"""Dense and landmark U-FGW pair builders for the current pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any

import numpy as np
import ot
from . import _telemetry as psutil
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from .geometry import align_spatial_for_cost


@dataclass
class PairBuilderResult:
    coupling: np.ndarray
    transport_mass: float
    source_mass: np.ndarray
    target_mass: np.ndarray
    diagnostics: dict[str, Any]
    source_assignment: np.ndarray | None = None
    target_assignment: np.ndarray | None = None
    source_sampling_mass: np.ndarray | None = None
    target_sampling_mass: np.ndarray | None = None

    def sample_pairs(
        self, n_pairs: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample original-cell indices from a dense or landmark coupling."""
        source_landmark, target_landmark = _sample_joint_indices(
            self.coupling, n_pairs, rng
        )
        if self.source_assignment is None and self.target_assignment is None:
            return source_landmark, target_landmark
        if self.source_assignment is None or self.target_assignment is None:
            raise RuntimeError("Incomplete landmark assignments in PairBuilderResult")
        source = _sample_assignment_members(
            source_landmark,
            self.source_assignment,
            self.source_sampling_mass,
            rng,
        )
        target = _sample_assignment_members(
            target_landmark,
            self.target_assignment,
            self.target_sampling_mass,
            rng,
        )
        return source, target


def _sample_joint_indices(
    coupling: np.ndarray, n_pairs: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    row_mass = coupling.sum(axis=1, dtype=np.float64)
    total = float(row_mass.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"Invalid coupling mass: {total}")
    source = rng.choice(
        coupling.shape[0], size=int(n_pairs), replace=True, p=row_mass / total
    )
    target = np.empty(int(n_pairs), dtype=np.int32)
    order = np.argsort(source, kind="stable")
    ordered = source[order]
    unique, starts, counts = np.unique(ordered, return_index=True, return_counts=True)
    for source_index, start, count in zip(unique, starts, counts):
        positions = order[start : start + count]
        conditional = coupling[source_index].astype(np.float64, copy=True)
        conditional /= conditional.sum()
        target[positions] = rng.choice(
            coupling.shape[1], size=count, replace=True, p=conditional
        )
    return source.astype(np.int32), target


def _sample_assignment_members(
    sampled_group: np.ndarray,
    assignment: np.ndarray,
    sampling_mass: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    weights = (
        np.ones(len(assignment), dtype=np.float64)
        if sampling_mass is None
        else np.asarray(sampling_mass, dtype=np.float64)
    )
    sampled = np.empty(len(sampled_group), dtype=np.int32)
    order = np.argsort(sampled_group, kind="stable")
    ordered = sampled_group[order]
    unique, starts, counts = np.unique(ordered, return_index=True, return_counts=True)
    for group, start, count in zip(unique, starts, counts):
        positions = order[start : start + count]
        members = np.flatnonzero(assignment == group)
        probabilities = weights[members].astype(np.float64, copy=True)
        probabilities /= probabilities.sum()
        sampled[positions] = rng.choice(
            members, size=count, replace=True, p=probabilities
        )
    return sampled


class _PeakMemory:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.start = self.peak = self.process.memory_info().rss
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _uniform_mass(length: int, supplied: np.ndarray | None) -> np.ndarray:
    if supplied is None:
        return np.full(length, 1.0 / length, dtype=np.float64)
    mass = np.asarray(supplied, dtype=np.float64)
    if mass.shape != (length,) or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError(f"Invalid mass vector with shape {mass.shape}; expected {(length,)}")
    if float(mass.sum()) <= 0:
        raise ValueError("Mass vector must have positive total mass")
    return mass


def robust_cost_scale(cost: np.ndarray, percentile: float = 50.0) -> float:
    values = np.asarray(cost, dtype=np.float64)
    positive = values[np.isfinite(values) & (values > 0)]
    if not len(positive):
        return 1.0
    scale = float(np.percentile(positive, percentile))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(positive.mean())
    return max(scale, 1e-12)


def _generalized_kl(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    positive = left > 0
    value = np.sum(left[positive] * np.log(left[positive] / np.maximum(right[positive], 1e-300)))
    return float(value - left.sum() + right.sum())


def _structure_cost(plan: np.ndarray, source_structure: np.ndarray, target_structure: np.ndarray) -> float:
    row = plan.sum(axis=1, dtype=np.float64)
    col = plan.sum(axis=0, dtype=np.float64)
    source_sq = np.square(source_structure, dtype=np.float64)
    target_sq = np.square(target_structure, dtype=np.float64)
    cross = source_structure.astype(np.float64) @ plan @ target_structure.astype(np.float64).T
    value = row @ source_sq @ row + col @ target_sq @ col - 2.0 * np.sum(cross * plan)
    return float(max(value, 0.0))


def _barycentric_stats(plan: np.ndarray, aligned_source_xy: np.ndarray, target_xy: np.ndarray) -> dict[str, float]:
    row_mass = plan.sum(axis=1, dtype=np.float64)
    valid = row_mass > 1e-15
    barycentric = np.zeros((len(plan), target_xy.shape[1]), dtype=np.float64)
    barycentric[valid] = (plan[valid] @ target_xy.astype(np.float64)) / row_mass[valid, None]
    displacement = np.linalg.norm(barycentric[valid] - aligned_source_xy[valid], axis=1)
    if not len(displacement):
        return {
            "barycentric_valid_source_fraction": 0.0,
            "barycentric_displacement_mean": float("nan"),
            "barycentric_displacement_median": float("nan"),
            "barycentric_displacement_p95": float("nan"),
        }
    return {
        "barycentric_valid_source_fraction": float(valid.mean()),
        "barycentric_displacement_mean": float(displacement.mean()),
        "barycentric_displacement_median": float(np.median(displacement)),
        "barycentric_displacement_p95": float(np.percentile(displacement, 95)),
    }


def _coupling_diagnostics(
    coupling_raw: np.ndarray,
    source_input_mass: np.ndarray,
    target_input_mass: np.ndarray,
    gene_cost: np.ndarray,
    direct_xy_cost: np.ndarray,
    source_structure: np.ndarray,
    target_structure: np.ndarray,
    aligned_source_xy: np.ndarray,
    target_xy: np.ndarray,
    gene_cost_scale: float,
    direct_xy_cost_scale: float,
    gene_weight: float,
    direct_xy_weight: float,
    structure_weight: float,
    unbalanced_weight: float,
    entropy_reg: float,
) -> dict[str, Any]:
    """Report interpretable single-plan terms without claiming the POT objective."""
    transport_mass = float(coupling_raw.sum(dtype=np.float64))
    probability = coupling_raw / max(transport_mass, 1e-300)
    positive = probability > 0
    entropy = float(-np.sum(probability[positive] * np.log(probability[positive])))
    row_mass = coupling_raw.sum(axis=1, dtype=np.float64)
    col_mass = coupling_raw.sum(axis=0, dtype=np.float64)
    gene_term = float(np.sum(coupling_raw * gene_cost, dtype=np.float64))
    xy_term = float(np.sum(coupling_raw * direct_xy_cost, dtype=np.float64))
    structure_term = _structure_cost(coupling_raw, source_structure, target_structure)
    marginal_kl = _generalized_kl(row_mass, source_input_mass) + _generalized_kl(col_mass, target_input_mass)
    reference = source_input_mass[:, None] * target_input_mass[None, :]
    entropy_kl = _generalized_kl(coupling_raw, reference)
    total = (
        gene_weight * gene_term
        + direct_xy_weight * xy_term
        + structure_weight * structure_term
        + unbalanced_weight * marginal_kl
        + entropy_reg * entropy_kl
    )
    stats = {
        "gene_cost": gene_term,
        "direct_xy_cost": xy_term,
        "fgw_structure_cost": structure_term,
        "unbalanced_penalty": marginal_kl,
        "entropy_term": entropy_kl,
        "total_objective_diagnostic": float(total),
        "single_plan_objective_proxy": float(total),
        "objective_diagnostic_kind": "single_plan_proxy_not_pot_fugw_objective",
        "objective_diagnostic_note": (
            "This proxy uses one plan and ordinary marginal/entropy KL; POT FUGW "
            "uses two equal-mass plans with tensor marginal/entropy KL."
        ),
        "transported_mass": transport_mass,
        "source_input_mass_total": float(source_input_mass.sum()),
        "target_input_mass_total": float(target_input_mass.sum()),
        "input_target_to_source_mass_ratio": float(
            target_input_mass.sum() / source_input_mass.sum()
        ),
        "source_mass_ratio": float(row_mass.sum() / source_input_mass.sum()),
        "target_mass_ratio": float(col_mass.sum() / target_input_mass.sum()),
        "coupling_entropy": entropy,
        "coupling_effective_support": float(np.exp(entropy)),
        "coupling_max_edge_probability": float(probability.max()),
        "gene_cosine_similarity": float(
            1.0 - gene_cost_scale * np.sum(probability * gene_cost, dtype=np.float64)
        ),
        "direct_xy_distance": float(
            direct_xy_cost_scale * np.sum(probability * direct_xy_cost, dtype=np.float64)
        ),
        "direct_xy_distance_normalized": float(
            np.sum(probability * direct_xy_cost, dtype=np.float64)
        ),
        "topology_distortion": float(_structure_cost(probability, source_structure, target_structure)),
    }
    stats.update(_barycentric_stats(probability, aligned_source_xy, target_xy))
    return stats



def _finite_scalar_or_none(value: Any) -> float | None:
    """Keep optional solver scalars compatible with strict JSON metadata."""
    return float(value) if value is not None and np.isfinite(value) else None


def _solver_convergence_diagnostics(log: dict, tolerance: float, max_iter: int) -> dict[str, Any]:
    """Report POT's strict outer BCD stopping rule without inferring inner convergence."""
    errors = np.asarray(log.get("error", []), dtype=np.float64).reshape(-1)
    final_error = float(errors[-1]) if len(errors) else None
    valid = bool(len(errors) and np.isfinite(errors).all() and np.all(errors >= 0))
    converged = bool(valid and final_error < tolerance)
    if not len(errors):
        reason = "convergence_not_reported"
    elif not valid:
        reason = "invalid_convergence_diagnostic"
    elif converged:
        reason = "tolerance_reached"
    elif len(errors) >= max_iter:
        reason = "max_iterations_reached"
    else:
        reason = "stopped_before_tolerance"
    return {
        "solver_iterations": len(errors),
        "solver_final_error": final_error if final_error is not None and np.isfinite(final_error) else None,
        "solver_converged": converged,
        "solver_termination_reason": reason,
        "solver_tolerance": float(tolerance),
        "solver_max_iterations": int(max_iter),
        "solver_convergence_criterion": "L1_change_of_first_plan < tolerance",
        "solver_convergence_scope": "outer_bcd_first_plan_only",
        "solver_inner_convergence": "not_reported_by_pot",
    }


class UFGWPairBuilder:
    """Dense U-FGW correctness reference; large inputs are rejected explicitly."""

    method = "ufgw_dense_reference"

    def __init__(
        self,
        *,
        gene_weight: float = 1.0,
        direct_xy_weight: float = 0.25,
        fgw_structure_weight: float = 0.25,
        unbalanced_weight: float = 1.0,
        entropy_reg: float = 0.03,
        spatial_align_method: str = "affine_rbf",
        cost_scale_percentile: float = 50.0,
        structure_scale_percentile: float = 90.0,
        structure_metric: str = "euclidean",
        max_dense_cells: int = 2000,
        max_dense_entries: int = 4_000_000,
        max_iter: int = 100,
        tolerance: float = 1e-5,
        max_iter_ot: int = 300,
        tolerance_ot: float = 1e-6,
        unbalanced_solver: str = "sinkhorn_log",
        retry_iteration_limits: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self.gene_weight = float(gene_weight)
        self.direct_xy_weight = float(direct_xy_weight)
        self.structure_weight = float(fgw_structure_weight)
        self.unbalanced_weight = float(unbalanced_weight)
        self.entropy_reg = float(entropy_reg)
        self.spatial_align_method = spatial_align_method
        self.cost_scale_percentile = float(cost_scale_percentile)
        self.structure_scale_percentile = float(structure_scale_percentile)
        self.structure_metric = structure_metric
        self.max_dense_cells = int(max_dense_cells)
        self.max_dense_entries = int(max_dense_entries)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.max_iter_ot = int(max_iter_ot)
        self.tolerance_ot = float(tolerance_ot)
        self.unbalanced_solver = unbalanced_solver
        self.retry_iteration_limits = retry_iteration_limits
        numeric = (self.gene_weight, self.direct_xy_weight, self.structure_weight,
                   self.unbalanced_weight, self.entropy_reg, self.cost_scale_percentile,
                   self.structure_scale_percentile, self.tolerance, self.tolerance_ot)
        if not np.isfinite(numeric).all():
            raise ValueError("U-FGW weights, percentiles and tolerances must be finite")
        if min(self.gene_weight, self.direct_xy_weight, self.structure_weight) < 0:
            raise ValueError("Cost weights must be non-negative")
        if self.unbalanced_weight <= 0 or self.entropy_reg < 0:
            raise ValueError("unbalanced_weight must be positive and entropy_reg non-negative")
        if self.unbalanced_solver not in {"sinkhorn", "sinkhorn_log", "mm", "lbfgsb"}:
            raise ValueError(f"Unknown U-FGW unbalanced solver: {self.unbalanced_solver}")
        if self.entropy_reg == 0 and self.unbalanced_solver in {"sinkhorn", "sinkhorn_log"}:
            raise ValueError("Zero entropy requires an explicit mm or lbfgsb solver; implicit solver switching is disabled")
        if not 0 <= self.cost_scale_percentile <= 100 or not 0 <= self.structure_scale_percentile <= 100:
            raise ValueError("U-FGW cost percentiles must lie between 0 and 100")
        if min(self.max_dense_cells, self.max_dense_entries, self.max_iter, self.max_iter_ot) < 1:
            raise ValueError("U-FGW size and iteration limits must be positive")
        if self.tolerance <= 0 or self.tolerance_ot <= 0:
            raise ValueError("U-FGW tolerances must be positive")
        if self.structure_metric != "euclidean":
            raise ValueError("The correctness-reference backend currently supports euclidean structure only")

    def build(
        self,
        source_gene_latent: np.ndarray,
        target_gene_latent: np.ndarray,
        source_xy: np.ndarray,
        target_xy: np.ndarray,
        source_mass: np.ndarray | None = None,
        target_mass: np.ndarray | None = None,
        **_metadata,
    ) -> PairBuilderResult:
        """Solve the two-plan KL relaxation and retain convergence diagnostics."""
        q0 = np.asarray(source_gene_latent, dtype=np.float32)
        q1 = np.asarray(target_gene_latent, dtype=np.float32)
        s0 = np.asarray(source_xy, dtype=np.float32)
        s1 = np.asarray(target_xy, dtype=np.float32)
        if q0.ndim != 2 or q1.ndim != 2 or q0.shape[1] != q1.shape[1]:
            raise ValueError(f"Incompatible gene latent shapes: {q0.shape}, {q1.shape}")
        if s0.shape != (len(q0), 2) or s1.shape != (len(q1), 2):
            raise ValueError(f"Expected two-dimensional XY arrays, got {s0.shape}, {s1.shape}")
        if not len(q0) or not len(q1) or q0.shape[1] == 0:
            raise ValueError("U-FGW requires nonempty cell populations and latent features")
        if not all(np.isfinite(values).all() for values in (q0, q1, s0, s1)):
            raise ValueError("U-FGW latent features and coordinates must be finite")
        if np.any(np.linalg.norm(q0, axis=1) == 0) or np.any(np.linalg.norm(q1, axis=1) == 0):
            raise ValueError("U-FGW cosine cost is undefined for zero-norm latent rows")
        if max(len(q0), len(q1)) > self.max_dense_cells or len(q0) * len(q1) > self.max_dense_entries:
            raise MemoryError(
                f"Dense U-FGW reference limit exceeded for {len(q0)}x{len(q1)} cells; "
                "use a scalable backend rather than constructing full matrices"
            )
        a = _uniform_mass(len(q0), source_mass)
        b = _uniform_mass(len(q1), target_mass)
        started = time.perf_counter()
        with _PeakMemory() as memory:
            aligned_s0 = align_spatial_for_cost(s0, s1, self.spatial_align_method)
            gene_raw = cdist(q0, q1, metric="cosine").astype(np.float64)
            xy_raw = cdist(aligned_s0, s1, metric="euclidean").astype(np.float64)
            source_structure_raw = cdist(s0, s0, metric=self.structure_metric).astype(np.float64)
            target_structure_raw = cdist(s1, s1, metric=self.structure_metric).astype(np.float64)
            scales = {
                "gene_cost_normalization_scale": robust_cost_scale(gene_raw, self.cost_scale_percentile),
                "direct_xy_cost_normalization_scale": robust_cost_scale(xy_raw, self.cost_scale_percentile),
                "source_structure_normalization_scale": robust_cost_scale(
                    source_structure_raw, self.structure_scale_percentile
                ),
                "target_structure_normalization_scale": robust_cost_scale(
                    target_structure_raw, self.structure_scale_percentile
                ),
            }
            gene = gene_raw / scales["gene_cost_normalization_scale"]
            direct_xy = xy_raw / scales["direct_xy_cost_normalization_scale"]
            source_structure = source_structure_raw / scales["source_structure_normalization_scale"]
            target_structure = target_structure_raw / scales["target_structure_normalization_scale"]
            linear_cost = self.gene_weight * gene + self.direct_xy_weight * direct_xy
            structure_scale = np.sqrt(self.structure_weight)
            solver = ot.gromov.fused_unbalanced_gromov_wasserstein
            solver_options = {}
            if self.unbalanced_solver == "sinkhorn_log":
                from .log_ufgw import fused_unbalanced_gromov_wasserstein
                solver = fused_unbalanced_gromov_wasserstein
                solver_options["retry_iteration_limits"] = self.retry_iteration_limits
            coupling, _second, log = solver(
                source_structure * structure_scale,
                target_structure * structure_scale,
                wx=a,
                wy=b,
                reg_marginals=self.unbalanced_weight,
                epsilon=self.entropy_reg,
                divergence="kl",
                unbalanced_solver=self.unbalanced_solver,
                alpha=1.0,
                M=linear_cost,
                max_iter=self.max_iter,
                tol=self.tolerance,
                max_iter_ot=self.max_iter_ot,
                tol_ot=self.tolerance_ot,
                log=True,
                **solver_options,
            )
            coupling = np.asarray(coupling, dtype=np.float64)
            if not np.isfinite(coupling).all() or np.any(coupling < 0) or coupling.sum() <= 0:
                raise FloatingPointError("U-FGW produced a non-finite or zero-mass coupling")
            diagnostics = _coupling_diagnostics(
                coupling, a, b, gene, direct_xy, source_structure, target_structure,
                aligned_s0, s1,
                scales["gene_cost_normalization_scale"],
                scales["direct_xy_cost_normalization_scale"],
                self.gene_weight, self.direct_xy_weight,
                self.structure_weight, self.unbalanced_weight, self.entropy_reg,
            )
        diagnostics.update(_solver_convergence_diagnostics(
            log, self.tolerance, int(log.get("max_iter", self.max_iter))))
        if self.unbalanced_solver == "sinkhorn_log":
            diagnostics.update({
                "solver_converged": bool(log["converged"]),
                "solver_actual_backend": log["solver_actual_backend"],
                "solver_convergence_scope": "outer_bcd_first_plan_and_both_final_inner_solves",
                "solver_inner_convergence": log["inner_converged"],
                "solver_inner_sample": log["inner_sample"],
                "solver_inner_feature": log["inner_feature"],
                "solver_attempts": log["attempts"],
                "solver_retry_count": log["retry_count"],
                "solver_initial_max_iterations": self.max_iter,
                "solver_initial_max_iterations_ot": self.max_iter_ot,
                "solver_max_iterations_ot": log["max_iter_ot"],
                "solver_tolerance_ot": self.tolerance_ot,
                "solver_first_plan_mass": log["first_plan_mass"],
                "solver_second_plan_mass": log["second_plan_mass"],
            })
        diagnostics.update(scales)
        diagnostics.update({
            "pairing_method": self.method,
            "gene_cost_metric": "cosine",
            "direct_xy_cost_metric": "euclidean",
            "structure_cost_metric": self.structure_metric,
            "cost_normalization": (
                f"gene_xy_nonzero_p{self.cost_scale_percentile:g};"
                f"structure_nonzero_p{self.structure_scale_percentile:g}"
            ),
            "gene_xy_cost_scale_percentile": self.cost_scale_percentile,
            "structure_cost_scale_percentile": self.structure_scale_percentile,
            "gene_weight": self.gene_weight,
            "direct_xy_weight": self.direct_xy_weight,
            "fgw_structure_weight": self.structure_weight,
            "unbalanced_weight": self.unbalanced_weight,
            "entropy_reg": self.entropy_reg,
            "solver": self.unbalanced_solver,
            "solver_linear_cost": _finite_scalar_or_none(log.get("linear_cost")),
            "solver_total_objective": _finite_scalar_or_none(log.get("fugw_cost")),
            "solver_objective_kind": "pot_two_plan_fugw_tensor_kl",
            "runtime_seconds": float(time.perf_counter() - started),
            "peak_memory_gib": float(memory.peak / 1024**3),
            "incremental_peak_memory_gib": float(max(0, memory.peak - memory.start) / 1024**3),
        })
        mass = float(coupling.sum(dtype=np.float64))
        return PairBuilderResult(coupling, mass, coupling.sum(1), coupling.sum(0), diagnostics)



def _landmark_compress(
    gene_latent: np.ndarray,
    xy: np.ndarray,
    input_mass: np.ndarray,
    n_landmarks: int,
    gene_weight: float,
    direct_xy_weight: float,
    structure_weight: float,
    random_state: int,
    projection_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Compress cells into mass-preserving landmarks without dense cell distances."""
    n_landmarks = min(int(n_landmarks), len(gene_latent))
    if n_landmarks == len(gene_latent):
        assignment = np.arange(len(gene_latent), dtype=np.int32)
        return (
            gene_latent.copy(),
            xy.copy(),
            input_mass.copy(),
            assignment,
            {
                "gene_landmark_quantization_cosine": 1.0,
                "xy_landmark_quantization_distance": 0.0,
            },
        )

    gene_norm = gene_latent / np.maximum(
        np.linalg.norm(gene_latent, axis=1, keepdims=True), 1e-12
    )
    xy_center = np.median(xy, axis=0, keepdims=True)
    xy_scale = np.sqrt(np.mean(np.square(xy - xy_center)))
    xy_feature = (xy - xy_center) / max(float(xy_scale), 1e-12)
    projected_gene = gene_norm
    if 0 < int(projection_dim) < gene_norm.shape[1]:
        projection_rng = np.random.default_rng(int(random_state))
        projection = projection_rng.normal(
            0.0,
            1.0 / np.sqrt(projection_dim),
            size=(gene_norm.shape[1], int(projection_dim)),
        ).astype(np.float32)
        projected_gene = gene_norm @ projection
    feature = np.concatenate(
        [
            projected_gene * np.sqrt(max(gene_weight, 1e-12)),
            xy_feature
            * np.sqrt(max(direct_xy_weight + structure_weight, 1e-12)),
        ],
        axis=1,
    ).astype(np.float32)
    model = MiniBatchKMeans(
        n_clusters=n_landmarks,
        init="k-means++",
        n_init=1,
        max_iter=100,
        batch_size=min(4096, len(feature)),
        max_no_improvement=10,
        reassignment_ratio=0.0,
        random_state=int(random_state),
    )
    assignment = model.fit_predict(feature, sample_weight=input_mass).astype(np.int32)
    occupied = np.unique(assignment)
    if len(occupied) != n_landmarks:
        remap = np.full(n_landmarks, -1, dtype=np.int32)
        remap[occupied] = np.arange(len(occupied), dtype=np.int32)
        assignment = remap[assignment]
        n_landmarks = len(occupied)

    landmark_mass = np.bincount(
        assignment, weights=input_mass, minlength=n_landmarks
    ).astype(np.float64)
    landmark_gene = np.zeros((n_landmarks, gene_latent.shape[1]), dtype=np.float64)
    landmark_xy = np.zeros((n_landmarks, 2), dtype=np.float64)
    np.add.at(landmark_gene, assignment, gene_latent * input_mass[:, None])
    np.add.at(landmark_xy, assignment, xy * input_mass[:, None])
    landmark_gene /= landmark_mass[:, None]
    landmark_xy /= landmark_mass[:, None]

    assigned_gene = landmark_gene[assignment]
    cosine = np.sum(gene_latent * assigned_gene, axis=1) / np.maximum(
        np.linalg.norm(gene_latent, axis=1)
        * np.linalg.norm(assigned_gene, axis=1),
        1e-12,
    )
    xy_error = np.linalg.norm(xy - landmark_xy[assignment], axis=1)
    diagnostics = {
        "gene_landmark_quantization_cosine": float(
            np.average(cosine, weights=input_mass)
        ),
        "xy_landmark_quantization_distance": float(
            np.average(xy_error, weights=input_mass)
        ),
    }
    return (
        landmark_gene.astype(np.float32),
        landmark_xy.astype(np.float32),
        landmark_mass,
        assignment,
        diagnostics,
    )


def _distribute_landmark_mass(
    landmark_transport_mass: np.ndarray,
    assignment: np.ndarray,
    cell_input_mass: np.ndarray,
    landmark_input_mass: np.ndarray,
) -> np.ndarray:
    fraction = cell_input_mass / landmark_input_mass[assignment]
    return landmark_transport_mass[assignment] * fraction


class ScalableUFGWPairBuilder(UFGWPairBuilder):
    """Exact on small units and mass-preserving landmark U-FGW on large units."""

    method = "ufgw_auto"

    def __init__(
        self,
        *,
        n_landmarks: int = 512,
        landmark_projection_dim: int = 32,
        random_state: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.n_landmarks = int(n_landmarks)
        self.landmark_projection_dim = int(landmark_projection_dim)
        self.random_state = int(random_state)
        if self.n_landmarks < 2:
            raise ValueError("n_landmarks must be at least 2")

    def build(
        self,
        source_gene_latent: np.ndarray,
        target_gene_latent: np.ndarray,
        source_xy: np.ndarray,
        target_xy: np.ndarray,
        source_mass: np.ndarray | None = None,
        target_mass: np.ndarray | None = None,
        **metadata,
    ) -> PairBuilderResult:
        """Use dense U-FGW or preserve every cell through mass-weighted landmarks."""
        n_source = len(source_gene_latent)
        n_target = len(target_gene_latent)
        if (
            max(n_source, n_target) <= self.max_dense_cells
            and n_source * n_target <= self.max_dense_entries
        ):
            result = super().build(
                source_gene_latent,
                target_gene_latent,
                source_xy,
                target_xy,
                source_mass,
                target_mass,
                **metadata,
            )
            result.diagnostics.update({
                "pairing_method": "ufgw_dense_exact",
                "approximation": False,
                "n_source_landmarks": n_source,
                "n_target_landmarks": n_target,
                "source_compression_ratio": 1.0,
                "target_compression_ratio": 1.0,
            })
            return result

        q0 = np.asarray(source_gene_latent, dtype=np.float32)
        q1 = np.asarray(target_gene_latent, dtype=np.float32)
        s0 = np.asarray(source_xy, dtype=np.float32)
        s1 = np.asarray(target_xy, dtype=np.float32)
        if q0.ndim != 2 or q1.ndim != 2 or q0.shape[1] != q1.shape[1]:
            raise ValueError(f"Incompatible gene latent shapes: {q0.shape}, {q1.shape}")
        if s0.shape != (n_source, 2) or s1.shape != (n_target, 2):
            raise ValueError(f"Expected two-dimensional XY arrays, got {s0.shape}, {s1.shape}")
        a = _uniform_mass(n_source, source_mass)
        b = _uniform_mass(n_target, target_mass)
        started = time.perf_counter()
        with _PeakMemory() as memory:
            lq0, ls0, la, assign0, quant0 = _landmark_compress(
                q0,
                s0,
                a,
                self.n_landmarks,
                self.gene_weight,
                self.direct_xy_weight,
                self.structure_weight,
                self.random_state,
                self.landmark_projection_dim,
            )
            lq1, ls1, lb, assign1, quant1 = _landmark_compress(
                q1,
                s1,
                b,
                self.n_landmarks,
                self.gene_weight,
                self.direct_xy_weight,
                self.structure_weight,
                self.random_state + 1,
                self.landmark_projection_dim,
            )
            landmark_builder = UFGWPairBuilder(
                gene_weight=self.gene_weight,
                direct_xy_weight=self.direct_xy_weight,
                fgw_structure_weight=self.structure_weight,
                unbalanced_weight=self.unbalanced_weight,
                entropy_reg=self.entropy_reg,
                spatial_align_method=self.spatial_align_method,
                cost_scale_percentile=self.cost_scale_percentile,
                structure_scale_percentile=self.structure_scale_percentile,
                structure_metric=self.structure_metric,
                max_dense_cells=max(len(lq0), len(lq1)),
                max_dense_entries=len(lq0) * len(lq1),
                max_iter=self.max_iter,
                tolerance=self.tolerance,
                max_iter_ot=self.max_iter_ot,
                tolerance_ot=self.tolerance_ot,
                unbalanced_solver=self.unbalanced_solver,
                retry_iteration_limits=self.retry_iteration_limits,
            )
            landmark = landmark_builder.build(lq0, lq1, ls0, ls1, la, lb)
            source_transport = _distribute_landmark_mass(
                landmark.source_mass, assign0, a, la
            )
            target_transport = _distribute_landmark_mass(
                landmark.target_mass, assign1, b, lb
            )

        diagnostics = dict(landmark.diagnostics)
        diagnostics.update({
            "pairing_method": "ufgw_landmark",
            "approximation": True,
            "diagnostic_scope": "mass_weighted_landmarks",
            "n_source_cells": n_source,
            "n_target_cells": n_target,
            "n_source_landmarks": len(lq0),
            "n_target_landmarks": len(lq1),
            "landmark_projection_dim": self.landmark_projection_dim,
            "source_compression_ratio": float(n_source / len(lq0)),
            "target_compression_ratio": float(n_target / len(lq1)),
            "source_gene_landmark_quantization_cosine": quant0[
                "gene_landmark_quantization_cosine"
            ],
            "target_gene_landmark_quantization_cosine": quant1[
                "gene_landmark_quantization_cosine"
            ],
            "source_xy_landmark_quantization_distance": quant0[
                "xy_landmark_quantization_distance"
            ],
            "target_xy_landmark_quantization_distance": quant1[
                "xy_landmark_quantization_distance"
            ],
            "source_input_mass_total": float(a.sum()),
            "target_input_mass_total": float(b.sum()),
            "input_target_to_source_mass_ratio": float(b.sum() / a.sum()),
            "runtime_seconds": float(time.perf_counter() - started),
            "peak_memory_gib": float(memory.peak / 1024**3),
            "incremental_peak_memory_gib": float(
                max(0, memory.peak - memory.start) / 1024**3
            ),
        })
        return PairBuilderResult(
            coupling=landmark.coupling,
            transport_mass=landmark.transport_mass,
            source_mass=source_transport,
            target_mass=target_transport,
            diagnostics=diagnostics,
            source_assignment=assign0,
            target_assignment=assign1,
            source_sampling_mass=a,
            target_sampling_mass=b,
        )


