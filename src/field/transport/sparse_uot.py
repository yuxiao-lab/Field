"""Sparse candidate-graph UOT for whole-slice cell matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from pynndescent import NNDescent
from scipy import sparse
from sklearn.random_projection import SparseRandomProjection

from .geometry import align_spatial_for_cost


@dataclass
class SparseUOTResult:
    source_local_index: np.ndarray
    target_local_index: np.ndarray
    row_mass: np.ndarray
    col_mass: np.ndarray
    transport_mass: float
    stats: Dict[str, float | int | bool | str]


def _paired_squared_distances(
    left: np.ndarray,
    right: np.ndarray,
    left_index: np.ndarray,
    right_index: np.ndarray,
    chunk_size: int = 32768,
) -> np.ndarray:
    result = np.empty(len(left_index), dtype=np.float32)
    left_norm = np.einsum("ij,ij->i", left, left, dtype=np.float64)
    right_norm = np.einsum("ij,ij->i", right, right, dtype=np.float64)
    for start in range(0, len(left_index), chunk_size):
        stop = min(start + chunk_size, len(left_index))
        li = left_index[start:stop]
        ri = right_index[start:stop]
        dot = np.einsum(
            "ij,ij->i", left[li], right[ri], dtype=np.float64, optimize=True
        )
        distance = left_norm[li] + right_norm[ri] - 2.0 * dot
        result[start:stop] = np.maximum(distance, 0.0).astype(np.float32)
    return result


def _estimate_cost_scales(
    s0: np.ndarray,
    s1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    sample_count = max(1024, int(n_samples))
    i = rng.integers(0, len(s0), size=sample_count, dtype=np.int64)
    j = rng.integers(0, len(s1), size=sample_count, dtype=np.int64)
    spatial = np.square(s0[i] - s1[j]).sum(axis=1, dtype=np.float64)
    gene = _paired_squared_distances(q0, q1, i, j)
    return (
        float(np.mean(spatial) + 1e-8),
        float(np.median(spatial)),
        float(np.mean(gene, dtype=np.float64) + 1e-8),
        float(np.median(gene)),
    )


def _candidate_features(
    s0: np.ndarray,
    s1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    spatial_mean: float,
    gene_mean: float,
    spatial_weight: float,
    gene_weight: float,
    projection_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    projection_dim = min(max(2, int(projection_dim)), q0.shape[1])
    projector = SparseRandomProjection(
        n_components=projection_dim,
        dense_output=True,
        random_state=int(seed),
    )
    projector.fit(np.zeros((1, q0.shape[1]), dtype=np.float32))
    q0_projected = np.asarray(projector.transform(q0), dtype=np.float32)
    q1_projected = np.asarray(projector.transform(q1), dtype=np.float32)
    spatial_scale = np.sqrt(float(spatial_weight) / spatial_mean)
    gene_scale = np.sqrt(float(gene_weight) / gene_mean)
    f0 = np.concatenate([s0 * spatial_scale, q0_projected * gene_scale], axis=1)
    f1 = np.concatenate([s1 * spatial_scale, q1_projected * gene_scale], axis=1)
    return f0.astype(np.float32), f1.astype(np.float32)


def _bidirectional_candidate_edges(
    features0: np.ndarray,
    features1: np.ndarray,
    n_neighbors: int,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    k01 = min(max(1, int(n_neighbors)), max(1, len(features1) - 1))
    k10 = min(max(1, int(n_neighbors)), max(1, len(features0) - 1))
    index1 = NNDescent(
        features1,
        n_neighbors=k01,
        metric="euclidean",
        random_state=int(seed),
        n_jobs=int(n_jobs),
        low_memory=True,
    )
    neighbors01, _ = index1.query(features0, k=k01)
    del index1
    index0 = NNDescent(
        features0,
        n_neighbors=k10,
        metric="euclidean",
        random_state=int(seed) + 1,
        n_jobs=int(n_jobs),
        low_memory=True,
    )
    neighbors10, _ = index0.query(features1, k=k10)
    del index0

    rows = np.concatenate(
        [
            np.repeat(np.arange(len(features0), dtype=np.int64), k01),
            neighbors10.reshape(-1).astype(np.int64),
        ]
    )
    cols = np.concatenate(
        [
            neighbors01.reshape(-1).astype(np.int64),
            np.repeat(np.arange(len(features1), dtype=np.int64), k10),
        ]
    )
    keys = np.unique(rows * np.int64(len(features1)) + cols)
    return keys // np.int64(len(features1)), keys % np.int64(len(features1))


def _sparse_sinkhorn_unbalanced(
    rows: np.ndarray,
    cols: np.ndarray,
    cost: np.ndarray,
    shape: tuple[int, int],
    reg: float,
    reg_m: float,
    max_iter: int,
    tolerance: float,
) -> tuple[sparse.csr_matrix, float, int, bool, float]:
    """Solve sparse KL-unbalanced OT and return its checked log-scaling residual."""
    if not np.isfinite((reg, reg_m, tolerance)).all() or tolerance <= 0 or max_iter < 1:
        raise ValueError("Sparse UOT requires finite regularizers, positive tolerance and iterations")
    if not np.isfinite(cost).all() or np.any(np.asarray(cost) < 0):
        raise ValueError("Sparse UOT costs must be finite and nonnegative")
    if reg <= 0 or reg_m <= 0:
        raise ValueError(f"reg and reg_m must be positive, got {reg}, {reg_m}")
    exponent = -np.clip(np.asarray(cost, dtype=np.float64) / float(reg), 0.0, 700.0)
    kernel_data = np.exp(exponent)
    kernel_data = np.maximum(kernel_data, np.finfo(np.float64).tiny)
    kernel_data *= 1.0 / (int(shape[0]) * int(shape[1]))
    kernel = sparse.coo_matrix((kernel_data, (rows, cols)), shape=shape).tocsr()
    kernel.sum_duplicates()
    kernel.sort_indices()
    transpose = kernel.transpose().tocsr()

    n0, n1 = shape
    a = np.full(n0, 1.0 / n0, dtype=np.float64)
    b = np.full(n1, 1.0 / n1, dtype=np.float64)
    tau = float(reg_m) / (float(reg_m) + float(reg))
    u = np.ones(n0, dtype=np.float64)
    v = np.ones(n1, dtype=np.float64)
    converged = False
    residual = float("inf")
    iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        old_u = u
        old_v = v
        kv = np.maximum(kernel @ old_v, np.finfo(np.float64).tiny)
        u = np.power(np.clip(a / kv, 1e-300, 1e300), tau)
        ktu = np.maximum(transpose @ u, np.finfo(np.float64).tiny)
        v = np.power(np.clip(b / ktu, 1e-300, 1e300), tau)
        u = np.clip(u, 1e-150, 1e150)
        v = np.clip(v, 1e-150, 1e150)
        iterations = iteration
        if iteration == 1 or iteration % 10 == 0:
            du = np.max(np.abs(np.log(u) - np.log(old_u)))
            dv = np.max(np.abs(np.log(v) - np.log(old_v)))
            residual = float(max(du, dv))
            if residual < float(tolerance):
                converged = True
                break

    edge_rows = np.repeat(
        np.arange(n0, dtype=np.int64), np.diff(kernel.indptr)
    )
    coupling_data = u[edge_rows] * kernel.data * v[kernel.indices]
    if not np.isfinite(coupling_data).all() or coupling_data.sum() <= 0:
        raise FloatingPointError("Sparse UOT produced invalid coupling weights")
    coupling = sparse.csr_matrix(
        (coupling_data, kernel.indices.copy(), kernel.indptr.copy()), shape=shape
    )
    return coupling, float(coupling_data.sum()), iterations, converged, residual


def _expected_coverage(marginal: np.ndarray, n_pairs: int) -> float:
    marginal = np.clip(np.asarray(marginal, dtype=np.float64), 0.0, 1.0)
    return float(np.mean(-np.expm1(int(n_pairs) * np.log1p(-marginal))))


def solve_sparse_whole_slice_uot(
    z0: np.ndarray,
    z1: np.ndarray,
    n_pairs: int,
    seed: int,
    reg: float = 0.03,
    reg_m: float = 1.0,
    spatial_weight: float = 5.0,
    gene_weight: float = 0.3,
    spatial_align_method: str = "affine_rbf",
    n_neighbors: int = 32,
    projection_dim: int = 32,
    scale_samples: int = 65536,
    max_iter: int = 200,
    tolerance: float = 1e-4,
    n_jobs: int = 1,
) -> SparseUOTResult:
    """Approximate full-slice UOT while keeping every cell eligible."""
    z0 = np.asarray(z0, dtype=np.float32)
    z1 = np.asarray(z1, dtype=np.float32)
    if z0.ndim != 2 or z1.ndim != 2 or z0.shape[1] != z1.shape[1]:
        raise ValueError(f"Incompatible states: {z0.shape}, {z1.shape}")
    if z0.shape[1] < 3 or not np.isfinite(z0).all() or not np.isfinite(z1).all():
        raise ValueError("Whole-slice UOT requires finite 2D coordinates and latent features")
    if (not np.isfinite((spatial_weight, gene_weight)).all()
            or min(spatial_weight, gene_weight) < 0 or spatial_weight + gene_weight <= 0):
        raise ValueError("Whole-slice cost weights must be finite, nonnegative and have positive sum")
    if int(n_pairs) < 1 or int(n_neighbors) < 1:
        raise ValueError("Whole-slice pair and neighbor counts must be positive")
    if len(z0) < 2 or len(z1) < 2:
        raise ValueError("Whole-slice sparse UOT requires at least two cells per side")
    rng = np.random.default_rng(int(seed))
    s0 = align_spatial_for_cost(
        z0[:, :2], z1[:, :2], method=spatial_align_method
    )
    s1 = z1[:, :2]
    q0 = z0[:, 2:]
    q1 = z1[:, 2:]
    spatial_mean, spatial_median, gene_mean, gene_median = _estimate_cost_scales(
        s0, s1, q0, q1, scale_samples, rng
    )
    features0, features1 = _candidate_features(
        s0,
        s1,
        q0,
        q1,
        spatial_mean,
        gene_mean,
        spatial_weight,
        gene_weight,
        projection_dim,
        seed,
    )
    rows, cols = _bidirectional_candidate_edges(
        features0, features1, n_neighbors, seed, n_jobs
    )
    del features0, features1
    if np.unique(rows).size != len(z0) or np.unique(cols).size != len(z1):
        raise RuntimeError("Bidirectional candidate graph does not cover every cell")

    spatial_cost = np.square(s0[rows] - s1[cols]).sum(axis=1, dtype=np.float64)
    gene_cost = _paired_squared_distances(q0, q1, rows, cols)
    weighted = (
        float(spatial_weight) * spatial_cost / spatial_mean
        + float(gene_weight) * gene_cost / gene_mean
    )
    cost = (weighted / (float(spatial_weight) + float(gene_weight))).astype(
        np.float64
    )
    coupling, transport_mass, iterations, converged, residual = (
        _sparse_sinkhorn_unbalanced(
            rows,
            cols,
            cost,
            (len(z0), len(z1)),
            reg,
            reg_m,
            max_iter,
            tolerance,
        )
    )
    del rows, cols, spatial_cost, gene_cost, weighted, cost
    edge_rows = np.repeat(
        np.arange(len(z0), dtype=np.int32), np.diff(coupling.indptr)
    )
    probability = coupling.data.astype(np.float64, copy=True)
    probability /= probability.sum()
    selected = rng.choice(len(probability), size=int(n_pairs), replace=True, p=probability)
    source = edge_rows[selected]
    target = coupling.indices[selected].astype(np.int32)
    row_mass = np.asarray(coupling.sum(axis=1)).ravel().astype(np.float64)
    col_mass = np.asarray(coupling.sum(axis=0)).ravel().astype(np.float64)
    row_mass /= row_mass.sum()
    col_mass /= col_mass.sum()
    entropy = float(-np.sum(probability * np.log(probability + 1e-300)))
    stats: Dict[str, float | int | bool | str] = {
        "uot_backend": "sparse_bidirectional_pynndescent",
        "candidate_neighbors": int(n_neighbors),
        "candidate_projection_dim": int(projection_dim),
        "candidate_edges": int(coupling.nnz),
        "candidate_density": float(coupling.nnz / (len(z0) * len(z1))),
        "sinkhorn_iterations": int(iterations),
        "sinkhorn_converged": bool(converged),
        "sinkhorn_log_residual": float(residual),
        "sinkhorn_tolerance": float(tolerance),
        "sinkhorn_max_iterations": int(max_iter),
        "sinkhorn_termination_reason": "tolerance_reached" if converged else "max_iterations_reached",
        "sinkhorn_convergence_criterion": "max_log_scaling_change < tolerance",
        "sinkhorn_residual_iteration": 1 if iterations < 10 else (iterations // 10) * 10,
        "coupling_entropy": entropy,
        "coupling_effective_support": float(np.exp(entropy)),
        "coupling_max_edge_probability": float(probability.max()),
        "gene_cost_mean_raw": float(gene_mean),
        "gene_cost_median_raw": float(gene_median),
        "spatial_cost_mean_raw": float(spatial_mean),
        "spatial_cost_median_raw": float(spatial_median),
        "gene_to_spatial_mean_raw": float(gene_mean / spatial_mean),
        "expected_T1_coverage": _expected_coverage(row_mass, n_pairs),
        "expected_T2_coverage": _expected_coverage(col_mass, n_pairs),
    }
    return SparseUOTResult(
        source_local_index=source,
        target_local_index=target,
        row_mass=row_mass,
        col_mass=col_mass,
        transport_mass=transport_mass,
        stats=stats,
    )
