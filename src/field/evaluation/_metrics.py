"""Selected evaluation kernels, including the original human ODS correction."""
from __future__ import annotations
import hashlib
import math
import numpy as np
from scipy.stats import rankdata

HIGHER_IS_BETTER = {"de_score", "de_direction", "occupancy_dice"}


LOWER_IS_BETTER = {
    "mmd_u",
    "variogram",
    "d2_shape",
    "scale_log_ratio_abs",
    "neighborhood_mmd",
}


def _sample_rows(x: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= limit:
        return x
    return x[rng.choice(len(x), size=limit, replace=False)]


def _metric_rng(seed: int, metric: str) -> np.random.Generator:
    """Stable metric-specific randomness; metrics cannot perturb each other."""
    digest = hashlib.blake2b(metric.encode("utf-8"), digest_size=8).digest()
    offset = int.from_bytes(digest, "little")
    return np.random.default_rng((int(seed) + offset) % (2**63 - 1))


def _squared_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared distances without materializing an N x M x D array."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    dist2 = np.sum(a * a, axis=1, keepdims=True) + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(dist2, 0.0)


def _validate_metric_inputs(
    pred_x: np.ndarray,
    pred_c: np.ndarray,
    true_x: np.ndarray,
    true_c: np.ndarray,
    ref_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = tuple(np.asarray(value) for value in (pred_x, pred_c, true_x, true_c, ref_x))
    pred_x, pred_c, true_x, true_c, ref_x = arrays
    if pred_x.ndim != 2 or true_x.ndim != 2 or ref_x.ndim != 2:
        raise ValueError("Expression matrices must be two-dimensional")
    if pred_c.ndim != 2 or true_c.ndim != 2 or pred_c.shape[1] != 2 or true_c.shape[1] != 2:
        raise ValueError("Spatial coordinate matrices must have shape (n_cells, 2)")
    if pred_x.shape[0] != pred_c.shape[0] or true_x.shape[0] != true_c.shape[0]:
        raise ValueError("Expression and coordinates must have the same cell count for prediction and truth")
    if pred_x.shape[1] != true_x.shape[1] or true_x.shape[1] != ref_x.shape[1]:
        raise ValueError("Prediction, truth, and reference must have identical ordered gene dimensions")
    if min(len(pred_x), len(true_x), len(ref_x)) < 16:
        raise ValueError("All expression inputs need at least 16 cells for neighborhood metrics")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("Metric inputs contain NaN or infinite values")
    if _rms_radius(pred_c) <= 1e-12 or _rms_radius(true_c) <= 1e-12:
        raise ValueError("Prediction and truth coordinates must each have non-zero spatial radius")
    return tuple(np.asarray(value, dtype=np.float32) for value in arrays)


def directional_concordance(pred_x: np.ndarray, true_x: np.ndarray, ref_x: np.ndarray) -> float:
    pred_delta = pred_x.mean(axis=0) - ref_x.mean(axis=0)
    true_delta = true_x.mean(axis=0) - ref_x.mean(axis=0)
    ref_level = ref_x.mean(axis=0)
    p, t, r = (rankdata(v) for v in (pred_delta, true_delta, ref_level))
    if any(np.std(v) <= 1e-12 for v in (p, t, r)):
        return 0.0
    corr = np.corrcoef(np.stack([p, t, r]))
    denom = np.sqrt(max((1.0 - corr[0, 2] ** 2) * (1.0 - corr[1, 2] ** 2), 1e-12))
    value = (corr[0, 1] - corr[0, 2] * corr[1, 2]) / denom
    return float(value) if np.isfinite(value) else 0.0


def _median_gamma(x: np.ndarray, rng: np.random.Generator) -> float:
    x = _sample_rows(x, 1000, rng)
    dist2 = _squared_euclidean(x, x)
    values = dist2[np.triu_indices(len(x), k=1)]
    median = float(np.median(values[values > 0])) if np.any(values > 0) else 1.0
    return 1.0 / max(median, 1e-8)


def _rms_radius(coords: np.ndarray) -> float:
    centred = coords - coords.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(centred**2, axis=1))))


def canonicalize_2d(coords: np.ndarray) -> tuple[np.ndarray, float]:
    centred = np.asarray(coords, dtype=np.float64) - np.mean(coords, axis=0, keepdims=True)
    rms = _rms_radius(coords)
    if rms <= 1e-12:
        raise ValueError("Cannot score a point cloud with zero spatial radius")
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return (centred / rms) @ vt.T, rms


def _pair_distances(coords: np.ndarray, rng: np.random.Generator, n_pairs: int) -> np.ndarray:
    if len(coords) < 2:
        return np.empty(0, dtype=np.float64)
    left = rng.integers(0, len(coords), size=n_pairs)
    right = rng.integers(0, len(coords) - 1, size=n_pairs)
    right += right >= left
    return np.sqrt(np.sum((coords[left] - coords[right]) ** 2, axis=1))


def _occupancy(coords: np.ndarray, grid_size: int) -> set[tuple[int, int]]:
    scaled = np.floor((coords + 3.0) * grid_size / 6.0).astype(int)
    scaled = np.clip(scaled, 0, grid_size - 1)
    return {tuple(row) for row in scaled}


def _canonicalize_ods_2d(coords: np.ndarray) -> np.ndarray:
    """Preserve spatial handedness using the original human ODS-only correction."""
    c = np.asarray(coords, dtype=np.float64)
    c = c - c.mean(0, keepdims=True)
    r = float(np.sqrt(np.sum(c * c, axis=1).mean()))
    if not np.isfinite(r) or r <= 1e-12:
        raise ValueError('Nonfinite or zero spatial radius')
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    basis = vt.T.copy()
    if np.linalg.det(basis) < 0:
        basis[:, 1] *= -1
    return (c / r) @ basis


def occupancy_dice_2d(pred_c: np.ndarray, true_c: np.ndarray, grid_size: int = 16) -> float:
    """ODS Dice with the original human right-handed PCA correction."""
    pred_z = _canonicalize_ods_2d(pred_c)
    true_z = _canonicalize_ods_2d(true_c)
    true_occ = _occupancy(true_z, grid_size)
    # A right-handed basis makes the remaining sign ambiguity a proper rotation.
    # Flipping one PCA axis alone would incorrectly credit reflected shapes.
    score = 0.0
    for signs in ((1.0, 1.0), (-1.0, -1.0)):
        pred_occ = _occupancy(pred_z * np.asarray(signs), grid_size)
        score = max(score, 2.0 * len(pred_occ & true_occ) / max(len(pred_occ) + len(true_occ), 1))
    return float(score)


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(p_values, dtype=np.float64), nan=1.0)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0.0, 1.0)
    return output


def _distance(value: float, ceiling: float, metric: str) -> float:
    if metric == "scale_log_ratio":
        value, ceiling = abs(value), abs(ceiling)
    return ceiling - value if metric in HIGHER_IS_BETTER else value - ceiling


def metric_skill(value: float, floor: float, ceiling: float, metric: str) -> float:
    """Official-style hyperbolic calibration: floor maps to 0.5, ceiling to 1."""
    if not all(math.isfinite(x) for x in (value, floor, ceiling)):
        return 0.0
    d_value = _distance(value, ceiling, metric)
    d_floor = _distance(floor, ceiling, metric)
    if d_value <= 0:
        return 1.0
    if d_floor <= 1e-12:
        return 0.0
    return float(min(d_floor / (d_floor + d_value), 1.0))


def target_halves(labels, rng):
    """V57/V68 per-label random split; singleton classes go to the left."""
    left, right = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        midpoint = max(1, len(indices) // 2)
        left.extend(indices[:midpoint])
        right.extend(indices[midpoint:])
    if min(len(left), len(right)) < 16:
        raise ValueError("Each T2 split needs >=16 cells; check class sizes/labels")
    return np.asarray(left, np.int64), np.asarray(right, np.int64)

