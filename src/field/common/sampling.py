"""Original deployment population sampler and whole-cloud geometry."""
import hashlib
from numbers import Integral, Real
import numpy as np

def _require_integer(value, name, minimum=None):
    """Reject boolean or fractional settings before using them as counts or indices."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or (minimum is not None and value < minimum)):
        raise ValueError(f'{name} must be an integer' + (f' >= {minimum}' if minimum is not None else ''))


def _real_array(value, name):
    """Require real finite numeric input without coercing away invalid values."""
    value = np.asarray(value)
    if value.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must contain finite real numeric values')
    for start in range(0, value.size, 1_000_000):
        if not np.isfinite(value.flat[start:start+1_000_000]).all():
            raise ValueError(f'{name} must contain finite real numeric values')
    return value


def stable_seed(seed: int, value: str) -> int:
    """Derive the original deterministic pair-specific deployment seed."""
    _require_integer(seed, 'seed')
    seed = int(seed)
    if not isinstance(value, str):
        raise ValueError('Seed identity must be a string')
    digest = hashlib.blake2b(value.encode(), digest_size=8).digest()
    return int((seed + int.from_bytes(digest, "little")) % (2**63 - 1))

def rms_radius(coords: np.ndarray) -> float:
    """Measure whole-cloud RMS radius using the original float64 reduction."""
    values = _real_array(coords, 'coordinates')
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise ValueError('Coordinates must be a nonempty point matrix')
    values = np.asarray(coords, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    radius = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(radius):
        raise ValueError('Coordinate RMS radius is nonfinite')
    return radius

def scale_shape(
    all_coords: np.ndarray,
    selected_indices: np.ndarray,
    target_radius: float,
    output_center: np.ndarray,
) -> np.ndarray:
    """Scale the full predicted cloud before selecting the unchanged shared parent indices."""
    points = _real_array(all_coords, 'predicted coordinates')
    if points.ndim != 2 or not len(points) or not points.shape[1]:
        raise ValueError('Predicted coordinates must be a nonempty point matrix')
    selected_indices = np.asarray(selected_indices)
    if (selected_indices.ndim != 1 or not len(selected_indices) or selected_indices.dtype.kind not in 'iu'
            or (selected_indices < 0).any() or selected_indices.max() >= len(points)):
        raise ValueError('Selected parent indices must be valid nonempty integer indices')
    center = _real_array(output_center, 'output center')
    if center.shape != (points.shape[1],):
        raise ValueError('Output center dimension differs from the point cloud')
    if (isinstance(target_radius, (bool, np.bool_)) or not isinstance(target_radius, Real)
            or not np.isfinite(target_radius) or target_radius <= 0):
        raise ValueError('Target radius must be finite and positive')
    values = np.asarray(all_coords, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    radius = rms_radius(values)
    if radius <= 1e-12:
        raise ValueError("predicted point cloud has zero RMS radius")
    output = centered[selected_indices] * (float(target_radius) / radius)
    output += np.asarray(output_center, dtype=np.float64)[None]
    with np.errstate(over='ignore', invalid='ignore'):
        stored = output.astype(np.float32)
    if not np.isfinite(stored).all():
        raise ValueError('Scaled coordinates are not finite in float32')
    return stored

def population_sample(logw, pair_id, seed=42):
    """Apply the original clipped growth weights and pair-seeded population sampling."""
    _require_integer(seed, 'seed')
    logw = _real_array(logw, 'log weights')
    if logw.ndim != 1 or not len(logw) or not np.isfinite(logw).all():
        raise ValueError("Need finite nonempty log weights")
    weights=np.exp(np.clip(logw.astype(np.float64),-4.0,4.0))
    ratio=float(np.clip(weights.mean(),0.05,20.0))
    n=max(1,int(round(len(logw)*ratio)))
    parent=np.random.default_rng(stable_seed(seed,str(pair_id))+4).choice(len(logw),n,replace=n>len(logw),p=weights/weights.sum()).astype(np.int64)
    return parent,weights,ratio
