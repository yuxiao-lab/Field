"""Canonical time, normalized XY and source-only kNN features."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

DEFAULT_STAGE_ORDER = tuple(f"E{x}.5" for x in range(9,17))

def default_stage_time_map(gamma=.6, stage_order=None):
    stages = tuple(DEFAULT_STAGE_ORDER if stage_order is None else stage_order)
    if len(stages)<2 or len(set(stages))!=len(stages):
        raise ValueError("Need at least two unique ordered stages")
    return {stage: float((i/(len(stages)-1))**float(gamma)) for i,stage in enumerate(stages)}

def make_time_features(
    t1_time: float,
    t2_time: float,
    fourier_bands: int = 4,
) -> np.ndarray:
    delta = float(t2_time - t1_time)
    if delta <= 0:
        raise ValueError(f"Non-positive stage interval: {t1_time} -> {t2_time}")
    features = [float(t1_time), float(t2_time), delta]
    for value in (float(t1_time), float(t2_time)):
        for band in range(int(fourier_bands)):
            angle = 2.0 * np.pi * float(2**band) * value
            features.extend([float(np.sin(angle)), float(np.cos(angle))])
    return np.asarray(features, dtype=np.float32)

def slice_center_rms_spatial(spatial: np.ndarray) -> np.ndarray:
    """Map one whole slice to a centered, aspect-ratio-preserving frame."""
    values = np.asarray(spatial, dtype=np.float32)
    center = values.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    centered = values - center
    scale = float(np.sqrt(np.mean(np.sum(centered.astype(np.float64) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"Invalid whole-slice RMS spatial scale: {scale}")
    return (centered / scale).astype(np.float32)

def knn_mean_context(
    spatial: np.ndarray,
    normalized_embedding: np.ndarray,
    k: int = 32,
    chunk_size: int = 1024,
) -> np.ndarray:
    coordinates = np.asarray(spatial, dtype=np.float32)
    embedding = np.asarray(normalized_embedding, dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] < 2 or len(coordinates) != len(embedding):
        raise ValueError("invalid spatial/embedding arrays for kNN context")
    use_k = min(int(k), len(coordinates))
    tree = cKDTree(coordinates[:, :2])
    try:
        _, neighbors = tree.query(coordinates[:, :2], k=use_k, workers=-1)
    except TypeError:
        _, neighbors = tree.query(coordinates[:, :2], k=use_k)
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    output = np.empty_like(embedding)
    for start in range(0, len(embedding), int(chunk_size)):
        stop = min(start + int(chunk_size), len(embedding))
        output[start:stop] = embedding[neighbors[start:stop]].mean(
            axis=1, dtype=np.float64
        ).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("non-finite kNN context")
    return output

def source_states_and_knn_context(
    cache_path: str,
    q_mean: np.ndarray,
    q_std: np.ndarray,
    slice_center_rms_spatial,
    k: int = 32,
):
    with np.load(cache_path, allow_pickle=False) as cache:
        embedding = cache["embedding"].astype(np.float32)
        spatial = cache["spatial"].astype(np.float32)
    normalized = ((embedding - q_mean) / q_std).astype(np.float32)
    states = np.concatenate(
        [slice_center_rms_spatial(spatial), normalized], axis=1
    ).astype(np.float32)
    context = knn_mean_context(spatial, normalized, k=k)
    return states, context
