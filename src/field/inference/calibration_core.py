#!/usr/bin/env python3
"""Separate exact duplicate predicted XY points while preserving each parent centroid."""

from __future__ import annotations

from numbers import Real
from ..common.sampling import _require_integer, _real_array


import numpy as np
from scipy.spatial import cKDTree


ALGORITHM = "deterministic_local_pca_regular_polygon_v1"




def rms_radius(xy: np.ndarray) -> float:
    """Compute the original RMS radius for finite nonempty XY coordinates."""
    xy = _real_array(xy, 'coordinates')
    if xy.ndim != 2 or not len(xy) or xy.shape[1] != 2:
        raise ValueError('XY coordinates must be a nonempty (cells, 2) matrix')
    center = xy.mean(axis=0, dtype=np.float64)
    radius = float(np.sqrt(np.square(xy - center).sum(axis=1).mean()))
    if not np.isfinite(radius):
        raise ValueError('Coordinate RMS radius is nonfinite')
    return radius


def ods16_occupancy_signature(xy: np.ndarray) -> frozenset[frozenset[tuple[int, int]]]:
    """Return the two sign-equivalent occupancy sets used by frozen ODS."""
    _real_array(xy, 'coordinates')
    values = np.asarray(xy, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] != 2:
        raise ValueError('ODS coordinates must be a nonempty (cells, 2) matrix')
    centered = values - values.mean(axis=0, keepdims=True)
    radius = rms_radius(values)
    if radius <= 1e-12:
        raise ValueError("cannot canonicalize a point cloud with zero RMS radius")
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    canonical = (centered / radius) @ vt.T

    def occupied(coords: np.ndarray) -> frozenset[tuple[int, int]]:
        bins = np.floor((coords + 3.0) * 16.0 / 6.0).astype(np.int64)
        bins = np.clip(bins, 0, 15)
        return frozenset(map(tuple, bins))

    return frozenset((occupied(canonical), occupied(-canonical)))


def nearest_neighbor_summary(xy: np.ndarray, prefix: str) -> dict[str, float]:
    """Summarize nearest-neighbor spacing for at least two finite XY points."""
    xy = _real_array(xy, 'coordinates')
    if xy.ndim != 2 or len(xy) < 2 or xy.shape[1] != 2:
        raise ValueError('Neighbor summaries require at least two XY points')
    radius = max(rms_radius(xy), 1e-12)
    normalized = (xy - xy.mean(axis=0, dtype=np.float64)) / radius
    distance = cKDTree(normalized).query(normalized, k=2)[0][:, 1]
    return {
        f"{prefix}_exact_overlap_fraction": float(np.mean(distance <= 1e-8)),
        f"{prefix}_near_overlap_fraction_0p01_rms": float(np.mean(distance <= 0.01)),
        f"{prefix}_nn_q01_rms": float(np.quantile(distance, 0.01)),
        f"{prefix}_nn_q05_rms": float(np.quantile(distance, 0.05)),
        f"{prefix}_nn_median_rms": float(np.median(distance)),
    }


def _canonical_basis(delta: np.ndarray, anisotropy_floor: float) -> tuple[np.ndarray, float]:
    if len(delta) < 2 or np.allclose(delta, 0.0):
        return np.eye(2, dtype=np.float64), 1.0
    covariance = delta.T @ delta / max(len(delta), 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vectors = vectors[:, order]
    # Fix eigenvector sign and handedness deterministically.
    major = vectors[:, 0]
    pivot = int(np.argmax(np.abs(major)))
    if major[pivot] < 0:
        vectors[:, 0] *= -1
    if np.linalg.det(vectors) < 0:
        vectors[:, 1] *= -1
    ratio = float(np.sqrt(values[1] / max(values[0], 1e-12)))
    ratio = float(np.clip(ratio, anisotropy_floor, 1.0))
    return vectors, ratio


def _regular_polygon(count: int, ratio: float, basis: np.ndarray) -> np.ndarray:
    angles = 2.0 * np.pi * np.arange(count, dtype=np.float64) / count
    template = np.column_stack((np.cos(angles), np.sin(angles)))
    template[:, 1] *= ratio
    template -= template.mean(axis=0, keepdims=True)
    template = template @ basis.T
    maximum = float(np.linalg.norm(template, axis=1).max())
    if maximum <= 1e-12:
        raise RuntimeError("degenerate child-offset template")
    return template / maximum


def calibrate_exact_duplicates(
    xy: np.ndarray,
    *,
    alpha: float = 0.25,
    neighbors: int = 8,
    anisotropy_floor: float = 0.35,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float | int]]:
    """Return the unchanged deterministic calibration with per-cell metadata and audit data."""
    _real_array(xy, 'coordinates')
    _require_integer(neighbors, 'neighbors', 2)
    for name, value in (('alpha', alpha), ('anisotropy_floor', anisotropy_floor)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite real number')
    values = np.asarray(xy, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("coordinates must have shape (cells, >=2)")
    if len(values) < 2 or not np.isfinite(values[:, :2]).all():
        raise ValueError("at least two finite XY coordinates are required")
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must be in (0, 0.5)")
    if neighbors < 2:
        raise ValueError("neighbors must be at least 2")
    if not (0.0 < anisotropy_floor <= 1.0):
        raise ValueError("anisotropy_floor must be in (0, 1]")

    source = values[:, :2]
    unique, inverse, counts = np.unique(
        source, axis=0, return_inverse=True, return_counts=True
    )
    calibrated = source.copy()
    clone_rank = np.zeros(len(source), dtype=np.int32)
    clone_count = counts[inverse].astype(np.int32, copy=False)

    if len(unique) < 2:
        raise ValueError("all predicted coordinates are identical")
    query_k = min(neighbors + 1, len(unique))
    distances, indices = cKDTree(unique).query(unique, k=query_k)
    if query_k == 2:
        distances = distances[:, None] if distances.ndim == 1 else distances
        indices = indices[:, None] if indices.ndim == 1 else indices
    distinct_distances = distances[:, 1:]
    positive = distinct_distances[np.isfinite(distinct_distances) & (distinct_distances > 0)]
    if not len(positive):
        raise ValueError("unique predicted coordinates have zero local spacing")
    fallback_spacing = float(np.median(positive))

    group_centroid_error = 0.0
    local_scale_ratios: list[float] = []
    for group_id in np.flatnonzero(counts > 1):
        members = np.flatnonzero(inverse == group_id)
        clone_rank[members] = np.arange(len(members), dtype=np.int32)
        local_distance = distinct_distances[group_id]
        local_distance = local_distance[
            np.isfinite(local_distance) & (local_distance > 0)
        ]
        spacing = float(np.median(local_distance)) if len(local_distance) else fallback_spacing
        neighbor_ids = np.asarray(indices[group_id, 1:], dtype=np.int64).reshape(-1)
        neighbor_ids = neighbor_ids[(neighbor_ids >= 0) & (neighbor_ids < len(unique))]
        delta = unique[neighbor_ids] - unique[group_id]
        basis, ratio = _canonical_basis(delta, anisotropy_floor)
        template = _regular_polygon(len(members), ratio, basis)
        offsets = alpha * spacing * template
        # Preserve the original parent centroid.
        offsets -= offsets.mean(axis=0, keepdims=True)
        calibrated[members] = unique[group_id] + offsets
        centroid_error = np.linalg.norm(
            calibrated[members].mean(axis=0) - unique[group_id]
        )
        group_centroid_error = max(group_centroid_error, float(centroid_error))
        local_scale_ratios.extend((np.linalg.norm(offsets, axis=1) / spacing).tolist())

    output = values.copy()
    output[:, :2] = calibrated
    displacement = np.linalg.norm(calibrated - source, axis=1)
    radius = max(rms_radius(source), 1e-12)
    source_center = source.mean(axis=0, dtype=np.float64)
    calibrated_center = calibrated.mean(axis=0, dtype=np.float64)
    source_cov = np.cov(source, rowvar=False, bias=True)
    calibrated_cov = np.cov(calibrated, rowvar=False, bias=True)
    audit: dict[str, float | int] = {
        "n_cells": int(len(source)),
        "n_unique_raw_coordinates": int(len(unique)),
        "n_duplicate_groups": int(np.sum(counts > 1)),
        "n_cells_in_duplicate_groups": int(np.sum(clone_count > 1)),
        "max_clone_count": int(counts.max()),
        "alpha": float(alpha),
        "neighbors": int(neighbors),
        "anisotropy_floor": float(anisotropy_floor),
        "global_centroid_shift_rms": float(np.linalg.norm(calibrated_center - source_center) / radius),
        "max_group_centroid_error_rms": float(group_centroid_error / radius),
        "rms_displacement_rms": float(np.sqrt(np.mean(displacement**2)) / radius),
        "q95_displacement_rms": float(np.quantile(displacement, 0.95) / radius),
        "max_displacement_rms": float(displacement.max() / radius),
        "global_rms_radius_ratio": float(rms_radius(calibrated) / radius),
        "covariance_relative_frobenius_change": float(
            np.linalg.norm(calibrated_cov - source_cov)
            / max(np.linalg.norm(source_cov), 1e-12)
        ),
        "max_offset_over_local_spacing": float(max(local_scale_ratios, default=0.0)),
    }
    audit.update(nearest_neighbor_summary(source, "raw"))
    audit.update(nearest_neighbor_summary(calibrated, "calibrated"))
    metadata = {
        "group_id": inverse.astype(np.int64, copy=False),
        "clone_rank": clone_rank,
        "clone_count": clone_count,
        "offset": calibrated - source,
    }
    if not np.isfinite(output).all() or not all(np.isfinite(value) for value in audit.values()):
        raise ValueError('Calibration produced nonfinite coordinates or diagnostics')
    return output, metadata, audit






