"""Spatial alignment used only to construct transport costs."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _matrix_sqrt_psd(covariance: np.ndarray, inverse: bool = False) -> np.ndarray:
    values, vectors = np.linalg.eigh(covariance.astype(np.float64))
    values = np.maximum(values, 1e-6)
    scale = 1.0 / np.sqrt(values) if inverse else np.sqrt(values)
    return (vectors * scale[None, :]) @ vectors.T


def affine_align_spatial(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Match spatial means and covariances for the transport cost only."""
    source, target = np.asarray(source), np.asarray(target)
    if (source.ndim != 2 or target.ndim != 2 or source.shape[1] != 2
            or target.shape[1] != 2 or min(len(source), len(target)) < 2):
        raise ValueError("Affine spatial alignment requires at least two 2D points per side")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Spatial alignment coordinates must be finite")
    source_mean = source.mean(axis=0, keepdims=True)
    target_mean = target.mean(axis=0, keepdims=True)
    source_covariance = np.cov(source.T) + np.eye(source.shape[1]) * 1e-5
    target_covariance = np.cov(target.T) + np.eye(target.shape[1]) * 1e-5
    transform = _matrix_sqrt_psd(source_covariance, inverse=True) @ _matrix_sqrt_psd(
        target_covariance
    )
    return ((source - source_mean) @ transform + target_mean).astype(np.float32)


def rbf_nonrigid_align_spatial(
    source: np.ndarray,
    target: np.ndarray,
    grid_size: int = 5,
    sigma: Optional[float] = None,
) -> np.ndarray:
    """Apply covariance alignment followed by smooth local mean displacement."""
    aligned = affine_align_spatial(source, target)
    minima = np.minimum(aligned.min(axis=0), target.min(axis=0))
    maxima = np.maximum(aligned.max(axis=0), target.max(axis=0))
    axes = [np.linspace(minima[d], maxima[d], grid_size) for d in range(source.shape[1])]
    yy, xx = np.meshgrid(axes[1], axes[0], indexing="ij")
    anchors = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    if sigma is None:
        sigma = float(np.mean(maxima - minima) / max(grid_size - 1, 1))
    sigma = max(float(sigma), 1e-3)

    def weighted_means(points: np.ndarray) -> np.ndarray:
        distance = np.square(points[:, None, :] - anchors[None, :, :]).sum(axis=2)
        weight = np.exp(-0.5 * distance / (sigma**2))
        return (weight.T @ points) / (weight.sum(axis=0)[:, None] + 1e-8)

    displacement = weighted_means(target) - weighted_means(aligned)
    distance = np.square(aligned[:, None, :] - anchors[None, :, :]).sum(axis=2)
    weight = np.exp(-0.5 * distance / (sigma**2))
    weight /= weight.sum(axis=1, keepdims=True) + 1e-8
    return (aligned + weight @ displacement).astype(np.float32)


def align_spatial_for_cost(
    source: np.ndarray,
    target: np.ndarray,
    method: str = "none",
) -> np.ndarray:
    """Choose the explicitly requested coordinate alignment for transport costs."""
    if method == "none":
        return source
    if method == "affine":
        return affine_align_spatial(source, target)
    if method == "affine_rbf":
        return rbf_nonrigid_align_spatial(source, target)
    raise ValueError(f"Unknown spatial alignment method: {method}")


