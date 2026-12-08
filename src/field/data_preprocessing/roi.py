"""Select tissue cores and their surrounding spatial context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class TissueROIResult:
    """ROI masks and component statistics in original row order."""

    core_mask: np.ndarray
    roi_mask: np.ndarray
    component_labels: np.ndarray
    components: pd.DataFrame
    metadata: dict

    @property
    def selected_rows(self):
        return np.flatnonzero(self.roi_mask)

    @property
    def core_rows(self):
        return np.flatnonzero(self.core_mask)


def _labels(points, radius):
    """Label radius-connected sites, grouping duplicate coordinates together."""
    if not len(points):
        return np.empty(0, dtype=np.int64)
    sites, inverse = np.unique(points, axis=0, return_inverse=True)
    if len(sites) == 1:
        return np.zeros(len(points), dtype=np.int64)
    edges = cKDTree(sites).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(edges), dtype=np.uint8), (edges[:, 0], edges[:, 1])),
        shape=(len(sites), len(sites)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    return labels[inverse]


def tissue_roi_mask(
    coordinates,
    tissue_mask,
    *,
    margin=350.0,
    component="largest",
    neighbor_radius=None,
    radius_factor=1.5,
    spacing=None,
    area_grid_size=None,
    keep_connected_roi=True,
):
    """Select a tissue core and expand its spatial context."""
    xy = np.asarray(coordinates, dtype=float)
    tissue = np.asarray(tissue_mask)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 1 or not np.isfinite(xy).all():
        raise ValueError("coordinates must be a nonempty finite (n,2) array.")
    if tissue.shape != (len(xy),) or tissue.dtype.kind != "b":
        raise ValueError("tissue_mask must be a boolean vector matching coordinates.")
    if not tissue.any():
        raise ValueError("No tissue points were found.")
    if component not in {"largest", "all"}:
        raise ValueError("component must be 'largest' or 'all'.")
    if not isinstance(keep_connected_roi, (bool, np.bool_)):
        raise TypeError("keep_connected_roi must be a boolean.")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative.")
    if not np.isfinite(radius_factor) or radius_factor <= 0:
        raise ValueError("radius_factor must be positive.")
    if spacing is None:
        sites = np.unique(xy, axis=0)
        if len(sites) < 2:
            raise ValueError("Provide spacing explicitly for a single unique site.")
        nearest = cKDTree(sites).query(sites, k=2)[0][:, 1]
        spacing = float(np.median(nearest))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive.")
    radius = float(
        neighbor_radius if neighbor_radius is not None else radius_factor * spacing
    )
    pixel = float(area_grid_size if area_grid_size is not None else spacing)
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(pixel) or pixel <= 0:
        raise ValueError("neighbor_radius and area_grid_size must be finite and positive.")

    tissue_rows = np.flatnonzero(tissue)
    labels = _labels(xy[tissue], radius)
    origin = xy.min(axis=0)
    table = []
    for label in np.unique(labels):
        points = xy[tissue_rows[labels == label]]
        bins = np.floor((points - origin) / pixel + 1e-9).astype(np.int64)
        occupied = len(np.unique(bins, axis=0))
        table.append({
            "component": int(label),
            "n_points": len(points),
            "n_unique_positions": len(np.unique(points, axis=0)),
            "occupied_bins": occupied,
            "occupied_area_estimate": float(occupied * pixel**2),
        })
    components = pd.DataFrame(table).sort_values(
        ["occupied_area_estimate", "n_points", "component"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    component_ids = components.component.to_numpy()
    kept = component_ids if component == "all" else component_ids[:1]
    components["retained"] = components.component.isin(kept)
    core = np.zeros(len(xy), dtype=bool)
    core[tissue_rows[np.isin(labels, kept)]] = True
    expanded = cKDTree(xy[core]).query(xy, k=1)[0] <= margin
    roi = expanded.copy()
    context_components_removed = 0
    if keep_connected_roi:
        roi_rows = np.flatnonzero(expanded)
        context_labels = _labels(xy[expanded], radius)
        anchor_labels = np.unique(context_labels[core[roi_rows]])
        connected = np.isin(context_labels, anchor_labels)
        roi[roi_rows[~connected]] = False
        context_components_removed = len(
            np.setdiff1d(np.unique(context_labels), anchor_labels)
        )
    component_labels = np.full(len(xy), -1, dtype=np.int64)
    component_labels[tissue_rows] = labels
    assert np.all(roi[core])
    metadata = {
        "n_total": len(xy),
        "n_tissue_before": int(tissue.sum()),
        "n_tissue_core_retained": int(core.sum()),
        "n_tissue_core_removed": int(tissue.sum() - core.sum()),
        "n_tissue_components": len(components),
        "component_selection": component,
        "kept_components": list(map(int, kept)),
        "n_roi_before_context_connectivity": int(expanded.sum()),
        "n_roi_retained": int(roi.sum()),
        "n_context_components_removed": int(context_components_removed),
        "estimated_spacing": float(spacing),
        "neighbor_radius": radius,
        "radius_factor": float(radius_factor),
        "margin": float(margin),
        "area_grid_size": pixel,
        "area_method": "occupied_bins_not_convex_hull",
        "area_units": "input coordinate units squared; sampled-area estimate",
        "area_grid_origin": origin.tolist(),
        "keep_connected_roi": bool(keep_connected_roi),
        "original_row_order_preserved": True,
        "coordinates_and_expression_modified": False,
    }
    return TissueROIResult(core, roi, component_labels, components, metadata)


def select_tissue_roi(
    source, *, tissue_key="celltype", tissue_label="Liver", spatial_key="spatial", **options
):
    """Select an ROI from AnnData or H5AD without loading expression."""
    if isinstance(source, (str, Path)):
        import h5py
        from anndata._io.specs import read_elem

        with h5py.File(source, "r") as handle:
            obs = read_elem(handle["obs"])
            if tissue_key not in obs:
                raise KeyError(tissue_key)
            coordinates = read_elem(handle["obsm"][spatial_key])
    else:
        obs = source.obs
        if tissue_key not in obs:
            raise KeyError(tissue_key)
        coordinates = source.obsm[spatial_key]
    xy = np.asarray(coordinates)
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError("spatial coordinates must have at least two columns.")
    mask = obs[tissue_key].astype(str).eq(str(tissue_label)).to_numpy(dtype=bool)
    result = tissue_roi_mask(xy[:, :2], mask, **options)
    result.metadata.update(
        tissue_key=tissue_key, tissue_label=str(tissue_label), spatial_key=spatial_key
    )
    return result
