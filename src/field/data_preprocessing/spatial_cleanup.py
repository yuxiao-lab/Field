"""Remove small spatial components within clusters while preserving retained data."""

import math
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


_COMPONENT_COLUMNS = [
    "group", "component", "n_cells", "group_n", "radius", "minimum_cells",
    "keep", "reason",
]


def spatial_component_mask(
    coordinates,
    groups,
    *,
    k=6,
    radius_factor=2.5,
    min_component_cells=5,
    min_component_fraction=0.01,
):
    """Return a cell mask and component counts using the historical mouse spatial rule."""
    xy = np.asarray(coordinates, dtype=float)
    labels = np.asarray(groups)
    if xy.ndim != 2 or xy.shape[1] < 2 or labels.ndim != 1 or len(xy) != len(labels):
        raise ValueError("Expected aligned N x D coordinates and N group labels.")
    if not np.isfinite(xy).all() or pd.isna(labels).any():
        raise ValueError("Coordinates and group labels must be finite/nonmissing.")
    for name, value, minimum in (("k", k, 2), ("min_component_cells", min_component_cells, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    for name, value in (("radius_factor", radius_factor), ("min_component_fraction", min_component_fraction)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number.")
    if radius_factor <= 0 or not 0 <= min_component_fraction <= 1:
        raise ValueError("radius_factor must be positive and min_component_fraction must be in [0, 1].")

    parameters = {
        "k": int(k), "radius_factor": float(radius_factor),
        "min_component_cells": int(min_component_cells),
        "min_component_fraction": float(min_component_fraction),
    }
    keep = np.ones(len(xy), dtype=bool)
    records = []
    for label in pd.unique(labels):
        rows = np.flatnonzero(labels == label)
        n_cells = len(rows)
        cutoff = max(min_component_cells, math.ceil(n_cells * min_component_fraction))
        radius = 0.0
        reason = "component_threshold"
        if n_cells < k:
            components = np.zeros(n_cells, dtype=int)
            sizes = np.array([n_cells])
            accepted = np.array([True])
            reason = "small_group_retained"
        else:
            tree = cKDTree(xy[rows])
            distances, _ = tree.query(xy[rows], k=k)
            # The kth neighbour includes the query cell itself.
            with np.errstate(over="ignore", invalid="ignore"):
                radius = float(np.median(distances[:, -1])) * float(radius_factor)
            if not np.isfinite(distances).all() or not np.isfinite(radius):
                raise ValueError("Spatial distances or radius overflowed; rescale the coordinates.")
            radius = max(radius, np.finfo(float).eps)
            pairs = tree.query_pairs(radius, output_type="ndarray")
            if not len(pairs):
                components = np.arange(n_cells)
                sizes = np.ones(n_cells, dtype=int)
                accepted = np.ones(n_cells, dtype=bool)
                reason = "no_edges_retained_legacy"
            else:
                edges = np.concatenate((pairs, pairs[:, ::-1]))
                graph = coo_matrix(
                    (np.ones(len(edges), dtype=np.uint8), (edges[:, 0], edges[:, 1])),
                    shape=(n_cells, n_cells),
                ).tocsr()
                n_components, components = connected_components(graph, directed=False)
                sizes = np.bincount(components, minlength=n_components)
                accepted = sizes >= cutoff
        keep[rows] = accepted[components]
        for component, size in enumerate(sizes):
            records.append({
                "group": str(label), "component": component, "n_cells": int(size),
                "group_n": n_cells, "radius": radius, "minimum_cells": cutoff,
                "keep": bool(accepted[component]), "reason": reason,
            })

    table = pd.DataFrame(records, columns=_COMPONENT_COLUMNS)
    table.attrs["parameters"] = parameters
    return keep, table


def clean_spatial_components(
    adata, *, cluster_key="final_cluster", spatial_key="spatial", **kwargs
):
    """Return a spatially cleaned AnnData copy and its per-component audit table."""
    if cluster_key not in adata.obs:
        raise KeyError(cluster_key)
    if spatial_key not in adata.obsm:
        raise KeyError(spatial_key)
    keep, table = spatial_component_mask(
        adata.obsm[spatial_key], adata.obs[cluster_key].to_numpy(), **kwargs
    )
    cleaned = adata[keep].copy()
    cleaned.uns["spatialt_component_qc"] = {
        "cluster_key": cluster_key, "spatial_key": spatial_key,
        "n_before": adata.n_obs, "n_after": cleaned.n_obs,
        "n_removed": int((~keep).sum()), **table.attrs["parameters"],
        "coordinates_transformed": False,
    }
    return cleaned, table
