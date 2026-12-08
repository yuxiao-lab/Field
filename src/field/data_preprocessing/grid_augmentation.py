"""Group stable clusters while reserving reviewed eligibility for standalone units."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GridAugmentationResult:
    source_cells: pd.DataFrame
    target_cells: pd.DataFrame
    source_grids: pd.DataFrame
    target_grids: pd.DataFrame
    units: pd.DataFrame


def _validate_grid_options(grid_size, min_cells_per_grid, min_cells_per_unit, similarity_threshold):
    """Validate grid options and normalize numeric metadata to Python scalars."""
    for name, value, lower in (
        ('grid_size', grid_size, 2),
        ('min_cells_per_grid', min_cells_per_grid, 1),
        ('min_cells_per_unit', min_cells_per_unit, 1),
    ):
        if name == 'grid_size' and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}.')
    if (isinstance(similarity_threshold, (bool, np.bool_))
            or not isinstance(similarity_threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(similarity_threshold) or not 0 <= similarity_threshold <= 1):
        raise ValueError('similarity_threshold must be finite and in [0, 1].')
    return (None if grid_size is None else int(grid_size), int(min_cells_per_grid),
            int(min_cells_per_unit), float(similarity_threshold))


def _training_cell_table(data, cluster_key, eligibility_key, label_key=None):
    """Read validated training membership and original coordinates without accessing expression."""
    for key in [cluster_key, eligibility_key] + ([label_key] if label_key else []):
        if key not in data.obs:
            raise KeyError(f'Missing obs column: {key}')
    eligibility = data.obs[eligibility_key]
    if eligibility.isna().any() or not pd.api.types.is_bool_dtype(eligibility.dtype):
        raise ValueError('Eligibility must be a non-missing boolean column, not strings.')
    eligible = eligibility.to_numpy(dtype=bool)
    if label_key and not data.obs.loc[eligible, label_key].astype(str).eq('label1').all():
        raise ValueError('Single-unit eligible cells must be label1.')
    stable = np.ones(len(data.obs), dtype=bool)
    if 'three_sample_filter_status' in data.obs:
        stable = data.obs['three_sample_filter_status'].astype(str).eq('stable').to_numpy()
    if 'final_label' in data.obs:
        final = data.obs['final_label']
        stable &= final.notna().to_numpy() & ~final.astype(str).isin(('', 'nan', 'None', '<NA>', 'other')).to_numpy()
        if cluster_key == 'final_cluster' and not data.obs.loc[stable, cluster_key].astype(str).eq(final.loc[stable].astype(str)).all():
            raise ValueError('Stable final_cluster and final_label identities disagree.')
    if not stable[eligible].all():
        raise ValueError('Eligible cells must have stable ICPC status.')
    names = np.asarray(data.obs_names, dtype=str)
    if len(set(names)) != len(names) or any(not name or '\n' in name or '\r' in name for name in names):
        raise ValueError('Cell names must be unique, nonempty and contain no newline.')
    clusters = data.obs[cluster_key]
    if clusters[eligible].isna().any():
        raise ValueError('Eligible cells have missing clusters.')
    clusters = clusters.astype(str).to_numpy()
    if any(c in ('', 'nan', 'None', '<NA>', 'other') or ';' in c for c in clusters[eligible]):
        raise ValueError('Eligible cells require named clusters without semicolons.')
    if any(';' in c for c in clusters):
        raise ValueError('Cluster names cannot contain semicolons.')
    clusters[np.isin(clusters, ('', 'nan', 'None', '<NA>'))] = 'other'
    composite = stable & (clusters != 'other')
    if 'spatial' not in data.obsm:
        raise KeyError('Missing obsm["spatial"].')
    xy = np.asarray(data.obsm['spatial'])
    if xy.ndim != 2 or xy.shape[0] != len(names) or xy.shape[1] < 2:
        raise ValueError('Spatial coordinates must have one row per cell and at least two columns.')
    xy = xy[:, :2]
    if not np.issubdtype(xy.dtype, np.number) or not np.isfinite(xy).all():
        raise ValueError('Spatial coordinates must be finite numeric values.')
    return pd.DataFrame(dict(cell_id=names, cluster=clusters, x=xy[:, 0], y=xy[:, 1],
                             eligible=eligible, composite_eligible=composite, icpc_stable=stable,
                             obs_index=np.arange(len(names), dtype=np.int64)))


def _cell_table(adata, grid_size: int, cluster_key: str, eligibility_key: str,
                min_cells_per_grid: int, similarity_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = _training_cell_table(adata, cluster_key, eligibility_key)
    selected = table.loc[table.composite_eligible]
    xy = selected[['x', 'y']].to_numpy(dtype=float)
    if selected.empty:
        return (pd.DataFrame(columns=['cell_id', 'cluster', 'x', 'y', 'single_eligible',
                                     'cell_grid_id', 'cell_grid_x', 'cell_grid_y',
                                     'grid_id', 'grid_x', 'grid_y', 'macro_id']),
                pd.DataFrame(columns=['grid_id', 'grid_x', 'grid_y', 'n_cells',
                                      'n_clusters', 'clusters', 'used_for_merge', 'macro_id']))
    if not (np.ptp(xy, axis=0) > 0).all():
        raise ValueError('Eligible coordinates must span both axes for grid augmentation.')
    clusters = selected.cluster.to_numpy(dtype=str)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    edges = [np.linspace(lo[i], hi[i] + 1e-9, grid_size + 1) for i in range(2)]
    gx = np.clip(np.searchsorted(edges[0], xy[:, 0], side='right') - 1, 0, grid_size - 1)
    gy = np.clip(np.searchsorted(edges[1], xy[:, 1], side='right') - 1, 0, grid_size - 1)
    cell_bin = np.array([f'g{x:02d}_{y:02d}' for x, y in zip(gx, gy)], dtype=object)
    cells = pd.DataFrame({
        'cell_id': selected.cell_id.to_numpy(dtype=str),
        'cluster': clusters, 'x': xy[:, 0], 'y': xy[:, 1],
        'single_eligible': selected.eligible.to_numpy(dtype=bool),
        'cell_grid_id': cell_bin, 'cell_grid_x': gx, 'cell_grid_y': gy,
    })
    if cells['cell_id'].duplicated().any():
        raise ValueError('Cell IDs are not unique within a slice')
    # Deterministic tie break by grid ID, matching the old dominant-bin idea.
    counts = cells.groupby(['cluster', 'cell_grid_id'], sort=True).size().rename('n').reset_index()
    dominant = counts.sort_values(['cluster', 'n', 'cell_grid_id'],
                                  ascending=[True, False, True]).drop_duplicates('cluster')
    to_grid = dict(zip(dominant['cluster'], dominant['cell_grid_id']))
    cells['grid_id'] = cells['cluster'].map(to_grid)
    grid_xy = cells['grid_id'].str[1:].str.split('_', expand=True).astype(int)
    cells['grid_x'] = grid_xy[0].to_numpy()
    cells['grid_y'] = grid_xy[1].to_numpy()
    groups = cells.groupby('grid_id', sort=True)
    cluster_names = sorted(set(clusters))
    grids = []
    vectors = {}
    for gid, sub in groups:
        n = len(sub)
        composition = sub['cluster'].value_counts()
        vector = np.array([composition.get(c, 0) / n for c in cluster_names], dtype=float)
        vectors[gid] = vector
        grids.append({'grid_id': gid, 'grid_x': int(sub['grid_x'].iloc[0]),
                      'grid_y': int(sub['grid_y'].iloc[0]), 'n_cells': n,
                      'n_clusters': int(composition.size),
                      'clusters': ';'.join(sorted(composition.index)),
                      'used_for_merge': n >= min_cells_per_grid})
    grid_table = pd.DataFrame(grids)
    valid = {row.grid_id: row for row in grid_table.itertuples(index=False)
             if row.used_for_merge}
    by_xy = {(v.grid_x, v.grid_y): k for k, v in valid.items()}
    adjacency = defaultdict(set)
    for gid, row in valid.items():
        for dx, dy in ((1, 0), (0, 1)):
            neighbor = by_xy.get((row.grid_x + dx, row.grid_y + dy))
            if neighbor is None:
                continue
            a, b = vectors[gid], vectors[neighbor]
            cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            if cosine >= similarity_threshold:
                adjacency[gid].add(neighbor)
                adjacency[neighbor].add(gid)
    grid_to_macro = {}
    visited = set()
    for gid in sorted(valid):
        if gid in visited:
            continue
        macro = f'M{len(set(grid_to_macro.values())):03d}'
        queue = deque([gid])
        visited.add(gid)
        while queue:
            current = queue.popleft()
            grid_to_macro[current] = macro
            for neighbor in sorted(adjacency[current]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
    cells['macro_id'] = cells['grid_id'].map(grid_to_macro).fillna('small_grid')
    grid_table['macro_id'] = grid_table['grid_id'].map(grid_to_macro).fillna('small_grid')
    return cells, grid_table


def augment_grid_units(source, target, grid_size: int, *,
                       pair_id: str = '', cluster_key: str = 'final_cluster',
                       eligibility_key: str = 'single_unit_train_eligible',
                       min_cells_per_grid: int = 10,
                       min_cells_per_unit: int = 10,
                       similarity_threshold: float = 0.60) -> GridAugmentationResult:
    """Select paired complete-cluster memberships using each source macro's cluster labels."""
    grid_size, min_cells_per_grid, min_cells_per_unit, similarity_threshold = _validate_grid_options(
        grid_size, min_cells_per_grid, min_cells_per_unit, similarity_threshold)
    src, sg = _cell_table(source, grid_size, cluster_key, eligibility_key,
                          min_cells_per_grid, similarity_threshold)
    tgt, tg = _cell_table(target, grid_size, cluster_key, eligibility_key,
                          min_cells_per_grid, similarity_threshold)
    unit_rows = []
    for gid, group in src.groupby('macro_id', sort=True):
        if gid == 'small_grid':
            continue
        labels = sorted(group['cluster'].unique())
        target_group = tgt.loc[tgt['cluster'].isin(labels)]
        target_count = len(target_group)
        if not (group.single_eligible.all() and target_group.single_eligible.all()):
            if group.cluster.nunique() < 2 or target_group.cluster.nunique() < 2:
                continue
        if len(group) < min_cells_per_unit or target_count < min_cells_per_unit:
            continue
        unit_rows.append({'pair_id': pair_id, 'grid': f'grid{grid_size}',
                          'unit_id': f'{pair_id}::grid{grid_size}::{gid}',
                          'source_macro_id': gid, 'cluster_id': ';'.join(labels),
                          'n_T1': len(group), 'n_T2': target_count,
                          'source_grid_ids': ';'.join(sorted(group['grid_id'].unique()))})
    columns = ['pair_id', 'grid', 'unit_id', 'source_macro_id', 'cluster_id',
               'n_T1', 'n_T2', 'source_grid_ids']
    return GridAugmentationResult(src, tgt, sg, tg, pd.DataFrame(unit_rows, columns=columns))
