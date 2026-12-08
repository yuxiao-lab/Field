"""Validate exported training-unit manifests and exact memberships without reading expression."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd
from ..common.io import sha256 as _sha256

_UNIT_COLUMNS = ['pair_id', 'unit_id', 'grid', 'unit_level', 'cluster_id', 'source_macro_id',
                 'n_T1', 'n_T2', 'T1_h5ad', 'T2_h5ad', 'T1_cell_ids_sha256',
                 'T2_cell_ids_sha256', 'exact_membership_key', 'exact_duplicate_membership']
_ALIAS_COLUMNS = ['pair_id', 'unit_id', 'unit_level', 'exact_membership_key', 'retained_unit_id']
_CELL_COLUMNS = ['cell_id', 'cluster', 'x', 'y', 'eligible', 'obs_index']
_SELECTION_POLICY_V2 = 'single_reviewed_grid_stable_whole_qc_v2'
_V2_CELL_COLUMNS = ['composite_eligible', 'icpc_stable']
_GRID_CELL_COLUMNS = ['cell_id', 'cluster', 'x', 'y', 'cell_grid_id', 'cell_grid_x',
                      'cell_grid_y', 'grid_id', 'grid_x', 'grid_y', 'macro_id']
_GRID_SUMMARY_COLUMNS = ['grid_id', 'grid_x', 'grid_y', 'n_cells', 'n_clusters',
                         'clusters', 'used_for_merge', 'macro_id']
_GRID_UNIT_COLUMNS = ['pair_id', 'grid', 'unit_id', 'source_macro_id', 'cluster_id',
                      'n_T1', 'n_T2', 'source_grid_ids']
_BASE_FILES = {'all_units_unique_membership.csv', 'all_units_candidate_manifest.csv',
               'unit_membership_aliases.csv', 'T1_cell_map.csv.gz', 'T2_cell_map.csv.gz'}
_GRID_FILES = {'T1_cell_map.csv.gz', 'T2_cell_map.csv.gz', 'T1_grid_summary.csv',
               'T2_grid_summary.csv', 'candidate_units.csv'}


def _digest_ids(ids):
    """Hash the sorted exact cell-name membership using the historical encoding."""
    return hashlib.sha256(('\n'.join(sorted(map(str, ids))) + '\n').encode()).hexdigest()


class _InvalidExport(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise _InvalidExport(message)


def _artifact(root, relative):
    _require(isinstance(relative, str) and bool(relative), 'Invalid artifact path.')
    parts = PurePosixPath(relative)
    _require(not parts.is_absolute() and '..' not in parts.parts and
             str(parts) == relative and '\\' not in relative, 'Artifact path escapes its directory.')
    path = (root / relative).resolve()
    _require(path.is_relative_to(root) and path != root, 'Artifact path escapes its directory.')
    if not path.is_file():
        raise FileNotFoundError('A required training-unit artifact is missing.')
    return path


def _csv(path, columns):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    _require(set(columns).issubset(frame.columns), 'Training-unit CSV schema is incomplete.')
    return frame


def _integers(frame, names):
    for name in names:
        values = frame[name]
        _require(values.str.fullmatch(r'\d+').all(), 'Expected nonnegative integer CSV values.')
        numeric = pd.to_numeric(values, errors='raise')
        _require(numeric.empty or (pd.api.types.is_integer_dtype(numeric.dtype) and
                 (numeric <= np.iinfo(np.int64).max).all()), 'Integer CSV values are out of range.')
        frame[name] = numeric.astype(np.int64)


def _booleans(frame, names):
    for name in names:
        _require(frame[name].isin(['True', 'False']).all(), 'Expected boolean CSV values.')
        frame[name] = frame[name].eq('True')


def _coordinates(frame):
    for name in ('x', 'y'):
        frame[name] = pd.to_numeric(frame[name], errors='raise')
    _require(np.isfinite(frame[['x', 'y']].to_numpy(dtype=float)).all(),
             'Cell-map coordinates must be finite.')


def _valid_named_clusters(clusters):
    """Identify named clusters eligible for single and composite training units."""
    return ~clusters.isin(['', 'nan', 'None', 'other']) & ~clusters.str.contains(';', regex=False)


def _selection_mask(table, unit_level, labels, schema_version):
    """Select complete cluster memberships under the export's recorded policy."""
    if schema_version == 1:
        return table.eligible if unit_level == 'whole' else table.eligible & table.cluster.isin(labels)
    if unit_level == 'whole':
        return pd.Series(True, index=table.index, dtype=bool)
    eligible = table.eligible if unit_level == 'single' else table.composite_eligible
    return eligible & table.cluster.isin(labels)


def _cell_map(path, schema_version=1):
    columns = _CELL_COLUMNS + (_V2_CELL_COLUMNS if schema_version == 2 else [])
    cells = _csv(path, columns)
    _integers(cells, ['obs_index'])
    _booleans(cells, ['eligible'] + (_V2_CELL_COLUMNS if schema_version == 2 else []))
    _coordinates(cells)
    _require(not cells.empty and cells.cell_id.is_unique and
             cells.cell_id.map(lambda value: bool(value) and '\n' not in value).all(),
             'Cell-map names must be nonempty and unique.')
    _require(np.array_equal(cells.obs_index.to_numpy(), np.arange(len(cells))),
             'Cell-map observation indices must preserve original row order.')
    labels = cells.loc[cells.eligible, 'cluster']
    _require((schema_version == 2 or not labels.empty) and _valid_named_clusters(labels).all(),
             'Eligible cells need valid clusters.')
    if schema_version == 2:
        _require(not cells.cluster.str.contains(';', regex=False).any(),
                 'Cluster labels cannot contain the manifest delimiter.')
        expected = cells.icpc_stable & _valid_named_clusters(cells.cluster)
        _require(cells.composite_eligible.equals(expected),
                 'Composite eligibility must match stable cells with valid named clusters.')
        _require((~cells.eligible | cells.composite_eligible).all(),
                 'Single eligibility must be a subset of composite eligibility.')
    return cells


def _metadata(path):
    def invalid_constant(_):
        raise ValueError('Completion metadata must contain finite JSON values.')
    metadata = json.loads(path.read_text(), parse_constant=invalid_constant)
    _require(isinstance(metadata, dict), 'Completion metadata must be an object.')
    _require(type(metadata.get('schema_version')) is int and metadata['schema_version'] in (1, 2)
             and metadata.get('status') == 'complete', 'Unsupported or incomplete training-unit metadata.')
    if metadata['schema_version'] == 2:
        _require(metadata.get('selection_policy') == _SELECTION_POLICY_V2,
                 'Unsupported training-unit selection policy.')
    _require(isinstance(metadata.get('artifact_hashes'), dict),
             'Artifact inventory is missing; re-export training units with complete metadata.')
    pair = metadata.get('pair_id')
    _require(isinstance(pair, str) and bool(pair) and '\n' not in pair, 'Invalid pair identity.')
    sizes = metadata.get('grid_sizes')
    _require(isinstance(sizes, list) and all(type(size) is int and size >= 2 for size in sizes)
             and len(set(sizes)) == len(sizes), 'Invalid grid sizes in completion metadata.')
    for flag in ('include_single', 'include_whole'):
        _require(type(metadata.get(flag)) is bool, 'Unit inclusion flags must be boolean.')
    for name in ('n_candidates', 'n_unique_units', 'duplicates_removed',
                 'min_cells_per_grid', 'min_cells_per_unit'):
        value = metadata.get(name)
        _require(type(value) is int and value >= (1 if name.startswith('min_') else 0),
                 'Invalid unit count in completion metadata.')
    threshold = metadata.get('similarity_threshold')
    _require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 <= threshold <= 1,
             'Invalid similarity threshold in completion metadata.')
    for key in ('source_h5ad', 'target_h5ad', 'cluster_key', 'eligibility_key'):
        _require(isinstance(metadata.get(key), str), 'Missing source or column metadata.')
    _require(metadata.get('label_key') is None or isinstance(metadata['label_key'], str),
             'Invalid label column metadata.')
    return metadata


def _check_candidates(candidate, cells, metadata):
    pair = metadata['pair_id']
    schema_version = metadata['schema_version']
    allowed = {f'grid{size}' for size in metadata['grid_sizes']}
    allowed |= {'whole'} if metadata['include_whole'] else set()
    allowed |= {'single'} if metadata['include_single'] else set()
    _require(candidate.unit_id.is_unique, 'Candidate unit IDs must be unique.')
    for row in candidate.itertuples(index=False):
        labels = row.cluster_id.split(';')
        _require(row.pair_id == pair and row.unit_level in allowed and row.grid == row.unit_level
                 and labels == sorted(set(labels)) and all(labels), 'Invalid candidate identity or clusters.')
        whole = row.unit_level == 'whole'
        _require(row.T1_h5ad == metadata['source_h5ad'] and row.T2_h5ad == metadata['target_h5ad'],
                 'Candidate source paths differ from completion metadata.')
        if whole:
            expected_labels = sorted(set().union(*(set(table.loc[
                _selection_mask(table, 'whole', [], schema_version), 'cluster']) for table in cells)))
            _require(labels == expected_labels and not row.source_macro_id, 'Whole-unit cluster labels disagree.')
            suffix = 'roi' if schema_version == 2 else 'label1'
        elif row.unit_level == 'single':
            _require(len(labels) == 1 and not row.source_macro_id, 'Invalid single-unit cluster labels.')
            suffix = labels[0]
        else:
            _require(bool(re.fullmatch(r'M\d+', row.source_macro_id)), 'Invalid grid macro identity.')
            suffix = row.source_macro_id
        _require(row.unit_id == f'{pair}::{row.unit_level}::{suffix}', 'Candidate unit ID disagrees with its selection.')
        digests = []
        selected_sides = []
        for table, count, digest in zip(cells, (row.n_T1, row.n_T2),
                                       (row.T1_cell_ids_sha256, row.T2_cell_ids_sha256)):
            selected = table.loc[_selection_mask(table, row.unit_level, labels, schema_version)]
            selected_sides.append(selected)
            _require(len(selected) == count and count >= metadata['min_cells_per_unit'],
                     'Candidate counts differ from the recorded selection policy.')
            computed = _digest_ids(selected.cell_id)
            _require(computed == digest, 'Candidate cell-name digest disagrees with cell maps.')
            digests.append(computed)
        if (schema_version == 2 and row.unit_level.startswith('grid') and
                any(not selected.eligible.all() for selected in selected_sides)):
            _require(all(selected.cluster.nunique() >= 2 for selected in selected_sides),
                     'Grid units with cells lacking single eligibility require multiple clusters on both sides.')
        key = hashlib.sha256((pair + '|' + digests[0] + '|' + digests[1]).encode()).hexdigest()
        _require(row.exact_membership_key == key, 'Candidate exact-membership key disagrees.')


def _check_grids(root, cells, candidate, metadata):
    schema_version = metadata['schema_version']
    for size in metadata['grid_sizes']:
        folder = f'grid{size}'
        for side, original in zip(('T1', 'T2'), cells):
            columns = _GRID_CELL_COLUMNS + (['single_eligible'] if schema_version == 2 else [])
            frame = _csv(_artifact(root, f'{folder}/{side}_cell_map.csv.gz'), columns)
            _coordinates(frame)
            mask = original.composite_eligible if schema_version == 2 else original.eligible
            expected = original.loc[mask, ['cell_id', 'cluster', 'x', 'y', 'eligible']].reset_index(drop=True)
            if schema_version == 2:
                _booleans(frame, ['single_eligible'])
                _require(frame.single_eligible.equals(expected.eligible),
                         'Grid single eligibility disagrees with source cells.')
            _require(frame[['cell_id', 'cluster']].equals(expected[['cell_id', 'cluster']]) and
                     np.array_equal(frame[['x', 'y']].to_numpy(), expected[['x', 'y']].to_numpy()),
                     'Grid cell map disagrees with selected source cells.')
            summary = _csv(_artifact(root, f'{folder}/{side}_grid_summary.csv'), _GRID_SUMMARY_COLUMNS)
            _integers(summary, ['grid_x', 'grid_y', 'n_cells', 'n_clusters'])
            _booleans(summary, ['used_for_merge'])
            _require(summary.grid_id.is_unique and set(frame.grid_id) == set(summary.grid_id),
                     'Grid summaries do not cover their cell maps.')
        grid_units = _csv(_artifact(root, f'{folder}/candidate_units.csv'), _GRID_UNIT_COLUMNS)
        _integers(grid_units, ['n_T1', 'n_T2'])
        columns = [name for name in _GRID_UNIT_COLUMNS if name != 'source_grid_ids']
        expected = candidate.loc[candidate.unit_level.eq(folder), columns].reset_index(drop=True)
        _require(grid_units[columns].equals(expected), 'Grid candidates disagree with the combined manifest.')


def _validate_training_units(output_dir, *, manifest_root=None):
    """Validate published or staged unit artifacts and return their unique manifest."""
    root = Path(output_dir).expanduser().resolve()
    final_root = root if manifest_root is None else Path(manifest_root).expanduser().resolve()
    try:
        metadata = _metadata(_artifact(root, 'COMPLETE.json'))
        inventory = metadata['artifact_hashes']
        required = _BASE_FILES | {f'grid{size}/{name}' for size in metadata['grid_sizes'] for name in _GRID_FILES}
        _require(required.issubset(inventory), 'Artifact inventory omits required training-unit outputs.')
        for relative, digest in inventory.items():
            _require(isinstance(digest, str) and bool(re.fullmatch(r'[0-9a-f]{64}', digest)),
                     'Invalid artifact digest.')
            _require(_sha256(_artifact(root, relative)) == digest, 'Training-unit artifact hash mismatch.')
        discovered = {path.relative_to(root).as_posix() for path in root.rglob('*')
                      if path.is_file() and (path.name.endswith('.csv') or path.name.endswith('.csv.gz')
                                            or path.name.endswith('.npz'))}
        _require(discovered == set(inventory), 'Artifact inventory differs from files on disk.')
        candidate = _csv(_artifact(root, 'all_units_candidate_manifest.csv'), _UNIT_COLUMNS)
        unique = _csv(_artifact(root, 'all_units_unique_membership.csv'),
                      _UNIT_COLUMNS + ['available_levels', 'membership_file'])
        aliases = _csv(_artifact(root, 'unit_membership_aliases.csv'), _ALIAS_COLUMNS)
        for frame in (candidate, unique):
            _integers(frame, ['n_T1', 'n_T2'])
            _booleans(frame, ['exact_duplicate_membership'])
        _require(len(candidate) == metadata['n_candidates'] and len(unique) == metadata['n_unique_units']
                 and len(candidate) - len(unique) == metadata['duplicates_removed'] and len(aliases) == len(candidate),
                 'Unit manifest counts disagree with completion metadata.')
        cells = [_cell_map(_artifact(root, f'{side}_cell_map.csv.gz'), metadata['schema_version'])
                 for side in ('T1', 'T2')]
        _check_candidates(candidate, cells, metadata)
        duplicates = candidate.duplicated('exact_membership_key', keep=False)
        _require(candidate.exact_duplicate_membership.equals(duplicates), 'Candidate duplicate flags disagree.')
        retained = candidate.drop_duplicates('exact_membership_key', keep='first').reset_index(drop=True)
        _require(unique[_UNIT_COLUMNS].equals(retained[_UNIT_COLUMNS]),
                 'Unique units must preserve the first candidate for each exact membership.')
        levels = candidate.groupby('exact_membership_key', sort=False)['unit_level'].agg(lambda group: ';'.join(dict.fromkeys(group)))
        _require(unique.available_levels.tolist() == unique.exact_membership_key.map(levels).tolist(),
                 'Available unit levels disagree with candidates.')
        expected_aliases = candidate[_ALIAS_COLUMNS[:-1]].copy()
        expected_aliases['retained_unit_id'] = expected_aliases.exact_membership_key.map(retained.set_index('exact_membership_key').unit_id)
        _require(aliases[_ALIAS_COLUMNS].to_dict('records') == expected_aliases.to_dict('records'), 'Unit aliases disagree with retained candidates.')
        membership_paths = set()
        for row in unique.itertuples(index=False):
            recorded = Path(row.membership_file)
            _require(recorded.is_absolute(), 'Membership paths must be absolute.')
            relative = recorded.relative_to(final_root).as_posix()
            _require(PurePosixPath(relative).parent == PurePosixPath('memberships') and relative.endswith('.npz'),
                     'Membership path must remain inside its memberships directory.')
            _require(relative in inventory and relative not in membership_paths, 'Membership artifact is absent or reused.')
            membership_paths.add(relative)
            with np.load(_artifact(root, relative), allow_pickle=False) as archive:
                needed = {f'{side}_{suffix}' for side in ('source', 'target')
                          for suffix in ('obs_names', 'member_index_in_h5ad')}
                _require(set(archive.files) == needed, 'Membership NPZ requires exactly four arrays.')
                for side, table, count in zip(('source', 'target'), cells, (row.n_T1, row.n_T2)):
                    names = archive[f'{side}_obs_names']
                    indices = archive[f'{side}_member_index_in_h5ad']
                    _require(names.ndim == indices.ndim == 1 and names.dtype.kind == 'U' and
                             indices.dtype.kind in 'iu' and len(names) == len(indices) == count,
                             'Invalid membership array dimensions, types or lengths.')
                    _require(np.unique(names).size == count and np.unique(indices).size == count and
                             (indices >= 0).all() and (indices < len(table)).all(), 'Invalid or repeated membership rows.')
                    selected = table.loc[_selection_mask(
                        table, row.unit_level, row.cluster_id.split(';'), metadata['schema_version'])]
                    _require(np.array_equal(indices, selected.obs_index.to_numpy()) and
                             np.array_equal(names, selected.cell_id.to_numpy()),
                             'Membership arrays differ from the recorded selection policy.')
        _require(set(inventory) == required | membership_paths, 'Artifact inventory includes unexpected outputs.')
        _check_grids(root, cells, candidate, metadata)
        unique.attrs['metadata'] = metadata
        return unique
    except FileNotFoundError:
        raise
    except _InvalidExport as error:
        raise ValueError(str(error)) from None
    except Exception:
        raise ValueError('Invalid or unreadable training-unit export.') from None


def validate_training_units(output_dir):
    """Verify an exported training-unit directory and return its unique manifest."""
    return _validate_training_units(output_dir)
