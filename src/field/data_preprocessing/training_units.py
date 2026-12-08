"""Build reviewed single, stable composite, and complete QC-ROI units without reading X."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from ..common.io import sha256

from .grid_augmentation import (
    augment_grid_units, GridAugmentationResult, _training_cell_table, _validate_grid_options,
)
from ._unit_io import _digest_ids, _validate_training_units, validate_training_units


@contextmanager
def _open_data(value):
    """Load path inputs as annotations and coordinates without reading expression layers."""
    if isinstance(value, (str, Path)):
        import h5py
        from anndata._io.specs import read_elem
        from types import SimpleNamespace

        path = Path(value).expanduser().resolve()
        with h5py.File(path, 'r') as handle:
            obs = read_elem(handle['obs'])
            spatial = read_elem(handle['obsm']['spatial'])
        data = SimpleNamespace(obs=obs, obs_names=obs.index,
                               obsm={'spatial': spatial}, filename=str(path))
        yield data, str(path)
    else:
        yield value, str(getattr(value, 'filename', '') or '')


@dataclass
class TrainingUnitResult:
    """Hold exact paired memberships, candidate aliases and their original cell maps."""
    units: pd.DataFrame
    candidate_units: pd.DataFrame
    aliases: pd.DataFrame
    memberships: dict
    source_cells: pd.DataFrame
    target_cells: pd.DataFrame
    grids: dict[int, GridAugmentationResult]
    metadata: dict

    def write(self, output_dir):
        """Atomically export verified manifests and memberships into a new directory."""
        output = Path(output_dir).expanduser().resolve()
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
        try:
            (temporary / 'memberships').mkdir()
            units = self.units.copy()
            files = []
            for i, row in enumerate(units.itertuples(index=False)):
                relative = Path('memberships') / f'unit_{i:05d}.npz'
                np.savez_compressed(temporary / relative, **self.memberships[row.unit_id])
                files.append(str(output / relative))
            units['membership_file'] = files
            units.to_csv(temporary / 'all_units_unique_membership.csv', index=False)
            self.candidate_units.to_csv(temporary / 'all_units_candidate_manifest.csv', index=False)
            self.aliases.to_csv(temporary / 'unit_membership_aliases.csv', index=False)
            self.source_cells.to_csv(temporary / 'T1_cell_map.csv.gz', index=False, float_format='%.17g')
            self.target_cells.to_csv(temporary / 'T2_cell_map.csv.gz', index=False, float_format='%.17g')
            for size, result in self.grids.items():
                folder = temporary / f'grid{size}'
                folder.mkdir()
                for name, frame in [('T1_cell_map.csv.gz', result.source_cells),
                                    ('T2_cell_map.csv.gz', result.target_cells),
                                    ('T1_grid_summary.csv', result.source_grids),
                                    ('T2_grid_summary.csv', result.target_grids),
                                    ('candidate_units.csv', result.units)]:
                    frame.to_csv(folder / name, index=False, float_format='%.17g')
            hashes = {
                str(path.relative_to(temporary)): sha256(path)
                for path in sorted(temporary.rglob('*')) if path.is_file()
            }
            (temporary / 'COMPLETE.json').write_text(json.dumps(
                dict(self.metadata, status='complete', artifact_hashes=hashes),
                indent=2, allow_nan=False) + '\n')
            _validate_training_units(temporary, manifest_root=output)
            # A populated output is the final commit; clean temporary files on failure.
            if output.exists():
                raise FileExistsError(output)
            temporary.rename(output)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return output


def build_training_units(source, target, *, pair_id, grid_sizes=(6, 5, 4, 3, 2),
                         include_single=True, include_whole=True,
                         cluster_key='final_cluster',
                         eligibility_key='single_unit_train_eligible',
                         label_key='manual_training_label',
                         min_cells_per_grid=10, min_cells_per_unit=10,
                         similarity_threshold=0.60):
    """Build whole, single and grid units, retaining only distinct paired cell memberships."""
    if not isinstance(pair_id, str) or not pair_id.strip() or any(c in pair_id for c in '\n\r'):
        raise ValueError('Provide a nonempty pair_id without newlines.')
    if not isinstance(include_single, bool) or not isinstance(include_whole, bool):
        raise ValueError('include_single and include_whole must be boolean.')
    try:
        sizes = tuple(grid_sizes)
    except TypeError as error:
        raise ValueError('grid_sizes must be an iterable of distinct integers >=2.') from error
    _, min_cells_per_grid, min_cells_per_unit, similarity_threshold = _validate_grid_options(
        None, min_cells_per_grid, min_cells_per_unit, similarity_threshold)
    for size in sizes:
        _validate_grid_options(size, min_cells_per_grid, min_cells_per_unit, similarity_threshold)
    sizes = tuple(map(int, sizes))
    if len(set(sizes)) != len(sizes):
        raise ValueError('grid_sizes must contain distinct integers >=2.')
    with _open_data(source) as (a, source_path), _open_data(target) as (b, target_path):
        tables = [_training_cell_table(d, cluster_key, eligibility_key, label_key) for d in (a, b)]
        grids = {}
        candidates = []
        members = {}

        def add(level, labels, source_macro_id=''):
            chosen = [tab if level == 'whole' else tab.loc[
                (tab.eligible if level == 'single' else tab.composite_eligible)
                & tab.cluster.isin(labels)] for tab in tables]
            if min(map(len, chosen)) < min_cells_per_unit:
                return
            suffix = 'roi' if level == 'whole' else labels[0] if level == 'single' else source_macro_id
            uid = f'{pair_id}::{level}::{suffix}'
            h1, h2 = (_digest_ids(tab.cell_id) for tab in chosen)
            key = hashlib.sha256((pair_id + '|' + h1 + '|' + h2).encode()).hexdigest()
            candidates.append(dict(pair_id=pair_id, unit_id=uid, grid=level,
                                   unit_level=level, cluster_id=';'.join(labels),
                                   source_macro_id=source_macro_id,
                                   n_T1=len(chosen[0]), n_T2=len(chosen[1]),
                                   T1_h5ad=source_path, T2_h5ad=target_path,
                                   T1_cell_ids_sha256=h1, T2_cell_ids_sha256=h2,
                                   exact_membership_key=key))
            members[uid] = dict(
                source_obs_names=chosen[0].cell_id.to_numpy(dtype=str),
                target_obs_names=chosen[1].cell_id.to_numpy(dtype=str),
                source_member_index_in_h5ad=chosen[0].obs_index.to_numpy(dtype=np.int64),
                target_member_index_in_h5ad=chosen[1].obs_index.to_numpy(dtype=np.int64))

        if include_whole:
            add('whole', sorted(set().union(*(set(t.cluster) for t in tables))))
        if include_single:
            common = set(tables[0].loc[tables[0].eligible, 'cluster']) & set(tables[1].loc[tables[1].eligible, 'cluster'])
            for cluster in sorted(common):
                add('single', [cluster])
        for size in sizes:
            result = augment_grid_units(
                a, b, int(size), pair_id=pair_id, cluster_key=cluster_key,
                eligibility_key=eligibility_key, min_cells_per_grid=min_cells_per_grid,
                min_cells_per_unit=min_cells_per_unit,
                similarity_threshold=similarity_threshold)
            grids[int(size)] = result
            for row in result.units.itertuples(index=False):
                labels = row.cluster_id.split(';')
                add(f'grid{size}', labels, row.source_macro_id)
                # Ensure the shared cluster selection matches the grid algorithm.
                if candidates and candidates[-1]['unit_id'] == f'{pair_id}::grid{size}::{row.source_macro_id}':
                    if candidates[-1]['n_T1'] != row.n_T1 or candidates[-1]['n_T2'] != row.n_T2:
                        raise ValueError('Grid and unit membership counts disagree.')
        columns = ['pair_id', 'unit_id', 'grid', 'unit_level', 'cluster_id', 'source_macro_id',
                   'n_T1', 'n_T2', 'T1_h5ad', 'T2_h5ad', 'T1_cell_ids_sha256',
                   'T2_cell_ids_sha256', 'exact_membership_key']
        candidate = pd.DataFrame(candidates, columns=columns)
        candidate['exact_duplicate_membership'] = candidate.duplicated('exact_membership_key', keep=False)
        unique = candidate.drop_duplicates('exact_membership_key', keep='first').copy()
        levels = candidate.groupby('exact_membership_key', sort=False)['unit_level'].agg(lambda x: ';'.join(dict.fromkeys(x)))
        unique['available_levels'] = unique['exact_membership_key'].map(levels)
        aliases = candidate[['pair_id', 'unit_id', 'unit_level', 'exact_membership_key']].copy()
        retained = unique.set_index('exact_membership_key')['unit_id']
        aliases['retained_unit_id'] = aliases['exact_membership_key'].map(retained)
        return TrainingUnitResult(
            unique.reset_index(drop=True), candidate, aliases,
            {uid: members[uid] for uid in unique.unit_id}, tables[0], tables[1], grids,
            dict(schema_version=2, selection_policy='single_reviewed_grid_stable_whole_qc_v2',
                 pair_id=pair_id, grid_sizes=list(map(int, sizes)),
                 include_single=include_single, include_whole=include_whole,
                 whole_definition='all retained cells within provided QC ROI, including ICPC other',
                 single_definition='reviewed label1 cells with stable ICPC status',
                 composite_definition='stable named clusters regardless of single eligibility; label2 requires combination',
                 n_candidates=len(candidate), n_unique_units=len(unique),
                 duplicates_removed=len(candidate)-len(unique),
                 source_h5ad=source_path, target_h5ad=target_path,
                 cluster_key=cluster_key, eligibility_key=eligibility_key, label_key=label_key,
                 min_cells_per_grid=min_cells_per_grid, min_cells_per_unit=min_cells_per_unit,
                 similarity_threshold=similarity_threshold,
                 original_expression_and_coordinates_modified=False,
                 split_assignment='not assigned; group units by original input slices before fitting'))
