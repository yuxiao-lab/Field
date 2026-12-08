"""Exercise exported unit integrity using small synthetic metadata-only objects."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from field.data_preprocessing.training_units import build_training_units
from field.data_preprocessing._unit_io import validate_training_units, _validate_training_units


def _sample(side):
    names = ['NA', '001', 's2', 's3', 's4'] if side == 's' else ['N/A', '002', 't2', 't3', 't4']
    obs = pd.DataFrame({
        'final_cluster': ['NA', 'NA', 'c1', 'c1', 'reject'],
        'manual_training_label': ['label1'] * 4 + ['label2'],
        'single_unit_train_eligible': [True] * 4 + [False],
        'three_sample_filter_status': ['stable'] * 5,
    }, index=names)
    return SimpleNamespace(obs=obs, obs_names=obs.index,
                           obsm={'spatial': np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]], dtype=float)})


def _refresh_inventory(root):
    complete = root / 'COMPLETE.json'
    metadata = json.loads(complete.read_text())
    metadata['artifact_hashes'] = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob('*') if path.is_file() and path.name != 'COMPLETE.json'
    }
    complete.write_text(json.dumps(metadata))


def _export(tmp_path, **kwargs):
    result = build_training_units(_sample('s'), _sample('t'), pair_id='pair',
                                  grid_sizes=kwargs.pop('grid_sizes', ()),
                                  min_cells_per_grid=1, min_cells_per_unit=kwargs.pop('min_cells_per_unit', 1),
                                  **kwargs)
    root = result.write(tmp_path / 'units')
    _refresh_inventory(root)
    return root


def _edit_csv(root, name, edit):
    path = root / name
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(frame)
    frame.to_csv(path, index=False)
    _refresh_inventory(root)


def test_round_trip_preserves_na_ids_and_integer_counts(tmp_path):
    root = _export(tmp_path)
    result = validate_training_units(root)
    assert len(result) == 3
    assert result.iloc[1].cluster_id == 'NA'
    assert result.n_T1.dtype == np.dtype('int64')
    assert result.attrs['metadata']['status'] == 'complete'


def test_staging_uses_final_manifest_root(tmp_path):
    root = _export(tmp_path)
    staging = tmp_path / 'staging'
    shutil.copytree(root, staging)
    assert len(_validate_training_units(staging, manifest_root=root)) == 3
    with pytest.raises(ValueError):
        validate_training_units(staging)


@pytest.mark.parametrize('empty', [False, True])
def test_grid_outputs_and_empty_schema(tmp_path, empty):
    root = _export(tmp_path, grid_sizes=(2,), min_cells_per_unit=100 if empty else 1)
    result = validate_training_units(root)
    assert result.empty is empty
    assert 'membership_file' in result


def test_legacy_completion_requires_reexport(tmp_path):
    root = _export(tmp_path)
    complete = root / 'COMPLETE.json'
    metadata = json.loads(complete.read_text())
    del metadata['artifact_hashes']
    complete.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='re-export'):
        validate_training_units(root)


@pytest.mark.parametrize('relative', ['all_units_unique_membership.csv', 'memberships/unit_00000.npz'])
def test_missing_artifact_rejected(tmp_path, relative):
    root = _export(tmp_path)
    (root / relative).unlink()
    with pytest.raises(FileNotFoundError):
        validate_training_units(root)


def test_content_hash_rejects_modified_csv(tmp_path):
    root = _export(tmp_path)
    with (root / 'unit_membership_aliases.csv').open('a') as handle:
        handle.write('changed\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        validate_training_units(root)


@pytest.mark.parametrize('corruption', ['rejected_cell', 'float_index', 'duplicate_index', 'missing_array', 'object_names'])
def test_npz_structure_and_exact_membership_checked_after_rehash(tmp_path, corruption):
    root = _export(tmp_path)
    manifest = validate_training_units(root)
    # A label2 row is a valid whole member but must remain outside a single unit.
    selected = manifest.loc[manifest.unit_level.eq('single')].iloc[0] if corruption == 'rejected_cell' else manifest.iloc[0]
    path = Path(selected.membership_file)
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    index_key = 'source_member_index_in_h5ad'
    if corruption == 'rejected_cell':
        payload[index_key][0] = 4
        payload['source_obs_names'][0] = 's4'
    elif corruption == 'float_index':
        payload[index_key] = payload[index_key].astype(float)
    elif corruption == 'duplicate_index':
        payload[index_key][0] = payload[index_key][1]
    elif corruption == 'missing_array':
        del payload[index_key]
    else:
        payload['source_obs_names'] = payload['source_obs_names'].astype(object)
    np.savez_compressed(path, **payload)
    _refresh_inventory(root)
    with pytest.raises(ValueError):
        validate_training_units(root)


@pytest.mark.parametrize('table,column,value', [
    ('unit_membership_aliases.csv', 'retained_unit_id', 'wrong'),
    ('all_units_unique_membership.csv', 'available_levels', 'wrong'),
    ('all_units_unique_membership.csv', 'n_T1', '1'),
    ('all_units_candidate_manifest.csv', 'T1_cell_ids_sha256', '0' * 64),
    ('all_units_candidate_manifest.csv', 'exact_duplicate_membership', 'True'),
    ('all_units_unique_membership.csv', 'membership_file', '/tmp/outside.npz'),
])
def test_structural_csv_corruption_rejected_after_rehash(tmp_path, table, column, value):
    root = _export(tmp_path)
    _edit_csv(root, table, lambda frame: frame.loc.__setitem__((0, column), value))
    with pytest.raises(ValueError):
        validate_training_units(root)


def test_inventory_cannot_escape_directory(tmp_path):
    root = _export(tmp_path)
    complete = root / 'COMPLETE.json'
    metadata = json.loads(complete.read_text())
    metadata['artifact_hashes']['../outside.npz'] = '0' * 64
    complete.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='escapes'):
        validate_training_units(root)


def test_symlink_artifact_cannot_escape_directory(tmp_path):
    root = _export(tmp_path)
    member = root / 'memberships/unit_00000.npz'
    outside = tmp_path / 'outside.npz'
    member.rename(outside)
    member.symlink_to(outside)
    with pytest.raises(ValueError, match='escapes'):
        validate_training_units(root)


@pytest.fixture
def offline_batch(tmp_path, monkeypatch):
    import anndata as ad
    from field.data_preprocessing import cluster_review as review

    paths = []
    for side, count in [('a', 45), ('b', 50)]:
        labels = ['iter00_c0'] * (count - 5) + ['iter01_c0'] * 4 + ['other']
        obs = pd.DataFrame({'final_label': labels, 'final_cluster': labels,
                            'three_sample_filter_status': ['stable'] * (count - 1) + ['other']},
                           index=[f'{side}{index}' for index in range(count)])
        data = ad.AnnData(np.ones((count, 2)), obs=obs)
        data.obsm['spatial'] = np.column_stack((np.arange(count) % 10, np.arange(count) // 10)).astype(float)
        path = tmp_path / f'{side}.h5ad'
        data.write_h5ad(path)
        paths.append(path)
    manifest = review.prepare_cluster_review(*paths, tmp_path / 'packets', pair_id='pair')
    config = review.VisionReviewConfig('https://example.invalid/v1', 'offline', require_human_approval=False)
    monkeypatch.setattr(review, '_call_vision', lambda *args: {
        'cluster_id': 'iter00_c0', 'label': 'label1', 'confidence': .95,
        'reason': 'Synthetic offline contract test.', 'morphology_score': .8,
        'coherence_score': .8, 'abundance_score': .7,
    })
    out = tmp_path / 'batch'

    def run():
        return review.review_cluster_batch([manifest], out, config, apply_labels=True, augment=True)

    return review, out, run


@pytest.mark.parametrize('corruption', ['missing_csv', 'missing_npz', 'malformed_complete', 'rejected_member'])
def test_batch_rejects_damaged_unit_cache(offline_batch, corruption):
    _, out, run = offline_batch
    assert run()['pairs'][0]['units_status'] == 'complete'
    units = out / 'pair/units'
    if corruption == 'missing_csv':
        (units / 'all_units_unique_membership.csv').unlink()
    elif corruption == 'missing_npz':
        (units / 'memberships/unit_00000.npz').unlink()
    elif corruption == 'malformed_complete':
        (units / 'COMPLETE.json').write_text('not JSON')
    else:
        path = units / 'memberships/unit_00000.npz'
        with np.load(path, allow_pickle=False) as archive:
            payload = {name: archive[name] for name in archive.files}
        payload['source_member_index_in_h5ad'][0] = 44
        payload['source_obs_names'][0] = 'a44'
        np.savez_compressed(path, **payload)
        _refresh_inventory(units)
    with pytest.raises((ValueError, FileNotFoundError)):
        run()


def test_batch_recovers_committed_units_after_record_write_failure(offline_batch, monkeypatch):
    review, out, run = offline_batch
    original_write = review._write

    def fail_record(path, value):
        if Path(path).name == 'UNITS.json':
            raise OSError('Injected unit-record write failure.')
        return original_write(path, value)

    monkeypatch.setattr(review, '_write', fail_record)
    with pytest.raises(OSError):
        run()
    assert (out / 'pair/units/COMPLETE.json').is_file()
    assert not (out / 'pair/UNITS.json').exists()
    monkeypatch.setattr(review, '_write', original_write)
    result = run()
    assert result['pairs'][0]['units_status'] == 'complete'
    complete = json.loads((out / 'pair/units/COMPLETE.json').read_text())
    record = json.loads((out / 'pair/UNITS.json').read_text())
    assert record['review_identity'] == complete['review_identity']
    assert record['rules_sha256'] == complete['rules_sha256']


def test_float32_coordinates_round_trip_without_grid_disagreement(tmp_path):
    source, target = _sample('s'), _sample('t')
    for data in (source, target):
        data.obsm['spatial'] = np.array([[.1, .2], [.1, 1.3], [1.4, .2], [1.4, 1.3], [2.5, 2.6]], dtype=np.float32)
    result = build_training_units(source, target, pair_id='float32', grid_sizes=(2,),
                                  min_cells_per_grid=1, min_cells_per_unit=1)
    root = result.write(tmp_path / 'float32_units')
    assert len(validate_training_units(root)) == 3
    for side, data in zip(('T1', 'T2'), (source, target)):
        saved = pd.read_csv(root / f'{side}_cell_map.csv.gz', float_precision='round_trip', keep_default_na=False)
        np.testing.assert_array_equal(saved[['x', 'y']].to_numpy(), data.obsm['spatial'].astype(np.float64))


def _scoped_export(tmp_path):
    source, target = _sample('s'), _sample('t')
    for data in (source, target):
        data.obs['final_cluster'] = ['NA', 'NA', 'c2', 'c2', 'other']
        data.obs['manual_training_label'] = ['label1'] * 2 + ['label2'] * 3
        data.obs['single_unit_train_eligible'] = [True] * 2 + [False] * 3
        data.obs['three_sample_filter_status'] = ['stable'] * 4 + ['other']
    result = build_training_units(
        source, target, pair_id='scope', grid_sizes=(2,),
        min_cells_per_grid=1, min_cells_per_unit=1, similarity_threshold=0,
    )
    return result.write(tmp_path / 'units')


def test_export_round_trip_keeps_three_distinct_selection_scopes(tmp_path):
    root = _scoped_export(tmp_path)
    units = validate_training_units(root)
    assert units.unit_level.tolist() == ['whole', 'single', 'grid2']
    assert units.n_T1.tolist() == units.n_T2.tolist() == [5, 2, 4]
    assert units.attrs['metadata']['schema_version'] == 2
    assert units.attrs['metadata']['selection_policy'] == 'single_reviewed_grid_stable_whole_qc_v2'
    for side in ('T1', 'T2'):
        cells = pd.read_csv(root / f'{side}_cell_map.csv.gz', keep_default_na=False)
        assert cells.eligible.tolist() == [True, True, False, False, False]
        assert cells.composite_eligible.tolist() == [True, True, True, True, False]
        assert cells.icpc_stable.tolist() == [True, True, True, True, False]
    for row, indices in zip(units.itertuples(index=False), ([0, 1, 2, 3, 4], [0, 1], [0, 1, 2, 3])):
        with np.load(row.membership_file, allow_pickle=False) as members:
            for side in ('source', 'target'):
                np.testing.assert_array_equal(members[f'{side}_member_index_in_h5ad'], indices)


@pytest.mark.parametrize('column,row,value', [
    ('eligible', 0, 'False'),
    ('eligible', 4, 'True'),
    ('composite_eligible', 2, 'False'),
    ('composite_eligible', 4, 'True'),
    ('icpc_stable', 2, 'False'),
    ('eligible', 0, 'yes'),
    ('composite_eligible', 0, 'yes'),
    ('icpc_stable', 0, 'yes'),
])
def test_validator_rejects_scope_corruption_even_after_rehash(tmp_path, column, row, value):
    root = _scoped_export(tmp_path)
    _edit_csv(root, 'T1_cell_map.csv.gz', lambda frame: frame.loc.__setitem__((row, column), value))
    with pytest.raises(ValueError):
        validate_training_units(root)


def test_validator_rejects_grid_single_scope_mismatch_after_rehash(tmp_path):
    root = _scoped_export(tmp_path)
    _edit_csv(root, 'grid2/T1_cell_map.csv.gz',
              lambda frame: frame.loc.__setitem__((2, 'single_eligible'), 'True'))
    with pytest.raises(ValueError):
        validate_training_units(root)


def _legacy_export(tmp_path):
    # All rows are label1 so membership is the same under both selection policies.
    source, target = _sample('s'), _sample('t')
    for data in (source, target):
        data.obs['manual_training_label'] = 'label1'
        data.obs['single_unit_train_eligible'] = True
    result = build_training_units(source, target, pair_id='pair', grid_sizes=(),
                                  min_cells_per_grid=1, min_cells_per_unit=1)
    root = result.write(tmp_path / 'units')
    for name in ('all_units_candidate_manifest.csv', 'all_units_unique_membership.csv', 'unit_membership_aliases.csv'):
        path = root / name
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        for column in ('unit_id', 'retained_unit_id'):
            if column in frame:
                frame[column] = frame[column].replace({'pair::whole::roi': 'pair::whole::label1'})
        frame.to_csv(path, index=False)
    for side in ('T1', 'T2'):
        path = root / f'{side}_cell_map.csv.gz'
        cells = pd.read_csv(path, keep_default_na=False)
        cells.drop(columns=['composite_eligible', 'icpc_stable']).to_csv(path, index=False)
    complete = root / 'COMPLETE.json'
    metadata = json.loads(complete.read_text())
    metadata['schema_version'] = 1
    metadata['whole_definition'] = 'all eligible label1 cells within provided ROI'
    metadata.pop('selection_policy', None)
    complete.write_text(json.dumps(metadata))
    _refresh_inventory(root)
    return root


def test_legacy_single_scope_export_remains_readable(tmp_path):
    root = _legacy_export(tmp_path)
    checked = validate_training_units(root)
    assert checked.attrs['metadata']['schema_version'] == 1
    assert checked.iloc[0].unit_id == 'pair::whole::label1'
    assert checked.iloc[0].n_T1 == checked.iloc[0].n_T2 == 5


def test_batch_refuses_valid_legacy_scope_export(offline_batch):
    _, out, run = offline_batch
    assert run()['pairs'][0]['units_status'] == 'complete'
    root = out / 'pair/units'
    current = json.loads((root / 'COMPLETE.json').read_text())
    shutil.rmtree(root)
    root = _legacy_export(out / 'pair')
    complete = root / 'COMPLETE.json'
    legacy = json.loads(complete.read_text())
    legacy.update({key: current[key] for key in ('review_identity', 'rules_sha256')})
    complete.write_text(json.dumps(legacy))
    assert validate_training_units(root).attrs['metadata']['schema_version'] == 1
    with pytest.raises(ValueError, match='legacy|scope|rebuild'):
        run()
