"""Filter numerical transport failures without hiding invalid data or losing audits."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from field.data_preprocessing import prepare_flow_manifest
from field.transport import TransportConfig
from field.transport.log_ufgw import NumericalConvergenceError
from test_preprocessing_flow_manifest import make_inputs


def _inputs(tmp_path, specifications, *, heldout=False):
    base, pairs, sections, _, normalization = make_inputs(tmp_path)
    original = base.units.iloc[0]
    membership = base.memberships[original.unit_id]
    pairs = pairs.copy()
    pairs.loc[0, 'pair_id'] = 'future_training_pair'
    pairs = pd.concat([pairs, pd.DataFrame([dict(
        pair_id='future_validation_pair', source_sample='source_val',
        target_sample='target_val', split='val', T1_stage='E11.5', T2_stage='E12.5',
    )])], ignore_index=True)
    section_rows = sections.to_dict('records')
    for sample in ('source', 'target'):
        path = tmp_path / f'{sample}_val.npz'
        shutil.copy2(tmp_path / f'{sample}.npz', path)
        shutil.copy2(tmp_path / f'{sample}.metadata.json', path.with_suffix('.metadata.json'))
        section_rows.append(dict(sample_id=f'{sample}_val', cache_file=str(path)))
    records, memberships = [], {}
    for name, split in specifications:
        row = original.to_dict()
        row.update(unit_id=name, pair_id=(
            'future_training_pair' if split == 'train' else 'future_validation_pair'))
        records.append(row)
        memberships[name] = {key: values.copy() for key, values in membership.items()}
    if heldout:
        pairs = pd.concat([pairs, pd.DataFrame([dict(
            pair_id='future_heldout_pair', source_sample='unencoded_test_source',
            target_sample='unencoded_test_target', split='test', T1_stage='E12.5', T2_stage='E13.5',
        )])], ignore_index=True)
        row = original.to_dict()
        row.update(unit_id='future_test_unit', pair_id='future_heldout_pair')
        records.append(row)
    units = SimpleNamespace(units=pd.DataFrame(records), memberships=memberships)
    return units, pairs, pd.DataFrame(section_rows), normalization


def _prepare(inputs, output, **kwargs):
    units, pairs, sections, normalization = inputs
    return prepare_flow_manifest(
        units, pairs, sections, output, normalization_path=normalization,
        normalization_metadata={'fit_split': 'train', 'frozen': True},
        transport_config=TransportConfig(n_pairs=8), **kwargs,
    )


def _failing_solver(monkeypatch, failed, *, error=None):
    import field.transport
    original = field.transport.compute_unit_transport
    called = []

    def compute(*args, **kwargs):
        name = kwargs['unit_id']
        called.append(name)
        if name in failed:
            if error is not None:
                raise error
            raise NumericalConvergenceError('Zero transport mass after bounded retries', [{
                'max_iter': 1000, 'max_iter_ot': 3000,
                'tolerance': 1e-5, 'tolerance_ot': 1e-6,
                'converged': False, 'reason': 'numerical_failure',
                'error': 'Rescaled coupling has nonfinite or zero mass',
            }])
        return original(*args, **kwargs)

    monkeypatch.setattr(field.transport, 'compute_unit_transport', compute)
    return called


def _exclusion_records(output):
    value = json.loads((output / 'excluded_numerical_units.json').read_text())
    if isinstance(value, list):
        return value
    return value['units'] if 'units' in value else value['records']


def test_default_filters_only_numerical_failures_and_preserves_parent_splits(tmp_path, monkeypatch):
    specification = [
        ('future_train_keep_first', 'train'), ('future_train_zero_mass', 'train'),
        ('future_val_zero_mass', 'val'), ('future_val_keep_last', 'val'),
    ]
    inputs = _inputs(tmp_path, specification, heldout=True)
    units, parents, _, _ = inputs
    original_units, original_parents = units.units.copy(deep=True), parents.copy(deep=True)
    failed = {'future_train_zero_mass', 'future_val_zero_mass'}
    called = _failing_solver(monkeypatch, failed)
    output = tmp_path / 'filtered'
    with pytest.warns(UserWarning, match='Excluded 2 numerical OT failures'):
        report = _prepare(inputs, output)
    manifest = pd.read_csv(output / 'fm_input_manifest.csv', dtype=str)
    assert manifest.unit_id.tolist() == ['future_train_keep_first', 'future_val_keep_last']
    assert manifest.split.tolist() == ['train', 'val']
    assert called == [name for name, _ in specification]
    assert not any('test' in name for name in called)
    assert report['status'] == 'complete' and report['training_ready'] is True
    assert report['n_units_input'] == 4
    assert report['n_units'] == report['n_units_kept'] == 2
    assert report['n_units_numerical_excluded'] == 2
    assert report['n_test_units_excluded'] == 1
    assert report['parent_splits_preserved'] is True
    assert report['counts_by_split'] == {
        'train': {'input': 2, 'kept': 1, 'numerical_excluded': 1},
        'val': {'input': 2, 'kept': 1, 'numerical_excluded': 1},
    }
    excluded = pd.read_csv(output / 'excluded_numerical_units.csv', dtype=str)
    assert set(excluded.unit_id) == failed
    assert set(excluded.split) == {'train', 'val'}
    assert set(excluded.pair_id) == {'future_training_pair', 'future_validation_pair'}
    assert set(excluded.n_T1.astype(int)) == {20}
    assert set(excluded.n_T2.astype(int)) == {24}
    records = _exclusion_records(output)
    assert {record['unit_id'] for record in records} == failed
    assert all(record.get('attempts') or record.get('solver_attempts') for record in records)
    assert all(record.get('reason') for record in records)
    eligible = pd.read_csv(output / 'eligible_unit_manifest.csv', dtype=str)
    assert eligible.unit_id.tolist() == manifest.unit_id.tolist()
    assert len(list((output / 'pairs').glob('*.npz'))) == 2
    for path in manifest.pair_file:
        with np.load(path, allow_pickle=False) as payload:
            assert str(payload['unit_id'].item()) not in failed
            assert np.isfinite(payload['transport_mass']) and payload['transport_mass'] > 0
    pd.testing.assert_frame_equal(units.units, original_units)
    pd.testing.assert_frame_equal(parents, original_parents)


def test_all_filtered_keeps_audit_but_never_announces_trainable_data(tmp_path, monkeypatch):
    specification = [('future_train_no_transport', 'train'), ('future_val_no_transport', 'val')]
    inputs = _inputs(tmp_path, specification)
    _failing_solver(monkeypatch, {name for name, _ in specification})
    output = tmp_path / 'no_usable_units'
    with pytest.warns(UserWarning, match='Excluded 2 numerical OT failures'):
        report = _prepare(inputs, output)
    assert report['status'] == 'no_usable_units'
    assert report['training_ready'] is False
    assert report['n_units_input'] == report['n_units_numerical_excluded'] == 2
    assert report['n_units'] == report['n_units_kept'] == 0
    assert len(_exclusion_records(output)) == 2
    manifest = pd.read_csv(output / 'fm_input_manifest.csv', dtype=str)
    assert manifest.empty
    assert {'unit_id', 'split', 'pair_file', 'n_T1', 'n_T2', 'n_pairs'}.issubset(manifest.columns)
    assert pd.read_csv(output / 'eligible_unit_manifest.csv', dtype=str).empty
    assert not list(output.rglob('unit_*.npz'))
    assert json.loads((output / 'COMPLETE.json').read_text()) == report


def test_filtering_entire_validation_split_blocks_training_readiness(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, [('future_train_kept', 'train'), ('future_val_failed', 'val')])
    _failing_solver(monkeypatch, {'future_val_failed'})
    output = tmp_path / 'empty_validation'
    with pytest.warns(UserWarning, match='Excluded 1 numerical OT failures'):
        report = _prepare(inputs, output)
    assert report['status'] == 'complete'
    assert report['training_ready'] is False
    assert 'val' in report['missing_splits']
    assert report['counts_by_split']['val'] == {'input': 1, 'kept': 0, 'numerical_excluded': 1}
    manifest = pd.read_csv(output / 'fm_input_manifest.csv', dtype=str)
    assert manifest.unit_id.tolist() == ['future_train_kept']
    assert manifest.split.tolist() == ['train']


def test_test_only_input_does_not_become_an_empty_success(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, [], heldout=True)
    called = _failing_solver(monkeypatch, set())
    output = tmp_path / 'test_only'
    with pytest.raises(ValueError, match='No train/val'):
        _prepare(inputs, output)
    assert called == []
    assert not output.exists()


def test_strict_policy_preserves_original_atomic_failure(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, [('future_keep_before_failure', 'train'), ('future_failure', 'val')])
    _failing_solver(monkeypatch, {'future_failure'})
    output = tmp_path / 'strict'
    with pytest.raises(NumericalConvergenceError):
        _prepare(inputs, output, numerical_failure_policy='raise')
    assert not output.exists()
    assert not list(tmp_path.glob('.strict-*'))


@pytest.mark.parametrize('error', [ValueError('Malformed coordinates'), OSError('Unreadable input'), RuntimeError('Unexpected implementation bug')])
def test_default_policy_does_not_hide_nonnumerical_errors(tmp_path, monkeypatch, error):
    inputs = _inputs(tmp_path, [('future_invalid_input', 'train')])
    _failing_solver(monkeypatch, {'future_invalid_input'}, error=error)
    output = tmp_path / 'invalid'
    with pytest.raises(type(error), match=str(error)):
        _prepare(inputs, output)
    assert not output.exists()


def test_bad_membership_is_not_silently_filtered(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, [('future_wrong_members', 'train')])
    inputs[0].memberships['future_wrong_members']['source_obs_names'][0] = 'absent_cell'
    called = _failing_solver(monkeypatch, {'future_wrong_members'})
    output = tmp_path / 'bad_membership'
    with pytest.raises(ValueError, match='missing from its full encoder cache'):
        _prepare(inputs, output)
    assert called == []
    assert not output.exists()


@pytest.mark.parametrize('policy', ['ignore', '', None, True])
def test_invalid_policy_is_rejected_before_solving(tmp_path, monkeypatch, policy):
    inputs = _inputs(tmp_path, [('future_valid_unit', 'train')])
    called = _failing_solver(monkeypatch, set())
    with pytest.raises(ValueError, match='numerical_failure_policy'):
        _prepare(inputs, tmp_path / 'invalid_policy', numerical_failure_policy=policy)
    assert called == []


@pytest.mark.parametrize('entrypoint', ['fm', 'endpoint_finetuning'])
@pytest.mark.parametrize('report', [
    {'status': 'complete', 'training_ready': False, 'missing_splits': ['val']},
    {'status': 'no_usable_units'},
])
def test_training_entries_reject_unready_transport_before_reading_resources(
    tmp_path, monkeypatch, entrypoint, report,
):
    import torch
    from field.training import fm, endpoint_finetuning

    root = tmp_path / 'prepared'
    root.mkdir()
    (root / 'COMPLETE.json').write_text(json.dumps(report))

    def forbidden(*args, **kwargs):
        pytest.fail('Unready transport must fail before reading inputs or allocating models')

    monkeypatch.setattr(pd, 'read_csv', forbidden)
    monkeypatch.setattr(torch, 'load', forbidden)
    monkeypatch.setattr(fm, 'initialize_flow', forbidden)
    monkeypatch.setattr(endpoint_finetuning, '_flow_from_payload', forbidden)
    monkeypatch.setattr(endpoint_finetuning, '_decoder_from_payload', forbidden)
    output = tmp_path / 'training'
    with pytest.raises(ValueError, match='not training-ready'):
        if entrypoint == 'fm':
            fm.train_fm(root, output)
        else:
            endpoint_finetuning.train_endpoint_finetuning(
                root, output, tmp_path / 'absent_fm.pt', tmp_path / 'absent_decoder.pt', None,
            )
    assert not output.exists()


@pytest.mark.parametrize('entrypoint', ['fm', 'endpoint_finetuning'])
@pytest.mark.parametrize('report', [None, {'status': 'complete', 'n_units': 1}])
def test_training_entries_preserve_legacy_marker_compatibility(
    tmp_path, monkeypatch, entrypoint, report,
):
    import torch
    from field.training import fm, endpoint_finetuning

    root = tmp_path / 'legacy_prepared'
    root.mkdir()
    if report is not None:
        (root / 'COMPLETE.json').write_text(json.dumps(report))

    class ReachedLegacyInput(Exception):
        pass

    def reached(*args, **kwargs):
        raise ReachedLegacyInput

    monkeypatch.setattr(pd, 'read_csv', reached)
    monkeypatch.setattr(torch, 'load', reached)
    with pytest.raises(ReachedLegacyInput):
        if entrypoint == 'fm':
            fm.train_fm(root, tmp_path / 'training')
        else:
            config = endpoint_finetuning.EndpointFinetuningConfig(
                device='cpu', gpu_resident_cache=False,
            )
            endpoint_finetuning.train_endpoint_finetuning(
                root, tmp_path / 'training', tmp_path / 'fm.pt', tmp_path / 'decoder.pt',
                None, config,
            )
