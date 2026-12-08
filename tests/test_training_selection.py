"""Checkpoint selection contracts; integration tests exercise actual training writers."""
from pathlib import Path
import json

import pandas as pd
import pytest
import torch

from field.training import select as selection
from field.training.select import six_arm_specs, select_training_checkpoints


def save_json(path, value):
    path.write_text(json.dumps(value))


def modify_json(path, function):
    value = json.loads(path.read_text())
    function(value)
    save_json(path, value)


def modify_checkpoint(path, **changes):
    value = torch.load(path, weights_only=False, map_location='cpu')
    value.update(changes)
    torch.save(value, path)


def make_runs(tmp_path, strategy='internal_val', mode='scratch', legacy=False):
    fm, decoder = tmp_path/'fm', tmp_path/'decoder'
    (fm/'checkpoints').mkdir(parents=True)
    decoder.mkdir()
    val = strategy == 'internal_val'
    fe, de = (2, 2) if val else ((49, 85) if strategy == 'mouse_epochs' else (50, 100))
    fs, ds = 'a'*64, 'b'*64
    fp = fm/'checkpoints'/('best_gene.pt' if val else f'epoch_{fe:04d}.pt')
    dp = decoder/('best_decoder_checkpoint.pt' if val else f'decoder_epoch_{de:03d}.pt')
    torch.save(dict(epoch=fe, model_state_dict={'w': torch.ones(2)}, model_type='SharedStageFlowModel',
                    model_config={'gene_latent_dim': 512}, args={'initialization': mode}, signature=fs,
                    best_gene_epoch=fe if val else None, best_gene_score=1. if val else float('inf')), fp)
    decoder_payload = dict(epoch=de, model_state_dict={'w': torch.ones(2)}, input_dim=512,
                           initialization=mode, body_frozen=mode == 'mouse_pretrained',
                           validation_used_for_checkpoint_selection=val)
    if not legacy:
        decoder_payload.update(signature=ds, training_stage='decoder', selection_metric=1. if val else None)
    torch.save(decoder_payload, dp)
    save_json(fm/'config.json', dict(config={'epochs': 3 if val else 50, 'initialization': mode,
                  'gene_checkpoint_min_delta': 0.}, signature=fs, validation_unit_ids=['v1'] if val else [],
                  validation_selection='pair-balanced gene objective' if val else 'prespecified epoch'))
    save_json(decoder/'protocol.json', dict(config={'epochs': 3 if val else 100, 'initialization': mode},
                  signature=ds, population_identity={'train': 'c'*64, 'val': 'd'*64 if val else None},
                  validation_selection='minimum_internal_val_cell_huber' if val else 'prespecified_epoch'))
    pd.DataFrame([dict(unit_id='u1', pair_id='p1', split='train')] + (
        [dict(unit_id='v1', pair_id='p2', split='val')] if val else [])).to_csv(fm/'fm_input_manifest_snapshot.csv', index=False)
    fh = pd.DataFrame({'epoch': range(1, 4 if val else 51), 'train_loss': 1.})
    dh = pd.DataFrame({'epoch': range(1, 4 if val else 101), 'train_cell': 1.})
    if val:
        fh['val_pair_gene_objective'] = [2., 1., 1.5]
        dh['val_cell'] = [2., 1., 1.5]
    fh.to_csv(fm/'metrics.csv', index=False)
    dh.to_csv(decoder/'decoder_train_log.csv', index=False)
    save_json(fm/'COMPLETE.json', dict(signature=fs, status='completed', epochs_completed=len(fh),
                                      best_gene_epoch=fe if val else None, validation_used=val))
    save_json(decoder/'COMPLETE.json', dict(signature=ds, epochs=len(dh), best_epoch=de if val else None,
                                           validation_used_for_checkpoint_selection=val))
    return fm, decoder, fp, dp


def choose(runs, strategy='internal_val'):
    return select_training_checkpoints(*runs[:2], strategy)


@pytest.mark.parametrize('strategy', selection.STRATEGIES)
@pytest.mark.parametrize('mode', ('scratch', 'mouse_pretrained'))
def test_six_arm_policies_and_sidecar_evidence(tmp_path, strategy, mode):
    specs = six_arm_specs()
    assert len(specs) == 6 and len({s['name'] for s in specs}) == 6
    assert {(s['fm_epochs'], s['decoder_epochs']) for s in specs} == {(49, 85), (50, 100)}
    runs = make_runs(tmp_path, strategy, mode)
    result = choose(runs, strategy)
    assert result['initialization'] == mode
    assert result['endpoint_finetuning_epochs'] == 50
    assert result['test_used_for_selection'] is False
    assert result['decoder_provenance'] == 'checkpoint_signature'
    assert result['selection_evidence_sha256']
    specs[0]['fm_epochs'] = 1
    assert six_arm_specs()[0]['fm_epochs'] == 49


@pytest.mark.parametrize('strategy', selection.STRATEGIES)
def test_legacy_decoder_still_accepted_with_explicit_limited_provenance(tmp_path, strategy):
    result = choose(make_runs(tmp_path, strategy, legacy=True), strategy)
    assert result['decoder_provenance'] == 'legacy_sidecars'


def test_fixed_published_checkpoint_does_not_wait_for_longer_run(tmp_path):
    runs = make_runs(tmp_path, 'mouse_epochs')
    for folder in runs[:2]:
        (folder/'COMPLETE.json').unlink()
    assert choose(runs, 'mouse_epochs')['fm_epoch'] == 49


@pytest.mark.parametrize('folder', (0, 1))
def test_val_requires_completion(tmp_path, folder):
    runs = make_runs(tmp_path)
    (runs[folder]/'COMPLETE.json').unlink()
    with pytest.raises(FileNotFoundError):
        choose(runs)


@pytest.mark.parametrize('value', (-1, 0, 1.5, True, '2', None))
@pytest.mark.parametrize('index', (2, 3))
def test_invalid_epochs_fail_without_cast(tmp_path, value, index):
    runs = make_runs(tmp_path)
    modify_checkpoint(runs[index], epoch=value)
    with pytest.raises(ValueError, match='positive integer'):
        choose(runs)


@pytest.mark.parametrize('index,epoch', ((2, 51), (3, 101)))
def test_val_cannot_exceed_declared_arm_budget(tmp_path, index, epoch):
    runs = make_runs(tmp_path)
    modify_checkpoint(runs[index], epoch=epoch)
    with pytest.raises(ValueError, match='budget'):
        choose(runs)


def test_fixed_filename_does_not_override_actual_epoch(tmp_path):
    runs = make_runs(tmp_path, 'mouse_epochs')
    modify_checkpoint(runs[2], epoch=3)
    with pytest.raises(ValueError, match='prespecified policy'):
        choose(runs, 'mouse_epochs')


@pytest.mark.parametrize('key,value', [('initialization', 'mouse_pretrained'), ('body_frozen', True),
        ('input_dim', 256), ('signature', 'e'*64), ('model_state_dict', {}),
        ('training_stage', 'endpoint_finetuning'), ('diagnostic_only', True)])
def test_decoder_cannot_come_from_other_arm_stage_or_run(tmp_path, key, value):
    runs = make_runs(tmp_path)
    modify_checkpoint(runs[3], **{key: value})
    with pytest.raises(ValueError):
        choose(runs)


@pytest.mark.parametrize('key,value', [('signature', 'e'*64), ('model_type', 'other'),
        ('best_gene_epoch', 1), ('best_gene_score', 1.5), ('best_gene_score', float('nan')),
        ('training_stage', 'endpoint_finetuning'), ('endpoint_finetuning_epoch', 50),
        ('engineering_only', True), ('not_for_deployment', True), ('args', {})])
def test_fm_cannot_come_from_other_stage_run_or_stale_best(tmp_path, key, value):
    runs = make_runs(tmp_path)
    modify_checkpoint(runs[2], **{key: value})
    with pytest.raises(ValueError):
        choose(runs)


@pytest.mark.parametrize('strategy', selection.STRATEGIES)
@pytest.mark.parametrize('key', ('validation_used_for_checkpoint_selection', 'body_frozen'))
def test_missing_boolean_provenance_is_not_false(tmp_path, strategy, key):
    runs = make_runs(tmp_path, strategy)
    payload = torch.load(runs[3], weights_only=False)
    payload.pop(key)
    torch.save(payload, runs[3])
    with pytest.raises(ValueError):
        choose(runs, strategy)


def test_missing_fm_provenance_is_not_no_validation(tmp_path):
    runs = make_runs(tmp_path, 'fixed_50_100')
    payload = torch.load(runs[2], weights_only=False)
    payload.pop('best_gene_epoch')
    torch.save(payload, runs[2])
    with pytest.raises(ValueError, match='provenance'):
        choose(runs, 'fixed_50_100')


@pytest.mark.parametrize('value', (1, 'True', None))
def test_validation_flag_must_be_boolean(tmp_path, value):
    runs = make_runs(tmp_path)
    modify_checkpoint(runs[3], validation_used_for_checkpoint_selection=value)
    with pytest.raises(ValueError, match='boolean'):
        choose(runs)


@pytest.mark.parametrize('index', (2, 3))
def test_renamed_last_or_stale_best_rejected(tmp_path, index):
    runs = make_runs(tmp_path)
    changes = {'epoch': 3}
    if index == 2:
        changes.update(best_gene_epoch=3, best_gene_score=1.5)
    modify_checkpoint(runs[index], **changes)
    with pytest.raises(ValueError, match='recorded best'):
        choose(runs)


@pytest.mark.parametrize('index,field', ((0, 'best_gene_epoch'), (1, 'best_epoch')))
def test_completion_must_match_selected_best(tmp_path, index, field):
    runs = make_runs(tmp_path)
    modify_json(runs[index]/'COMPLETE.json', lambda d: d.update({field: 3}))
    with pytest.raises(ValueError, match='recorded best'):
        choose(runs)


def test_improvement_delta_and_first_tie_are_preserved(tmp_path):
    runs = make_runs(tmp_path)
    modify_json(runs[0]/'config.json', lambda d: d['config'].update(gene_checkpoint_min_delta=.2))
    frame = pd.read_csv(runs[0]/'metrics.csv')
    frame['val_pair_gene_objective'] = [2., 1., .9]
    frame.to_csv(runs[0]/'metrics.csv', index=False)
    frame = pd.read_csv(runs[1]/'decoder_train_log.csv')
    frame['val_cell'] = [2., 1., 1.]
    frame.to_csv(runs[1]/'decoder_train_log.csv', index=False)
    assert choose(runs)['fm_epoch'] == 2
    assert choose(runs)['decoder_epoch'] == 2


@pytest.mark.parametrize('issue', ('test', 'overlap', 'duplicate', 'no_train', 'empty'))
def test_fm_snapshot_split_contract(tmp_path, issue):
    runs = make_runs(tmp_path)
    path = runs[0]/'fm_input_manifest_snapshot.csv'
    frame = pd.read_csv(path)
    if issue == 'test': frame.loc[0, 'split'] = 'test'
    if issue == 'overlap': frame.loc[1, 'pair_id'] = frame.loc[0, 'pair_id']
    if issue == 'duplicate': frame.loc[1, 'unit_id'] = frame.loc[0, 'unit_id']
    if issue == 'no_train': frame['split'] = 'val'
    if issue == 'empty': frame.loc[0, 'pair_id'] = ''
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        choose(runs)


def test_val_unit_ids_cannot_refer_to_train_units(tmp_path):
    runs = make_runs(tmp_path)
    modify_json(runs[0]/'config.json', lambda d: d.update(validation_unit_ids=['u1']))
    with pytest.raises(ValueError, match='val population'):
        choose(runs)


@pytest.mark.parametrize('strategy', selection.STRATEGIES)
def test_decoder_population_provenance_matches_policy(tmp_path, strategy):
    runs = make_runs(tmp_path, strategy)
    modify_json(runs[1]/'protocol.json', lambda d: d['population_identity'].update(val='c'*64))
    with pytest.raises(ValueError, match='population|validation'):
        choose(runs, strategy)


@pytest.mark.parametrize('kind', ('unordered', 'missing', 'nan', 'infinite', 'overbudget'))
def test_invalid_validation_history(tmp_path, kind):
    runs = make_runs(tmp_path)
    path = runs[1]/'decoder_train_log.csv'
    frame = pd.read_csv(path)
    if kind == 'unordered': frame['epoch'] = [1, 3, 2]
    if kind == 'missing': frame = frame.drop(columns='val_cell')
    if kind == 'nan': frame.loc[0, 'val_cell'] = float('nan')
    if kind == 'infinite': frame.loc[0, 'val_cell'] = float('inf')
    if kind == 'overbudget': frame.loc[3] = [4, 1., .5]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        choose(runs)


def test_fixed_cannot_use_val_scheduler_even_if_flag_removed(tmp_path):
    runs = make_runs(tmp_path, 'fixed_50_100')
    frame = pd.read_csv(runs[1]/'decoder_train_log.csv')
    frame['val_cell'] = 1.
    frame.to_csv(runs[1]/'decoder_train_log.csv', index=False)
    with pytest.raises(ValueError, match='Fixed arm'):
        choose(runs, 'fixed_50_100')


def test_test_scores_do_not_rank_checkpoints(tmp_path):
    runs = make_runs(tmp_path)
    initial = choose(runs)
    for folder, name in zip(runs[:2], ('metrics.csv', 'decoder_train_log.csv')):
        frame = pd.read_csv(folder/name)
        frame['test_score'] = [100., 0., 100.]
        frame.to_csv(folder/name, index=False)
    revised = choose(runs)
    assert revised['fm_sha256'] == initial['fm_sha256']
    assert revised['decoder_sha256'] == initial['decoder_sha256']


def test_inflight_checkpoint_replacement_fails(tmp_path, monkeypatch):
    runs = make_runs(tmp_path)
    original = selection.sha256
    def replace_during_hash(path):
        digest = original(path)
        if path == runs[2]:
            path.touch()
        return digest
    monkeypatch.setattr(selection, 'sha256', replace_during_hash)
    with pytest.raises(RuntimeError, match='changed during selection'):
        choose(runs)


def test_unknown_policy_does_not_read_files(tmp_path):
    with pytest.raises(ValueError, match='Unknown'):
        select_training_checkpoints(tmp_path/'absent', tmp_path/'absent', 'test_best')


def test_roundtrip_scores_do_not_create_a_false_tie(tmp_path):
    import numpy as np
    runs = make_runs(tmp_path)
    best = float(np.nextafter(1.1, -np.inf))
    frame = pd.read_csv(runs[0]/'metrics.csv')
    frame['val_pair_gene_objective'] = [1.1, best, 1.2]
    frame.to_csv(runs[0]/'metrics.csv', index=False)
    modify_checkpoint(runs[2], best_gene_score=best)
    frame = pd.read_csv(runs[1]/'decoder_train_log.csv')
    frame['val_cell'] = [1.1, best, 1.2]
    frame.to_csv(runs[1]/'decoder_train_log.csv', index=False)
    modify_checkpoint(runs[3], selection_metric=best)
    assert choose(runs)['fm_epoch'] == 2
    assert choose(runs)['decoder_epoch'] == 2


@pytest.mark.parametrize('ids', ([1, 2], ['01', '02']))
def test_numeric_unit_ids_remain_valid(tmp_path, ids):
    runs = make_runs(tmp_path)
    frame = pd.read_csv(runs[0]/'fm_input_manifest_snapshot.csv')
    frame['unit_id'] = ids
    frame.to_csv(runs[0]/'fm_input_manifest_snapshot.csv', index=False)
    modify_json(runs[0]/'config.json', lambda d: d.update(validation_unit_ids=[str(ids[1])]))
    assert choose(runs)['fm_epoch'] == 2


@pytest.mark.parametrize('early_stop', (False, True))
def test_shorter_val_fm_requires_real_early_stop_record(tmp_path, early_stop):
    runs = make_runs(tmp_path)
    modify_json(runs[0]/'config.json', lambda d: d['config'].update(
        epochs=50, disable_early_stopping=not early_stop))
    modify_json(runs[0]/'COMPLETE.json', lambda d: d.update(stop_reason=(
        'pair-balanced internal-validation patience' if early_stop else 'maximum_epochs')))
    if early_stop:
        assert choose(runs)['fm_epoch'] == 2
    else:
        with pytest.raises(ValueError, match='shorter'):
            choose(runs)
