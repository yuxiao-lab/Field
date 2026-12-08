from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from field.models import ResidualWideDecoder, loading
from field.training import EndpointFinetuningConfig, train_fm, train_endpoint_finetuning
from field.training import endpoint_finetuning
from test_training_entrypoints import prepared, EndpointStore


def resources(tmp_path, validation=False, **parent_options):
    root, cfg, source, target, table = prepared(tmp_path)
    cfg = replace(cfg, dropout=.25, cluster_context_dropout=.2, **parent_options)
    if validation:
        val = pd.concat([table] * 3, ignore_index=True)
        val['pair_id'], val['split'] = 'v', 'val'
        val['unit_id'] = ['v::single', 'v::grid4', 'v::whole']
        val['unit_level'] = ['single', 'grid4', 'whole_slice']
        pd.concat([table, val], ignore_index=True).to_csv(root/'fm_input_manifest.csv', index=False)
        table = pd.concat([table, val.iloc[:1]], ignore_index=True)
    result = train_fm(root, tmp_path/'fm', cfg, stage_order=['E9.5', 'E10.5'])
    model = ResidualWideDecoder(512, 32, 8, 16, 1)
    decoder_payload = dict(input_dim=512, n_genes=32, width=8, expansion=16, n_blocks=1,
        model_state_dict=model.state_dict(), genes=np.array([f'g{i}' for i in range(32)]),
        mean=np.ones(32, np.float32), std=np.ones(32, np.float32), epoch=1)
    checkpoint = tmp_path/'decoder.pt'
    torch.save(decoder_payload, checkpoint)
    store = EndpointStore(table, source, target, decoder_payload)
    finetuning_config = EndpointFinetuningConfig(epochs=2, device='cpu', gpu_resident_cache=False, batch_units=1,
                          calibration_units=1, aux_cells=20, torch_threads=1)
    return root, result['last_checkpoint'], checkpoint, store, finetuning_config


def run(res, output, **kwargs):
    root, fm_checkpoint, decoder_checkpoint, store, cfg = res
    return train_endpoint_finetuning(root, output, fm_checkpoint, decoder_checkpoint, store, cfg,
                    stage_order=['E9.5', 'E10.5'], **kwargs)


@pytest.mark.parametrize('name,value', [
    ('epochs', 0), ('epochs', 1.5), ('aux_cells', 15), ('aux_cells', True),
    ('calibration_units', 0), ('warmup_epochs', -1), ('torch_threads', 0),
    ('seed', 2**32), ('learning_rate', np.nan), ('learning_rate', 'bad'),
    ('weight_decay', -1), ('grad_clip', 0), ('de_gradient_ratio', np.inf),
    ('nfs_gradient_ratio', -1), ('resume', 'False'), ('gpu_resident_cache', 1),
    ('gradient_combine', 'bad'), ('device', 'meta')])
def test_endpoint_finetuning_config_rejects_invalid_values(name, value):
    with pytest.raises(ValueError):
        EndpointFinetuningConfig(**{name: value})


def test_endpoint_finetuning_resume_matches_continuous_training_bitwise(tmp_path, monkeypatch):
    res = resources(tmp_path)
    reference = run(res, tmp_path/'reference')
    save = endpoint_finetuning.atomic_checkpoint
    def interrupt_after_resume(path, payload):
        save(path, payload)
        if path.name == 'resume_full.pt' and payload['epoch'] == 1:
            raise RuntimeError('simulated interruption')
    monkeypatch.setattr(endpoint_finetuning, 'atomic_checkpoint', interrupt_after_resume)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        run(res, tmp_path/'resumed')
    monkeypatch.setattr(endpoint_finetuning, 'atomic_checkpoint', save)
    resumed = run(res, tmp_path/'resumed')
    a = torch.load(reference['last_checkpoint'], map_location='cpu', weights_only=False)
    b = torch.load(resumed['last_checkpoint'], map_location='cpu', weights_only=False)
    assert a['endpoint_finetuning_epoch'] == b['endpoint_finetuning_epoch'] == 2
    for name, value in a['model_state_dict'].items():
        torch.testing.assert_close(value, b['model_state_dict'][name], rtol=0, atol=0)
    ca = torch.load(tmp_path/'reference/resume_full.pt', weights_only=False)
    cb = torch.load(tmp_path/'resumed/resume_full.pt', weights_only=False)
    assert ca['lambdas'] == cb['lambdas']
    torch.testing.assert_close(ca['rng']['torch'], cb['rng']['torch'], rtol=0, atol=0)
    for x, y in zip(ca['history'], cb['history']):
        for key in x:
            if key != 'seconds':
                assert x[key] == y[key]
    assert ca['optimizer_state_dict']['param_groups'] == cb['optimizer_state_dict']['param_groups']
    for index, values in ca['optimizer_state_dict']['state'].items():
        for name, value in values.items():
            torch.testing.assert_close(value, cb['optimizer_state_dict']['state'][index][name], rtol=0, atol=0)


@pytest.mark.parametrize('changed', ['pairs', 'source', 'expression', 'missing_resume'])
def test_endpoint_finetuning_rejects_resource_changes_before_model_allocation(tmp_path, monkeypatch, changed):
    res = resources(tmp_path)
    output = tmp_path/'run'
    run(res, output)
    original = (output/'config.json').read_bytes()
    if changed == 'missing_resume':
        (output/'resume_full.pt').unlink()
    elif changed == 'expression':
        res[3].values['source'][0, 0] += .2
    else:
        path = res[0]/f'{changed}.npz'
        with np.load(path) as archive:
            data = {key: archive[key] for key in archive.files}
        key = 'source_obs_index' if changed == 'pairs' else 'embedding'
        data[key].flat[0] += 1
        np.savez(path, **data)
    def reject_allocation(*args, **kwargs):
        raise AssertionError('Compatibility must be checked before model allocation')
    monkeypatch.setattr(loading, 'SharedStageFlowModel', reject_allocation)
    with pytest.raises((ValueError, FileNotFoundError), match='different configuration|no resume_full'):
        run(res, output)
    assert (output/'config.json').read_bytes() == original


def test_endpoint_finetuning_monitors_all_nonwhole_units_and_keeps_fixed_epoch(tmp_path):
    res = resources(tmp_path, validation=True)
    result = run(res, tmp_path/'endpoint_finetuning')
    protocol = json.loads((tmp_path/'endpoint_finetuning/config.json').read_text())
    assert protocol['resources']['validation_unit_ids'] == ['v::single', 'v::grid4']
    assert result['fixed_epoch_selection'] and result['epochs'] == 2
    assert result['last_checkpoint'].endswith('epoch_0002.pt')
    audit = json.loads((tmp_path/'endpoint_finetuning/gradient_audit.json').read_text())
    assert audit['calibration_split'] == 'train'
    history = pd.read_csv(tmp_path/'endpoint_finetuning/history.csv')
    assert history.loc[history.split == 'val', 'steps'].tolist() == [2, 2]


def test_endpoint_finetuning_does_not_relabel_val_as_train(tmp_path, monkeypatch):
    res = resources(tmp_path)
    frame = pd.read_csv(res[0]/'fm_input_manifest.csv')
    frame['split'] = 'val'
    frame.to_csv(res[0]/'fm_input_manifest.csv', index=False)
    res[3].table['split'] = 'val'
    monkeypatch.setattr(loading, 'SharedStageFlowModel', lambda **kw: pytest.fail('No model should be allocated'))
    with pytest.raises(ValueError, match='Insufficient train units'):
        run(res, tmp_path/'endpoint_finetuning')
    assert not (tmp_path/'endpoint_finetuning').exists()


def test_endpoint_finetuning_rejects_stage_changes_from_parent(tmp_path):
    root, fm_checkpoint, decoder_checkpoint, store, cfg = resources(tmp_path)
    with pytest.raises(ValueError, match='stage_order differs'):
        train_endpoint_finetuning(root, tmp_path/'endpoint_finetuning', fm_checkpoint, decoder_checkpoint, store, cfg,
                 stage_order=['E9.5', 'E10.5', 'E11.5'])


def test_endpoint_finetuning_uses_normalization_hash_recorded_in_parent_checkpoint(tmp_path):
    res = resources(tmp_path)
    path = res[0]/'normalization.npz'
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    data['q_mean'][0] = .1
    np.savez(path, **data)
    with pytest.raises(ValueError, match='normalization differs'):
        run(res, tmp_path/'endpoint_finetuning')


@pytest.mark.parametrize('corruption', ['epoch', 'frozen', 'missing_final'])
def test_endpoint_finetuning_completed_resume_checks_state_and_final_checkpoint(tmp_path, corruption):
    res = resources(tmp_path)
    out = tmp_path/'endpoint_finetuning'
    result = run(res, out)
    before = (out/'config.json').read_bytes()
    if corruption == 'missing_final':
        from pathlib import Path
        Path(result['last_checkpoint']).unlink()
    else:
        state = torch.load(out/'resume_full.pt', map_location='cpu', weights_only=False)
        if corruption == 'epoch':
            state['epoch'] = 9
        else:
            state['model_state_dict']['stage_embedding.weight'][0, 0] += 1.
        torch.save(state, out/'resume_full.pt')
    with pytest.raises((ValueError, FileNotFoundError), match='resume epoch|frozen FM|fixed final checkpoint'):
        run(res, out)
    assert (out/'config.json').read_bytes() == before


def test_endpoint_finetuning_inherits_parent_time_and_context_configuration(tmp_path, monkeypatch):
    res = resources(tmp_path, knn_context_k=4, time_fourier_bands=2,
                    stage_time_gamma=.8, spatial_coordinate_mode='global_zscore')
    original = endpoint_finetuning.CachedFlowDataset
    seen = []
    def record(*args, **kwargs):
        seen.append(kwargs.copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(endpoint_finetuning, 'CachedFlowDataset', record)
    run(res, tmp_path/'endpoint_finetuning')
    assert seen[0]['knn_context_k'] == 4
    assert seen[0]['time_fourier_bands'] == 2
    assert seen[0]['stage_time_gamma'] == .8
    assert seen[0]['spatial_coordinate_mode'] == 'global_zscore'
