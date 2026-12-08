from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from field.training import FMTrainingConfig, train_fm
from field.training import fm
from field.training.checkpoints import atomic_checkpoint
from test_training_entrypoints import prepared


@pytest.mark.parametrize('setting,value', [
    ('epochs', 0), ('epochs', 1.5), ('batch_size', True), ('seed', -1),
    ('seed', 2**32), ('hidden_dim', 0), ('time_fourier_bands', -1),
    ('knn_context_k', 1), ('learning_rate', float('nan')),
    ('weight_decay', -1), ('lambda_gene', float('inf')), ('dropout', 1.),
    ('spatial_dropout', -.1), ('growth_hidden_dims', (1, 0)),
    ('gpu_resident_cache', 'False'), ('resume', 1), ('amp_dtype', 'wrong'),
    ('spatial_loss', 'typo'), ('gene_loss', 'typo'), ('initialization', 'wrong'),
    ('validation_unit_level', ''),
])
def test_invalid_config_rejected(setting, value):
    with pytest.raises(ValueError):
        FMTrainingConfig(**{setting: value})


@pytest.mark.parametrize('resource', ['pairs', 'source', 'frame'])
def test_resume_binds_referenced_content_before_model_init(tmp_path, monkeypatch, resource):
    root, cfg, _, _, _ = prepared(tmp_path)
    frames = None
    if resource == 'frame':
        frames = tmp_path/'frames'
        frames.mkdir()
        for sample in ['source', 'target']:
            (frames/f'{sample}.json').write_text(json.dumps({'center': [0., 0.], 'rms': 1.}))
    output = tmp_path/'run'
    train_fm(root, output, cfg, stage_order=['E9.5', 'E10.5'], frames_dir=frames)
    original_config = (output/'config.json').read_bytes()
    original_checkpoint = (output/'checkpoints/last.pt').read_bytes()
    if resource == 'frame':
        (frames/'source.json').write_text(json.dumps({'center': [1., 0.], 'rms': 1.}))
    else:
        path = root/f'{resource}.npz'
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        key = 'source_obs_index' if resource == 'pairs' else 'embedding'
        arrays[key] = arrays[key].copy()
        arrays[key].flat[0] += 1
        np.savez(path, **arrays)
    def no_model(*args, **kwargs):
        raise AssertionError('Output compatibility must be checked before model allocation')
    monkeypatch.setattr(fm, 'initialize_flow', no_model)
    with pytest.raises(ValueError, match='different configuration or resources'):
        train_fm(root, output, cfg, stage_order=['E9.5', 'E10.5'], frames_dir=frames)
    assert (output/'config.json').read_bytes() == original_config
    assert (output/'checkpoints/last.pt').read_bytes() == original_checkpoint


def test_loader_values_are_bound_independently_of_files(tmp_path):
    root, _, source, target, table = prepared(tmp_path)
    arrays = {str(root/'source.npz'): source, str(root/'target.npz'): target}
    def loader(path, keys):
        return {key: arrays[path][key] for key in keys}
    before = fm._input_identity(table, None, loader)
    arrays[str(root/'source.npz')]['embedding'][0, 0] += .1
    after = fm._input_identity(table, None, loader)
    assert before['files'] == after['files']
    assert before['loaded_section_arrays'] != after['loaded_section_arrays']


def test_frame_identity_uses_manifest_basename_for_symlink(tmp_path):
    root, _, _, _, table = prepared(tmp_path)
    alias = root/'alias.npz'
    alias.symlink_to(root/'source.npz')
    table['source_cache_file'] = str(alias)
    frames = tmp_path/'frames'
    frames.mkdir()
    for sample in ['alias', 'target']:
        (frames/f'{sample}.json').write_text(json.dumps({'center': [0., 0.], 'rms': 1.}))
    identity = fm._input_identity(table, frames)
    assert str(frames/'alias.json') in identity['files']


@pytest.mark.parametrize('existing', [False, True])
def test_checkpoint_failed_serialization_preserves_old_and_cleans_temp(tmp_path, monkeypatch, existing):
    path = tmp_path/'last.pt'
    if existing:
        path.write_bytes(b'old-checkpoint')
    def failed_save(value, destination):
        destination.write_bytes(b'partial')
        raise OSError('write failed')
    monkeypatch.setattr(torch, 'save', failed_save)
    with pytest.raises(OSError, match='write failed'):
        atomic_checkpoint(path, {'epoch': 1})
    assert list(tmp_path.glob('*.tmp')) == []
    assert list(tmp_path.glob('.*.tmp')) == []
    if existing:
        assert path.read_bytes() == b'old-checkpoint'
    else:
        assert not path.exists()


def test_resume_respects_already_reached_early_stop(tmp_path, monkeypatch):
    root, cfg, _, _, table = prepared(tmp_path)
    val = table.copy()
    val['pair_id'], val['unit_id'], val['split'] = 'v', 'v::cluster1', 'val'
    pd.concat([table, val], ignore_index=True).to_csv(root/'fm_input_manifest.csv', index=False)
    cfg = replace(cfg, epochs=4, disable_early_stopping=False,
                  early_stop_min_epochs=1, early_stop_patience=1)
    calls = []
    def stable_epoch(*args, **kwargs):
        calls.append(1)
        return {'pair_score': 1., 'pair_gene_objective': 1., 'pair_gene_delta_r2': 0.}
    monkeypatch.setattr(fm, 'run_split', stable_epoch)
    first = train_fm(root, tmp_path/'run', cfg, stage_order=['E9.5', 'E10.5'])
    assert first['epochs_completed'] == 2
    assert len(calls) == 4
    checkpoint = (tmp_path/'run/checkpoints/last.pt').read_bytes()
    second = train_fm(root, tmp_path/'run', cfg, stage_order=['E9.5', 'E10.5'])
    assert second['epochs_completed'] == 2
    assert second['stop_reason'] == first['stop_reason']
    assert len(calls) == 4
    assert (tmp_path/'run/checkpoints/last.pt').read_bytes() == checkpoint
