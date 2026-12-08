"""Prediction input identity, trained settings and publication failure regressions."""
from dataclasses import replace
import hashlib
import importlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch

from field.common.io import sha256
from field.encoder._integrity import source_content_digest
from field.inference.predict import PredictionConfig, _decoder_panel, _time_features, _validate_cache_provenance, predict
from field.common.features import make_time_features
from test_inference_integration import tiny_prediction


@pytest.mark.parametrize('change', [
    {'steps': 1.5}, {'steps': True}, {'rollout_batch_size': 0}, {'decoder_batch_size': False},
    {'seed': -1}, {'source_stage_id': .5}, {'target_stage_id': True}, {'context_k': 1.2},
    {'conditioning_t1': np.nan}, {'conditioning_t2': np.inf}, {'scale_ratio': True},
    {'conditioning_t2': .1}, {'scale_ratio': 0}, {'pair_id': ' '}, {'scale_provenance': ''},
    {'reverse': 1}, {'apply_ca': 'yes'}, {'device': 'meta'},
])
def test_invalid_configuration_is_rejected_before_loading(tiny_prediction, change):
    config, _ = tiny_prediction
    with pytest.raises((ValueError, RuntimeError)):
        replace(config, **change)


def test_time_features_follow_saved_architecture(tiny_prediction):
    config, _ = tiny_prediction
    payload = {'model_config': {'time_feature_dim': 11, 'num_stages': 3},
               'args': {'time_fourier_bands': 2, 'knn_context_k': 32}}
    np.testing.assert_array_equal(_time_features(payload, config), make_time_features(.1, .7, 2))
    np.testing.assert_array_equal(_time_features(payload, replace(config, reverse=True)), make_time_features(.1, .7, 2))
    for name, value in [('time_fourier_bands', 4), ('knn_context_k', 16),
                        ('source_context_mode', 'target'), ('spatial_coordinate_mode', 'global_zscore')]:
        bad = {**payload, 'args': {**payload['args'], name: value}}
        with pytest.raises(ValueError):
            _time_features(bad, config)
    with pytest.raises(ValueError, match='stage ID'):
        _time_features(payload, replace(config, target_stage_id=3))


@pytest.mark.parametrize('name', ['mean', 'std'])
def test_decoder_statistics_cannot_silently_override_checkpoint(tiny_prediction, tmp_path, name):
    config, _ = tiny_prediction
    payload = torch.load(config.decoder_checkpoint, weights_only=False)
    path = tmp_path / (name + '.npy')
    np.save(path, payload[name])
    _decoder_panel(payload, replace(config, **{'decoder_' + name: str(path)}))
    np.save(path, payload[name] + .01)
    with pytest.raises(ValueError, match='differs'):
        _decoder_panel(payload, replace(config, **{'decoder_' + name: str(path)}))


def test_versioned_source_counts_and_embedding_are_bound(tiny_prediction, tmp_path):
    config, _ = tiny_prediction
    source = ad.read_h5ad(config.source_h5ad)
    path = tmp_path / 'versioned.npz'
    names = source.obs_names.to_numpy(dtype=str)
    np.savez(path, embedding_schema_version=np.array(1), cell_id=names,
             embedding=np.zeros((source.n_obs, 512), dtype=np.float32), spatial=source.obsm['spatial'])
    metadata = dict(embedding_schema_version=1, n_cells=source.n_obs, embedding_dim=512,
                    frozen_model=True, target_T2_used=False, spatial_key='spatial', count_layer=None,
                    cell_ids_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest(),
                    cache_sha256=sha256(path), source_content_sha256=source_content_digest(source, None, 'spatial'))
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata))
    candidate = replace(config, source_cache=str(path))
    observed = ad.read_h5ad(config.source_h5ad, backed='r')
    try:
        assert _validate_cache_provenance(observed, candidate) == 'versioned_source_content_and_cache_hash'
    finally:
        observed.file.close()
    source.X[0, 0] += 1
    changed = tmp_path / 'changed.h5ad'
    source.write_h5ad(changed)
    observed = ad.read_h5ad(changed, backed='r')
    try:
        with pytest.raises(ValueError, match='Source counts'):
            _validate_cache_provenance(observed, candidate)
    finally:
        observed.file.close()
    path.with_suffix('.metadata.json').unlink()
    observed = ad.read_h5ad(config.source_h5ad, backed='r')
    try:
        with pytest.raises(ValueError, match='sidecar'):
            _validate_cache_provenance(observed, candidate)
    finally:
        observed.file.close()


@pytest.mark.parametrize('field,value', [('target_T2_used', True), ('frozen_model', False), ('spatial_key', 'target')])
def test_declared_legacy_cache_policy_is_enforced(tiny_prediction, field, value):
    config, _ = tiny_prediction
    Path(config.source_cache).with_suffix('.metadata.json').write_text(json.dumps({field: value}))
    with pytest.raises(ValueError):
        predict(config)


def test_audit_failure_rolls_back_only_our_output(tiny_prediction, monkeypatch):
    config, _ = tiny_prediction
    module = importlib.import_module('field.inference.predict')
    target = Path(config.output_path)
    def fail(*args, **kwargs):
        raise OSError('simulated marker write failure')
    monkeypatch.setattr(module, 'dump_json', fail)
    with pytest.raises(OSError, match='simulated'):
        predict(config)
    assert not target.exists()
    assert not list(target.parent.glob(target.name + '*.partial'))


def test_competing_output_is_not_removed(tiny_prediction, monkeypatch):
    config, _ = tiny_prediction
    module = importlib.import_module('field.inference.predict')
    target = Path(config.output_path)
    real_link = module.os.link
    def compete(source, destination, **kwargs):
        if Path(destination) == target:
            target.write_bytes(b'other writer')
        return real_link(source, destination, **kwargs)
    monkeypatch.setattr(module.os, 'link', compete)
    with pytest.raises(FileExistsError):
        predict(config)
    assert target.read_bytes() == b'other writer'
    assert not list(target.parent.glob(target.name + '*.partial'))


def test_competing_complete_marker_is_preserved(tiny_prediction, monkeypatch):
    config, _ = tiny_prediction
    module = importlib.import_module('field.inference.predict')
    target = Path(config.output_path)
    complete = target.with_suffix('.complete.json')
    original = module.dump_json
    def compete(*args, **kwargs):
        complete.write_text('other marker')
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'dump_json', compete)
    with pytest.raises(FileExistsError):
        predict(config)
    assert not target.exists() and complete.read_text() == 'other marker'


def test_equivalent_float64_statistics_remain_compatible(tiny_prediction, tmp_path):
    config, _ = tiny_prediction
    payload = torch.load(config.decoder_checkpoint, weights_only=False)
    payload['mean'] = np.full(7, .1, dtype=np.float32)
    path = tmp_path / 'mean64.npy'
    np.save(path, np.full(7, .1, dtype=np.float64))
    _, mean, _ = _decoder_panel(payload, replace(config, decoder_mean=str(path)))
    np.testing.assert_array_equal(mean, payload['mean'])


def test_numpy_scalars_and_paths_have_serializable_provenance(tiny_prediction):
    config, _ = tiny_prediction
    result = predict(replace(config, seed=np.int64(42), steps=np.int32(3),
                             scale_ratio=np.float64(1.2), output_path=Path(config.output_path)))
    metadata = json.loads(result.with_suffix('.complete.json').read_text())
    assert metadata['configuration']['steps'] == 3
    assert metadata['configuration']['seed'] == 42
