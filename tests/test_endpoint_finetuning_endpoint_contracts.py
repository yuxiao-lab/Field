"""Endpoint cache integrity and frozen-geometry input contracts."""
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from field.common.io import sha256
from field.models import ResidualWideDecoder
from field.training import endpoint
from field.training.endpoint_finetuning_math import LOSS_NAMES


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(.03))
        self.nan_geometry = False
        self.calls = 0
    def velocity(self, z, t, tf, ctx, s1, s2):
        return self.gain*z[:, 2:] + .01*ctx + t*.001
    def forward(self, z, t, tf, **kwargs):
        self.calls += 1
        ds = .02*z[:, :2]
        if self.nan_geometry: ds = ds*float('nan')
        return dict(ds_dt=ds, dq_dt=self.velocity(z, t, tf, kwargs['source_cluster_mean'], None, None),
                    dlogw_dt=.01 + .002*t)


def velocity(model, *args): return model.velocity(*args)


@pytest.fixture(autouse=True)
def reset_verification_memo():
    endpoint._VERIFIED_CACHES.clear()
    yield
    endpoint._VERIFIED_CACHES.clear()


@pytest.fixture
def resources(tmp_path):
    rng = np.random.default_rng(15)
    states, context = rng.normal(size=(24, 514)).astype(np.float32), rng.normal(size=(24, 512)).astype(np.float32)
    class Dataset:
        def _state(self, key): return states
        def source_slice_cluster_context(self, key): return context, None
    class Store:
        genes = np.array([f'g{i}' for i in range(32)])
        mean, std = np.ones(32, np.float32), np.ones(32, np.float32)
        source_ids, target_ids = np.arange(2, 22), np.arange(1, 37, 2)
        target_xy = rng.normal(size=(18, 2)).astype(np.float32)
        target_values = rng.random((18, 32)).astype(np.float32)
        def indices(self, key): return self.source_ids if key == 'source' else self.target_ids
        def coordinates(self, key): return self.target_xy
        def rows(self, key, ids): return self.target_values[ids]
        def slice_stats(self, source, target):
            return np.full(32, .5, np.float32), self.target_values.mean(0), np.ones(32, bool), 18
    field = Field().requires_grad_(False)
    row = SimpleNamespace(pair_id='s__t', split='train', T1_h5ad='source', T2_h5ad='target', source_cache_file='source-cache')
    features = lambda row: (np.array([.1, .2, .3], np.float32), .6, 0, 1)
    return dict(row=row, cache_root=tmp_path/'cache', store=Store(), frozen=field,
                dataset=Dataset(), features=features, identity={'baseline': 'reference'})


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()}


@pytest.mark.parametrize('name', endpoint._CACHE_FILES)
def test_cache_checksum_detects_tampering_without_overwriting(resources, name):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    path = folder/name
    value = bytearray(path.read_bytes())
    value[-1] ^= 1
    path.write_bytes(value)
    before = snapshot(folder)
    with pytest.raises(ValueError, match='checksum'): endpoint.cache_endpoint(**resources)
    assert snapshot(folder) == before


@pytest.mark.parametrize('change', ['missing', 'old_metadata', 'xy_shape', 'nan_logw', 'mask_dtype', 'target_count'])
def test_cache_shapes_and_contents_are_validated_even_with_updated_hash(resources, change):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    meta = json.loads((folder/'COMPLETE.json').read_text())
    if change == 'missing': (folder/'context.npy').unlink()
    elif change == 'old_metadata': meta.pop('files')
    elif change == 'xy_shape':
        np.save(folder/'xy.npy', np.load(folder/'xy.npy')[:-1])
        meta['files']['xy.npy'] = sha256(folder/'xy.npy')
    elif change == 'nan_logw':
        x = np.load(folder/'logw.npy'); x[0] = np.nan; np.save(folder/'logw.npy', x)
        meta['files']['logw.npy'] = sha256(folder/'logw.npy')
    else:
        with np.load(folder/'target_stats.npz') as z: arrays = {k:z[k] for k in z.files}
        if change == 'mask_dtype': arrays['mask'] = arrays['mask'].astype(int)
        else: arrays['count'] = np.array(18.5)
        np.savez(folder/'target_stats.npz', **arrays)
        meta['files']['target_stats.npz'] = sha256(folder/'target_stats.npz')
    (folder/'COMPLETE.json').write_text(json.dumps(meta))
    before = snapshot(folder)
    with pytest.raises(ValueError): endpoint.cache_endpoint(**resources)
    assert snapshot(folder) == before


def test_published_cache_is_fully_verified_once_then_reused_without_writes(resources, monkeypatch):
    folder = endpoint.cache_endpoint(**resources)
    before = snapshot(folder)
    hashes, finite = [], []
    real_finite = endpoint._finite_array
    monkeypatch.setattr(endpoint, 'sha256', lambda path: hashes.append(path.name) or sha256(path))
    def check(*args, **kwargs):
        finite.append(args[1])
        return real_finite(*args, **kwargs)
    monkeypatch.setattr(endpoint, '_finite_array', check)
    assert not endpoint._VERIFIED_CACHES
    endpoint.cache_endpoint(**resources)
    assert hashes == list(endpoint._CACHE_FILES)
    assert 'xy.npy' in finite and 'target coordinates' in finite
    hashes.clear(); finite.clear()
    calls = resources['frozen'].calls
    assert endpoint.cache_endpoint(**resources) == folder
    assert not hashes and finite == ['time features']
    assert resources['frozen'].calls == calls
    assert snapshot(folder) == before


@pytest.mark.parametrize('name', ['source.npy', 'COMPLETE.json'])
def test_replacement_with_preserved_size_and_mtime_requires_full_verification(resources, monkeypatch, name):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    path = folder/name
    original = path.stat()
    replacement = folder/'replacement'
    replacement.write_bytes(path.read_bytes())
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_ino != original.st_ino
    hashes = []
    monkeypatch.setattr(endpoint, 'sha256', lambda path: hashes.append(path.name) or sha256(path))
    endpoint.cache_endpoint(**resources)
    assert hashes == list(endpoint._CACHE_FILES)


def test_same_size_and_mtime_tampering_is_rejected_after_a_warm_hit(resources):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    path = folder/'source.npy'; original = path.stat()
    value = bytearray(path.read_bytes()); value[-1] ^= 1
    path.write_bytes(value)
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert path.stat().st_mtime_ns == original.st_mtime_ns
    with pytest.raises(ValueError, match='checksum'):
        endpoint.cache_endpoint(**resources)
    assert not endpoint._VERIFIED_CACHES


def test_expected_hash_changes_cannot_reuse_memo(resources):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    record = json.loads((folder/'COMPLETE.json').read_text())
    record['files']['source.npy'] = '0'*64
    with pytest.raises(ValueError, match='checksum'):
        endpoint._cache_arrays(folder, record)
    assert not endpoint._VERIFIED_CACHES


@pytest.mark.parametrize('name', ['source.npy', 'COMPLETE.json'])
def test_files_changed_during_initial_validation_are_not_memoized(resources, monkeypatch, name):
    folder = endpoint.cache_endpoint(**resources)
    changed = False
    def racing_hash(path):
        nonlocal changed
        value = sha256(path)
        if path.name == endpoint._CACHE_FILES[-1] and not changed:
            changed = True
            target = folder/name
            before = target.stat()
            os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        return value
    monkeypatch.setattr(endpoint, 'sha256', racing_hash)
    with pytest.raises(ValueError, match='changed during validation'):
        endpoint.cache_endpoint(**resources)
    assert not endpoint._VERIFIED_CACHES
    monkeypatch.setattr(endpoint, 'sha256', sha256)
    assert endpoint.cache_endpoint(**resources) == folder


def test_metadata_changed_while_reading_is_not_memoized(resources, monkeypatch):
    folder = endpoint.cache_endpoint(**resources)
    original = endpoint._cache_arrays
    def raced(folder, record, **kwargs):
        path = folder/'COMPLETE.json'
        path.write_bytes(path.read_bytes() + b'\n')
        return original(folder, record, **kwargs)
    monkeypatch.setattr(endpoint, '_cache_arrays', raced)
    with pytest.raises(ValueError, match='metadata changed during validation'):
        endpoint.cache_endpoint(**resources)
    assert not endpoint._VERIFIED_CACHES


def test_warm_cache_changed_during_signature_check_is_not_reused(resources, monkeypatch):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    original = endpoint._cache_signature
    changed = False
    def signature(path, record):
        nonlocal changed
        result = original(path, record)
        if not changed:
            changed = True
            target = path/'source.npy'; before = target.stat()
            os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        return result
    monkeypatch.setattr(endpoint, '_cache_signature', signature)
    with pytest.raises(ValueError, match='changed during validation'):
        endpoint.cache_endpoint(**resources)
    assert not endpoint._VERIFIED_CACHES


def test_verification_memo_is_process_local_and_bounded(resources, monkeypatch, tmp_path):
    folder = endpoint.cache_endpoint(**resources)
    endpoint.cache_endpoint(**resources)
    hashes = []
    monkeypatch.setattr(endpoint, 'sha256', lambda path: hashes.append(path.name) or sha256(path))
    monkeypatch.setattr(endpoint.os, 'getpid', lambda: 999999)
    endpoint.cache_endpoint(**resources)
    assert hashes == list(endpoint._CACHE_FILES)
    monkeypatch.setattr(endpoint, '_VERIFIED_CACHE_LIMIT', 2)
    record = json.loads((folder/'COMPLETE.json').read_text())
    for index in range(3):
        copy = tmp_path/f'copy{index}'
        shutil.copytree(folder, copy)
        endpoint._cache_arrays(copy, record)
    assert len(endpoint._VERIFIED_CACHES) == 2
    assert all(key[0] == 999999 for key in endpoint._VERIFIED_CACHES)
    hashes.clear()
    endpoint.cache_endpoint(**resources)
    assert hashes == list(endpoint._CACHE_FILES)


def test_staging_arrays_are_always_fully_validated_without_memo(resources, monkeypatch):
    folder = endpoint.cache_endpoint(**resources)
    names = []
    original = endpoint._finite_array
    def check(*args, **kwargs):
        names.append(args[1])
        return original(*args, **kwargs)
    monkeypatch.setattr(endpoint, '_finite_array', check)
    endpoint._cache_arrays(folder)
    first = list(names); names.clear()
    endpoint._cache_arrays(folder)
    assert first == names and len(names) == 8
    assert not endpoint._VERIFIED_CACHES


def test_nonfinite_geometry_cannot_publish_complete_or_overwrite_partial(resources):
    resources['frozen'].nan_geometry = True
    folder = resources['cache_root']/'train/s__t'
    folder.mkdir(parents=True)
    (folder/'source.npy').write_bytes(b'previous incomplete data')
    with pytest.raises(ValueError, match='nonfinite'): endpoint.cache_endpoint(**resources)
    assert (folder/'source.npy').read_bytes() == b'previous incomplete data'
    assert not (folder/'COMPLETE.json').exists()
    assert list(folder.glob('.build-*')) == []


@pytest.mark.parametrize('indices', [[], [-1], [20], [1.5], [True], [[0]]])
def test_rollout_rejects_invalid_indices_before_model(resources, monkeypatch, indices):
    folder = endpoint.cache_endpoint(**resources)
    monkeypatch.setattr(endpoint, 'gene_velocity', lambda *a: pytest.fail('No invalid rollout should execute'))
    with pytest.raises(ValueError):
        endpoint.gene_rollout(Field(), folder, indices, resources['row'], features=resources['features'])


@pytest.mark.parametrize('change', ['loss_name', 'count', 'nfs_cells', 'mask_genes', 'unfrozen_decoder', 'qstd'])
def test_auxiliary_invalid_input_fails_before_rollout(resources, monkeypatch, change):
    folder = endpoint.cache_endpoint(**resources)
    decoder = ResidualWideDecoder(512, 32, 8, 16, 1).eval().requires_grad_(False)
    enabled, count, qstd = LOSS_NAMES, 20, torch.ones(512)
    if change == 'loss_name': enabled = ('invalid',)
    elif change == 'count': count = 1.5
    elif change == 'nfs_cells': count = 15
    elif change == 'unfrozen_decoder': decoder.requires_grad_(True)
    elif change == 'qstd': qstd[0] = 0
    else:
        with np.load(folder/'target_stats.npz') as z: arrays = {k:z[k] for k in z.files}
        arrays['mask'][0] = False
        np.savez(folder/'target_stats.npz', **arrays)
    monkeypatch.setattr(endpoint, 'gene_rollout', lambda *a, **k: pytest.fail('Invalid endpoint inputs must fail before rollout'))
    with pytest.raises(ValueError):
        endpoint.auxiliary(Field(), decoder, resources['store'], folder, resources['row'],
                           torch.zeros(512), qstd, np.random.default_rng(12), count, enabled, features=resources['features'])
