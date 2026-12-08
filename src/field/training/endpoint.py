"""Differentiable 200-step gene endpoint along frozen source-only geometry."""
from pathlib import Path
from collections import OrderedDict
import fcntl
import hashlib
import json
import os
import stat
from numbers import Integral, Real
from tempfile import TemporaryDirectory
import numpy as np
import torch
import math
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from field.common.io import sha256
from .checkpoints import write_json
from .endpoint_finetuning_math import gene_velocity, expression_losses, validate_loss_names


_CACHE_FILES = ('source.npy', 'context.npy', 'xy.npy', 'gene_endpoint.npy',
                'logw.npy', 'target_stats.npz', 'target_xy.npy')
_VERIFIED_CACHES = OrderedDict()
_VERIFIED_CACHE_LIMIT = 128


def _file_signature(path):
    try:
        info = path.stat()
    except OSError as exc:
        raise ValueError(f'Endpoint cache file is unavailable: {path.name}') from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Endpoint cache file is not regular: {path.name}')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _cache_signature(folder, record):
    metadata = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).digest()
    return metadata, tuple(_file_signature(folder/name) for name in (*_CACHE_FILES, 'COMPLETE.json'))


def _indices(values, size=None, unique=False):
    """Validate exact cell indices before casting or indexing cached populations."""
    values = np.asarray(values)
    if (values.ndim != 1 or not len(values) or values.dtype.kind not in 'iu'
            or (values < 0).any() or values.max() > np.iinfo(np.int64).max
            or (size is not None and values.max() >= size)
            or (unique and len(np.unique(values)) != len(values))):
        raise ValueError('Endpoint indices must be nonempty valid integer cell indices')
    return values.astype(np.int64, copy=False)


def _finite_array(value, name, shape=None, float32=False):
    """Validate array geometry and finite values in bounded blocks."""
    value = np.asarray(value)
    if (value.dtype.kind != 'f' or (shape is not None and value.shape != tuple(shape))
            or (float32 and value.dtype != np.float32)):
        raise ValueError(f'{name} has invalid shape or floating dtype')
    flat = value.reshape(-1)
    for start in range(0, flat.size, 1_000_000):
        if not np.isfinite(flat[start:start+1_000_000]).all():
            raise ValueError(f'{name} contains nonfinite values')
    return value


def _features(features, row):
    """Check time and stage metadata without changing the original feature values."""
    if not callable(features):
        raise ValueError('Endpoint rollout requires an explicit feature provider')
    feature, dt, st1, st2 = features(row)
    feature = np.asarray(feature)
    if feature.ndim != 1 or not len(feature):
        raise ValueError('Endpoint time features must be a nonempty vector')
    _finite_array(feature, 'time features', float32=True)
    if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('Endpoint stage interval must be finite and positive')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0 for v in (st1, st2)):
        raise ValueError('Endpoint stage IDs must be nonnegative integers')
    return feature, dt, st1, st2


def _cache_arrays(folder, record=None, *, metadata_signature=None):
    """Fully verify published caches once per process while every file signature remains unchanged."""
    if record is not None:
        expected = record.get('files')
        if not isinstance(expected, dict) or set(expected) != set(_CACHE_FILES):
            raise ValueError('Endpoint cache lacks integrity metadata; use a new cache directory')
        key = os.getpid(), str(folder.resolve())
        previous = _VERIFIED_CACHES.pop(key, None)
        signature = _cache_signature(folder, record)
        if metadata_signature is not None and signature[1][-1] != metadata_signature:
            raise ValueError('Endpoint cache metadata changed during validation')
        if previous is not None and previous[0] == signature:
            if _cache_signature(folder, record) != signature:
                raise ValueError('Endpoint cache changed during validation')
            _VERIFIED_CACHES[key] = previous
            return previous[1]
        for name in _CACHE_FILES:
            if not (folder/name).is_file() or sha256(folder/name) != expected[name]:
                raise ValueError(f'Endpoint cache checksum differs: {name}')
    source = np.load(folder/'source.npy', mmap_mode='r', allow_pickle=False)
    if source.ndim != 2 or not len(source) or source.shape[1] != 514:
        raise ValueError('Endpoint source must contain nonempty 514-dimensional states')
    n_source = len(source)
    shapes = {'source.npy': (n_source, 514), 'context.npy': (n_source, 512),
              'xy.npy': (201, n_source, 2), 'gene_endpoint.npy': (n_source, 512),
              'logw.npy': (n_source,)}
    for name, shape in shapes.items():
        _finite_array(np.load(folder/name, mmap_mode='r', allow_pickle=False), name, shape, float32=True)
    with np.load(folder/'target_stats.npz', allow_pickle=False) as stats:
        if not {'source_mean', 'target_mean', 'mask', 'count'} <= set(stats.files):
            raise ValueError('Endpoint cache lacks target population statistics')
        mask, count = stats['mask'], stats['count']
        if mask.ndim != 1 or mask.dtype != bool or not mask.any():
            raise ValueError('Endpoint common gene mask must be a nonempty boolean vector')
        if count.shape != () or count.dtype.kind not in 'iu' or int(count) < 1:
            raise ValueError('Endpoint target count must be a positive integer')
        n_target = int(count)
        for name in ('source_mean', 'target_mean'):
            _finite_array(stats[name], name, mask.shape)
    _finite_array(np.load(folder/'target_xy.npy', mmap_mode='r', allow_pickle=False),
                  'target coordinates', (n_target, 2))
    if record is not None and (record.get('source_cells') != n_source or record.get('target_cells') != n_target):
        raise ValueError('Endpoint cache population counts disagree')
    if record is not None:
        if _cache_signature(folder, record) != signature:
            raise ValueError('Endpoint cache changed during validation')
        _VERIFIED_CACHES[key] = signature, (n_source, n_target)
        while len(_VERIFIED_CACHES) > _VERIFIED_CACHE_LIMIT:
            _VERIFIED_CACHES.popitem(last=False)
    return n_source, n_target


def gene_rollout(model, folder, indices, row, gradients=False, amp=False, *, features=None):
    """Integrate the original 200 gene steps with optional 20-step activation checkpoints."""
    if not isinstance(gradients, (bool, np.bool_)) or not isinstance(amp, (bool, np.bool_)):
        raise ValueError('Endpoint gradients and amp flags must be boolean')
    folder = Path(folder)
    source = np.load(folder/'source.npy', mmap_mode='r', allow_pickle=False)
    context = np.load(folder/'context.npy', mmap_mode='r', allow_pickle=False)
    geometry = np.load(folder/'xy.npy', mmap_mode='r', allow_pickle=False)
    if (source.ndim != 2 or source.shape[1] != 514
            or context.shape != (len(source), 512) or geometry.shape != (201, len(source), 2)):
        raise ValueError('Endpoint rollout cache dimensions disagree')
    indices = _indices(indices, len(source))
    source = _finite_array(source[indices], 'source states', float32=True)
    context = _finite_array(context[indices], 'source context', float32=True)
    geometry = _finite_array(geometry[:, indices], 'frozen geometry', float32=True)
    feature, dt, st1, st2 = _features(features, row)
    device = next(model.parameters()).device
    states = torch.tensor(source, device=device)
    ctx = torch.tensor(context, device=device)
    xy = torch.tensor(geometry, device=device)
    tf = torch.tensor(feature, device=device)[None].expand(len(states), -1)
    s1 = torch.full((len(states),), st1, device=device, dtype=torch.long)
    s2 = torch.full_like(s1, st2)
    q = states[:, 2:]
    def block(qin, start):
        qout = qin
        for step in range(start, min(start + 20, 200)):
            t = torch.full((len(qout), 1), step / 200, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == 'cuda'):
                velocity = gene_velocity(model, torch.cat([xy[step], qout], 1), t, tf, ctx, s1, s2)
            qout = qout + velocity * (dt / 200)
        return qout
    for start in range(0, 200, 20):
        fn = lambda value, start=start: block(value, start)
        q = activation_checkpoint(fn, q, use_reentrant=False) if gradients else fn(q)
    if not torch.isfinite(q).all().item():
        raise ValueError('Endpoint gene rollout contains nonfinite values')
    return q


def auxiliary(model, decoder, store, folder, row, qmean, qstd, rng, count,
              enabled, gradients=True, *, features=None):
    """Evaluate sampled endpoint losses through the frozen decoder's input Jacobian."""
    enabled = validate_loss_names(enabled)
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count < 1:
        raise ValueError('Endpoint sample count must be a positive integer')
    if not isinstance(rng, np.random.Generator):
        raise ValueError('Endpoint sampling requires a NumPy Generator')
    if any(parameter.requires_grad for parameter in decoder.parameters()):
        raise ValueError('Endpoint decoder parameters must be frozen')
    genes = np.asarray(store.genes)
    if genes.ndim != 1 or not len(genes) or len(np.unique(genes)) != len(genes):
        raise ValueError('Endpoint decoder genes must be a nonempty unique vector')
    _finite_array(store.mean, 'decoder mean', genes.shape)
    scales = _finite_array(store.std, 'decoder std', genes.shape)
    if (scales <= 0).any():
        raise ValueError('Endpoint decoder std must be positive')
    for value in (qmean, qstd):
        if (not isinstance(value, torch.Tensor) or value.shape != (512,)
                or not value.is_floating_point() or not torch.isfinite(value).all().item()):
            raise ValueError('Endpoint embedding normalization must contain finite 512-vectors')
    if (qstd <= 0).any().item():
        raise ValueError('Endpoint embedding std must be positive')
    folder = Path(folder)
    device = next(model.parameters()).device
    logw = np.load(folder / 'logw.npy', allow_pickle=False)
    _finite_array(logw, 'frozen growth weights')
    if (logw.ndim != 1 or not len(logw)
            or np.load(folder/'source.npy', mmap_mode='r', allow_pickle=False).shape != (len(logw), 514)):
        raise ValueError('Frozen growth weights must match the source population')
    with np.load(folder / 'target_stats.npz', allow_pickle=False) as stats:
        mask = stats['mask'].copy()
        raw_count = stats['count']
        if mask.dtype != bool or mask.shape != genes.shape or not mask.any():
            raise ValueError('Endpoint common gene mask must match the decoder panel')
        if raw_count.shape != () or raw_count.dtype.kind not in 'iu' or int(raw_count) < 1:
            raise ValueError('Endpoint target count must be a positive integer')
        _finite_array(stats['source_mean'], 'source mean', genes.shape)
        _finite_array(stats['target_mean'], 'target mean', genes.shape)
        source_mean = stats['source_mean'][mask].copy()
        target_mean = stats['target_mean'][mask].copy()
        n_target = int(raw_count)
    if ('de' in enabled and mask.sum() < 32) or ('css' in enabled and mask.sum() < 2):
        raise ValueError('Endpoint common gene count is too small for the enabled loss')
    if ({'mmd', 'nfs'} & set(enabled) and min(count, n_target) < 2) or ('nfs' in enabled and min(count, n_target) <= 15):
        raise ValueError('Endpoint cell count is too small for the enabled loss')
    target_geometry = np.load(folder/'target_xy.npy', mmap_mode='r', allow_pickle=False)
    if target_geometry.shape != (n_target, 2):
        raise ValueError('Endpoint target coordinate population differs from statistics')
    weights = np.exp(np.clip(logw.astype(np.float64), -4, 4))
    indices = rng.choice(len(logw), count, replace=True, p=weights / weights.sum())
    target_ids = rng.choice(n_target, min(count, n_target), replace=False)
    target_rows = _finite_array(store.rows(row.T2_h5ad, target_ids), 'target expression', (len(target_ids), len(genes)))
    _finite_array(target_geometry[target_ids], 'target coordinates', (len(target_ids), 2))
    target = torch.tensor(target_rows[:, mask], device=device)
    model.eval()  # Keep eval mode through checkpoint recomputation and backward.
    q = gene_rollout(model, folder, indices, row, gradients=gradients, amp=True, features=features)
    raw = q * qstd + qmean
    decoded = []
    for chunk in raw.split(128):
        def decode(x):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                return decoder(x)[0].float()
        decoded.append(activation_checkpoint(decode, chunk, use_reentrant=False) if gradients else decode(chunk))
    z = torch.cat(decoded)
    mean = torch.tensor(store.mean, device=device)
    std = torch.tensor(store.std, device=device)
    pred = (z * std + mean).clamp_min(0)[:, mask]
    scale = std[mask].clamp_min(.1)
    generator = torch.Generator(device=device).manual_seed(420013)
    projection = torch.randn((len(store.genes), 64), generator=generator, device=device)[mask] / math.sqrt(64)
    pred_xy = torch.tensor(np.load(folder / 'xy.npy', mmap_mode='r')[-1, indices], device=device)
    target_xy = torch.tensor(target_geometry[target_ids], device=device)
    return expression_losses(
        pred, target,
        torch.tensor(source_mean, device=device),
        torch.tensor(target_mean, device=device),
        scale, projection, pred_xy, target_xy, enabled, rng,
    )


def cache_endpoint(row, cache_root, store, frozen, dataset, features, identity):
    """Publish a verified source-only 200-step baseline cache after every array is complete."""
    pair_id, split = str(row.pair_id), str(row.split)
    if split not in ('train', 'val') or not pair_id or Path(pair_id).name != pair_id or pair_id in ('.', '..'):
        raise ValueError('Endpoint cache requires a safe pair ID and a train/val split')
    if not isinstance(identity, dict):
        raise ValueError('Endpoint cache identity must be a mapping')
    source_ids = _indices(store.indices(row.T1_h5ad), unique=True)
    target_ids = _indices(store.indices(row.T2_h5ad), unique=True)
    feature, dt, st1, st2 = _features(features, row)
    expected = dict(identity, steps=200, pair_id=pair_id, split=split,
                    source_indices_sha256=hashlib.sha256(source_ids.tobytes()).hexdigest(),
                    target_indices_sha256=hashlib.sha256(target_ids.tobytes()).hexdigest())
    folder = Path(cache_root)/split/pair_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = folder/'COMPLETE.json'
        if done.exists():
            metadata_signature = _file_signature(done)
            old = json.loads(done.read_text())
            if not isinstance(old, dict) or old.get('inputs') != expected:
                raise ValueError('Endpoint cache identity differs; use a new cache directory')
            _cache_arrays(folder, old, metadata_signature=metadata_signature)
            return folder
        full_states = dataset._state(row.source_cache_file)
        source_ids = _indices(source_ids, len(full_states), unique=True)
        full_context, _ = dataset.source_slice_cluster_context(row.source_cache_file)
        if np.asarray(full_context).shape != (len(full_states), 512):
            raise ValueError('Endpoint full-source context dimensions disagree')
        states = _finite_array(full_states[source_ids], 'source states', (len(source_ids), 514), float32=True)
        context = _finite_array(full_context[source_ids], 'source context', (len(source_ids), 512), float32=True)
        source_mean, target_mean, mask, count = store.slice_stats(row.T1_h5ad, row.T2_h5ad)
        mask = np.asarray(mask)
        if mask.ndim != 1 or mask.dtype != bool or not mask.any():
            raise ValueError('Endpoint common gene mask must be a nonempty boolean vector')
        _finite_array(source_mean, 'source mean', mask.shape)
        _finite_array(target_mean, 'target mean', mask.shape)
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count != len(target_ids):
            raise ValueError('Endpoint target count differs from its selected population')
        target_xy = _finite_array(store.coordinates(row.T2_h5ad), 'target coordinates', (count, 2))
        if any(parameter.requires_grad for parameter in frozen.parameters()):
            raise ValueError('Baseline endpoint model must be frozen')
        with TemporaryDirectory(prefix='.build-', dir=folder) as temporary:
            staging = Path(temporary)
            np.save(staging/'source.npy', states, allow_pickle=False)
            np.save(staging/'context.npy', context, allow_pickle=False)
            xy = np.lib.format.open_memmap(staging/'xy.npy', mode='w+', dtype='float32', shape=(201, len(states), 2))
            endpoint = np.empty((len(states), 512), np.float32)
            logw = np.empty(len(states), np.float32)
            device = next(frozen.parameters()).device
            frozen.eval()
            with torch.no_grad():
                for start in range(0, len(states), 4096):
                    stop = min(start+4096, len(states))
                    z = torch.tensor(states[start:stop], device=device)
                    ctx = torch.tensor(context[start:stop], device=device)
                    tf = torch.tensor(feature, device=device)[None].expand(len(z), -1)
                    s1 = torch.full((len(z),), st1, device=device, dtype=torch.long)
                    s2 = torch.full_like(s1, st2)
                    w = torch.zeros(len(z), device=device)
                    xy_gpu = torch.empty((201, len(z), 2), device=device)
                    xy_gpu[0].copy_(z[:, :2])
                    for step in range(200):
                        t = torch.full((len(z), 1), step/200, device=device)
                        v = frozen(z, t, tf, source_cluster_mean=ctx, t1_stage_id=s1, t2_stage_id=s2)
                        z.add_(torch.cat([v['ds_dt'], v['dq_dt']], 1), alpha=dt/200)
                        w.add_(v['dlogw_dt'].squeeze(1), alpha=dt/200)
                        xy_gpu[step+1].copy_(z[:, :2])
                    xy[:, start:stop] = xy_gpu.cpu().numpy()
                    endpoint[start:stop] = z[:, 2:].cpu().numpy()
                    logw[start:stop] = w.cpu().numpy()
            xy.flush()
            del xy
            np.save(staging/'gene_endpoint.npy', endpoint, allow_pickle=False)
            np.save(staging/'logw.npy', logw, allow_pickle=False)
            np.savez(staging/'target_stats.npz', source_mean=source_mean, target_mean=target_mean, mask=mask, count=count)
            np.save(staging/'target_xy.npy', target_xy, allow_pickle=False)
            n_source, n_target = _cache_arrays(staging)
            hashes = {name: sha256(staging/name) for name in _CACHE_FILES}
            for name in _CACHE_FILES:
                (staging/name).replace(folder/name)
            write_json(done, dict(inputs=expected, files=hashes, source_cells=n_source, target_cells=n_target,
                                  source_only_context=True, source_only_geometry=True))
    return folder
