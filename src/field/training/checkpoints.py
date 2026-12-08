"""Atomic training checkpoints and exact epoch-boundary RNG restoration."""
from pathlib import Path
import hashlib
import json
import random
import tempfile
import numpy as np
import torch


def atomic_checkpoint(path, payload):
    """Publish a checkpoint only after serialization succeeds and clean failed writes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    """Write finite JSON metadata through the shared atomic writer."""
    from field.common.io import dump_json
    # Shared atomic writer; normalize Paths/dataclasses already encoded by callers.
    return dump_json(path, json.loads(json.dumps(value, default=str, allow_nan=False)))


def seed_all(seed):
    """Seed Python, NumPy and available Torch generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    """Capture all generators required for epoch-boundary continuation."""
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    """Restore recorded random streams without substituting a different device."""
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None:
        if not torch.cuda.is_available():
            raise ValueError('CUDA checkpoint cannot resume an identical RNG stream on CPU')
        torch.cuda.set_rng_state_all(state['cuda'])


def training_signature(config, *files):
    """Hash training settings and supplied resource contents while ignoring resume mode."""
    def semantic(value):
        if isinstance(value, dict):
            return {k:semantic(v) for k,v in value.items() if k != 'resume'}
        if isinstance(value, (list,tuple)):
            return [semantic(v) for v in value]
        return value
    h = hashlib.sha256(json.dumps(semantic(config), sort_keys=True, default=str).encode())
    for file in files:
        with Path(file).open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024**2), b''):
                h.update(block)
    return h.hexdigest()


def ensure_output_compatible(output, signature, resume, protocol='config.json'):
    """Reject incompatible reuse before writing any existing run metadata."""
    output = Path(output)
    existing = output/protocol
    has_results = any((output/name).exists() for name in (
        'COMPLETE.json','resume_full.pt','resume_full_model_optimizer.pt','metrics.csv',
        'decoder_train_log.csv','history.csv','checkpoints/last.pt'))
    if not resume and (has_results or existing.exists()):
        raise FileExistsError('Output already contains a training run; use a new directory or resume=True')
    if existing.exists():
        record = json.loads(existing.read_text())
        if record.get('signature') != signature:
            raise ValueError('Existing output belongs to different configuration or resources')
    elif has_results:
        raise ValueError('Existing training results lack the required run signature')
