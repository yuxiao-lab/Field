"""Shared file identity and atomic JSON output."""
from pathlib import Path
import hashlib
import json
import os
import tempfile


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def dump_json(path, value, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(text)
    try:
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def cache_signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def resolve_path(value, base_dir):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (Path(base_dir) / path).resolve() if not path.is_absolute() else path.resolve()


def load_resources(manifest, *, verify_hashes=True):
    """Resolve declared data/weight files; never import external Python code."""
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text())['resources']
    resolved = {}
    for name, record in records.items():
        if not isinstance(record, dict) or 'path' not in record:
            raise ValueError(f'Invalid resource record: {name}')
        path = resolve_path(record['path'], manifest.parent)
        if not path.exists():
            raise FileNotFoundError(path)
        if verify_hashes and record.get('sha256') and sha256(path) != record['sha256']:
            raise ValueError(f'Resource checksum mismatch: {name}')
        resolved[name] = path
    return resolved
