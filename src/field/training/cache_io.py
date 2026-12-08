"""Convert and verify lossless decoder mmap resources without normalizing expression."""
from collections import OrderedDict
from pathlib import Path
from threading import RLock
import hashlib
import json
import shutil
import tempfile

import numpy as np
from scipy import sparse


_verified_arrays = OrderedDict()
_verification_lock = RLock()


def identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    record = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(), record


def _digest(array):
    array = np.asarray(array)
    digest = hashlib.sha256()
    if array.flags.c_contiguous:
        digest.update(memoryview(array.reshape(-1)).cast('B'))
    else:
        for chunk in np.nditer(array, flags=['external_loop', 'buffered', 'zerosize_ok'],
                               order='C', buffersize=max(1, 1048576 // max(array.dtype.itemsize, 1))):
            digest.update(chunk.tobytes(order='C'))
    return digest.hexdigest()


def _read_audit(directory, source_record=None):
    audit = json.loads((Path(directory) / 'COMPLETE.json').read_text())
    if not isinstance(audit, dict) or audit.get('bitwise_verified') is not True:
        raise ValueError(f'{directory}: mmap cache was not bitwise verified')
    if source_record is not None and audit.get('source') != source_record:
        raise ValueError(f'{directory}: mmap source identity differs')
    if not isinstance(audit.get('arrays'), dict):
        raise ValueError(f'{directory}: mmap array metadata is missing')
    return audit


def _file_state(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _load_verified_array(directory, name, audit):
    """Open a read-only array and verify its recorded metadata and optional hash."""
    path = Path(directory) / (name + '.npy')
    expected = audit['arrays'].get(name)
    if not isinstance(expected, dict):
        raise ValueError(f'{path}: array metadata is missing')
    before = _file_state(path)
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if list(array.shape) != expected.get('shape') or array.dtype.str != expected.get('dtype'):
        raise ValueError(f'{path}: mmap array shape or dtype differs from its audit')
    if 'sha256' in expected:
        recorded = expected['sha256']
        if (not isinstance(recorded, str) or len(recorded) != 64
                or any(character not in '0123456789abcdefABCDEF' for character in recorded)):
            raise ValueError(f'{path}: invalid recorded SHA256')
        signature = (str(path.resolve()), before, recorded.lower(), array.shape, array.dtype.str)
        with _verification_lock:
            if signature not in _verified_arrays:
                if _digest(array) != recorded.lower():
                    raise ValueError(f'{path}: mmap array SHA256 differs from its audit')
                if _file_state(path) != before:
                    raise ValueError(f'{path}: mmap array changed during verification')
                _verified_arrays[signature] = None
                while len(_verified_arrays) > 4096:
                    _verified_arrays.popitem(last=False)
            else:
                _verified_arrays.move_to_end(signature)
    if _file_state(path) != before:
        raise ValueError(f'{path}: mmap array changed while opening')
    return array


def convert_mmap(source, base, kind):
    """Convert NPZ arrays or CSR losslessly and verify before atomic publication."""
    if kind not in ('csr', 'arrays'):
        raise ValueError('kind must be csr or arrays')
    source, base = Path(source), Path(base)
    key, record = identity(source)
    destination = base / kind / key
    if (destination / 'COMPLETE.json').exists():
        audit = _read_audit(destination, record)
        if audit.get('kind', kind) != kind:
            raise ValueError('Existing mmap cache kind differs')
        for name in audit['arrays']:
            _load_verified_array(destination, name, audit)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=destination.name + '.tmp.', dir=destination.parent))
    try:
        if kind == 'csr':
            matrix = sparse.load_npz(source)
            if not sparse.isspmatrix_csr(matrix):
                raise ValueError('CSR input required; conversion must not reorder/sum counts')
            values = dict(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                          shape=np.array(matrix.shape, dtype=np.int64))
        else:
            with np.load(source, allow_pickle=False) as z:
                values = {k: z[k] for k in z.files}
        audits = {}
        for name, value in values.items():
            np.save(temp / (name + '.npy'), value, allow_pickle=False)
            mapped = np.load(temp / (name + '.npy'), mmap_mode='r', allow_pickle=False)
            digest = _digest(value)
            if value.dtype != mapped.dtype or value.shape != mapped.shape or digest != _digest(mapped):
                raise ValueError(f'Lossless conversion verification failed: {name}')
            audits[name] = dict(shape=list(value.shape), dtype=value.dtype.str, sha256=digest)
        if identity(source)[1] != record:
            raise ValueError('Source changed during conversion')
        (temp / 'COMPLETE.json').write_text(json.dumps(dict(source=record, kind=kind, arrays=audits,
                                                           bitwise_verified=True), indent=2))
        temp.rename(destination)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return destination
