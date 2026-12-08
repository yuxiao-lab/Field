"""Read verified decoder mmaps with unchanged expression conversion and row order."""
from collections import OrderedDict
from operator import index as integer_index
from pathlib import Path
import json
import os
import threading

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .cache_io import identity, _read_audit, _load_verified_array


def mmap_root(root):
    plan = json.loads((Path(root) / 'PLAN.json').read_text())
    configured = Path(plan['decoder_mmap_root']).resolve(strict=True)
    override = os.environ.get('FIELD_DECODER_MMAP_ROOT') or os.environ.get('SPATIALT_DECODER_MMAP_ROOT')
    if override and Path(override).resolve(strict=True) != configured:
        raise AssertionError('Mmap root override disagrees with frozen PLAN')
    return configured


def read_mmap_section(root, section, keys):
    """Read verified arrays, using NPZ for keys omitted by older mmap caches."""
    root = Path(root)
    source = root / 'data/cache/sections' / (section + '.npz')
    array_id, identity_record = identity(source)
    directory = mmap_root(root) / 'arrays' / array_id
    audit = _read_audit(directory, identity_record)
    result, missing = {}, []
    for key in keys:
        if key in audit['arrays'] or (directory / (key + '.npy')).exists():
            result[key] = _load_verified_array(directory, key, audit)
        else:
            missing.append(key)
    if missing:
        with np.load(source, allow_pickle=False) as z:
            for key in missing:
                result[key] = z[key]
                result[key].flags.writeable = False
    return result


def _csr_from_arrays(data, indices, indptr, shape):
    if shape.shape != (2,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('CSR shape must contain two nonnegative integers')
    shape = tuple(int(value) for value in shape)
    if (data.ndim != 1 or indices.ndim != 1 or len(data) != len(indices)
            or indices.dtype.kind not in 'iu' or indptr.dtype.kind not in 'iu'
            or indptr.shape != (shape[0] + 1,)):
        raise ValueError('CSR data, indices or row pointer shape is invalid')
    if (indptr[0] != 0 or indptr[-1] != len(data) or np.any(indptr[1:] < indptr[:-1])
            or np.any(indices < 0) or np.any(indices >= shape[1])):
        raise ValueError('CSR row pointers or column indices are out of bounds')
    counts = sparse.csr_matrix((data, indices, indptr), shape=shape, copy=False)
    for actual, expected in ((counts.data, data), (counts.indices, indices), (counts.indptr, indptr)):
        if expected.size and not np.shares_memory(actual, expected):
            raise ValueError('CSR construction must preserve read-only mmap storage')
        actual.flags.writeable = False
    return counts


class SectionReader:
    def __init__(self, root, genes, max_sections=4):
        self.root = Path(root)
        self.genes = np.asarray(genes).astype(str)
        if self.genes.ndim != 1:
            raise ValueError('Decoder genes must be one-dimensional')
        try:
            self.max_sections = integer_index(max_sections)
        except TypeError as exc:
            raise ValueError('max_sections must be a positive integer') from exc
        if isinstance(max_sections, (bool, np.bool_)) or self.max_sections < 1:
            raise ValueError('max_sections must be a positive integer')
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.mmap_root = mmap_root(self.root)

    def paths(self, section):
        source = self.root / 'data/cache/sections' / (section + '.npz')
        source_csr = source.with_name(section + '.counts.npz')
        array_id, array_source = identity(source)
        csr_id, csr_source = identity(source_csr)
        array_path = self.mmap_root / 'arrays' / array_id
        csr_path = self.mmap_root / 'csr' / csr_id
        for path, expected in ((array_path, array_source), (csr_path, csr_source)):
            _read_audit(path, expected)
        return array_path, csr_path

    def get(self, section):
        with self.lock:
            if section in self.cache:
                value = self.cache.pop(section)
                self.cache[section] = value
                return value
            arrays, csr = self.paths(section)
            array_audit, csr_audit = _read_audit(arrays), _read_audit(csr)
            symbols = _load_verified_array(arrays, 'genes', array_audit).astype(str)
            if symbols.ndim != 1 or not pd.Index(symbols).is_unique:
                raise ValueError(f'{section}: source genes must be a unique one-dimensional panel')
            value = dict(embedding=_load_verified_array(arrays, 'embedding', array_audit),
                         library_size=_load_verified_array(arrays, 'library_size', array_audit),
                         columns=pd.Index(symbols).get_indexer(self.genes))
            value['counts'] = _csr_from_arrays(*[_load_verified_array(csr, key, csr_audit)
                                                for key in ('data', 'indices', 'indptr', 'shape')])
            n_cells, n_genes = value['counts'].shape
            if (value['embedding'].shape != (n_cells, 512)
                    or value['library_size'].shape != (n_cells,) or len(symbols) != n_genes):
                raise ValueError(f'{section}: embedding, library, gene and CSR dimensions disagree')
            self.cache[section] = value
            while len(self.cache) > self.max_sections:
                self.cache.popitem(last=False)
            return value


def _row_indices(record, start=None, stop=None):
    indices = np.asarray(record['indices'])
    if indices.ndim != 1 or indices.dtype.kind not in 'iu':
        raise ValueError('LazyArray row indices must be nonnegative one-dimensional integers')
    indices = indices[start:stop]
    if np.any(indices < 0):
        raise ValueError('LazyArray row indices must be nonnegative one-dimensional integers')
    return indices


class LazyArray:
    def __init__(self, rows, reader, kind):
        if kind not in ('embedding', 'expression'):
            raise ValueError('LazyArray kind must be embedding or expression')
        self.rows, self.reader, self.kind = list(rows), reader, kind
        offset = 0
        for record in self.rows:
            indices = _row_indices(record)
            try:
                start, stop = integer_index(record['start']), integer_index(record['stop'])
            except TypeError as exc:
                raise ValueError('LazyArray row bounds must be integers') from exc
            if start != offset or stop < start or stop - start != len(indices):
                raise ValueError('LazyArray rows must cover consecutive intervals from zero')
            offset = stop
        self.shape = (offset, 512 if kind == 'embedding' else len(reader.genes))
        self.dtype = np.dtype('float16')

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        if not isinstance(item, slice) or item.step not in (None, 1):
            raise TypeError('Original decoder accesses contiguous row slices only.')
        start, stop, _ = item.indices(len(self))
        output = np.empty((max(stop-start, 0), self.shape[1]), np.float16)
        if stop <= start:
            return output
        covered = start
        for rec in self.rows:
            lo, hi = max(start, rec['start']), min(stop, rec['stop'])
            if hi <= lo:
                continue
            if lo != covered:
                raise ValueError('Requested slice is not covered by consecutive section rows')
            ids = _row_indices(rec, lo-rec['start'], hi-rec['start'])
            if len(ids) != hi-lo:
                raise ValueError('Section row bounds and indices disagree')
            data = self.reader.get(rec['section'])
            if len(ids) and ids.max() >= data['embedding'].shape[0]:
                raise IndexError('LazyArray row index is outside the source section')
            if self.kind == 'embedding':
                values = data['embedding'][ids]
                if values.shape != (hi-lo, self.shape[1]):
                    raise ValueError('Embedding dimensions disagree with LazyArray')
                output[lo-start:hi-start] = values
            else:
                columns = data['columns']
                present = columns >= 0
                block = data['counts'][ids][:, columns[present]].toarray().astype(np.float32)
                block *= 10000/data['library_size'][ids, None]
                np.log1p(block, out=block)
                values = np.zeros((len(ids), len(columns)), np.float16)
                values[:, present] = block
                output[lo-start:hi-start] = values
            covered = hi
        if covered != stop:
            raise ValueError('Requested slice is not fully covered by section rows')
        return output


def load_split(root, split, genes, core, reader=None):
    root = Path(root)
    sections = json.loads((root / 'sections.json').read_text())
    chosen = [r for r in sections if r['split'] == split]
    if len({r['section'] for r in chosen}) != len(chosen):
        raise ValueError('Canonical sections must be unique.')
    reader = reader or SectionReader(root, genes)
    rows, ranges, masks, offset = [], [], [], 0
    for rec in chosen:
        section = rec['section']
        arrays, _ = reader.paths(section)
        audit = _read_audit(arrays)
        key = 'eligible_' + split
        if key not in audit['arrays'] and not (arrays / (key + '.npy')).exists():
            key = 'eligible'
        eligible = _load_verified_array(arrays, key, audit)
        embedding = _load_verified_array(arrays, 'embedding', audit)
        if embedding.ndim != 2 or embedding.shape[1] != 512:
            raise ValueError(f'{section}: embedding must have 512 columns')
        if eligible.dtype != np.bool_ or eligible.shape != (embedding.shape[0],):
            raise ValueError(f'{section}: eligibility must be a boolean vector with one entry per cell')
        indices = np.flatnonzero(eligible)
        symbols = _load_verified_array(arrays, 'genes', audit).astype(str)
        if not len(indices):
            raise ValueError(f'{section}: no eligible cells in split {split}')
        masks.append(torch.from_numpy(pd.Index(symbols).get_indexer(genes) >= 0))
        rows.append(dict(section=section, start=offset, stop=offset+len(indices), indices=indices))
        ranges.append(dict(sample_id=section, start=offset, stop=offset+len(indices), n_cells=len(indices)))
        offset += len(indices)
    if not rows:
        return None
    return core.ResidentSplit(LazyArray(rows, reader, 'embedding'), LazyArray(rows, reader, 'expression'), ranges, masks)
