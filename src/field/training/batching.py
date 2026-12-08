"""Prepare ordered decoder batches with exact sparse normalization and lazy fallback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from operator import index as integer_index
from pathlib import Path
from threading import Lock
from types import MappingProxyType
import time

import numpy as np
import torch


def _integer(value, name, minimum):
    try:
        result = integer_index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer >= {minimum}') from exc
    if isinstance(value, (bool, np.bool_)) or result < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return result


class PreloadedSectionReader:
    """Keep selected read-only arrays and column maps available to worker threads."""

    def __init__(self, root, genes, sections, reference_reader_cls):
        self.root = Path(root)
        self.genes = np.asarray(genes).astype(str)
        self.sections = tuple(dict.fromkeys(str(section) for section in sections))
        if not self.sections:
            raise ValueError('At least one selected section is required.')
        self._reference = reference_reader_cls(self.root, self.genes, max_sections=len(self.sections))
        started = time.perf_counter()
        values = {}
        for section in self.sections:
            value = self._reference.get(section)
            value['columns'].flags.writeable = False
            for key in ('embedding', 'library_size'):
                if value[key].flags.writeable:
                    raise AssertionError(f'{section}: {key} must be a read-only mmap')
            for array in (value['counts'].data, value['counts'].indices, value['counts'].indptr):
                if array.flags.writeable:
                    raise AssertionError(f'{section}: CSR must be backed by read-only mmap')
            values[section] = MappingProxyType(dict(value))
        self._values = MappingProxyType(values)
        self.preload_seconds = time.perf_counter() - started
        self.mmap_root = self._reference.mmap_root

    def paths(self, section):
        return self._reference.paths(section)

    def get(self, section):
        try:
            return self._values[str(section)]
        except KeyError as exc:
            raise KeyError(f'Section {section} was not explicitly preloaded') from exc


def build_section_metadata(data, n_genes):
    """Cache sparse eligibility and an immutable native-to-output column map."""
    n_genes = _integer(n_genes, 'n_genes', 0)
    counts, columns = data['counts'], np.asarray(data['columns'])
    reasons = []
    if columns.ndim != 1 or columns.size != n_genes:
        reasons.append('output_panel_length_mismatch')
    if columns.dtype.kind not in 'iu':
        reasons.append('noninteger_source_columns')
    valid_columns = columns.ndim == 1 and columns.dtype.kind in 'iu'
    selected = columns[columns >= 0] if valid_columns else np.empty(0, np.int64)
    if len(np.unique(selected)) != len(selected):
        reasons.append('one_native_gene_maps_to_multiple_output_columns')
    if np.any(selected >= counts.shape[1]):
        reasons.append('source_column_out_of_range')
    if getattr(counts, 'format', None) != 'csr':
        reasons.append('non_CSR_source')
    canonical = bool(getattr(counts, 'has_canonical_format', False))
    if not canonical:
        reasons.append('noncanonical_source_CSR')
    inverse = np.full(counts.shape[1], -1, np.int64)
    if not reasons:
        inverse[selected] = np.flatnonzero(columns >= 0)
    inverse.flags.writeable = False
    return MappingProxyType(dict(eligible=not reasons, reasons=tuple(reasons),
                                 canonical=canonical, native_to_global=inverse,
                                 n_genes=n_genes, n_present=len(selected)))


class SparsePreloadedSectionReader(PreloadedSectionReader):
    """Preload read-only sections and their sparse conversion eligibility."""

    def __init__(self, root, genes, sections, reference_reader_cls):
        started = time.perf_counter()
        super().__init__(root, genes, sections, reference_reader_cls)
        metadata = {section: build_section_metadata(self.get(section), len(self.genes))
                    for section in self.sections}
        self._fast_metadata = MappingProxyType(metadata)
        self.preload_seconds = time.perf_counter() - started

    def fast_metadata(self, section):
        return self._fast_metadata[str(section)]


def sparse_expression_block(data, ids, metadata):
    """Return full-panel float16 rows, or None when dense semantics are required."""
    if not metadata['eligible']:
        return None
    libraries = data['library_size'][ids]
    if np.iscomplexobj(libraries) or not np.isfinite(libraries).all() or np.any(libraries <= 0):
        return None
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scale = 10000 / libraries
    if not np.isfinite(scale).all():
        return None
    sub = data['counts'][ids]
    if getattr(sub, 'format', None) != 'csr' or not sub.has_canonical_format:
        return None
    row_ids = np.repeat(np.arange(len(ids), dtype=np.int64), np.diff(sub.indptr))
    output_columns = metadata['native_to_global'][sub.indices]
    keep = output_columns >= 0
    selected = sub.data[keep]
    if np.iscomplexobj(selected) or not np.isfinite(selected).all() or np.any(selected < 0):
        return None
    # Dense CSR conversion adds to +0, including explicitly stored negative zero.
    keep &= sub.data != 0
    row_ids, output_columns = row_ids[keep], output_columns[keep]
    values = sub.data[keep].astype(np.float32)
    # Keep the original division dtype and in-place float32 rounding before log1p.
    values *= scale[row_ids]
    np.log1p(values, out=values)
    output = np.zeros((len(ids), metadata['n_genes']), np.float16)
    output.ravel()[row_ids * metadata['n_genes'] + output_columns] = values.astype(np.float16)
    return output


def read_expression(original, start, stop):
    """Read expression in original row order, falling back for unsupported slices."""
    reader = getattr(original, 'reader', None)
    if not hasattr(reader, 'fast_metadata') or getattr(original, 'kind', None) != 'expression':
        return original[start:stop]
    try:
        start, stop = integer_index(start), integer_index(stop)
    except TypeError:
        return original[start:stop]
    if not 0 <= start <= stop <= original.shape[0]:
        return original[start:stop]
    pieces, covered_until = [], start
    for record in original.rows:
        lo, hi = max(start, record['start']), min(stop, record['stop'])
        if hi <= lo:
            continue
        if lo != covered_until:
            return original[start:stop]
        section = record['section']
        metadata = reader.fast_metadata(section)
        if not metadata['eligible']:
            return original[start:stop]
        ids = record['indices'][lo-record['start']:hi-record['start']]
        block = sparse_expression_block(reader.get(section), ids, metadata)
        if block is None:
            return original[start:stop]
        pieces.append((lo-start, hi-start, block))
        covered_until = hi
    if covered_until != stop:
        raise AssertionError('Requested slice is not fully covered by original section rows')
    if len(pieces) == 1:
        return pieces[0][2]
    output = np.empty((stop-start, original.shape[1]), np.float16)
    for lo, hi, block in pieces:
        output[lo:hi] = block
    return output


def _validated_group(split, group):
    group = tuple(group)
    if not group:
        raise ValueError('Expected one or more nonempty original chunks')
    if (len(split.embedding.shape) != 2 or len(split.expression.shape) != 2
            or split.embedding.shape[0] != split.expression.shape[0]):
        raise ValueError('Embedding and expression must be matrices with matching row counts')
    result = []
    for record in group:
        try:
            start, stop, index = record
        except (TypeError, ValueError) as exc:
            raise ValueError('Each chunk must contain start, stop and slice index') from exc
        start = _integer(start, 'chunk start', 0)
        stop = _integer(stop, 'chunk stop', 0)
        index = _integer(index, 'slice index', 0)
        if stop <= start or stop > split.embedding.shape[0]:
            raise ValueError('Each chunk must be nonempty and within split row bounds')
        result.append((start, stop, index))
    return tuple(result)


class ThreadedBatchPreparer:
    """Prepare float16 chunks in stable order with serialized preparation and close."""

    def __init__(self, workers=4, pin_memory=True, combine='concatenate'):
        self.workers = _integer(workers, 'workers', 1)
        if combine not in ('concatenate', 'preallocate'):
            raise ValueError('combine must be concatenate or preallocate')
        self.pin_memory, self.combine = bool(pin_memory), combine
        self._lock, self._closed = Lock(), False
        self.executor = ThreadPoolExecutor(max_workers=self.workers,
                                           thread_name_prefix='decoder_chunk')

    @staticmethod
    def _expression(original, start, stop):
        return original[start:stop]

    def _chunk(self, split, record):
        start, stop, _ = record
        q = split.embedding[start:stop]
        x = self._expression(split.expression, start, stop)
        if q.dtype != np.float16 or x.dtype != np.float16:
            raise AssertionError('Original decoder inputs must be float16')
        if (q.shape != (stop-start, split.embedding.shape[1])
                or x.shape != (stop-start, split.expression.shape[1])):
            raise ValueError('Reader returned a chunk with unexpected shape')
        return q, x

    def _scheduled_group(self, group):
        return group

    def _map(self, function, items):
        futures = []
        try:
            for item in items:
                futures.append(self.executor.submit(function, item))
            return [future.result() for future in futures]
        finally:
            # A failed chunk must not leave sibling tasks reading or writing a batch.
            for future in futures:
                future.cancel()
            wait(futures)

    def prepare_batch(self, split, group):
        with self._lock:
            if self._closed:
                raise RuntimeError(f'{type(self).__name__} is closed')
            original_group = _validated_group(split, group)
            lengths = [stop-start for start, stop, _ in original_group]
            indices = [index for _, _, index in original_group]
            scheduled = self._scheduled_group(original_group)
            if self.combine == 'concatenate':
                chunks = self._map(lambda record: self._chunk(split, record), scheduled)
                q = torch.from_numpy(np.concatenate([item[0] for item in chunks]))
                x = torch.from_numpy(np.concatenate([item[1] for item in chunks]))
                if self.pin_memory:
                    q, x = q.pin_memory(), x.pin_memory()
            else:
                q = torch.empty((sum(lengths), split.embedding.shape[1]), dtype=torch.float16,
                                pin_memory=self.pin_memory)
                x = torch.empty((sum(lengths), split.expression.shape[1]), dtype=torch.float16,
                                pin_memory=self.pin_memory)
                q_array, x_array = q.numpy(), x.numpy()
                offsets = np.r_[0, np.cumsum([stop-start for start, stop, _ in scheduled])]

                def fill(item):
                    index, record = item
                    q_chunk, x_chunk = self._chunk(split, record)
                    lo, hi = int(offsets[index]), int(offsets[index+1])
                    np.copyto(q_array[lo:hi], q_chunk, casting='no')
                    np.copyto(x_array[lo:hi], x_chunk, casting='no')

                self._map(fill, enumerate(scheduled))
            return q, x, lengths, indices

    __call__ = prepare_batch

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.executor.shutdown(wait=True, cancel_futures=False)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class SparseBatchPreparer(ThreadedBatchPreparer):
    """Optimize eligible sparse values while preserving original loss boundaries."""

    def __init__(self, workers=4, pin_memory=True, combine='concatenate', subchunk_rows=None):
        self.subchunk_rows = (None if subchunk_rows is None
                              else _integer(subchunk_rows, 'subchunk_rows', 1))
        super().__init__(workers=workers, pin_memory=pin_memory, combine=combine)

    _expression = staticmethod(read_expression)

    def _scheduled_group(self, group):
        if self.subchunk_rows is None:
            return group
        return tuple((lo, min(lo+self.subchunk_rows, stop), index)
                     for start, stop, index in group
                     for lo in range(start, stop, self.subchunk_rows))


def original_cpu_batch(split, group):
    """Prepare the original ordered batch without requiring pinned CPU memory."""
    group = tuple(group)
    q = np.concatenate([split.embedding[start:stop] for start, stop, _ in group])
    x = np.concatenate([split.expression[start:stop] for start, stop, _ in group])
    return (torch.from_numpy(q), torch.from_numpy(x),
            [stop-start for start, stop, _ in group], [index for _, _, index in group])
