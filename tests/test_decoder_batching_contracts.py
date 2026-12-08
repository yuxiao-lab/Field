from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from field.training import batch, fast_batch
from field.training.batching import (
    PreloadedSectionReader,
    SparsePreloadedSectionReader,
    SparseBatchPreparer,
    ThreadedBatchPreparer,
    build_section_metadata,
    original_cpu_batch,
    read_expression,
)
from field.training.reader import LazyArray


class Reader:
    def __init__(self, sections):
        self.sections = sections
        self.genes = np.arange(len(next(iter(sections.values()))['columns']))

    def get(self, section):
        return self.sections[section]

    def fast_metadata(self, section):
        return build_section_metadata(self.get(section), len(self.genes))


class CountingLazyArray(LazyArray):
    def __init__(self, *args):
        super().__init__(*args)
        self.reads = 0

    def __getitem__(self, item):
        self.reads += 1
        return super().__getitem__(item)


def section(count_dtype=np.float64, library_dtype=np.float64):
    raw = np.array([[0, 2, 1, 0, 4], [1, 0, 7, 0, 2], [0, 0, 0, 0, 0],
                    [0, 1, 3, 4, 0], [8, 0, 1, 0, 2], [1, 5, 0, 6, 0]], dtype=count_dtype)
    raw[0, 0] = -0.0
    counts = sparse.csr_matrix((raw.ravel(), np.tile(np.arange(5), 6), np.arange(0, 31, 5)), shape=raw.shape)
    return dict(counts=counts, columns=np.array([4, -1, 0, 3, 1]),
                library_size=(raw.sum(axis=1) + .25).astype(library_dtype),
                embedding=np.random.default_rng(12).normal(size=(6, 512)).astype(np.float32))


def expression(data, indices=None):
    indices = np.array([5, 2, 0, 5, 1]) if indices is None else np.asarray(indices)
    rows = [dict(section='a', start=0, stop=len(indices), indices=indices)]
    return CountingLazyArray(rows, Reader({'a': data}), 'expression')


def split_fixture():
    sections = {'a': section(), 'b': section(library_dtype=np.float32)}
    sections['b']['columns'] = np.array([0, 3, 1, -1, 4])
    rows = [dict(section='a', start=0, stop=4, indices=np.array([4, 1, 1, 0])),
            dict(section='b', start=4, stop=9, indices=np.array([2, 5, 0, 4, 1]))]
    reader = Reader(sections)
    return SimpleNamespace(embedding=LazyArray(rows, reader, 'embedding'),
                           expression=LazyArray(rows, reader, 'expression'))


def assert_bits_equal(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint16), np.asarray(expected).view(np.uint16))


def test_old_imports_export_the_same_general_and_sparse_implementations():
    assert batch.FastBatchPreparer is ThreadedBatchPreparer
    assert batch.PreloadedSectionReader is PreloadedSectionReader
    assert fast_batch.FastBatchPreparer is SparseBatchPreparer
    assert fast_batch.PreloadedSectionReader is SparsePreloadedSectionReader
    assert batch.original_cpu_batch is fast_batch.original_cpu_batch is original_cpu_batch


@pytest.mark.parametrize('count_dtype', [np.int32, np.float32, np.float64])
@pytest.mark.parametrize('library_dtype', [np.float32, np.float64])
def test_sparse_rounding_preserves_row_order_missing_genes_and_explicit_zero(count_dtype, library_dtype):
    original = expression(section(count_dtype, library_dtype))
    actual = read_expression(original, 0, len(original))
    assert original.reads == 0
    assert_bits_equal(actual, original[:])
    assert not np.signbit(actual[2, 2])


@pytest.mark.parametrize('case', ['csc', 'duplicate_columns', 'noncanonical', 'zero_library',
                                  'negative_library', 'infinite_library', 'nan_library',
                                  'negative_counts', 'infinite_counts'])
def test_unsupported_sparse_cases_use_exact_original_fallback(case):
    data = section()
    if case == 'csc':
        data['counts'] = data['counts'].tocsc()
    elif case == 'duplicate_columns':
        data['columns'][2] = data['columns'][0]
    elif case == 'noncanonical':
        data['counts'] = sparse.csr_matrix((np.array([1., 2.]), np.array([0, 0]),
                                           np.array([0, 2, 2, 2, 2, 2, 2])), shape=(6, 5))
    elif case.endswith('_library'):
        data['library_size'][0] = {'zero_library': 0., 'negative_library': -1.,
                                  'infinite_library': np.inf, 'nan_library': np.nan}[case]
    else:
        data['counts'].data[0] = -1. if case == 'negative_counts' else np.inf
    original = expression(data, np.arange(6))
    with np.errstate(all='ignore'):
        actual = read_expression(original, 0, len(original))
        assert original.reads == 1
        assert_bits_equal(actual, original[:])


@pytest.mark.parametrize('start,stop', [(-3, 9), (0, 99), (8, 3), (None, None), (0, 0)])
def test_nonstandard_slices_preserve_original_lazy_semantics(start, stop):
    original = expression(section())
    assert_bits_equal(read_expression(original, start, stop), original[start:stop])


@pytest.mark.parametrize('preparer_cls,subchunk_rows', [(ThreadedBatchPreparer, None),
                                                      (SparseBatchPreparer, None),
                                                      (SparseBatchPreparer, 2)])
@pytest.mark.parametrize('combine', ['concatenate', 'preallocate'])
def test_all_preparation_modes_preserve_complete_original_batches(preparer_cls, combine, subchunk_rows):
    split = split_fixture()
    group = [(3, 8, 1), (0, 3, 0), (8, 9, 1)]
    expected = original_cpu_batch(split, group)
    kwargs = dict(workers=3, pin_memory=False, combine=combine)
    if preparer_cls is SparseBatchPreparer:
        kwargs['subchunk_rows'] = subchunk_rows
    with preparer_cls(**kwargs) as preparer:
        actual = preparer(split, iter(group))
    assert actual[2:] == expected[2:]
    assert_bits_equal(actual[0].numpy(), expected[0].numpy())
    assert_bits_equal(actual[1].numpy(), expected[1].numpy())


@pytest.mark.parametrize('kwargs', [dict(workers=0), dict(workers=1.5), dict(workers=True),
                                   dict(subchunk_rows=0), dict(subchunk_rows=.5),
                                   dict(subchunk_rows=2.5), dict(subchunk_rows=True)])
def test_invalid_options_fail_before_allocating_executor(kwargs, monkeypatch):
    def unexpected_executor(*args, **kwargs):
        pytest.fail('Invalid configuration allocated an executor')
    monkeypatch.setattr('field.training.batching.ThreadPoolExecutor', unexpected_executor)
    with pytest.raises(ValueError):
        SparseBatchPreparer(pin_memory=False, **kwargs)


@pytest.mark.parametrize('group', [[], [(2, 2, 0)], [(3, 1, 0)], [(-1, 2, 0)],
                                  [(8, 10, 0)], [(0., 2, 0)], [(0, 2, -1)],
                                  [(0, 3, 0), (4, 4, 1)]])
@pytest.mark.parametrize('subchunk_rows', [None, 2])
def test_invalid_original_chunks_cannot_be_discarded_or_broadcast(group, subchunk_rows):
    with SparseBatchPreparer(workers=2, pin_memory=False, combine='preallocate',
                            subchunk_rows=subchunk_rows) as preparer:
        with pytest.raises(ValueError):
            preparer(split_fixture(), group)


@pytest.mark.parametrize('combine', ['concatenate', 'preallocate'])
def test_reader_shape_mismatch_never_broadcasts_into_a_batch(combine):
    class TruncatedArray:
        shape = (3, 2)

        def __getitem__(self, item):
            return np.ones((1, 2), dtype=np.float16)

    split = SimpleNamespace(embedding=TruncatedArray(), expression=TruncatedArray())
    with ThreadedBatchPreparer(workers=1, pin_memory=False, combine=combine) as preparer:
        with pytest.raises(ValueError, match='unexpected shape'):
            preparer(split, [(0, 3, 0)])


def test_failed_batch_waits_for_running_workers_and_can_be_reused():
    sibling_started, failure_started, release_sibling, sibling_finished = Event(), Event(), Event(), Event()
    split = SimpleNamespace(embedding=np.zeros((2, 2), np.float16), expression=np.zeros((2, 3), np.float16))

    class FailingPreparer(ThreadedBatchPreparer):
        def _chunk(self, split, record):
            if record[0] == 0:
                assert sibling_started.wait(5)
                failure_started.set()
                raise RuntimeError('reader failure')
            sibling_started.set()
            try:
                assert release_sibling.wait(5)
                return super()._chunk(split, record)
            finally:
                sibling_finished.set()

    preparer = FailingPreparer(workers=2, pin_memory=False, combine='preallocate')
    try:
        with ThreadPoolExecutor(max_workers=1) as caller:
            result = caller.submit(preparer, split, [(0, 1, 0), (1, 2, 0)])
            assert failure_started.wait(5)
            try:
                with pytest.raises(FutureTimeoutError):
                    result.result(timeout=.1)
            finally:
                release_sibling.set()
            with pytest.raises(RuntimeError, match='reader failure'):
                result.result(timeout=5)
            assert sibling_finished.is_set()
        actual = preparer(split, [(1, 2, 0)])
        assert actual[2:] == ([1], [0])
    finally:
        release_sibling.set()
        preparer.close()
    preparer.close()
    with pytest.raises(RuntimeError, match='closed'):
        preparer(split, [(1, 2, 0)])


def test_close_waits_for_an_inflight_preparation():
    started, release, close_started = Event(), Event(), Event()
    split = SimpleNamespace(embedding=np.zeros((2, 2), np.float16), expression=np.zeros((2, 3), np.float16))

    class PausingPreparer(ThreadedBatchPreparer):
        def _chunk(self, split, record):
            started.set()
            assert release.wait(5)
            return super()._chunk(split, record)

    preparer = PausingPreparer(workers=1, pin_memory=False)

    def close():
        close_started.set()
        preparer.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as caller:
            result = caller.submit(preparer, split, [(0, 2, 0)])
            assert started.wait(5)
            closing = caller.submit(close)
            assert close_started.wait(5)
            try:
                with pytest.raises(FutureTimeoutError):
                    closing.result(timeout=.1)
            finally:
                release.set()
            assert result.result(timeout=5)[2:] == ([2], [0])
            closing.result(timeout=5)
        with pytest.raises(RuntimeError, match='closed'):
            preparer(split, [(0, 2, 0)])
    finally:
        release.set()
        preparer.close()


def test_preloaded_sections_are_read_once_and_metadata_is_immutable(tmp_path):
    data = section()
    for array in (data['embedding'], data['library_size'], data['counts'].data,
                  data['counts'].indices, data['counts'].indptr):
        array.flags.writeable = False
    calls = []

    class ReferenceReader:
        def __init__(self, root, genes, max_sections):
            self.mmap_root = tmp_path
            assert max_sections == 1

        def get(self, name):
            calls.append(name)
            return data

        def paths(self, name):
            return tmp_path / name

    reader = SparsePreloadedSectionReader(tmp_path, ['a', 'b', 'c', 'd', 'e'],
                                          ['section', 'section'], ReferenceReader)
    assert calls == ['section']
    assert reader.paths('section') == tmp_path / 'section'
    assert reader.get('section') is reader.get('section')
    with pytest.raises(TypeError):
        reader.get('section')['columns'] = np.zeros(5)
    with pytest.raises(ValueError):
        reader.get('section')['columns'][0] = 0
    with pytest.raises(ValueError):
        reader.fast_metadata('section')['native_to_global'][0] = 0
    with pytest.raises(KeyError, match='not explicitly preloaded'):
        reader.get('unknown')
    assert calls == ['section']
