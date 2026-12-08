import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from field.training import cache_io
from field.training.cache_io import convert_mmap, identity
from field.training.decoder_math import ResidentSplit
from field.training.reader import LazyArray, SectionReader, load_split, read_mmap_section


def resources(tmp_path, eligible=None, zero_counts=False):
    root = tmp_path / 'project'
    source_dir = root / 'data/cache/sections'
    source_dir.mkdir(parents=True)
    base = tmp_path / 'mmap'
    raw = np.zeros((4, 3), np.float64) if zero_counts else np.array([[1., 0., 2.], [0., 4., 1.],
                                                                   [0., 0., 0.], [2., 3., 0.]])
    arrays = dict(genes=np.array(['g0', 'g1', 'g2']),
                  embedding=np.arange(4 * 512, dtype=np.float32).reshape(4, 512) / 100,
                  library_size=raw.sum(axis=1).astype(np.float32) + .5,
                  eligible=np.array([True, False, True, True]) if eligible is None else eligible,
                  spatial=np.arange(8, dtype=np.float32).reshape(4, 2))
    source = source_dir / 'a.npz'
    np.savez(source, **arrays)
    source_csr = source_dir / 'a.counts.npz'
    sparse.save_npz(source_csr, sparse.csr_matrix(raw))
    array_path = convert_mmap(source, base, 'arrays')
    csr_path = convert_mmap(source_csr, base, 'csr')
    (root / 'PLAN.json').write_text(json.dumps(dict(decoder_mmap_root=str(base))))
    (root / 'sections.json').write_text(json.dumps([dict(section='a', split='train')]))
    return SimpleNamespace(root=root, base=base, source=source, source_csr=source_csr,
                           array_path=array_path, csr_path=csr_path, arrays=arrays, raw=raw,
                           genes=np.array(['g2', 'missing', 'g0']))


def audit_edit(directory, change):
    path = directory / 'COMPLETE.json'
    audit = json.loads(path.read_text())
    change(audit)
    path.write_text(json.dumps(audit))


def rewrite_array(directory, name, value, update_audit=False):
    np.save(directory / (name + '.npy'), value, allow_pickle=False)
    if update_audit:
        audit_edit(directory, lambda audit: audit['arrays'].__setitem__(name,
                   dict(shape=list(value.shape), dtype=value.dtype.str, sha256=cache_io._digest(value))))


def test_source_identity_contract_is_unchanged(tmp_path):
    path = tmp_path / 'source'
    path.write_bytes(b'source')
    key, record = identity(path)
    stat = path.stat()
    expected = dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    assert record == expected
    assert key == hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize('shape', [(0,), (0, 3), (3, 0), (1, 0, 2), (3, 4)])
def test_conversion_preserves_empty_and_fortran_array_bytes(tmp_path, shape):
    value = np.asfortranarray(np.arange(np.prod(shape), dtype=np.float32).reshape(shape))
    source = tmp_path / 'arrays.npz'
    np.savez(source, value=value)
    destination = convert_mmap(source, tmp_path / 'mmap', 'arrays')
    loaded = np.load(destination / 'value.npy', mmap_mode='r')
    assert loaded.shape == value.shape and loaded.dtype == value.dtype
    assert loaded.tobytes(order='C') == value.tobytes(order='C')
    recorded = json.loads((destination / 'COMPLETE.json').read_text())['arrays']['value']['sha256']
    assert recorded == hashlib.sha256(value.tobytes(order='C')).hexdigest()
    assert convert_mmap(source, tmp_path / 'mmap', 'arrays') == destination


@pytest.mark.parametrize('zero_counts', [False, True])
def test_mmap_reader_preserves_original_values_order_and_readonly_storage(tmp_path, zero_counts):
    fixture = resources(tmp_path, zero_counts=zero_counts)
    reader = SectionReader(fixture.root, fixture.genes)
    data = reader.get('a')
    assert reader.get('a') is data
    for value in (data['embedding'], data['library_size'], data['counts'].data,
                  data['counts'].indices, data['counts'].indptr):
        assert not value.flags.writeable
    split = load_split(fixture.root, 'train', fixture.genes, SimpleNamespace(ResidentSplit=ResidentSplit), reader)
    ids = np.array([0, 2, 3])
    expected = fixture.raw[ids][:, [2, 0]].astype(np.float32)
    expected *= 10000 / fixture.arrays['library_size'][ids, None]
    np.log1p(expected, out=expected)
    panel = np.zeros((3, 3), np.float16)
    panel[:, [0, 2]] = expected
    np.testing.assert_array_equal(split.expression[:].view(np.uint16), panel.view(np.uint16))
    np.testing.assert_array_equal(split.embedding[:], fixture.arrays['embedding'][ids].astype(np.float16))
    assert split.ranges == [dict(sample_id='a', start=0, stop=3, n_cells=3)]


@pytest.mark.parametrize('target', ['embedding', 'library_size', 'genes', 'data', 'indices', 'indptr', 'shape'])
def test_recorded_hash_corruption_is_rejected_on_open(tmp_path, target):
    fixture = resources(tmp_path)
    directory = fixture.csr_path if target in ('data', 'indices', 'indptr', 'shape') else fixture.array_path
    value = np.load(directory / (target + '.npy')).copy()
    value.flat[0] = 'x0' if target == 'genes' else value.flat[0] + 1
    rewrite_array(directory, target, value)
    with pytest.raises(ValueError, match='SHA256'):
        SectionReader(fixture.root, fixture.genes).get('a')


def test_existing_conversion_does_not_trust_complete_after_payload_corruption(tmp_path):
    fixture = resources(tmp_path)
    value = fixture.arrays['embedding'].copy()
    value[0, 0] += 1
    rewrite_array(fixture.array_path, 'embedding', value)
    with pytest.raises(ValueError, match='SHA256'):
        convert_mmap(fixture.source, fixture.base, 'arrays')


def test_hashes_are_reused_until_file_stat_changes_even_with_restored_mtime(tmp_path, monkeypatch):
    fixture = resources(tmp_path)
    calls = []
    original_digest = cache_io._digest

    def digest(value):
        calls.append(Path(value.filename).name)
        return original_digest(value)

    monkeypatch.setattr(cache_io, '_digest', digest)
    SectionReader(fixture.root, fixture.genes).get('a')
    assert len(calls) == 7
    SectionReader(fixture.root, fixture.genes).get('a')
    read_mmap_section(fixture.root, 'a', ['embedding'])
    assert len(calls) == 7
    path = fixture.array_path / 'embedding.npy'
    before = path.stat()
    value = np.load(path, mmap_mode='r+')
    value[0, 0] += 1
    value.flush()
    del value
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match='SHA256'):
        read_mmap_section(fixture.root, 'a', ['embedding'])
    assert len(calls) == 8


@pytest.mark.parametrize('change', ['shape', 'dtype', 'invalid_hash', 'missing_metadata'])
def test_mmap_metadata_is_enforced(tmp_path, change):
    fixture = resources(tmp_path)
    def alter(audit):
        entry = audit['arrays']['embedding']
        if change == 'shape': entry['shape'] = [2, 1024]
        elif change == 'dtype': entry['dtype'] = '<f8'
        elif change == 'invalid_hash': entry['sha256'] = None
        else: del audit['arrays']['embedding']
    audit_edit(fixture.array_path, alter)
    with pytest.raises(ValueError):
        SectionReader(fixture.root, fixture.genes).get('a')


def test_legacy_audits_without_hashes_are_read_without_rewriting(tmp_path):
    fixture = resources(tmp_path)
    for directory in (fixture.array_path, fixture.csr_path):
        def legacy(audit):
            audit.pop('kind')
            for entry in audit['arrays'].values(): entry.pop('sha256')
        audit_edit(directory, legacy)
    before = [(directory / 'COMPLETE.json').read_bytes() for directory in (fixture.array_path, fixture.csr_path)]
    SectionReader(fixture.root, fixture.genes).get('a')
    convert_mmap(fixture.source, fixture.base, 'arrays')
    assert [(directory / 'COMPLETE.json').read_bytes() for directory in (fixture.array_path, fixture.csr_path)] == before
    rewrite_array(fixture.array_path, 'embedding', fixture.arrays['embedding'].astype(np.float64))
    with pytest.raises(ValueError, match='shape or dtype'):
        SectionReader(fixture.root, fixture.genes).get('a')


@pytest.mark.parametrize('legacy_missing_key', [False, True])
def test_npz_fallback_only_applies_to_undeclared_legacy_arrays(tmp_path, legacy_missing_key):
    fixture = resources(tmp_path)
    (fixture.array_path / 'spatial.npy').unlink()
    if legacy_missing_key:
        audit_edit(fixture.array_path, lambda audit: audit['arrays'].pop('spatial'))
        value = read_mmap_section(fixture.root, 'a', ['spatial'])['spatial']
        np.testing.assert_array_equal(value, fixture.arrays['spatial'])
        assert not value.flags.writeable
    else:
        with pytest.raises(FileNotFoundError):
            read_mmap_section(fixture.root, 'a', ['spatial'])


@pytest.mark.parametrize('change', ['source', 'unverified'])
def test_invalid_completion_record_is_rejected(tmp_path, change):
    fixture = resources(tmp_path)
    def alter(audit):
        if change == 'source': audit['source']['size'] += 1
        else: audit['bitwise_verified'] = False
    audit_edit(fixture.array_path, alter)
    with pytest.raises(ValueError):
        SectionReader(fixture.root, fixture.genes).get('a')
    with pytest.raises(ValueError):
        read_mmap_section(fixture.root, 'a', ['embedding'])


@pytest.mark.parametrize('eligible', [np.array([0, 1, 1, 0]), np.array([True, False]),
                                     np.ones((4, 1), bool), np.zeros(4, bool)])
def test_eligibility_requires_boolean_one_per_cell_and_nonempty_selection(tmp_path, eligible):
    fixture = resources(tmp_path, eligible=eligible)
    with pytest.raises(ValueError, match='eligib'):
        load_split(fixture.root, 'train', fixture.genes, SimpleNamespace(ResidentSplit=ResidentSplit))


@pytest.mark.parametrize('change', ['indptr_start', 'indptr_end', 'indptr_order', 'column_outside',
                                  'float_indices', 'bad_shape'])
def test_valid_hash_does_not_hide_invalid_csr_structure(tmp_path, change):
    fixture = resources(tmp_path)
    target = 'indptr' if change.startswith('indptr') else ('shape' if change == 'bad_shape' else 'indices')
    value = np.load(fixture.csr_path / (target + '.npy')).copy()
    if change == 'indptr_start': value[0] = 1
    elif change == 'indptr_end': value[-1] -= 1
    elif change == 'indptr_order': value[2] = value[1] - 1
    elif change == 'column_outside': value[0] = 3
    elif change == 'float_indices': value = value.astype(np.float64)
    else: value[0] = -1
    rewrite_array(fixture.csr_path, target, value, update_audit=True)
    with pytest.raises(ValueError, match='CSR'):
        SectionReader(fixture.root, fixture.genes).get('a')


def lazy_reader():
    data = dict(embedding=np.arange(4 * 512, dtype=np.float32).reshape(4, 512),
                counts=sparse.eye(4, format='csr'), columns=np.arange(4), library_size=np.ones(4))
    return SimpleNamespace(genes=np.arange(4), get=lambda section: data)


@pytest.mark.parametrize('rows', [
    [dict(section='a', start=1, stop=3, indices=np.array([0, 1]))],
    [dict(section='a', start=0, stop=3, indices=np.array([0, 1]))],
    [dict(section='a', start=0, stop=1, indices=np.array([-1]))],
    [dict(section='a', start=0, stop=1, indices=np.array([1.5]))],
    [dict(section='a', start=0, stop=1, indices=np.array([[1]]))],
    [dict(section='a', start=0, stop=2, indices=np.array([0, 1])),
     dict(section='b', start=1, stop=3, indices=np.array([2, 3]))],
])
def test_lazy_row_layout_rejects_gaps_overlap_or_invalid_indices(rows):
    with pytest.raises(ValueError):
        LazyArray(rows, lazy_reader(), 'expression')


@pytest.mark.parametrize('change', ['gap', 'truncated_indices', 'outside', 'negative'])
def test_mutated_lazy_rows_cannot_return_uninitialized_or_wrong_cells(change):
    rows = [dict(section='a', start=0, stop=4, indices=np.arange(4))]
    original = LazyArray(rows, lazy_reader(), 'expression')
    if change == 'gap': original.rows[0]['stop'] = 3
    elif change == 'truncated_indices': original.rows[0]['indices'] = np.array([0, 1])
    elif change == 'outside': original.rows[0]['indices'][3] = 4
    else: original.rows[0]['indices'][0] = -1
    with pytest.raises((ValueError, IndexError)):
        original[:]


def test_lazy_rows_keep_repeated_and_reversed_selection_and_slice_semantics():
    reader = lazy_reader()
    indices = np.array([3, 1, 1, 0])
    original = LazyArray([dict(section='a', start=0, stop=4, indices=indices)], reader, 'embedding')
    expected = reader.get('a')['embedding'][indices].astype(np.float16)
    for item in (slice(None), slice(-2, None), slice(1, 99), slice(3, 1)):
        np.testing.assert_array_equal(original[item], expected[item])


@pytest.mark.parametrize('target,value', [
    ('embedding', np.zeros((4, 1), np.float32)),
    ('embedding', np.zeros(4, np.float32)),
    ('embedding', np.array(0, np.float32)),
    ('library_size', np.ones((4, 1), np.float32)),
    ('genes', np.array(['g0', 'g1'])),
    ('genes', np.array(['g0', 'g0', 'g2'])),
])
def test_valid_hash_does_not_hide_inconsistent_section_dimensions(tmp_path, target, value):
    fixture = resources(tmp_path)
    rewrite_array(fixture.array_path, target, value, update_audit=True)
    with pytest.raises(ValueError):
        SectionReader(fixture.root, fixture.genes).get('a')
    if target == 'embedding':
        with pytest.raises(ValueError, match='512 columns'):
            load_split(fixture.root, 'train', fixture.genes, SimpleNamespace(ResidentSplit=ResidentSplit))


def test_noncanonical_csr_is_preserved_without_summing_duplicates(tmp_path):
    fixture = resources(tmp_path)
    source = sparse.csr_matrix((np.array([2., 1., 4.]), np.array([0, 0, 2]),
                                np.array([0, 2, 3, 3, 3])), shape=(4, 3))
    sparse.save_npz(fixture.source_csr, source)
    convert_mmap(fixture.source_csr, fixture.base, 'csr')
    actual = SectionReader(fixture.root, fixture.genes).get('a')['counts']
    assert not actual.has_canonical_format
    for name in ('data', 'indices', 'indptr'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(source, name))
