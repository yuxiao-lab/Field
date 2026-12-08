"""Encoder input and output contracts using synthetic local resources."""
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from field.encoder import (
    align_human_counts,
    embed_source,
    fit_technology_mean,
    validate_source_embedding,
)
from field.encoder.tokenization import _tokenize
from test_encoder_resources import resources


@pytest.fixture
def frozen_models(monkeypatch):
    import torch
    import transformers

    created = []

    class FrozenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.calls = []

        def get_embeddings(self, *, input_ids, attention_mask, layer, with_context):
            assert not self.training
            assert not self.weight.requires_grad
            assert not torch.is_grad_enabled()
            assert layer == -1 and with_context is False
            self.calls.append((input_ids.cpu().clone(), attention_mask.cpu().clone()))
            # The output distinguishes ranked sequences as well as rows.
            positions = torch.arange(input_ids.shape[1], device=input_ids.device) + 1
            values = (input_ids * positions).sum(1).float()
            return values[:, None].expand(-1, 512)

    def load_model(*args, **kwargs):
        assert kwargs == {'trust_remote_code': True, 'local_files_only': True}
        result = FrozenModel()
        created.append(result)
        return result

    monkeypatch.setattr(transformers.AutoModelForMaskedLM, 'from_pretrained', load_model)
    return created


def _source(values, names=('a', 'b', 'missing')):
    data = ad.AnnData(values)
    data.obs_names = [f'cell_{i}' for i in range(data.n_obs)][::-1]
    data.var_names = list(names)
    data.layers['count'] = data.X.copy()
    data.obsm['spatial'] = np.column_stack([
        np.arange(data.n_obs, dtype=np.float32) * 7,
        np.arange(data.n_obs, dtype=np.float32)[::-1] * 3,
    ])
    return data


def _embed(data, output, resources, **kwargs):
    options = dict(model_dir=resources['model'], ortholog_table=resources['ortholog'],
                   species='mouse', device='cpu', precision='float32')
    options.update(kwargs)
    return embed_source(data, output, **options)


@pytest.mark.parametrize('bad_count', [-1., 1.25, np.nan, np.inf])
@pytest.mark.parametrize('storage', ['dense', 'csr'])
def test_mouse_rejects_invalid_raw_counts_even_in_unmapped_columns(
        resources, frozen_models, tmp_path, bad_count, storage):
    values = np.array([[2., 1., bad_count]], dtype=np.float32)
    if storage == 'csr':
        values = sparse.csr_matrix(values)
    data = _source(values)
    output = tmp_path / 'invalid.npz'
    with pytest.raises(ValueError, match='raw|count|integer|finite'):
        _embed(data, output, resources)
    assert not output.exists()
    assert not output.with_suffix('.metadata.json').exists()
    assert not frozen_models, 'Invalid raw input should fail before loading the large checkpoint'


@pytest.mark.parametrize('storage', ['explicit_zero', 'unsorted_ties', 'duplicate_indices'])
def test_mouse_sparse_tokens_match_logical_dense_counts_without_mutation(storage):
    values, indices = {
        'explicit_zero': ([2., 2., 1., 0.], [0, 1, 2, 3]),
        'unsorted_ties': ([2., 2., 1.], [1, 0, 2]),
        'duplicate_indices': ([1., 1., 2., 1.], [0, 0, 1, 2]),
    }[storage]
    counts = sparse.csr_matrix((np.array(values), np.array(indices), np.array([0, len(values)])),
                               shape=(1, 4))
    before = (counts.data.copy(), counts.indices.copy(), counts.indptr.copy())
    tokens = np.arange(30, 34)
    expected = _tokenize(counts.toarray(), tokens, 1500)
    actual = _tokenize(counts, tokens, 1500)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result.numpy(), reference.numpy())
    for result, reference in zip((counts.data, counts.indices, counts.indptr), before):
        np.testing.assert_array_equal(result, reference)


def test_mouse_truncation_stable_ties_permuted_genes_and_empty_row():
    values = np.arange(1, 1701, dtype=np.float32)
    values[-2:] = 2000  # Equal maxima must retain source-column order.
    counts = np.vstack([values, np.zeros_like(values)])
    tokens = np.arange(30, 1730)
    expected_gene_tokens = tokens[np.argsort(-values, kind='stable')[:1497]]
    for matrix in [counts, sparse.csr_matrix(counts)]:
        ids, mask = _tokenize(matrix, tokens, 1500)
        np.testing.assert_array_equal(ids[0, 3:].numpy(), expected_gene_tokens)
        assert ids[0, 3:5].tolist() == [1728, 1729]
        assert mask.sum(1).tolist() == [1499, 2]
        assert ids[1, :3].tolist() == [6, 0, 4]
        assert np.count_nonzero(ids[1, 3:].numpy()) == 0
    # Untied expression is invariant to moving genes and their token IDs together.
    untied = np.arange(1, 1701, dtype=np.float32)[None, :]
    permutation = np.random.default_rng(72).permutation(1700)
    expected = _tokenize(untied, tokens, 1500)
    for matrix in [untied[:, permutation], sparse.csr_matrix(untied[:, permutation])]:
        actual = _tokenize(matrix, tokens[permutation], 1500)
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result.numpy(), reference.numpy())


def test_human_alignment_is_gene_order_invariant_and_preserves_source():
    values = np.array([[2, 3, 0, 9], [0, 1, 4, 2]], dtype=np.float32)
    names = np.array(['A', 'AliasA', 'B', 'missing'])
    records = [{'gene': name, 'token_id': token}
               for name, token in zip(names, [30, 30, 31, -1])]
    reference = align_human_counts(values, names, records, min_cells=1)
    permutation = np.array([3, 2, 0, 1])
    for counts in [values[:, permutation], sparse.csr_matrix(values[:, permutation])]:
        before = counts.copy()
        actual = align_human_counts(counts, names[permutation], records[::-1], min_cells=1)
        np.testing.assert_array_equal(actual.toarray(), reference.toarray())
        np.testing.assert_array_equal(counts.toarray() if sparse.issparse(counts) else counts,
                                      before.toarray() if sparse.issparse(before) else before)


def test_technology_mean_normalizes_duplicate_storage_without_mutating_source():
    counts = sparse.csr_matrix((np.array([1., 1., 2., 0., 3.]),
                                np.array([0, 0, 1, 2, 1]), np.array([0, 4, 5])),
                               shape=(2, 20310))
    before = (counts.data.copy(), counts.indices.copy(), counts.indptr.copy())
    mean, metadata = fit_technology_mean([('train', counts)], section_splits={'train': 'train'}, block_size=1)
    np.testing.assert_array_equal(mean[:3], [5000., 7500., 0.])
    assert metadata['fit_cell_counts'] == {'train': 2}
    for result, reference in zip((counts.data, counts.indices, counts.indptr), before):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize('batch_size', [True, 1.5, '2', 0, -1])
def test_embedding_batch_size_requires_positive_integer(resources, frozen_models, tmp_path, batch_size):
    data = _source(sparse.csr_matrix([[2., 1., 0.]]))
    with pytest.raises(ValueError, match='batch_size'):
        _embed(data, tmp_path / 'invalid_batch.npz', resources, batch_size=batch_size)
    assert not frozen_models


@pytest.mark.parametrize('max_length', [1500., True, 1499])
def test_embedding_sequence_length_requires_exact_integer(resources, frozen_models, tmp_path, max_length):
    data = _source(sparse.csr_matrix([[2., 1., 0.]]))
    with pytest.raises(ValueError, match='max_length'):
        _embed(data, tmp_path / 'invalid_length.npz', resources, max_length=max_length)
    assert not frozen_models


@pytest.mark.parametrize('precision', ['float16', 'bfloat16', 'invalid'])
def test_cpu_precision_rejected_before_model_load(resources, frozen_models, tmp_path, precision):
    data = _source(sparse.csr_matrix([[2., 1., 0.]]))
    with pytest.raises(ValueError, match='precision'):
        _embed(data, tmp_path / 'invalid_precision.npz', resources, precision=precision)
    assert not frozen_models


def test_backed_and_in_memory_embedding_preserve_rows_and_context_only_cells(
        resources, frozen_models, tmp_path):
    data = _source(sparse.csr_matrix([[2., 1., 0.], [0., 0., 7.], [1., 4., 0.]], dtype=np.float32))
    data.obs['annotation'] = ['first', 'empty_encoder', 'last']
    source_path = tmp_path / 'source.h5ad'
    data.write_h5ad(source_path)
    outputs = [tmp_path / 'memory.npz', tmp_path / 'backed.npz']
    for source, output, batch_size in [(data, outputs[0], 1), (source_path, outputs[1], 2)]:
        _embed(source, output, resources, batch_size=batch_size)
        with np.load(output, allow_pickle=False) as cache:
            assert cache['embedding'].dtype == np.float32
            assert cache['cell_id'].tolist() == data.obs_names.tolist()
            assert cache['obs_names'].tolist() == data.obs_names.tolist()
            assert cache['token_count'].tolist() == [2, 0, 2]
            assert cache['annotation'].tolist() == data.obs['annotation'].tolist()
            np.testing.assert_array_equal(cache['spatial'], data.obsm['spatial'])
        metadata = json.loads(output.with_suffix('.metadata.json').read_text())
        assert metadata['frozen_model'] is True and metadata['target_T2_used'] is False
        assert metadata['cell_ids_sha256'] == hashlib.sha256('\n'.join(data.obs_names).encode()).hexdigest()
        assert metadata['resource_sha256']
        backed = ad.read_h5ad(source_path, backed='r')
        try:
            validate_source_embedding(backed, output)
        finally:
            backed.file.close()
    with np.load(outputs[0]) as first, np.load(outputs[1]) as second:
        for key in first.files:
            np.testing.assert_array_equal(first[key], second[key])
    assert [len(model.calls) for model in frozen_models] == [3, 2]


@pytest.fixture
def cache_case(tmp_path):
    data = _source(sparse.csr_matrix([[2., 1., 0.], [1., 3., 0.]], dtype=np.float32))
    data.obsm['spatial'] = np.array([[100000., 200000.], [300000., 400000.]], dtype=np.float32)
    source = tmp_path / 'validate_source.h5ad'
    data.write_h5ad(source)
    backed = ad.read_h5ad(source, backed='r')
    arrays = dict(embedding=np.ones((2, 512), dtype=np.float32),
                  spatial=data.obsm['spatial'].copy(), cell_id=np.asarray(data.obs_names, dtype=str))
    try:
        yield backed, tmp_path / 'validate_cache.npz', arrays
    finally:
        backed.file.close()


def test_cache_xy_tolerance_is_absolute_at_large_coordinates(cache_case):
    data, output, arrays = cache_case
    arrays['spatial'][0, 0] += .5
    np.savez(output, **arrays)
    with pytest.raises(ValueError, match='XY|spatial|coordinate'):
        validate_source_embedding(data, output)


@pytest.mark.parametrize('change', ['reorder', 'id_shape', 'obs_names', 'nan_embedding', 'inf_spatial'])
def test_cache_rejects_identity_and_finite_value_corruption(cache_case, change):
    data, output, arrays = cache_case
    if change == 'reorder':
        arrays['cell_id'] = arrays['cell_id'][::-1]
    elif change == 'id_shape':
        arrays['cell_id'] = arrays['cell_id'][:, None]
    elif change == 'obs_names':
        arrays['obs_names'] = arrays['cell_id'][::-1]
    elif change == 'nan_embedding':
        arrays['embedding'][0, 0] = np.nan
    else:
        arrays['spatial'][0, 0] = np.inf
    np.savez(output, **arrays)
    with pytest.raises(ValueError):
        validate_source_embedding(data, output)


def test_legacy_cache_without_optional_alias_or_metadata_remains_valid(cache_case):
    data, output, arrays = cache_case
    np.savez(output, **arrays)
    actual_source, actual_cache = validate_source_embedding(data, output)
    assert actual_source == Path(data.filename).resolve()
    assert actual_cache == output.resolve()


def test_embedding_metadata_failure_leaves_no_partial_cache(resources, frozen_models, tmp_path, monkeypatch):
    import field.common.io as common_io

    def fail_metadata(*args, **kwargs):
        raise OSError('injected metadata failure')

    monkeypatch.setattr(common_io, 'dump_json', fail_metadata)
    output = tmp_path / 'transaction' / 'cache.npz'
    data = _source(sparse.csr_matrix([[2., 1., 0.]]))
    with pytest.raises(OSError, match='injected metadata failure'):
        _embed(data, output, resources)
    assert not output.exists(), 'Failed metadata write must not publish an unusable NPZ'
    assert not output.with_suffix('.metadata.json').exists()
    assert not list(output.parent.iterdir()), 'Failed cache transaction must clean temporary files'


@pytest.mark.parametrize('existing', ['npz', 'metadata'])
def test_embedding_never_replaces_existing_cache_artifact(
        resources, frozen_models, tmp_path, existing):
    output = tmp_path / 'existing.npz'
    occupied = output if existing == 'npz' else output.with_suffix('.metadata.json')
    occupied.write_bytes(b'preserve-existing-content')
    data = _source(sparse.csr_matrix([[2., 1., 0.]]))
    with pytest.raises(FileExistsError):
        _embed(data, output, resources)
    assert occupied.read_bytes() == b'preserve-existing-content'
    assert not frozen_models


@pytest.mark.parametrize('change', ['raw_count', 'gene_name', 'cache_embedding'])
def test_new_cache_integrity_rejects_changed_content(
        resources, frozen_models, tmp_path, change):
    data = _source(sparse.csr_matrix([[2., 1., 7.], [1., 4., 0.]], dtype=np.float32))
    source_path = tmp_path / 'content_source.h5ad'
    data.write_h5ad(source_path)
    output = tmp_path / 'content_cache.npz'
    _embed(source_path, output, resources)
    metadata = json.loads(output.with_suffix('.metadata.json').read_text())
    assert isinstance(metadata.get('source_content_sha256'), str)
    assert len(metadata['source_content_sha256']) == 64
    if change == 'raw_count':
        # Even an unmapped gene belongs to the selected raw-count resource.
        data.layers['count'][0, 2] += 1
        data.write_h5ad(source_path)
    elif change == 'gene_name':
        data.var_names = ['changed_gene', 'b', 'missing']
        data.write_h5ad(source_path)
    else:
        with np.load(output, allow_pickle=False) as cache:
            arrays = {name: cache[name].copy() for name in cache.files}
        arrays['embedding'][0, 0] += 1
        np.savez(output, **arrays)
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        with pytest.raises(ValueError):
            validate_source_embedding(backed, output)
    finally:
        backed.file.close()


@pytest.mark.parametrize('count_layer', ['count', None])
def test_cache_identity_uses_only_selected_count_layer(
        resources, frozen_models, tmp_path, count_layer):
    data = _source(sparse.csr_matrix([[2., 1., 7.], [1., 4., 0.]], dtype=np.float32))
    data.layers['unselected'] = data.X.copy()
    source_path = tmp_path / 'layer_source.h5ad'
    data.write_h5ad(source_path)
    output = tmp_path / 'layer_cache.npz'
    _embed(source_path, output, resources, count_layer=count_layer)
    if count_layer == 'count':
        data.X[0, 0] += 100
    else:
        data.layers['count'][0, 0] += 100
    data.layers['unselected'][0, 0] += 100
    data.write_h5ad(source_path)
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        validate_source_embedding(backed, output)
    finally:
        backed.file.close()
    # Changes to the selected expression resource must invalidate this cache.
    selected = data.X if count_layer is None else data.layers[count_layer]
    selected[0, 0] += 1
    data.write_h5ad(source_path)
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        with pytest.raises(ValueError):
            validate_source_embedding(backed, output)
    finally:
        backed.file.close()


def test_new_cache_validator_honors_explicit_spatial_key(
        resources, frozen_models, tmp_path):
    data = _source(sparse.csr_matrix([[2., 1., 0.], [1., 4., 0.]], dtype=np.float32))
    data.obsm['coordinates'] = data.obsm.pop('spatial')
    source_path = tmp_path / 'alternate_xy.h5ad'
    data.write_h5ad(source_path)
    output = tmp_path / 'alternate_xy.npz'
    _embed(source_path, output, resources, spatial_key='coordinates')
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        validate_source_embedding(backed, output)
    finally:
        backed.file.close()


@pytest.mark.parametrize('change', [
    'invalid_json', 'list_metadata', 'future_schema', 'boolean_schema',
    'missing_hash', 'wrong_dimensions', 'unfrozen', 'target_used', 'invalid_digest',
])
def test_new_metadata_rejects_invalid_schema_and_provenance(
        resources, frozen_models, tmp_path, change):
    data = _source(sparse.csr_matrix([[2., 1., 0.]], dtype=np.float32))
    source_path = tmp_path / 'metadata_source.h5ad'
    data.write_h5ad(source_path)
    output = tmp_path / 'metadata_cache.npz'
    _embed(source_path, output, resources)
    metadata_path = output.with_suffix('.metadata.json')
    metadata = json.loads(metadata_path.read_text())
    if change == 'invalid_json':
        metadata_path.write_text('{incomplete')
    elif change == 'list_metadata':
        metadata_path.write_text('[]')
    else:
        if change == 'future_schema':
            metadata['embedding_schema_version'] = 999
        elif change == 'boolean_schema':
            metadata['embedding_schema_version'] = True
        elif change == 'missing_hash':
            metadata.pop('cache_sha256')
        elif change == 'wrong_dimensions':
            metadata['embedding_dim'] = 511
        elif change == 'unfrozen':
            metadata['frozen_model'] = False
        elif change == 'target_used':
            metadata['target_T2_used'] = True
        else:
            metadata['source_content_sha256'] = 'z' * 64
        metadata_path.write_text(json.dumps(metadata))
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        with pytest.raises(ValueError):
            validate_source_embedding(backed, output)
    finally:
        backed.file.close()


def test_cache_source_digest_is_independent_of_sparse_storage_and_batch_size(
        resources, frozen_models, tmp_path):
    counts = sparse.csr_matrix((np.array([2., 1., 1., 0., 4., 1.]),
                                np.array([1, 0, 0, 2, 1, 0]), np.array([0, 4, 6])),
                               shape=(2, 3))
    before = (counts.data.copy(), counts.indices.copy(), counts.indptr.copy())
    hashes = []
    embeddings = []
    for label, values, batch_size in [('dense', counts.toarray(), 2), ('csr', counts, 1)]:
        data = _source(values)
        output = tmp_path / f'{label}.npz'
        _embed(data, output, resources, batch_size=batch_size)
        hashes.append(json.loads(output.with_suffix('.metadata.json').read_text())['source_content_sha256'])
        with np.load(output, allow_pickle=False) as cache:
            embeddings.append(cache['embedding'].copy())
    assert hashes[0] == hashes[1]
    np.testing.assert_array_equal(*embeddings)
    for result, reference in zip((counts.data, counts.indices, counts.indptr), before):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize('change', [
    'missing_sidecar', 'missing_marker', 'unsupported_marker', 'nonscalar_marker', 'float_marker',
])
def test_new_cache_requires_matching_npz_and_metadata_schema(
        resources, frozen_models, tmp_path, change):
    data = _source(sparse.csr_matrix([[2., 1., 0.]], dtype=np.float32))
    source_path = tmp_path / 'schema_source.h5ad'
    data.write_h5ad(source_path)
    output = tmp_path / 'schema_cache.npz'
    _embed(source_path, output, resources)
    metadata_path = output.with_suffix('.metadata.json')
    if change == 'missing_sidecar':
        metadata_path.unlink()
    else:
        with np.load(output, allow_pickle=False) as cache:
            arrays = {name: cache[name].copy() for name in cache.files}
        if change == 'missing_marker':
            arrays.pop('embedding_schema_version')
        elif change == 'unsupported_marker':
            arrays['embedding_schema_version'] = np.array(2, dtype=np.int64)
        elif change == 'nonscalar_marker':
            arrays['embedding_schema_version'] = np.array([1], dtype=np.int64)
        else:
            arrays['embedding_schema_version'] = np.array(1., dtype=np.float64)
        np.savez(output, **arrays)
        metadata = json.loads(metadata_path.read_text())
        # Preserve the content hash, so failure specifically proves schema validation.
        metadata['cache_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
        metadata_path.write_text(json.dumps(metadata))
    backed = ad.read_h5ad(source_path, backed='r')
    try:
        with pytest.raises(ValueError):
            validate_source_embedding(backed, output)
    finally:
        backed.file.close()


@pytest.mark.parametrize('count_layer', ['count', None])
def test_path_embedding_reads_only_selected_h5ad_count_matrix(
        resources, frozen_models, tmp_path, monkeypatch, count_layer):
    import h5py

    data = _source(sparse.csr_matrix([[2., 1., 7.], [1., 4., 0.]], dtype=np.float32))
    data.layers['unrelated'] = data.X.copy()
    source_path = tmp_path / 'selective_io.h5ad'
    data.write_h5ad(source_path)
    # Unselected data are intentionally unreadable through AnnData's element
    # decoder. They must have no effect on the selected expression resource.
    ignored = ['layers/unrelated', 'X' if count_layer == 'count' else 'layers/count']
    with h5py.File(source_path, 'r+') as handle:
        for path in ignored:
            handle[path].attrs['encoding-type'] = 'not-a-supported-anndata-encoding'

    def reject_whole_file_read(*args, **kwargs):
        raise AssertionError('Embedding must read only the selected H5AD matrix')

    monkeypatch.setattr(ad, 'read_h5ad', reject_whole_file_read)
    output = tmp_path / 'selective_io.npz'
    _embed(source_path, output, resources, count_layer=count_layer)
    with np.load(output, allow_pickle=False) as cache:
        assert cache['embedding'].shape == (2, 512)
        assert cache['token_count'].tolist() == [2, 2]
        np.testing.assert_array_equal(cache['cell_id'], data.obs_names.to_numpy())
