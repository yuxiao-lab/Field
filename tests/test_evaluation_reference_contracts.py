"""Reject malformed reference artifacts while retaining valid truth-only data paths."""
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from field.common.io import sha256
from field.evaluation import FrozenReferenceConfig, build_evaluation_reference, load_frozen_reference
from field.evaluation import _engine, _metrics
from field.evaluation.reference import _open_adata, _qc, _read, _validate_reference


@pytest.fixture(scope='module')
def valid_arrays():
    rng = np.random.default_rng(731)
    source = rng.gamma(2, 1, (64, 6)).astype(np.float32)
    target = rng.gamma(2, 1, (64, 6)).astype(np.float32)
    target[:, :2] += 2
    xy = rng.normal(size=(64, 2)).astype(np.float32)
    genes = np.asarray([f'g{i}' for i in range(6)])
    main = _engine.anchor(_metrics, target, xy, 42, (np.arange(6), np.roll(np.arange(6), 1)))
    projected = ((target - main['pca_mean']) @ main['pca_components'].T).astype(np.float32)
    nfs = dict(pca_mean=main['pca_mean'], pca_components=main['pca_components'],
               target_nb=projected[:16], gamma=0.1, anchor_seed=42)
    return dict(truth=dict(genes=genes, source_x=source, target_x=target, target_xy=xy),
                main=main, nfs=nfs, deg=dict(up=np.array([0]), down=np.array([1]), genes=genes))


def _write_reference(tmp_path, arrays, *, hashes=False, metadata=None):
    truth, nfs = tmp_path / 'truth', tmp_path / 'nfs'
    truth.mkdir(); nfs.mkdir()
    np.savez(truth / 'truth_samples.npz', **arrays['truth'])
    np.savez(truth / 'main_anchor.npz', **arrays['main'])
    np.savez(truth / 'truth_DEG.npz', **arrays['deg'])
    np.savez(nfs / 'anchor.npz', **arrays['nfs'])
    fixture = json.loads((Path(__file__).parent / 'fixtures/evaluation_synthetic.json').read_text())
    tm = dict(pair_key='toy', floor=fixture['floor'], ceiling=fixture['ceiling'])
    nm = dict(pair_key='toy', floor={'NFS': fixture['floor']['neighborhood_mmd']},
              ceiling={'NFS': fixture['ceiling']['neighborhood_mmd']})
    if hashes:
        for filename, key in (('truth_samples.npz', 'truth_samples_sha256'),
                              ('main_anchor.npz', 'main_anchor_sha256'), ('truth_DEG.npz', 'truth_DEG_sha256')):
            tm[key] = sha256(truth / filename)
        nm['anchor_sha256'] = sha256(nfs / 'anchor.npz')
    if metadata:
        tm.update(metadata)
    (truth / 'reference.json').write_text(json.dumps(tm))
    if hashes:
        nm['original_reference_sha256'] = sha256(truth / 'reference.json')
    (nfs / 'reference.json').write_text(json.dumps(nm))
    return FrozenReferenceConfig('toy', str(truth), str(nfs), 80, 96,
        sha256(truth / 'reference.json'), sha256(nfs / 'reference.json'), 'toy-fixed', 'complete supplied population')


def test_relative_frozen_manifest_preserves_arrays_and_full_population(tmp_path, valid_arrays, monkeypatch):
    config = _write_reference(tmp_path, valid_arrays, hashes=True,
                              metadata=dict(n_genes=6, n_source=64, n_target=64, n_truth_up=1, n_truth_down=1))
    values = asdict(config)
    values.update(truth_directory='truth', nfs_directory='nfs')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(values))
    monkeypatch.chdir(tmp_path.parent)
    result = load_frozen_reference(manifest)
    np.testing.assert_array_equal(result.source_x, valid_arrays['truth']['source_x'])
    np.testing.assert_array_equal(result.target_x, valid_arrays['truth']['target_x'])
    assert result.source_x.dtype == np.float32
    assert result.n_source_total == 80 and result.n_target_total == 96
    assert result.reference_kind == 'frozen'
    assert result.sampling_key == 'toy-fixed'


@pytest.mark.parametrize('directory,filename', [
    ('truth', 'truth_samples.npz'), ('truth', 'main_anchor.npz'),
    ('truth', 'truth_DEG.npz'), ('nfs', 'anchor.npz'),
])
def test_frozen_recorded_artifact_hashes_are_enforced(tmp_path, valid_arrays, directory, filename):
    config = _write_reference(tmp_path, valid_arrays, hashes=True)
    with (tmp_path / directory / filename).open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_frozen_reference(config)


def test_frozen_nfs_link_must_identify_the_truth_reference(tmp_path, valid_arrays):
    config = _write_reference(tmp_path, valid_arrays, hashes=True)
    path = tmp_path / 'nfs/reference.json'
    values = json.loads(path.read_text())
    values['original_reference_sha256'] = '0' * 64
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='different truth reference'):
        load_frozen_reference(replace(config, nfs_reference_sha256=sha256(path)))


@pytest.mark.parametrize('field,value', [
    ('n_source_total', True), ('n_target_total', 96.5), ('cell_cap', 64.5),
    ('min_genes', np.nan), ('min_cells', -1), ('pair_key', '  '), ('sampling_key', 42),
])
def test_frozen_config_rejects_invalid_counts_and_identity(tmp_path, valid_arrays, field, value):
    config = _write_reference(tmp_path, valid_arrays)
    with pytest.raises(ValueError, match=field):
        load_frozen_reference(replace(config, **{field: value}))


@pytest.mark.parametrize('section,key,value,match', [
    ('truth', 'source_x', np.ones((64, 5)), 'source_x'),
    ('truth', 'target_xy', np.ones((64, 3)), 'target_xy'),
    ('truth', 'genes', np.repeat('same', 6), 'genes'),
    ('truth', 'target_x', np.full((64, 6), np.inf), 'finite'),
    ('truth', 'source_x', -np.ones((64, 6)), 'nonnegative'),
    ('truth', 'source_rows', np.arange(64, dtype=float), 'source_rows'),
    ('truth', 'target_rows', np.arange(64)[::-1].astype(np.uint64), 'target_rows'),
    ('truth', 'target_cell_ids', np.repeat('id', 63), 'target_cell_ids'),
    ('deg', 'up', np.array([6]), 'integer indices'),
    ('deg', 'up', np.array([0.5]), 'integer indices'),
    ('deg', 'up', np.array([0, 0]), 'integer indices'),
    ('deg', 'down', np.array([0]), 'disjoint'),
    ('deg', 'genes', np.asarray([f'g{i}' for i in reversed(range(6))]), 'gene order'),
    ('main', 'css_left', np.array([6]), 'integer indices'),
    ('main', 'css_right', np.arange(6), 'paired and distinct'),
    ('main', 'distance_left', np.array([64]), 'integer indices'),
    ('main', 'nfs_centers', np.array([1]), 'sample count'),
    ('main', 'target_features', np.ones((64, 1)), 'target_features'),
    ('main', 'target_radius', 0., 'positive'),
    ('main', 'anchor_seed', 0.5, 'integer'),
    ('main', 'target_xy', np.zeros((64, 2)), 'differs from truth'),
    ('nfs', 'target_nb', np.ones((16, 1)), 'target_nb'),
    ('nfs', 'gamma', np.nan, 'finite'),
    ('nfs', 'gamma', True, 'dtype'),
])
def test_frozen_rejects_malformed_array_contracts(tmp_path, valid_arrays, section, key, value, match):
    arrays = copy.deepcopy(valid_arrays)
    arrays[section][key] = value
    if section == 'truth' and key == 'genes':
        arrays['deg']['genes'] = value
    config = _write_reference(tmp_path, arrays)
    with pytest.raises(ValueError, match=match):
        load_frozen_reference(config)


@pytest.mark.parametrize('field,value', [('n_source_total', 63), ('n_target_total', 63)])
def test_frozen_samples_cannot_exceed_population(tmp_path, valid_arrays, field, value):
    config = _write_reference(tmp_path, valid_arrays)
    with pytest.raises(ValueError, match='sample size'):
        load_frozen_reference(replace(config, **{field: value}))


def test_smaller_prediction_cap_preserves_frozen_truth_arrays(tmp_path, valid_arrays):
    config = replace(_write_reference(tmp_path, valid_arrays), cell_cap=32)
    reference = load_frozen_reference(config)
    assert reference.cell_cap == 32
    assert len(reference.source_x) == len(reference.target_x) == 64
    np.testing.assert_array_equal(reference.target_x, valid_arrays['truth']['target_x'])


def test_frozen_metadata_counts_describe_sampled_arrays(tmp_path, valid_arrays):
    config = _write_reference(tmp_path, valid_arrays, metadata={'n_target': 96})
    with pytest.raises(ValueError, match='metadata n_target'):
        load_frozen_reference(config)


@pytest.mark.parametrize('field,value', [('floor', {'bad': 1}), ('ceiling', None)])
def test_reference_rejects_missing_calibration_keys(tmp_path, valid_arrays, field, value):
    reference = load_frozen_reference(_write_reference(tmp_path, valid_arrays))
    with pytest.raises(ValueError, match='all eight metric keys'):
        _validate_reference(replace(reference, **{field: value}))


@pytest.mark.parametrize('encoding', ['dense', 'csr'])
@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf])
def test_qc_rejects_nonfinite_values_even_when_cell_would_be_filtered(encoding, invalid):
    import anndata as ad
    from scipy import sparse
    x = np.ones((65, 4), dtype=np.float32)
    x[0] = 0
    x[0, 0] = invalid
    if encoding == 'csr':
        x = sparse.csr_matrix(x)
    data = ad.AnnData(x)
    with pytest.raises(ValueError, match='Non-finite expression before QC'):
        _qc(data, None, 2, 2)


@pytest.mark.parametrize('encoding', ['dense', 'csr'])
def test_qc_rejects_complex_h5ad_before_float32_conversion(tmp_path, encoding):
    import anndata as ad
    from scipy import sparse
    x = np.ones((64, 4), dtype=np.complex64)
    x[0, 0] += 1j
    if encoding == 'csr':
        x = sparse.csr_matrix(x)
    data = ad.AnnData(x)
    path = tmp_path / 'complex.h5ad'
    data.write_h5ad(path)
    with _open_adata(path) as (backed, handle):
        with pytest.raises(ValueError, match='real numeric'):
            _qc(backed, handle, 2, 2)


def test_read_rejects_negative_infinity_before_clipping():
    import anndata as ad
    data = ad.AnnData(np.array([[-np.inf, 1], [1, 1]], dtype=np.float32))
    data.var_names = ['g0', 'g1']
    data.obsm['spatial'] = np.ones((2, 2))
    with pytest.raises(ValueError, match='before clipping'):
        _read(data, None, np.arange(2), np.asarray(data.var_names), spatial_key='spatial')


def test_read_preserves_finite_negative_clipping_and_supports_dataframe_coordinates():
    import anndata as ad
    import pandas as pd
    data = ad.AnnData(np.array([[-1., 2.], [3., 4.]], dtype=np.float32))
    data.var_names = ['g0', 'g1']
    data.obsm['spatial'] = pd.DataFrame([[1., 2., 3.], [4., 5., 6.]], index=data.obs_names)
    x, xy, available, labels = _read(data, None, np.arange(2), np.array(['g1', 'missing', 'g0']), spatial_key='spatial')
    np.testing.assert_array_equal(x, [[2, 0, 0], [4, 0, 3]])
    np.testing.assert_array_equal(xy, [[1, 2], [4, 5]])
    np.testing.assert_array_equal(available, [True, False, True])
    np.testing.assert_array_equal(labels, ['all', 'all'])
    assert x.dtype == xy.dtype == np.float32


def test_open_adata_closes_backed_file_if_second_handle_open_fails(tmp_path, monkeypatch):
    import anndata as ad
    import h5py
    path = tmp_path / 'input.h5ad'
    path.touch()
    closed = []
    monkeypatch.setattr(ad, 'read_h5ad', lambda *args, **kwargs: SimpleNamespace(file=SimpleNamespace(close=lambda: closed.append(True))))
    def fail(*args, **kwargs):
        raise OSError('cannot open second handle')
    monkeypatch.setattr(h5py, 'File', fail)
    with pytest.raises(OSError, match='second handle'):
        with _open_adata(path):
            pass
    assert closed == [True]


@pytest.mark.parametrize('field,value', [('cell_cap', 64.5), ('min_genes', True), ('min_cells', np.nan), ('pair_key', 42)])
def test_build_rejects_invalid_configuration_before_opening_inputs(field, value):
    with pytest.raises(ValueError, match=field):
        build_evaluation_reference('absent-source.h5ad', 'absent-target.h5ad', **{field: value})


def test_truth_only_build_dense_and_csr_h5ad_are_identical(tmp_path, valid_arrays):
    import anndata as ad
    from scipy import sparse
    datasets = []
    for key in ('source_x', 'target_x'):
        data = ad.AnnData(valid_arrays['truth'][key].copy())
        data.var_names = valid_arrays['truth']['genes']
        data.obsm['spatial'] = valid_arrays['truth']['target_xy'].copy()
        datasets.append(data)
    kwargs = dict(pair_key='truth-only-test', cell_cap=64, min_genes=2, min_cells=2)
    dense = build_evaluation_reference(*datasets, **kwargs)
    paths = []
    for index, data in enumerate(datasets):
        path = tmp_path / f'{index}.h5ad'
        data.X = sparse.csr_matrix(data.X)
        data.write_h5ad(path)
        paths.append(path)
    backed = build_evaluation_reference(*paths, **kwargs)
    _validate_reference(backed)
    for name in ('genes', 'source_x', 'target_x', 'target_xy', 'truth_up', 'truth_down'):
        np.testing.assert_array_equal(getattr(dense, name), getattr(backed, name))
    for name in ('main_anchor', 'nfs_anchor', 'floor', 'ceiling'):
        left, right = getattr(dense, name), getattr(backed, name)
        assert left.keys() == right.keys()
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
    assert backed.reference_kind == 'new_truth_only'
    assert backed.n_source_total == backed.n_target_total == 64
