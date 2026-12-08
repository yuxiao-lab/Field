"""Check threshold boundaries, filter order, and source alignment for QC."""
import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from field.data_preprocessing import filter_source


@pytest.mark.parametrize('as_sparse', [False, True])
def test_qc_keeps_source_values_and_one_pass_order(tmp_path, as_sparse):
    counts = np.array([[1,1,0,0], [1,0,1,0], [1,0,0,0], [0,1,0,1]])
    x = np.log1p(counts * 3)
    a = ad.AnnData(sparse.csr_matrix(x) if as_sparse else x)
    a.layers['count'] = sparse.csr_matrix(counts) if as_sparse else counts
    a.obsm['spatial'] = np.arange(8).reshape(4,2)
    a.obs_names = ['a','b','c','d']
    a.var_names = ['w','x','y','z']
    raw, output = tmp_path/'raw.h5ad', tmp_path/'qc.h5ad'
    a.write_h5ad(raw)
    filter_source(raw, output, min_genes=2, min_cells=2)
    q = ad.read_h5ad(output)
    assert q.obs_names.tolist() == ['a','b','d']
    assert q.var_names.tolist() == ['w','x']
    # Cell b is retained even though only one of its genes survives the gene pass.
    expected = a[[0,1,3], :2]
    dense = lambda x: x.toarray() if sparse.issparse(x) else x
    np.testing.assert_array_equal(dense(q.X), dense(expected.X))
    np.testing.assert_array_equal(dense(q.layers['count']), dense(expected.layers['count']))
    np.testing.assert_array_equal(q.obsm['spatial'], expected.obsm['spatial'])
    assert ad.read_h5ad(raw).shape == (4,4)
    np.testing.assert_array_equal(q.obs['n_genes'], [2, 2, 2])
    np.testing.assert_array_equal(q.var['n_cells'], [2, 2])
    assert not q.uns['spatialt_source_qc']['target_T2_used']
    with pytest.raises(FileExistsError):
        filter_source(raw, output, min_genes=2, min_cells=2)


def test_empty_qc_does_not_write_result(tmp_path):
    raw, output = tmp_path/'raw.h5ad', tmp_path/'qc.h5ad'
    ad.AnnData(np.zeros((3,3))).write_h5ad(raw)
    with pytest.raises(ValueError, match='No cells or genes'):
        filter_source(raw, output)
    assert not output.exists()
