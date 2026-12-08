import numpy as np
import anndata as ad
from scipy import sparse
from field.data_preprocessing import spatial_component_mask, clean_spatial_components

def test_keeps_multiple_major_regions_and_preserves_values():
    xy=np.r_[np.indices((10,10)).reshape(2,-1).T*.1, np.indices((5,7)).reshape(2,-1).T*.1+5, [[20,20],[30,30]]]
    keep,table=spatial_component_mask(xy,np.repeat('c0',len(xy)))
    assert keep[:135].all() and not keep[-2:].any()
    moved,_=spatial_component_mask(xy*3+10,np.repeat('c0',len(xy)))
    np.testing.assert_array_equal(keep,moved)
    a=ad.AnnData(sparse.eye(len(xy),format='csr'));a.obs['final_cluster']='c0';a.obsm['spatial']=xy;a.layers['counts']=a.X.copy()
    out,_=clean_spatial_components(a)
    np.testing.assert_array_equal(out.obsm['spatial'],xy[keep]);assert (out.X!=a.X[keep]).nnz==0
    assert out.var_names.equals(a.var_names) and a.n_obs==137

def test_small_groups_and_invalid_input():
    import pytest
    keep,_=spatial_component_mask(np.array([[0,0],[50,50]]),['a','b'])
    assert keep.all()
    with pytest.raises(ValueError):spatial_component_mask([[np.nan,0]],['a'])
