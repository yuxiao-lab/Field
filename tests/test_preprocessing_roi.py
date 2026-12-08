"""Core-before-margin selection, context islands, area and input preservation."""
import hashlib
import anndata as ad
import numpy as np
import pytest
from field.data_preprocessing import tissue_roi_mask, select_tissue_roi


def test_remove_annotated_island_before_margin():
    core=np.array([(x,y) for x in range(3) for y in range(3)],float)
    other=np.array([[20,20],[20,21],[21,20],[21,21]],float)
    xy=np.concatenate([core,other]);mask=np.array([True]*9+[True,False,False,False])
    old=tissue_roi_mask(xy,mask,margin=2,component='all')
    new=tissue_roi_mask(xy,mask,margin=2)
    assert old.roi_mask.all()
    np.testing.assert_array_equal(new.core_rows,np.arange(9))
    np.testing.assert_array_equal(new.selected_rows,np.arange(9))
    assert new.metadata['n_tissue_components']==2


def test_context_islands_removed_even_if_inside_euclidean_margin():
    xy=np.array([[0,0],[0,1],[1,0],[1,1],[10,0],[10,1]],float)
    mask=np.array([True]*4+[False]*2)
    baseline=tissue_roi_mask(xy,mask,margin=15,keep_connected_roi=False)
    cleaned=tissue_roi_mask(xy,mask,margin=15)
    assert baseline.roi_mask.all()
    assert cleaned.roi_mask.sum()==4
    assert cleaned.metadata['n_context_components_removed']==1


def test_occupied_area_not_point_count_with_duplicates():
    small=np.repeat([[20.,20.]],30,axis=0)
    main=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    xy=np.concatenate([main,small]);r=tissue_roi_mask(xy,np.ones(len(xy),bool),margin=0)
    assert r.core_mask.sum()==4  # 4 occupied area bins beat 30 duplicate points.
    assert r.components.iloc[0].occupied_bins==4


def test_rotated_regular_grid_and_original_row_order():
    xy=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.],[20.,20.]])
    angle=.63;rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    before=xy.copy();a=tissue_roi_mask(xy,np.ones(5,bool),margin=0)
    b=tissue_roi_mask(xy@rot,np.ones(5,bool),margin=0)
    np.testing.assert_array_equal(a.core_mask,b.core_mask)
    np.testing.assert_array_equal(xy,before)
    assert b.metadata['neighbor_radius']==pytest.approx(1.5)


def test_h5ad_wrapper_does_not_change_input(tmp_path):
    a=ad.AnnData(np.arange(15).reshape(5,3));a.obs['celltype']=['Liver']*5
    a.obsm['spatial']=np.array([[0,0],[0,1],[1,0],[1,1],[20,20]],float)
    p=tmp_path/'input.h5ad';a.write_h5ad(p);digest=lambda:hashlib.sha256(p.read_bytes()).hexdigest();before=digest()
    r=select_tissue_roi(p,margin=0)
    assert r.roi_mask.sum()==4 and before==digest()


def test_missing_tissue_and_invalid_parameters():
    xy=np.array([[0.,0.],[1.,1.]])
    with pytest.raises(ValueError,match='No tissue'):tissue_roi_mask(xy,np.array([False,False]))
    with pytest.raises(ValueError,match='boolean'):tissue_roi_mask(xy,np.array([1,1]))
    with pytest.raises(ValueError,match='margin'):tissue_roi_mask(xy,np.array([True,True]),margin=-1)
