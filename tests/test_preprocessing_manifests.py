import numpy as np
import pandas as pd
import anndata as ad
import pytest
from field.data_preprocessing import (
    apply_spatial_transform, validate_pair_manifest, inherit_unit_splits,
    audit_slice_split_overlap,
)

def pairs():
    return pd.DataFrame([
        dict(pair_id='p1', source_sample='A', target_sample='B', split='train', transition='1_2'),
        dict(pair_id='p2', source_sample='B', target_sample='C', split='test', transition='2_3'),
    ])

def test_recorded_transform_preserves_expression_and_original_order():
    a = ad.AnnData(np.arange(6).reshape(3, 2).astype(float))
    a.obsm['spatial'] = np.array([[2., 1.], [3., 2.], [4., 5.]])
    matrix = np.array([[-1, 0, 10], [0, 1, 2], [0, 0, 1.]])
    out = apply_spatial_transform(a, matrix)
    np.testing.assert_array_equal(out.X, a.X)
    np.testing.assert_array_equal(out.obs_names, a.obs_names)
    np.testing.assert_array_equal(out.obsm['spatial'], a.obsm['spatial'])
    np.testing.assert_array_equal(out.obsm['spatial_aligned'], [[8, 3], [7, 4], [6, 7]])
    assert 'spatial_aligned' not in a.obsm
    assert not out.uns['spatialt_transform_spatial_aligned']['registration_inferred']
    with pytest.raises(ValueError, match='new key'):
        apply_spatial_transform(out, matrix)
    with pytest.raises(ValueError, match='invertible'):
        apply_spatial_transform(a, np.diag([0, 1, 1]))

def test_parent_split_and_cross_endpoint_overlap():
    p = pairs()
    units = pd.DataFrame({'unit_id': ['u1', 'u2', 'u3'], 'pair_id': ['p1', 'p1', 'p2']})
    assigned = inherit_unit_splits(units, p)
    assert assigned.split.tolist() == ['train', 'train', 'test']
    overlap = audit_slice_split_overlap(p)
    assert overlap.slice_id.tolist() == ['B', 'B']
    assert set(overlap.endpoint) == {'target_sample', 'source_sample'}
    pd.testing.assert_frame_equal(p, pairs())
    assert 'split' not in units
    assigned.loc[0, 'split'] = 'val'
    with pytest.raises(ValueError, match='conflicts'):
        inherit_unit_splits(assigned, p)
    with pytest.raises(ValueError, match='unknown parent'):
        inherit_unit_splits(pd.DataFrame({'pair_id': ['missing']}), p)

def test_manifest_validation_scoped_one_to_one():
    p = pairs()
    assert len(validate_pair_manifest(p, require_one_to_one=True)) == 2
    with pytest.raises(ValueError, match='Unknown slices'):
        validate_pair_manifest(p, available_slices=['A', 'B'])
    bad = p.copy()
    bad.loc[1, 'source_sample'] = 'A'
    bad.loc[1, 'transition'] = '1_2'
    with pytest.raises(ValueError, match='reused'):
        validate_pair_manifest(bad, require_one_to_one=True)
    bad.loc[1, 'pair_id'] = 'p1'
    with pytest.raises(ValueError, match='unique'):
        validate_pair_manifest(bad)

def test_missing_unit_parent_is_rejected():
    with pytest.raises(ValueError):
        inherit_unit_splits(pd.DataFrame({'pair_id': [None]}), pairs())
