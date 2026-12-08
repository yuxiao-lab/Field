"""Regression checks for manifest identities and safe coordinate transforms."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from field.data_preprocessing import (
    apply_spatial_transform,
    audit_slice_split_overlap,
    inherit_unit_splits,
    validate_pair_manifest,
)


def pair_frame():
    return pd.DataFrame({
        'pair_id': ['p1', 'p2'], 'source_sample': ['A', 'B'],
        'target_sample': ['B', 'C'], 'split': ['train', 'test'],
        'transition': ['1_2', '2_3'],
    })


def section():
    data = ad.AnnData(np.arange(6).reshape(3, 2).astype(float))
    data.layers['count'] = data.X.copy()
    data.obsm['spatial'] = np.array([[1., 2.], [2., 3.], [3., 4.]])
    return data


@pytest.mark.parametrize('missing,literal', [(None, 'None'), (np.nan, 'nan'), (pd.NA, '<NA>')])
def test_missing_parent_id_does_not_match_literal_string(missing, literal):
    parents = pair_frame().iloc[:1].copy()
    parents.loc[0, 'pair_id'] = literal
    with pytest.raises(ValueError, match='missing IDs'):
        inherit_unit_splits(pd.DataFrame({'pair_id': [missing]}), parents)
    result = inherit_unit_splits(pd.DataFrame({'pair_id': [literal]}), parents)
    assert result.split.tolist() == ['train']


@pytest.mark.parametrize('column', ['pair_id', 'source_sample', 'target_sample'])
@pytest.mark.parametrize('space', ['prefix', 'suffix'])
def test_surrounding_id_whitespace_cannot_bypass_validation(column, space):
    frame = pair_frame()
    frame.loc[0, column] = (' ' + frame.loc[0, column]) if space == 'prefix' else (frame.loc[0, column] + ' ')
    with pytest.raises(ValueError, match='whitespace'):
        audit_slice_split_overlap(frame)


@pytest.mark.parametrize('transition', [None, '', ' ', '1_2 '])
def test_one_to_one_rejects_invalid_transition_scope(transition):
    frame = pair_frame()
    frame.loc[1, 'transition'] = transition
    with pytest.raises(ValueError, match='transition'):
        validate_pair_manifest(frame, require_one_to_one=True)


@pytest.mark.parametrize('flag', ['False', None, 0, 1])
def test_one_to_one_rejects_nonboolean_flag(flag):
    with pytest.raises(TypeError, match='require_one_to_one'):
        validate_pair_manifest(pair_frame(), require_one_to_one=flag)


def test_cross_transition_reuse_is_preserved_and_audited():
    frame = pair_frame()
    result = validate_pair_manifest(frame, require_one_to_one=np.bool_(True))
    pd.testing.assert_frame_equal(result, frame)
    overlap = audit_slice_split_overlap(result)
    assert overlap.slice_id.tolist() == ['B', 'B']
    assert set(overlap.endpoint) == {'source_sample', 'target_sample'}
    pd.testing.assert_frame_equal(frame, pair_frame())


def test_existing_nullable_unit_split_is_rejected():
    units = pd.DataFrame({'pair_id': ['p1'], 'split': pd.Series([pd.NA], dtype='string')})
    with pytest.raises(ValueError, match='conflicts'):
        inherit_unit_splits(units, pair_frame())
    assert pd.isna(units.loc[0, 'split'])


@pytest.mark.parametrize('flag', ['False', None, 0, 1])
def test_transform_rejects_nonboolean_copy_before_mutation(flag):
    data = section()
    with pytest.raises(TypeError, match='copy'):
        apply_spatial_transform(data, np.eye(3), copy=flag)
    assert list(data.obsm) == ['spatial']
    assert not data.uns


@pytest.mark.parametrize('copy', [False, True, np.bool_(False), np.bool_(True)])
def test_transform_keeps_matrix_record_independent_of_caller(copy):
    data = section()
    matrix = np.array([[-1., 0., 10.], [0., 1., 2.], [0., 0., 1.]])
    original_matrix = matrix.copy()
    original_xy = data.obsm['spatial'].copy()
    original_x = data.X.copy()
    result = apply_spatial_transform(data, matrix, copy=copy)
    assert (result is data) == (not copy)
    matrix[:] = 0
    np.testing.assert_array_equal(result.uns['spatialt_transform_spatial_aligned']['matrix'], original_matrix)
    np.testing.assert_array_equal(result.obsm['spatial_aligned'], [[9, 4], [8, 5], [7, 6]])
    np.testing.assert_array_equal(result.obsm['spatial'], original_xy)
    np.testing.assert_array_equal(result.X, original_x)
    np.testing.assert_array_equal(result.layers['count'], original_x)


def test_overflowing_transform_fails_without_mutating_source():
    data = section()
    data.obsm['spatial'][0, 0] = 1e308
    original_xy = data.obsm['spatial'].copy()
    with pytest.raises(ValueError, match='nonfinite'):
        apply_spatial_transform(data, np.diag([2., 1., 1.]), copy=False)
    assert list(data.obsm) == ['spatial']
    assert not data.uns
    np.testing.assert_array_equal(data.obsm['spatial'], original_xy)
