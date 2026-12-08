"""Check the spatial cleanup rule and preservation of AnnData payloads."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from field.data_preprocessing import clean_spatial_components, spatial_component_mask


TABLE_COLUMNS = [
    'group', 'component', 'n_cells', 'group_n', 'radius',
    'minimum_cells', 'keep', 'reason',
]


def _line(values):
    """Place manually specified positions on a two-dimensional horizontal line."""
    values = np.asarray(values, dtype=float)
    return np.column_stack((values, np.zeros(len(values))))


@pytest.mark.parametrize('k, radius, sizes, expected', [
    (2, 1.5, [2, 1, 1], [True, True, False, False]),
    (3, 3.0, [3, 1], [True, True, True, False]),
])
def test_k_counts_self_and_radius_uses_median(k, radius, sizes, expected):
    xy = _line([0, 1, 3, 10])
    keep, table = spatial_component_mask(
        xy, ['a'] * 4, k=k, radius_factor=1, min_component_cells=2,
    )
    np.testing.assert_array_equal(keep, expected)
    np.testing.assert_allclose(table['radius'], radius)
    assert table['n_cells'].tolist() == sizes
    assert table['group_n'].tolist() == [4] * len(sizes)
    assert table['minimum_cells'].tolist() == [2] * len(sizes)
    assert set(table['reason']) == {'component_threshold'}


def test_each_group_estimates_its_own_radius_in_original_row_order():
    xy = np.array([
        [0, 0], [0, 10], [1, 0], [10, 10],
        [3, 0], [30, 10], [10, 0], [100, 10],
    ], dtype=float)
    labels = np.array(['a', 'b'] * 4)
    before_xy, before_labels = xy.copy(), labels.copy()
    keep, table = spatial_component_mask(
        xy, labels, k=2, radius_factor=1, min_component_cells=2,
    )
    np.testing.assert_array_equal(keep, [True] * 4 + [False] * 4)
    for label, radius in [('a', 1.5), ('b', 15.0)]:
        rows = table.loc[table['group'] == label]
        np.testing.assert_allclose(rows['radius'], radius)
        assert rows['n_cells'].tolist() == [2, 1, 1]
        assert rows['group_n'].tolist() == [4, 4, 4]
    np.testing.assert_array_equal(xy, before_xy)
    np.testing.assert_array_equal(labels, before_labels)


@pytest.mark.parametrize('fraction, cutoff, expected', [
    (0.28, 2, [True] * 5 + [False] * 2),
    (0.30, 3, [True] * 3 + [False] * 4),
])
def test_fraction_is_ceiled_and_components_at_cutoff_are_retained(fraction, cutoff, expected):
    keep, table = spatial_component_mask(
        _line([0, 1, 2, 10, 11, 30, 40]), ['a'] * 7,
        k=2, radius_factor=1, min_component_cells=2,
        min_component_fraction=fraction,
    )
    np.testing.assert_array_equal(keep, expected)
    assert table['n_cells'].tolist() == [3, 2, 1, 1]
    assert table['minimum_cells'].tolist() == [cutoff] * 4


def test_multiple_major_regions_survive_and_isolated_point_is_removed():
    keep, table = spatial_component_mask(
        _line([0, 1, 2, 10, 11, 12, 30]), ['a'] * 7,
        k=2, radius_factor=1, min_component_cells=3,
    )
    np.testing.assert_array_equal(keep, [True] * 6 + [False])
    assert table['n_cells'].tolist() == [3, 3, 1]
    assert table['keep'].tolist() == [True, True, False]


def test_only_groups_strictly_smaller_than_k_bypass_threshold():
    keep, table = spatial_component_mask(
        _line([0, 100, 200, 201, 202]), ['small'] * 2 + ['equal'] * 3,
        k=3, radius_factor=1, min_component_cells=10,
    )
    np.testing.assert_array_equal(keep, [True, True, False, False, False])
    small = table.loc[table['group'] == 'small'].iloc[0]
    assert (small['n_cells'], small['radius'], small['minimum_cells']) == (2, 0, 10)
    assert small['reason'] == 'small_group_retained'
    equal = table.loc[table['group'] == 'equal'].iloc[0]
    assert equal['reason'] == 'component_threshold'
    assert not equal['keep']


def test_no_edges_retains_each_singleton_under_legacy_exception():
    keep, table = spatial_component_mask(
        _line([0, 2, 4]), ['a'] * 3,
        k=2, radius_factor=0.25, min_component_cells=10,
    )
    np.testing.assert_array_equal(keep, [True, True, True])
    assert table['n_cells'].tolist() == [1, 1, 1]
    assert table['minimum_cells'].tolist() == [10, 10, 10]
    assert table['keep'].all()
    np.testing.assert_allclose(table['radius'], 0.5)
    assert set(table['reason']) == {'no_edges_retained_legacy'}


def test_duplicate_coordinates_connect_at_epsilon_radius():
    keep, table = spatial_component_mask(
        _line([0, 0, 0, 10, 10, 30]), ['a'] * 6,
        k=2, radius_factor=1, min_component_cells=2,
    )
    np.testing.assert_array_equal(keep, [True] * 5 + [False])
    np.testing.assert_array_equal(table['radius'], np.repeat(np.finfo(float).eps, 3))
    assert table['n_cells'].tolist() == [3, 2, 1]


def test_all_coordinate_dimensions_contribute_to_distance():
    xy = np.column_stack((np.zeros((4, 2)), [0, 1, 3, 10]))
    keep, table = spatial_component_mask(
        xy, ['a'] * 4, k=2, radius_factor=1, min_component_cells=2,
    )
    np.testing.assert_array_equal(keep, [True, True, False, False])
    np.testing.assert_allclose(table['radius'], 1.5)


def test_empty_input_returns_bool_mask_and_full_table_schema():
    keep, table = spatial_component_mask(np.empty((0, 2)), [])
    assert keep.shape == (0,)
    assert keep.dtype == np.dtype(bool)
    assert table.empty
    assert table.columns.tolist() == TABLE_COLUMNS


@pytest.mark.parametrize('settings', [
    {'k': True}, {'k': 1}, {'k': 2.0},
    {'radius_factor': True}, {'radius_factor': 0}, {'radius_factor': np.inf},
    {'min_component_cells': True}, {'min_component_cells': 0},
    {'min_component_cells': 2.0},
    {'min_component_fraction': True}, {'min_component_fraction': -0.01},
    {'min_component_fraction': 1.01}, {'min_component_fraction': np.nan},
])
def test_invalid_numeric_parameters_are_rejected_before_small_group_shortcut(settings):
    with pytest.raises(ValueError):
        spatial_component_mask([[0, 0]], ['a'], **settings)


@pytest.mark.parametrize('coordinates, groups', [
    ([0, 1], ['a', 'a']),
    ([[0], [1]], ['a', 'a']),
    ([[[0, 0]]], ['a']),
    ([[0, 0], [1, 0]], ['a']),
    ([[0, 0]], [['a']]),
    ([[0, 0]], 'a'),
    ([[0, 0]], None),
    ([[0, 0]], [None]),
    ([[0, 0]], [pd.NA]),
    ([[np.nan, 0]], ['a']),
    ([[0, np.inf]], ['a']),
])
def test_malformed_or_missing_input_is_rejected(coordinates, groups):
    with pytest.raises(ValueError):
        spatial_component_mask(coordinates, groups)


@pytest.mark.parametrize('positions, radius_factor', [
    ([0, 2, 4], np.finfo(float).max),
    ([0, 1e200, 2e200], 1),
])
def test_finite_coordinates_cannot_produce_an_infinite_radius(positions, radius_factor):
    with pytest.raises(ValueError):
        spatial_component_mask(_line(positions), ['a'] * 3, k=2, radius_factor=radius_factor)


def _dense(matrix):
    """Return matrix values for exact payload comparisons."""
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _assert_payload_equal(actual, expected):
    """Check each aligned AnnData payload without depending on internal storage."""
    np.testing.assert_array_equal(_dense(actual.X), _dense(expected.X))
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var, expected.var)
    for attribute in ['layers', 'obsm', 'varm', 'obsp']:
        actual_items, expected_items = getattr(actual, attribute), getattr(expected, attribute)
        assert set(actual_items) == set(expected_items)
        for key in expected_items:
            np.testing.assert_array_equal(_dense(actual_items[key]), _dense(expected_items[key]))
    assert actual.raw is not None and expected.raw is not None
    np.testing.assert_array_equal(_dense(actual.raw.X), _dense(expected.raw.X))
    pd.testing.assert_frame_equal(actual.raw.var, expected.raw.var)
    assert actual.raw.obs_names.equals(expected.raw.obs_names)


def _payload_adata(sparse_x):
    """Build distinctive expression, metadata and raw payloads for seven cells."""
    matrix = np.arange(21, dtype=float).reshape(7, 3) + 0.125
    obs = pd.DataFrame({
        'annotation': pd.Categorical(['a'] * 7, categories=['a'], ordered=True),
        'final_cluster': ['decoy'] * 7,
        'batch': ['b2', 'b1', 'b2', 'b1', 'b2', 'b1', 'b2'],
        'measurement': np.arange(7) + 0.75,
    }, index=['cell_8', 'cell_2', 'cell_9', 'cell_1', 'cell_7', 'cell_4', 'cell_0'])
    var = pd.DataFrame({'symbol': ['Beta', 'Alpha', 'Gamma']}, index=['g_b', 'g_a', 'g_c'])
    source = ad.AnnData(sparse.csr_matrix(matrix) if sparse_x else matrix, obs=obs, var=var)
    source.layers['counts'] = sparse.csr_matrix(np.arange(21).reshape(7, 3) + 1)
    source.layers['extra_values'] = matrix * 3.25
    source.obsm['native_xy'] = _line([0, 1, 2, 10, 11, 12, 30])
    source.obsm['spatial'] = np.arange(14).reshape(7, 2) + 100
    source.obsm['embedding'] = np.arange(28).reshape(7, 4) / 7
    source.varm['loadings'] = np.arange(6).reshape(3, 2) + 0.5
    source.obsp['existing_graph'] = sparse.csr_matrix(np.arange(49).reshape(7, 7))
    source.uns['provenance'] = {'steps': ['input', 'annotated'], 'version': 2}
    source.uns['spatialt_component_qc'] = {'previous_run': True}
    raw_var = pd.DataFrame({'raw_symbol': ['Extra', 'Beta', 'Alpha', 'Gamma']},
                           index=['g_extra', 'g_b', 'g_a', 'g_c'])
    source.raw = ad.AnnData(
        sparse.csr_matrix(np.arange(28).reshape(7, 4) + 10),
        obs=source.obs.copy(), var=raw_var,
    )
    return source


@pytest.mark.parametrize('sparse_x', [False, True])
def test_cleaning_preserves_payloads_and_returns_independent_copy(sparse_x):
    source = _payload_adata(sparse_x)
    before = source.copy()
    expected = source[:6].copy()
    out, table = clean_spatial_components(
        source, cluster_key='annotation', spatial_key='native_xy',
        k=2, radius_factor=1, min_component_cells=3, min_component_fraction=0,
    )
    assert out is not source and not out.is_view
    assert sparse.issparse(out.X) == sparse_x
    _assert_payload_equal(out, expected)
    _assert_payload_equal(source, before)
    assert source.uns == before.uns
    assert out.uns['provenance'] == before.uns['provenance']
    assert table['n_cells'].tolist() == [3, 3, 1]
    assert out.uns['spatialt_component_qc'] == {
        'cluster_key': 'annotation', 'spatial_key': 'native_xy',
        'n_before': 7, 'n_after': 6, 'n_removed': 1, 'k': 2, 'radius_factor': 1,
        'min_component_cells': 3, 'min_component_fraction': 0,
        'coordinates_transformed': False,
    }
    out.X[0, 0] += 100
    out.layers['counts'][0, 0] += 100
    out.layers['extra_values'][0, 0] += 100
    out.obsm['native_xy'][0, 0] += 100
    out.obs.iloc[0, out.obs.columns.get_loc('batch')] = 'changed'
    out.var.iloc[0, 0] = 'changed'
    out.raw.X[0, 0] += 100
    out.raw.var.iloc[0, 0] = 'changed'
    out.uns['provenance']['steps'].append('changed')
    _assert_payload_equal(source, before)
    assert source.uns == before.uns


def test_default_metadata_records_effective_parameters():
    source = ad.AnnData(np.array([[1.0, 2.0]]))
    source.obs['final_cluster'] = ['a']
    source.obsm['spatial'] = np.array([[3.0, 4.0]])
    out, table = clean_spatial_components(source)
    assert out.uns['spatialt_component_qc'] == {
        'cluster_key': 'final_cluster', 'spatial_key': 'spatial',
        'n_before': 1, 'n_after': 1, 'n_removed': 0, 'k': 6, 'radius_factor': 2.5,
        'min_component_cells': 5, 'min_component_fraction': 0.01,
        'coordinates_transformed': False,
    }
    assert table.attrs['parameters'] == {
        'k': 6, 'radius_factor': 2.5, 'min_component_cells': 5,
        'min_component_fraction': 0.01,
    }
    assert 'spatialt_component_qc' not in source.uns


@pytest.mark.parametrize('settings', [{'cluster_key': 'missing'}, {'spatial_key': 'missing'}])
def test_missing_anndata_key_raises_without_changing_input(settings):
    source = _payload_adata(False)
    before = source.copy()
    with pytest.raises(KeyError):
        clean_spatial_components(source, **settings)
    _assert_payload_equal(source, before)
    assert source.uns == before.uns
