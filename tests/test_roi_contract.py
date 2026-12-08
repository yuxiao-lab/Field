"""Check ROI option types and coordinate-format consistency."""

import hashlib

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

from field.data_preprocessing import select_tissue_roi, tissue_roi_mask


@pytest.mark.parametrize("value", ["False", "True", None, 0, 1])
def test_roi_rejects_nonboolean_connectivity_option(value):
    with pytest.raises(TypeError, match="keep_connected_roi"):
        tissue_roi_mask(
            np.array([[0, 0], [1, 0]], dtype=float),
            np.ones(2, dtype=bool),
            keep_connected_roi=value,
        )


@pytest.mark.parametrize("value", [False, True, np.bool_(False), np.bool_(True)])
def test_roi_accepts_python_and_numpy_boolean_options(value):
    xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [10, 0], [10, 1]])
    result = tissue_roi_mask(
        xy, np.array([True] * 4 + [False] * 2),
        margin=15, keep_connected_roi=value,
    )
    assert result.roi_mask.sum() == (4 if value else 6)
    assert result.metadata['keep_connected_roi'] is bool(value)


@pytest.mark.parametrize("as_dataframe", [False, True])
@pytest.mark.parametrize("columns", [2, 3])
def test_roi_memory_and_h5ad_match_without_reading_expression(
    tmp_path, monkeypatch, as_dataframe, columns
):
    data = ad.AnnData(np.arange(15).reshape(5, 3))
    data.obs['celltype'] = ['Liver'] * 5
    xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [20, 20]], dtype=float)
    coordinates = xy if columns == 2 else np.column_stack([xy, np.arange(5) * 100])
    data.obsm['spatial'] = (
        pd.DataFrame(coordinates, index=data.obs_names, columns=list('xyz')[:columns])
        if as_dataframe else coordinates
    )
    path = tmp_path / 'input.h5ad'
    data.write_h5ad(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = select_tissue_roi(data, margin=0)
    original_getitem = h5py.Dataset.__getitem__

    def guard_expression(dataset, key, *args, **kwargs):
        if dataset.name == '/X' or dataset.name.startswith(('/X/', '/layers/')):
            pytest.fail('ROI selection attempted to read expression')
        return original_getitem(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', guard_expression)
    actual = select_tissue_roi(path, margin=0)
    for name in ('core_mask', 'roi_mask', 'component_labels'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    pd.testing.assert_frame_equal(actual.components, expected.components)
    assert actual.metadata == expected.metadata
    np.testing.assert_array_equal(actual.selected_rows, [0, 1, 2, 3])
    np.testing.assert_array_equal(np.asarray(data.obsm['spatial']), coordinates)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("from_file", [False, True])
def test_roi_reports_missing_xy_columns(tmp_path, from_file):
    data = ad.AnnData(np.ones((2, 1)))
    data.obs['celltype'] = ['Liver', 'Liver']
    data.obsm['spatial'] = np.ones((2, 1))
    source = data
    if from_file:
        source = tmp_path / 'one_column.h5ad'
        data.write_h5ad(source)
    with pytest.raises(ValueError, match='at least two columns'):
        select_tissue_roi(source)
