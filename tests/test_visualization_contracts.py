"""Numerical and output-safety contracts for the public visualization APIs."""

import inspect
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import anndata as ad
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from field.visualization import (
    plot_marker_comparison,
    plot_nine_metric_scores,
    plot_spatial_comparison,
)
from field.visualization import _common, spatial


_STORAGE = ["dense", "csr", "csc", "backed_dense", "backed_csr", "backed_csc"]


def _adata(values=None, xy=None):
    if values is None:
        values = np.array([[2., 100.], [1., 300.], [1., 200.], [4., 100.]])
    obj = ad.AnnData(values)
    obj.var_names = [f"G{i}" for i in range(obj.n_vars)]
    obj.obs_names = [f"cell{i}" for i in range(obj.n_obs)]
    obj.obsm["spatial"] = (
        np.column_stack([np.arange(obj.n_obs, dtype=float),
                         np.arange(obj.n_obs, dtype=float) * 2 + 5])
        if xy is None else xy
    )
    return obj


def _stored_adata(values, storage, tmp_path):
    matrix = values.copy()
    if storage.endswith("csr"):
        matrix = sparse.csr_matrix(matrix)
    elif storage.endswith("csc"):
        matrix = sparse.csc_matrix(matrix)
    obj = _adata(matrix)
    if storage.startswith("backed_"):
        path = tmp_path / f"{storage}.h5ad"
        obj.write_h5ad(path)
        obj = ad.read_h5ad(path, backed="r")
    return obj


def _close(obj):
    if obj.isbacked:
        obj.file.close()


def _score_result():
    fixture = Path(__file__).parent / "fixtures/evaluation_synthetic.json"
    return json.loads(fixture.read_text())["expected"]


def _plot(kind, output, **kwargs):
    if kind == "spatial":
        return plot_spatial_comparison({"Slice A": _adata()}, output, **kwargs)
    if kind == "markers":
        return plot_marker_comparison({"Slice A": _adata()}, ["G1", "G0"], output, **kwargs)
    return plot_nine_metric_scores(_score_result(), output, **kwargs)


@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize("row_mode", ["all", "reordered", "duplicates", "mask"])
@pytest.mark.parametrize("column_mode", ["all", "reordered", "subset"])
def test_marker_matrix_matches_numpy_for_backed_and_memory_views(
    tmp_path, storage, row_mode, column_mode
):
    # Cross multiple CSR row blocks; each cell/gene pair has a distinct, exact value.
    values = np.arange(2053 * 5, dtype=np.float64).reshape(2053, 5) / 4
    rows = {
        "all": slice(None),
        "reordered": [2048, 3, 1025, 1],
        "duplicates": [2049, 2, 2049, 1024, 2],
        "mask": np.isin(np.arange(len(values)), [0, 1024, 2052]),
    }[row_mode]
    columns = {
        "all": slice(None),
        "reordered": [4, 0, 3, 1, 2],
        "subset": [3, 1, 4],
    }[column_mode]
    obj = _stored_adata(values, storage, tmp_path)
    try:
        view = obj if row_mode == column_mode == "all" else obj[rows, columns]
        genes = [str(view.var_names[-1]), str(view.var_names[0])]
        expected_view = values[rows][:, columns]
        expected = expected_view[:, [-1, 0]]
        result = spatial._marker_matrix(view, genes)
        np.testing.assert_array_equal(result, expected)
        assert result.shape == (view.n_obs, len(genes))
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(spatial._marker_matrix(obj, ["G0"]), values[:, [0]])
    finally:
        _close(obj)


def test_dataframe_coordinates_preserve_float64_and_large_offset():
    obj = _adata()
    coordinates = pd.DataFrame(
        {"x": 1e12 + np.array([0., .125, .375, .5]),
         "y": -1e12 + np.array([0., .25, .5, .75]),
         "unused": np.full(4, np.nan)}, index=obj.obs_names,
    )
    obj.obsm["spatial"] = coordinates
    before = coordinates.copy(deep=True)
    actual = spatial._coordinates(obj)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, coordinates.iloc[:, :2].to_numpy())
    np.testing.assert_array_equal(np.diff(actual[:, 0]), [.125, .25, .125])
    pd.testing.assert_frame_equal(obj.obsm["spatial"], before)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1 + 2j, "invalid"])
def test_spatial_rejects_nonreal_or_nonfinite_coordinates(tmp_path, bad):
    dtype = object if isinstance(bad, str) else complex if isinstance(bad, complex) else float
    coordinates = np.array([[0, 0], [1, 1]], dtype=dtype)
    coordinates[1, 0] = bad
    obj = _adata(np.ones((2, 2)), coordinates)
    with pytest.raises(ValueError, match="finite|real|numeric"):
        plot_spatial_comparison({"Slice A": obj}, tmp_path / "invalid.svg")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.])
def test_marker_expression_validation_is_limited_to_requested_genes(tmp_path, storage, bad):
    values = np.array([[1., 2., 3.], [4., 5., 6.]])
    values[1, 2] = bad
    obj = _stored_adata(values, storage, tmp_path)
    try:
        np.testing.assert_array_equal(spatial._marker_matrix(obj, ["G1", "G0"]),
                                      values[:, [1, 0]])
        with pytest.raises(ValueError, match="finite|nonnegative|real"):
            spatial._marker_matrix(obj, ["G2"])
    finally:
        _close(obj)


@pytest.mark.parametrize("values", [
    np.array([[1 + 2j, 2], [3, 4]]),
    np.array([["invalid", "2"], ["3", "4"]], dtype=object),
    np.array([[1e100, 2], [3, 4]]),
])
def test_marker_plot_rejects_invalid_expression_with_panel_and_gene_context(tmp_path, values):
    with pytest.raises(ValueError, match="Slice A.*G0"):
        plot_marker_comparison({"Slice A": _adata(values)}, ["G0"], tmp_path / "invalid.svg")
    assert not list(tmp_path.iterdir())


def test_marker_requests_report_duplicates_and_missing_genes(tmp_path):
    obj = _adata()
    with pytest.raises(ValueError, match="unique|duplicate"):
        plot_marker_comparison({"Slice A": obj}, ["G0", "G0"], tmp_path / "duplicate.svg")
    with pytest.raises(KeyError) as error:
        plot_marker_comparison({"Slice A": obj}, ["missing_gene"], tmp_path / "missing.svg")
    assert "Slice A" in str(error.value) and "missing_gene" in str(error.value)
    obj.var_names = ["G0", "G0"]
    with pytest.raises(ValueError, match="unique|duplicate"):
        plot_marker_comparison({"Slice A": obj}, ["G0"], tmp_path / "ambiguous.svg")
    assert not list(tmp_path.iterdir())


def test_marker_panels_keep_original_points_stable_order_and_shared_gene_scales(tmp_path, monkeypatch):
    first = _adata()
    second = _adata(np.array([[0., 400.], [8., 0.], [1., 800.]]),
                    np.array([[1000., 10.], [1005., 12.], [1010., 20.]]))
    datasets = {"Slice A": first, "Slice B": second}
    before = {label: (obj.X.copy(), obj.obsm["spatial"].copy())
              for label, obj in datasets.items()}
    captured = []

    def capture(fig, path, dpi):
        captured.append(fig)
        return path

    monkeypatch.setattr(spatial, "save_figure", capture)
    initial_figures = plt.get_fignums()
    plot_marker_comparison(datasets, ["G1", "G0"], tmp_path / "markers.svg")
    assert plt.get_fignums() == initial_figures
    axes = {ax.get_title(): ax for ax in captured[0].axes if ax.get_title()}
    expected_orders = {
        ("G1", "Slice A"): [0, 3, 2, 1], ("G1", "Slice B"): [1, 0, 2],
        ("G0", "Slice A"): [1, 2, 0, 3], ("G0", "Slice B"): [0, 2, 1],
    }
    for (gene, label), order in expected_orders.items():
        ax = axes[f"{gene} | {label}"]
        points = ax.collections[0]
        values, coordinates = before[label]
        np.testing.assert_array_equal(points.get_offsets(), coordinates[order])
        np.testing.assert_array_equal(points.get_array(), values[order, int(gene[1:])])
        assert points.get_clim() == pytest.approx((0., 776. if gene == "G1" else 7.76))
        assert np.isfinite(points.get_offsets()).all() and np.isfinite(points.get_array()).all()
        assert ax.get_ylim()[0] > ax.get_ylim()[1]
        assert ax.get_xlim()[0] < coordinates[:, 0].min() < ax.get_xlim()[1]
        assert ax.get_xlim()[0] < coordinates[:, 0].max() < ax.get_xlim()[1]
    for label, obj in datasets.items():
        np.testing.assert_array_equal(obj.X, before[label][0])
        np.testing.assert_array_equal(obj.obsm["spatial"], before[label][1])


@pytest.mark.parametrize("kind", ["spatial", "markers"])
def test_spatial_svg_exports_keep_editable_labels_and_restore_rcparams(tmp_path, kind):
    with mpl.rc_context({"svg.fonttype": "path"}):
        path = _plot(kind, tmp_path / f"{kind}.svg")
        assert mpl.rcParams["svg.fonttype"] == "path"
    texts = {"".join(node.itertext()) for node in
             ET.parse(path).getroot().iter("{http://www.w3.org/2000/svg}text")}
    expected = ({"Slice A"} if kind == "spatial" else
                {"G1 | Slice A", "G0 | Slice A", "G1 expression", "G0 expression"})
    assert expected <= texts


@pytest.mark.parametrize("function,names,defaults", [
    (plot_spatial_comparison, ["datasets", "output_path", "dpi"], {"dpi": 200}),
    (plot_marker_comparison, ["datasets", "markers", "output_path", "dpi"], {"dpi": 180}),
    (plot_nine_metric_scores, ["result", "output_path", "title", "dpi"], {"title": None, "dpi": 200}),
])
def test_public_signatures_remain_compatible(function, names, defaults):
    parameters = inspect.signature(function).parameters
    assert list(parameters) == names
    for name in names:
        if name in defaults:
            assert parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default == defaults[name]
        else:
            assert parameters[name].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            assert parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize("kind", ["spatial", "markers", "scores"])
@pytest.mark.parametrize("filename", ["figure", "figure.unsupported"])
def test_public_exports_require_explicit_supported_suffix(tmp_path, kind, filename):
    with pytest.raises(ValueError, match="suffix|extension|format"):
        _plot(kind, tmp_path / filename)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["spatial", "markers", "scores"])
def test_public_exports_refuse_existing_files(tmp_path, kind):
    path = tmp_path / "existing.svg"
    path.write_bytes(b"original artifact")
    with pytest.raises(FileExistsError):
        _plot(kind, path)
    assert path.read_bytes() == b"original artifact"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("kind", ["spatial", "markers", "scores"])
def test_failed_render_cleans_partial_output_and_can_be_retried(tmp_path, monkeypatch, kind):
    path = tmp_path / "figure.svg"
    initial_figures = plt.get_fignums()

    def fail_after_partial_write(self, filename, *args, **kwargs):
        assert Path(filename) != path
        Path(filename).write_bytes(b"partial render")
        raise OSError("injected render failure")

    with monkeypatch.context() as patch:
        patch.setattr(Figure, "savefig", fail_after_partial_write)
        with pytest.raises(OSError, match="injected render failure"):
            _plot(kind, path)
    assert not list(tmp_path.iterdir())
    assert plt.get_fignums() == initial_figures
    assert _plot(kind, path) == path
    assert path.stat().st_size > 0
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("kind", ["spatial", "markers", "scores"])
@pytest.mark.parametrize("failure", ["publish", "race"])
def test_failed_publication_preserves_competing_output_and_cleans_temporary_files(
    tmp_path, monkeypatch, kind, failure
):
    path = tmp_path / "figure.svg"
    real_link = _common.os.link
    initial_figures = plt.get_fignums()

    def fail_publication(source, destination, *args, **kwargs):
        assert Path(destination) == path
        assert Path(source).parent == path.parent
        if failure == "race":
            path.write_bytes(b"competing artifact")
            return real_link(source, destination, *args, **kwargs)
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(_common.os, "link", fail_publication)
        with pytest.raises(FileExistsError if failure == "race" else OSError):
            _plot(kind, path)
    assert plt.get_fignums() == initial_figures
    if failure == "race":
        assert path.read_bytes() == b"competing artifact"
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not list(tmp_path.iterdir())
        assert _plot(kind, path) == path
        assert path.stat().st_size > 0
        assert list(tmp_path.iterdir()) == [path]
