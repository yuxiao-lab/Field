"""Exercise the real ICPC backend with small matrices and isolated optional models."""

import importlib.util
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


@pytest.fixture(scope="module")
def core():
    pytest.importorskip("scanpy")
    path = Path(__file__).parents[1] / "src/field/data_preprocessing/_icpc/core.py"
    spec = importlib.util.spec_from_file_location("_icpc_contract_backend", path)
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        patch.setitem(sys.modules, "scSLAT", None)
        patch.setitem(sys.modules, "scSLAT.model", None)
        patch.setitem(sys.modules, "scSLAT.viz", None)
        spec.loader.exec_module(module)
        patch.setattr(module, "clear_slat_memory", lambda: None)
        yield module


def make_adata(n=4, matrix=None):
    if matrix is None:
        matrix = np.ones((n, 3), dtype=float)
    x = ad.AnnData(matrix.copy())
    x.obs_names = [f"c{i}" for i in range(x.n_obs)]
    x.var_names = [f"g{i}" for i in range(x.n_vars)]
    x.obsm["spatial"] = np.column_stack([np.arange(x.n_obs), np.zeros(x.n_obs)])
    return x


def explicit_zero_matrix(kind):
    dense = np.array([[1, 0, 0], [0, 0, 2], [3, 4, 0], [5, 6, 0]])
    if kind == "dense":
        return dense
    stored = sparse.csr_matrix(
        (dense.ravel(), np.tile(np.arange(3), 4), np.arange(0, 13, 3)),
        shape=dense.shape,
    )
    return stored if kind == "csr" else stored.tocsc()


@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_nonzero_counts_and_qc_ignore_explicit_zeros(core, tmp_path, kind):
    matrix = explicit_zero_matrix(kind)
    original = matrix.copy()
    np.testing.assert_array_equal(core._nonzero_count(matrix, 1), [1, 1, 2, 2])
    np.testing.assert_array_equal(core._nonzero_count(matrix, 0), [3, 2, 1])
    x = make_adata(matrix=matrix)
    x.layers["counts"] = matrix.copy()
    cfg = core.IterativeSLATConfig(min_genes_qc=2, min_cells_qc=2)
    filtered, failed, summary = core.apply_pre_iteration_qc({"A": x}, str(tmp_path), cfg)
    assert filtered["A"].obs_names.tolist() == ["c2", "c3"]
    assert filtered["A"].var_names.tolist() == ["g0", "g1"]
    assert failed["A"].index.tolist() == ["c0", "c1"]
    assert summary.loc[0, "n_cells_filtered_min_genes_qc"] == 2
    assert summary.loc[0, "n_genes_filtered_min_cells_qc"] == 1
    assert x.shape == (4, 3) and x.obs.columns.empty
    if sparse.issparse(matrix):
        for actual in (matrix, x.X, x.layers["counts"]):
            np.testing.assert_array_equal(actual.data, original.data)
            np.testing.assert_array_equal(actual.indices, original.indices)
            np.testing.assert_array_equal(actual.indptr, original.indptr)
    else:
        np.testing.assert_array_equal(x.X, original)
        np.testing.assert_array_equal(x.layers["counts"], original)


def test_nonzero_rule_remains_consistent_for_negative_values(core):
    matrix = np.array([[-1, 0], [0, 2]])
    for value in (matrix, sparse.csr_matrix(matrix), sparse.csc_matrix(matrix)):
        np.testing.assert_array_equal(core._nonzero_count(value, 1), [1, 1])


@pytest.mark.parametrize("constructor", [sparse.csr_matrix, sparse.csc_matrix])
def test_duplicate_sparse_indices_are_counted_without_mutation(core, constructor):
    matrix = constructor((np.array([1, -1, 2, 0]), np.array([0, 0, 1, 1]), np.array([0, 4, 4])), shape=(2, 2))
    original = matrix.copy()
    for axis in (0, 1):
        expected = np.count_nonzero(matrix.toarray(), axis=axis)
        np.testing.assert_array_equal(core._nonzero_count(matrix, axis), expected)
    np.testing.assert_array_equal(matrix.data, original.data)
    np.testing.assert_array_equal(matrix.indices, original.indices)
    np.testing.assert_array_equal(matrix.indptr, original.indptr)


@pytest.mark.parametrize("entry", ["pipeline", "save", "reload", "pairwise"])
def test_colliding_cache_names_fail_before_io(core, tmp_path, monkeypatch, entry):
    names = {"A B": make_adata(), "A_B": make_adata()}
    out = tmp_path / "not_created"
    monkeypatch.setattr(core, "read_input_adatas", lambda *a, **k: pytest.fail("read before validation"))
    cfg = core.IterativeSLATConfig()
    calls = {
        "pipeline": lambda: core.run_iterative_pipeline(names, str(out), cfg),
        "save": lambda: core.save_clustered_adatas(names, str(out), 0),
        "reload": lambda: core._clustered_cache_paths(names, str(out), 0),
        "pairwise": lambda: core.run_all_pairwise_slat(names, str(out), cfg, 0),
    }
    with pytest.raises(ValueError, match="same cache name"):
        calls[entry]()
    assert not out.exists()


@pytest.mark.parametrize("name", ["", " ", " A", "A ", ".", "..", "A/B", "A\\B", "A\nB", "A\x00B", "A\x7fB", "A\x85B"])
def test_unsafe_sample_names_fail_before_io(core, tmp_path, name):
    out = tmp_path / "not_created"
    with pytest.raises(ValueError, match="Sample names"):
        core.run_iterative_pipeline({name: "missing", "valid": "missing"}, str(out))
    assert not out.exists()


def test_valid_cache_names_preserve_filenames_and_sample_contents(core, tmp_path):
    samples = {"A B": make_adata(2), "C-D": make_adata(3)}
    paths = core.save_clustered_adatas(samples, str(tmp_path), 2)
    assert Path(paths["A B"]).name == "iter02.A_B.after_coclustering.h5ad"
    assert Path(paths["C-D"]).name == "iter02.C-D.after_coclustering.h5ad"
    assert ad.read_h5ad(paths["A B"]).n_obs == 2
    assert ad.read_h5ad(paths["C-D"]).n_obs == 3
    assert core._clustered_cache_paths(samples, str(tmp_path), 2) == paths


def projected_samples(core, sample_count=2):
    samples = {name: make_adata() for name in "ABC"[:sample_count]}
    for name, x in samples.items():
        x.obs[core.IterativeSLATConfig.co_key] = "0"
        for ref in samples:
            if ref == name:
                continue
            x.obs[f"{core.IterativeSLATConfig.co_key}_projection_from_{ref}"] = ["0", "0", "0", "1"]
            x.obs[f"mapping_quality_from_{ref}"] = [0.1, 0.2, 0.3, 0.9]
            x.obs[f"slat_distance_from_{ref}"] = [1.0, 2.0, 3.0, 100.0]
    return samples


@pytest.mark.parametrize("sample_count", [2, 3])
@pytest.mark.parametrize("strict_quality,strict_distance,expected", [
    (True, True, []), (True, False, ["c2"]),
    (False, True, ["c1"]), (False, False, ["c1", "c2"]),
])
def test_filter_quality_and_distance_boundaries(core, tmp_path, sample_count, strict_quality, strict_distance, expected):
    cfg = core.IterativeSLATConfig(
        quality_cutoff=0.2, distance_quantile=1.0,
        strict_quality=strict_quality, strict_distance=strict_distance,
        save_plots=False, save_intermediate=False,
    )
    stable, remaining, summary = core.filter_three_or_more_samples(
        projected_samples(core, sample_count), str(tmp_path), cfg, 0,
    )
    for name in stable:
        assert stable[name].obs_names.tolist() == expected
        assert stable[name].n_obs + remaining[name].n_obs == 4
    assert summary["n_step1_projection_matches_query_cocluster"].tolist() == [3] * sample_count
    assert summary["distance_cutoff"].tolist() == [3.0] * sample_count


def test_empty_step2_pool_has_no_stable_cells(core, tmp_path):
    cfg = core.IterativeSLATConfig(quality_cutoff=1.0, save_plots=False, save_intermediate=False)
    stable, remaining, summary = core.filter_three_or_more_samples(projected_samples(core), str(tmp_path), cfg, 0)
    assert all(x.n_obs == 0 for x in stable.values())
    assert all(x.n_obs == 4 for x in remaining.values())
    assert summary["distance_cutoff"].isna().all()


def test_step1_ratio_weights_cells_across_samples(core):
    summary = pd.DataFrame({"n_step1_projection_matches_query_cocluster": [2, 0], "n_total_this_round": [2, 8]})
    assert core.summarize_step1_match_ratio(summary) == {
        "n_step1_projection_matches_query_cocluster_total": 2,
        "n_total_this_round_total": 10,
        "step1_projection_match_ratio": 0.2,
    }
    assert core.summarize_step1_match_ratio(summary * 0)["step1_projection_match_ratio"] == 0
    with pytest.raises(KeyError, match="required columns"):
        core.summarize_step1_match_ratio(pd.DataFrame())


def install_iteration_models(core, monkeypatch, schedule, quality=1.0):
    calls = []
    def cluster(adatas, out_dir, cfg, iteration):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        result = {name: x.copy() for name, x in adatas.items()}
        for x in result.values():
            x.obs[cfg.co_key] = "0"
        calls.append((iteration, {name: x.n_obs for name, x in adatas.items()}))
        return result
    def project(adatas, out_dir, cfg, iteration):
        result = {name: x.copy() for name, x in adatas.items()}
        for name, x in result.items():
            labels = np.full(x.n_obs, "1")
            labels[:schedule[iteration].get(name, 0)] = "0"
            for ref in result:
                if ref != name:
                    x.obs[f"{cfg.co_key}_projection_from_{ref}"] = labels
                    x.obs[f"mapping_quality_from_{ref}"] = quality
                    x.obs[f"slat_distance_from_{ref}"] = 1.0
        return result
    monkeypatch.setattr(core, "run_bbknn_coclustering", cluster)
    monkeypatch.setattr(core, "run_all_pairwise_slat", project)
    return calls


def iteration_files(tmp_path, counts=(2, 8)):
    files = {}
    for name, n in zip("AB", counts):
        path = tmp_path / f"{name}.h5ad"
        make_adata(n).write_h5ad(path)
        files[name] = str(path)
    return files


@pytest.mark.parametrize("accept", [False, True])
def test_low_support_round_acceptance_preserves_cell_coverage(core, tmp_path, monkeypatch, accept):
    calls = install_iteration_models(core, monkeypatch, [{"A": 2, "B": 0}])
    cfg = core.IterativeSLATConfig(
        step1_match_stop_ratio=0.3, accept_low_step1_round_stable_cells=accept,
        save_plots=False, save_intermediate=False,
    )
    result = core.run_iterative_pipeline(iteration_files(tmp_path), str(tmp_path / "out"), cfg)
    assert calls == [(0, {"A": 2, "B": 8})]
    assert result["stop_reason"] == "step1_projection_match_ratio_below_cutoff"
    annotation = result["final_annotation"]
    assert len(annotation) == 10
    assert not annotation.duplicated(["sample", "cell_id"]).any()
    assert annotation["status"].eq("stable").sum() == (2 if accept else 0)
    assert sum(x.n_obs for x in result["other"].values()) == (8 if accept else 10)
    if not accept:
        for x in result["other"].values():
            assert x.obs["low_support_round_assigned_other"].eq("True").all()
            assert x.obs[cfg.co_key].eq("0").all()


def test_exact_step1_cutoff_continues_then_stops_on_next_low_round(core, tmp_path, monkeypatch):
    calls = install_iteration_models(core, monkeypatch, [{"A": 1, "B": 1}, {}])
    cfg = core.IterativeSLATConfig(step1_match_stop_ratio=0.2, save_plots=False, save_intermediate=False)
    result = core.run_iterative_pipeline(iteration_files(tmp_path), str(tmp_path / "out"), cfg)
    assert calls == [(0, {"A": 2, "B": 8}), (1, {"A": 1, "B": 7})]
    assert result["iteration_metrics"]["step1_match_below_cutoff"].tolist() == [False, True]
    assert result["iteration_metrics"]["step1_projection_match_ratio"].tolist() == [0.2, 0.0]
    assert len(result["final_annotation"]) == 10
    assert result["final_annotation"]["status"].eq("stable").sum() == 2


def test_no_new_stable_stops_even_with_step1_support(core, tmp_path, monkeypatch):
    calls = install_iteration_models(core, monkeypatch, [{"A": 2, "B": 8}], quality=0)
    cfg = core.IterativeSLATConfig(save_plots=False, save_intermediate=False)
    result = core.run_iterative_pipeline(iteration_files(tmp_path), str(tmp_path / "out"), cfg)
    assert len(calls) == 1
    assert result["stop_reason"] == "no_new_stable_cells"
    assert len(result["final_annotation"]) == 10


@pytest.mark.parametrize("overrides,counts,reason", [
    ({"max_iter": 0}, (2, 8), "max_iter_reached:0"),
    ({"min_remaining_cells_stop": 11}, (2, 8), "remaining_cells_below_threshold:10<11"),
    ({"min_remaining_cells_per_sample_stop": 3}, (2, 8), "remaining_sample_cells_below_threshold:A:2<3"),
    ({}, (0, 8), "fewer_than_two_samples_with_remaining_cells"),
])
def test_pre_iteration_guards_do_not_call_models(core, tmp_path, monkeypatch, overrides, counts, reason):
    monkeypatch.setattr(core, "run_bbknn_coclustering", lambda *a, **k: pytest.fail("unexpected model call"))
    cfg = core.IterativeSLATConfig(save_plots=False, save_intermediate=False, **overrides)
    result = core.run_iterative_pipeline(iteration_files(tmp_path, counts), str(tmp_path / "out"), cfg)
    assert result["stop_reason"] == reason
    assert result["iteration_metrics"].empty
    assert len(result["final_annotation"]) == sum(counts)


def final_projection_inputs(tmp_path, n):
    files = iteration_files(tmp_path, (n, n))
    observations = {
        "A": pd.DataFrame({"final_label": ["other"] * n}, index=[f"c{i}" for i in range(n)]),
        "B": pd.DataFrame({"final_label": [f"iter00_c{i}" for i in range(n)]}, index=[f"c{i}" for i in range(n)]),
    }
    return files, observations


def final_project(core, files, observations, tmp_path, cfg):
    return core._run_final_other_slat_projection(files, observations, "A", "B", set(observations["A"].index), tmp_path, cfg)


@pytest.mark.parametrize("k,minimum,n", [(2, 5, 4), (4, 1, 4), (1, 1, 2)])
def test_final_projection_minimum_guard_retains_annotations(core, tmp_path, monkeypatch, k, minimum, n):
    files, observations = final_projection_inputs(tmp_path, n)
    originals = {name: frame.copy() for name, frame in observations.items()}
    monkeypatch.setattr(core, "Cal_Spatial_Net", lambda *a, **kw: pytest.fail("unexpected graph creation"))
    cfg = core.IterativeSLATConfig(final_projection_k_cutoff=k, min_final_projection_cells=minimum)
    assert final_project(core, files, observations, tmp_path, cfg) is None
    status = json.loads((tmp_path / "final/final_other_projection/STATUS.json").read_text())
    assert status["reason"] == "insufficient_cells"
    assert status["minimum_per_side"] == max(3, k + 1, minimum)
    for name in observations:
        pd.testing.assert_frame_equal(observations[name], originals[name])


@pytest.mark.parametrize("error,skipped", [
    (ValueError("reciprocal condition number"), True),
    (ValueError("There are other near singularities as well"), True),
    (ValueError("singularities in the fit"), True),
    (ValueError("unrelated preprocessing error"), False),
    (RuntimeError("reciprocal condition number"), False),
])
def test_final_projection_only_skips_known_loess_value_errors(core, tmp_path, monkeypatch, error, skipped):
    files, observations = final_projection_inputs(tmp_path, 3)
    originals = {name: frame.copy() for name, frame in observations.items()}
    monkeypatch.setattr(core, "Cal_Spatial_Net", lambda *a, **k: None)
    def fail_load(*args, **kwargs):
        raise error
    monkeypatch.setattr(core, "load_anndatas", fail_load)
    monkeypatch.setattr(core, "run_SLAT", lambda *a, **k: pytest.fail("unexpected training"))
    cfg = core.IterativeSLATConfig(final_projection_k_cutoff=2, min_final_projection_cells=3)
    if skipped:
        assert final_project(core, files, observations, tmp_path, cfg) is None
        status = json.loads((tmp_path / "final/final_other_projection/STATUS.json").read_text())
        assert status["reason"] == "hvg_loess_numerical_failure"
        assert status["error"] == str(error)
    else:
        with pytest.raises(type(error), match=str(error)):
            final_project(core, files, observations, tmp_path, cfg)
        assert not (tmp_path / "final/final_other_projection/STATUS.json").exists()
    for name in observations:
        pd.testing.assert_frame_equal(observations[name], originals[name])


def test_final_projection_uses_separate_settings_and_reference_to_query_labels(core, tmp_path, monkeypatch):
    files, observations = final_projection_inputs(tmp_path, 3)
    graph_calls, training_calls = [], []
    monkeypatch.setattr(core, "Cal_Spatial_Net", lambda x, **kw: graph_calls.append(kw))
    monkeypatch.setattr(core, "load_anndatas", lambda *a, **kw: ("edges", "features"))
    def train(features, edges, **kwargs):
        training_calls.append(kwargs)
        return np.ones((3, 2)), np.ones((3, 2)), 0
    monkeypatch.setattr(core, "run_SLAT", train)
    monkeypatch.setattr(core, "spatial_match", lambda *a, **kw: (
        np.array([2, 0, 1]), np.array([[2], [0], [1]]),
        np.array([[0.9], [0.8], [0.7]]), np.array([[3.0, 4.0], [1.0, 2.0], [2.0, 3.0]]),
    ))
    cfg = core.IterativeSLATConfig(
        slat_k_cutoff=1, final_projection_k_cutoff=2,
        final_projection_lgcn_layer=4, min_final_projection_cells=3,
        save_plots=False, save_intermediate=False,
    )
    path = final_project(core, files, observations, tmp_path, cfg)
    df = pd.read_csv(path)
    assert graph_calls == [{"k_cutoff": 2, "model": "KNN"}] * 2
    assert training_calls == [{"LGCN_layer": 4}]
    assert df["query_sample"].tolist() == ["A"] * 3
    assert df["ref_sample"].tolist() == ["B"] * 3
    assert df["projected_co_leiden"].tolist() == ["iter00_c2", "iter00_c0", "iter00_c1"]
    assert df["slat_match_distance"].tolist() == [3.0, 1.0, 2.0]
    ref, query = ad.read_h5ad(files["B"]), ad.read_h5ad(files["A"])
    ref.obs[cfg.co_key] = "0"
    query.obs[cfg.co_key] = "0"
    core.run_slat_projection(ref, query, "B", "A", str(tmp_path / "iterative"), cfg, 0)
    assert graph_calls[2:] == [{"k_cutoff": 1, "model": "KNN"}] * 2
    assert training_calls == [{"LGCN_layer": 4}, {}]
    defaults = core.IterativeSLATConfig()
    assert (defaults.slat_k_cutoff, defaults.final_projection_k_cutoff, defaults.final_projection_lgcn_layer, defaults.min_final_projection_cells) == (10, 20, 4, 200)
