"""Validate ICPC inputs, configuration and final output provenance."""

import json
from pathlib import Path

import numpy as np
import pytest

import field.data_preprocessing.icpc as wrapper
from field.data_preprocessing import run_icpc
from test_preprocessing_icpc import backend, inputs


@pytest.mark.parametrize('count', [0, 1, 4])
def test_invalid_sample_count_fails_before_loading_backend(tmp_path, monkeypatch, count):
    monkeypatch.setattr(wrapper, '_load_backend', lambda: pytest.fail('backend should not load'))
    files = {f's{i}': tmp_path/f'{i}.h5ad' for i in range(count)}
    with pytest.raises(ValueError, match='two or three'):
        run_icpc(files, tmp_path/'result')
    assert not (tmp_path/'result').exists()


def test_stringified_names_cannot_collapse_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(wrapper, '_load_backend', lambda: pytest.fail('backend should not load'))
    with pytest.raises(ValueError, match='unique'):
        run_icpc({1: tmp_path/'a.h5ad', '1': tmp_path/'b.h5ad', 'c': tmp_path/'c.h5ad'}, tmp_path/'result')
    assert not (tmp_path/'result').exists()


@pytest.mark.parametrize('settings', [
    {'min_genes_qc': True}, {'min_cells_qc': 0}, {'max_iter': -1},
    {'min_remaining_cells_stop': True}, {'min_remaining_cells_per_sample_stop': -1},
    {'min_final_projection_cells': False}, {'seed': -1}, {'seed': 2**32},
    {'distance_quantile': 1.1}, {'quality_quantile': -0.1},
    {'step1_match_stop_ratio': np.nan}, {'quality_cutoff': np.inf},
    {'resolutions': ()}, {'resolutions': (0.8,)},
    {'resolution': False},
])
def test_invalid_settings_do_not_create_run_directory(tmp_path, backend, settings):
    with pytest.raises(ValueError):
        run_icpc(inputs(tmp_path), tmp_path/'result', **settings)
    assert not (tmp_path/'result').exists()
    assert not backend[1]


@pytest.mark.parametrize('flag', ['save_plots', 'save_intermediate', 'write_final_h5ad',
    'strict_quality', 'stop_if_no_new_stable'])
def test_string_boolean_is_rejected(tmp_path, backend, flag):
    with pytest.raises(TypeError, match=flag):
        run_icpc(inputs(tmp_path), tmp_path/'result', **{flag: 'False'})
    assert not (tmp_path/'result').exists()


def test_backend_name_validation_precedes_output(tmp_path, backend):
    def reject(names):
        raise ValueError('cache-name collision')
    backend[0]._validate_sample_cache_names = reject
    with pytest.raises(ValueError, match='collision'):
        run_icpc(inputs(tmp_path), tmp_path/'result')
    assert not (tmp_path/'result').exists()
    assert not backend[1]


def test_final_paths_are_returned_and_recorded(tmp_path, backend):
    result = run_icpc(inputs(tmp_path), tmp_path/'result')
    expected = {name: str(tmp_path/'result'/'final'/f'{name}.final_with_iterative_annotation.h5ad')
                for name in ['a', 'b']}
    assert result['final_h5ad_paths'] == expected
    assert all(Path(path).is_file() for path in expected.values())
    record = json.loads((tmp_path/'result'/'ICPC_RUN.json').read_text())
    assert record['final_h5ad_paths'] == expected
    assert record['status'] == 'complete'


def test_missing_export_is_recorded_as_failed(tmp_path, backend):
    backend[0].run_pipeline_with_step1_stop = lambda *args, **kwargs: {'stop_reason': 'mock stop'}
    with pytest.raises(RuntimeError, match='final H5AD'):
        run_icpc(inputs(tmp_path), tmp_path/'result')
    record = json.loads((tmp_path/'result'/'ICPC_RUN.json').read_text())
    assert record['status'] == 'failed'
    assert 'finished_utc' in record


def test_disabled_export_returns_empty_paths(tmp_path, backend):
    result = run_icpc(inputs(tmp_path), tmp_path/'result', write_final_h5ad=False)
    assert result['final_h5ad_paths'] == {}
    assert not (tmp_path/'result'/'final').exists()
