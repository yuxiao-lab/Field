"""Exercise prediction replay, transactional outputs and invalid score boundaries."""
from dataclasses import replace
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from field.evaluation import evaluate_prediction, load_frozen_reference, score_nine_metrics
from field.evaluation import evaluator
from test_evaluation_reference_contracts import valid_arrays, _write_reference


@pytest.fixture
def prediction_and_reference(tmp_path, valid_arrays):
    reference = load_frozen_reference(replace(_write_reference(tmp_path, valid_arrays), cell_cap=32))
    prediction = ad.AnnData(valid_arrays['truth']['target_x'].copy())
    prediction.var_names = valid_arrays['truth']['genes']
    prediction.obs_names = [f'cell-{i}' for i in range(prediction.n_obs)]
    prediction.obsm['spatial'] = valid_arrays['truth']['target_xy'].copy()
    return prediction, reference


def _sample_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def test_saved_sampling_replays_exactly_with_full_identity(tmp_path, prediction_and_reference):
    prediction, reference = prediction_and_reference
    output = tmp_path / 'result.json'
    result = evaluate_prediction(prediction, reference, output_json=output)
    saved = _sample_arrays(output.with_suffix('.sampling.npz'))
    repeated = evaluate_prediction(prediction, reference, sampling_npz=output.with_suffix('.sampling.npz'))
    assert result == repeated == json.loads(output.read_text())
    assert result['n_prediction_total'] == 64
    assert result['n_prediction_evaluated'] == 32
    assert len(reference.target_x) == 64
    assert saved['n_prediction_total'].shape == () and int(saved['n_prediction_total']) == 64
    assert str(saved['prediction_cell_identity']) == evaluator._cell_identity(prediction.obs_names)
    np.testing.assert_array_equal(saved['genes'], reference.genes)
    np.testing.assert_array_equal(saved['prediction_cell_ids'], np.asarray(prediction.obs_names)[saved['rows']])


@pytest.mark.parametrize('id_key', ['cell_ids', 'prediction_cell_ids'])
def test_legacy_rows_and_cell_ids_remain_replayable(tmp_path, prediction_and_reference, id_key):
    prediction, reference = prediction_and_reference
    output = tmp_path / 'result.json'
    expected = evaluate_prediction(prediction, reference, output_json=output)
    saved = _sample_arrays(output.with_suffix('.sampling.npz'))
    legacy = tmp_path / 'legacy.npz'
    np.savez(legacy, rows=saved['rows'], **{id_key: saved['prediction_cell_ids']})
    assert evaluate_prediction(prediction, reference, sampling_npz=legacy) == expected


@pytest.mark.parametrize('field,change,match', [
    ('n_prediction_total', lambda x: np.asarray(63), 'population'),
    ('n_prediction_total', lambda x: np.asarray(True), 'population'),
    ('prediction_cell_identity', lambda x: np.asarray('0' * 64), 'full cell identity'),
    ('genes', lambda x: x[::-1], 'genes'),
    ('available_genes', lambda x: ~x, 'available_genes'),
    ('cell_ids', lambda x: np.repeat('wrong', 32), 'cell IDs'),
])
def test_sampling_metadata_tampering_is_rejected(tmp_path, prediction_and_reference, field, change, match):
    prediction, reference = prediction_and_reference
    output = tmp_path / 'result.json'
    evaluate_prediction(prediction, reference, output_json=output)
    saved = _sample_arrays(output.with_suffix('.sampling.npz'))
    saved[field] = change(saved.get(field))
    tampered = tmp_path / 'tampered.npz'
    np.savez(tampered, **saved)
    with pytest.raises(ValueError, match=match):
        evaluate_prediction(prediction, reference, sampling_npz=tampered)


def test_replay_detects_changed_unsampled_cell_identity(tmp_path, prediction_and_reference):
    prediction, reference = prediction_and_reference
    output = tmp_path / 'result.json'
    evaluate_prediction(prediction, reference, output_json=output)
    sample = output.with_suffix('.sampling.npz')
    rows = _sample_arrays(sample)['rows']
    names = prediction.obs_names.to_numpy(copy=True)
    unsampled = np.setdiff1d(np.arange(prediction.n_obs), rows)[0]
    names[unsampled] = 'changed-unsampled-cell'
    prediction.obs_names = names
    with pytest.raises(ValueError, match='full cell identity'):
        evaluate_prediction(prediction, reference, sampling_npz=sample)


@pytest.mark.parametrize('rows,match', [
    (np.arange(16, dtype=float), 'integers'),
    (np.ones(16, dtype=bool), 'integers'),
    (np.arange(16).reshape(4, 4), 'sorted, unique'),
    (np.repeat(1, 16), 'sorted, unique'),
    (np.arange(16)[::-1], 'sorted, unique'),
    (np.arange(15), 'sorted, unique'),
    (np.arange(33), 'sorted, unique'),
    (np.arange(64, 80), 'sorted, unique'),
])
def test_invalid_sampling_rows_fail_before_metric_computation(tmp_path, prediction_and_reference, rows, match):
    prediction, reference = prediction_and_reference
    path = tmp_path / 'rows.npz'
    np.savez(path, rows=rows)
    with pytest.raises(ValueError, match=match):
        evaluate_prediction(prediction, reference, sampling_npz=path)


@pytest.mark.parametrize('keyword,value,match', [
    ('spatial_scale', True, 'spatial_scale'),
    ('spatial_scale', np.bool_(True), 'spatial_scale'),
    ('spatial_scale', np.inf, 'spatial_scale'),
    ('spatial_scale', 0, 'spatial_scale'),
    ('spatial_offset', 1., 'spatial_offset'),
    ('spatial_offset', [True, False], 'spatial_offset'),
    ('spatial_offset', [1j, 0], 'spatial_offset'),
    ('spatial_offset', ['1', '2'], 'spatial_offset'),
    ('spatial_offset', [np.nan, 0], 'spatial_offset'),
    ('spatial_key', '', 'spatial_key'),
    ('model_label', 42, 'model_label'),
    ('sampling_key', '  ', 'sampling_key'),
    ('overwrite', 1, 'overwrite'),
])
def test_configuration_is_rejected_before_prediction_io(prediction_and_reference, keyword, value, match):
    _, reference = prediction_and_reference
    with pytest.raises(ValueError, match=match):
        evaluate_prediction('missing-prediction.h5ad', reference, **{keyword: value})


def test_transformed_coordinates_must_remain_finite(prediction_and_reference):
    prediction, reference = prediction_and_reference
    with pytest.raises(ValueError, match='Transformed spatial coordinates'):
        evaluate_prediction(prediction, reference, spatial_offset=[1e300, 0])


def test_duplicate_prediction_cell_ids_are_rejected(prediction_and_reference):
    prediction, reference = prediction_and_reference
    prediction.obs_names = np.repeat('duplicate', prediction.n_obs)
    with pytest.raises(ValueError, match='unique and nonempty'):
        evaluate_prediction(prediction, reference)


def test_no_overwrite_checks_both_result_files_before_prediction_io(tmp_path, prediction_and_reference):
    _, reference = prediction_and_reference
    output = tmp_path / 'result.json'
    output.with_suffix('.sampling.npz').write_bytes(b'existing sampling')
    with pytest.raises(FileExistsError):
        evaluate_prediction('missing-prediction.h5ad', reference, output_json=output)
    assert output.with_suffix('.sampling.npz').read_bytes() == b'existing sampling'
    assert not output.exists()


@pytest.mark.parametrize('overwrite', [False, True])
def test_second_publication_failure_rolls_back_both_outputs(tmp_path, monkeypatch, overwrite):
    output = tmp_path / 'result.json'
    sampling = output.with_suffix('.sampling.npz')
    if overwrite:
        output.write_bytes(b'original JSON')
        sampling.write_bytes(b'original NPZ')
    original = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    operation = evaluator.os.replace if overwrite else evaluator.os.link
    def fail_second(source, destination, *args, **kwargs):
        if Path(destination) == output and Path(source).name == 'score.json':
            raise OSError('second publication failed')
        return operation(source, destination, *args, **kwargs)
    monkeypatch.setattr(evaluator.os, 'replace' if overwrite else 'link', fail_second)
    with pytest.raises(OSError, match='second publication failed'):
        evaluator._save_evaluation(output, {'score': 1}, {'rows': np.arange(16)}, overwrite=overwrite)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original


@pytest.mark.parametrize('stage', ['json', 'npz'])
@pytest.mark.parametrize('existing', [False, True])
def test_serialization_failure_leaves_no_partial_output(tmp_path, monkeypatch, stage, existing):
    output = tmp_path / 'result.json'
    if existing:
        output.write_bytes(b'original JSON')
        output.with_suffix('.sampling.npz').write_bytes(b'original NPZ')
    original = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = {'not_serializable': object()} if stage == 'json' else {'score': 1}
    if stage == 'npz':
        def fail_npz(*args, **kwargs):
            raise OSError('NPZ serialization failed')
        monkeypatch.setattr(evaluator.np, 'savez', fail_npz)
    with pytest.raises(TypeError if stage == 'json' else OSError):
        evaluator._save_evaluation(output, result, {'rows': np.arange(16)}, overwrite=existing)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original


def _score_fixture():
    return json.loads((Path(__file__).parent / 'fixtures/evaluation_synthetic.json').read_text())


@pytest.mark.parametrize('name,value', [('n_prediction', True), ('n_target', np.bool_(True)),
                                       ('n_prediction', 1.5), ('n_target', 0)])
def test_score_counts_reject_boolean_fractional_and_empty_target(name, value):
    fixture = _score_fixture()
    counts = dict(n_prediction=fixture['n_prediction'], n_target=fixture['n_target'])
    counts[name] = value
    with pytest.raises(ValueError, match=name):
        score_nine_metrics(fixture['raw'], fixture['floor'], fixture['ceiling'], **counts)


@pytest.mark.parametrize('value', [True, np.bool_(True), np.nan, np.inf, 1j, '0.1'])
def test_score_rejects_nonreal_boolean_or_nonfinite_raw_values(value):
    fixture = _score_fixture()
    fixture['raw']['mmd_u'] = value
    with pytest.raises(ValueError, match='finite real scalar'):
        score_nine_metrics(fixture['raw'], fixture['floor'], fixture['ceiling'],
                           n_prediction=fixture['n_prediction'], n_target=fixture['n_target'])


def test_negative_css_is_rejected_but_unbiased_mmd_remains_valid():
    fixture = _score_fixture()
    fixture['raw']['mmd_u'] = -0.01
    fixture['raw']['neighborhood_mmd'] = -0.01
    score = score_nine_metrics(fixture['raw'], fixture['floor'], fixture['ceiling'],
                              n_prediction=fixture['n_prediction'], n_target=fixture['n_target'])
    assert score['raw']['mmd_u'] == score['raw']['neighborhood_mmd'] == -0.01
    fixture['raw']['variogram'] = -0.01
    with pytest.raises(ValueError, match='CSS variogram must be nonnegative'):
        score_nine_metrics(fixture['raw'], fixture['floor'], fixture['ceiling'],
                           n_prediction=fixture['n_prediction'], n_target=fixture['n_target'])
