"""Frozen annotation resource, gene mapping and safe row-aligned writeback contracts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

from field.inference.annotation import AnnotationResult, TissueClassifier, _network, annotate_tissues


@pytest.fixture
def annotation_resources(tmp_path):
    root = tmp_path / 'classifier'
    (root / 'prepared').mkdir(parents=True)
    union = [f'G{i}' for i in range(8)]
    selected = union[:5]
    anchors = union[:2]
    rng = np.random.default_rng(4)
    transform = dict(selected_genes=np.asarray(selected), variable_index=np.arange(5),
                     mean=np.array([5., 5., 3., 4., 2.], dtype=np.float32),
                     std=np.array([2., 2., 1., 2., 1.], dtype=np.float32),
                     marker_positions=np.array([1, 3]), pca_mean=np.zeros(5, dtype=np.float32),
                     components=rng.normal(size=(2, 5)).astype(np.float32),
                     pc_std=np.array([2., 3.], dtype=np.float32))
    np.savez(root / 'prepared/transform.npz', **transform)
    (root / 'prepared/union_genes.txt').write_text('\n'.join(union) + '\n')
    (root / 'prepared/normalization_anchor_genes.txt').write_text('\n'.join(anchors) + '\n')
    info = dict(feature_schema='real_train_gene_union_v1', labels=['Brain', 'Liver', 'Other'],
                n_union_genes=8, n_normalization_anchors=2, n_variable=5, pca_dim=2,
                expression_dim=7, spatiotemporal_dim=10, coordinate_radius=100.)
    (root / 'prepared/COMPLETE.json').write_text(json.dumps(info))
    for offset, arm in enumerate(('expression', 'spatiotemporal')):
        (root / arm).mkdir()
        torch.manual_seed(100 + offset)
        model = _network(7 + 3 * offset, 3)
        torch.save(dict(input_dim=7 + 3 * offset, n_classes=3, labels=info['labels'],
                        state_dict=model.state_dict()), root / arm / 'classifier.pt')
        (root / arm / 'TRAINING_COMPLETE.json').write_text(json.dumps(
            dict(acceptance_threshold=.7, checkpoint_epoch=2)))
    return root


@pytest.fixture
def annotation_input():
    counts = np.array([[4, 5, 2, 0, 3, 1, 2, 3], [7, 2, 3, 4, 5, 0, 1, 2],
                       [3, 8, 1, 2, 4, 7, 0, 1], [2, 3, 4, 5, 0, 0, 2, 1],
                       [9, 4, 1, 0, 3, 2, 5, 1]], dtype=np.float32)
    result = ad.AnnData(counts.copy(), obs=pd.DataFrame(index=[f'cell{i}' for i in range(5)]),
                        var=pd.DataFrame(index=[f'G{i}' for i in range(8)]))
    result.layers['count'] = counts.copy()
    result.obsm['spatial'] = np.array([[0, 1], [2, 3], [4, 1], [3, 2], [1, 5]], dtype=np.float32)
    result.obs['source_parent_index'] = [4, 2, 4, 1, 3]
    return result


def _replace_transform(root, **updates):
    path = root / 'prepared/transform.npz'
    with np.load(path) as data:
        transform = {key: data[key] for key in data.files}
    transform.update(updates)
    np.savez(path, **transform)


@pytest.mark.parametrize('arm', ['expression', 'spatiotemporal'])
def test_frozen_loading_and_predict_do_not_mutate_inputs(annotation_resources, annotation_input, arm):
    model = TissueClassifier.load(annotation_resources, arm=arm)
    assert not model._network.training and not any(p.requires_grad for p in model._network.parameters())
    before = annotation_input.copy()
    result = model.predict(annotation_input, age=12.5, expression_scale='counts', batch_size=2)
    assert result.obs.index.equals(before.obs_names)
    assert result.probabilities.shape == (5, 3)
    np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-6)
    assert result.obs.annotation.astype(str).tolist() == np.asarray(result.labels)[result.probabilities.argmax(1)].tolist()
    np.testing.assert_array_equal(result.obs.annotation_accepted.to_numpy(), result.probabilities.max(1) >= .7)
    assert result.metadata['source_labels_used'] is False and result.metadata['observed_target_used'] is False
    np.testing.assert_array_equal(annotation_input.X, before.X)
    np.testing.assert_array_equal(annotation_input.obsm['spatial'], before.obsm['spatial'])
    pd.testing.assert_frame_equal(annotation_input.obs, before.obs)


def test_gene_reordering_preserves_predictions_and_cells(annotation_resources, annotation_input):
    model = TissueClassifier.load(annotation_resources)
    original = model.predict(annotation_input, age=12.5, expression_scale='counts')
    reordered = annotation_input[:, [4, 0, 7, 1, 2, 6, 3, 5]].copy()
    actual = model.predict(reordered, age=12.5, expression_scale='counts')
    np.testing.assert_array_equal(actual.probabilities, original.probabilities)
    pd.testing.assert_frame_equal(actual.obs, original.obs)


@pytest.mark.parametrize('arm', ['expression', 'spatiotemporal'])
def test_counts_log_layer_sparse_and_backed_paths_agree(annotation_resources, annotation_input, tmp_path, arm):
    model = TissueClassifier.load(annotation_resources, arm=arm)
    baseline = model.predict(annotation_input, age=12.5, expression_scale='counts', batch_size=5)
    log = annotation_input.copy()
    log.X = np.log1p(log.X)
    dense = model.predict(log, age=12.5, batch_size=2)
    layer = model.predict(log, age=12.5, expression_scale='counts', layer='count', batch_size=3)
    log.X = sparse.csr_matrix(log.X)
    sparse_result = model.predict(log, age=12.5, batch_size=2)
    path = tmp_path / 'source.h5ad'
    log.write_h5ad(path)
    backed = model.predict(path, age=12.5, batch_size=2)
    for result in (dense, layer, sparse_result, backed):
        np.testing.assert_allclose(result.probabilities, baseline.probabilities, rtol=2e-6, atol=2e-7)
        assert result.obs.annotation.tolist() == baseline.obs.annotation.tolist()
        assert result.obs.index.equals(baseline.obs.index)


def test_missing_nonanchor_is_explicit_but_missing_anchor_is_rejected(annotation_resources, annotation_input):
    model = TissueClassifier.load(annotation_resources)
    subset = annotation_input[:, ['G0', 'G1', 'G2', 'G4']].copy()
    result = model.predict(subset, age=12.5, expression_scale='counts')
    assert result.metadata['missing_feature_genes'] == ['G3']
    assert result.metadata['n_measured_markers'] == 1
    assert len(result.obs) == len(annotation_input)
    with pytest.raises(ValueError, match='normalization-anchor'):
        model.predict(annotation_input[:, 1:].copy(), age=12.5, expression_scale='counts')


def test_expression_arm_ignores_age_and_does_not_need_xy(annotation_resources, annotation_input):
    model = TissueClassifier.load(annotation_resources, arm='expression')
    del annotation_input.obsm['spatial']
    first = model.predict(annotation_input, age=11.5, expression_scale='counts')
    later = model.predict(annotation_input, age=12.5, expression_scale='counts')
    np.testing.assert_array_equal(first.probabilities, later.probabilities)
    with pytest.raises(ValueError, match='only to the spatiotemporal'):
        model.predict(annotation_input, age=12.5, expression_scale='counts', coordinate_center=[0., 0.])


def test_explicit_slice_center_preserves_subset_context(annotation_resources, annotation_input):
    model = TissueClassifier.load(annotation_resources)
    center = annotation_input.obsm['spatial'].mean(0)
    whole = model.predict(annotation_input, age=12.5, expression_scale='counts', batch_size=2)
    subset = annotation_input[[1, 4]].copy()
    part = model.predict(subset, age=12.5, expression_scale='counts', coordinate_center=center, batch_size=2)
    np.testing.assert_allclose(part.probabilities, whole.probabilities[[1, 4]], atol=1e-7, rtol=1e-6)
    assert part.metadata['coordinate_center_source'] == 'explicit'


@pytest.mark.parametrize('change', [dict(age=True), dict(age=0), dict(age=np.nan), dict(age='12.5'),
                                    dict(batch_size=True), dict(batch_size=1.5), dict(batch_size=0),
                                    dict(expression_scale='CPM')])
def test_invalid_predict_settings_fail(annotation_resources, annotation_input, change):
    model = TissueClassifier.load(annotation_resources)
    kwargs = dict(age=12.5, expression_scale='counts')
    kwargs.update(change)
    with pytest.raises(ValueError):
        model.predict(annotation_input, **kwargs)


@pytest.mark.parametrize('kind', ['negative', 'nan', 'zero_anchor', 'duplicate_cell', 'duplicate_gene', 'missing_xy'])
def test_bad_input_data_are_not_silently_filtered(annotation_resources, annotation_input, kind):
    model = TissueClassifier.load(annotation_resources)
    if kind == 'negative': annotation_input.X[0, 0] = -1
    elif kind == 'nan': annotation_input.X[0, 0] = np.nan
    elif kind == 'zero_anchor': annotation_input.X[0, :2] = 0
    elif kind == 'duplicate_cell': annotation_input.obs_names = ['same'] * 5
    elif kind == 'duplicate_gene': annotation_input.var_names = ['same'] * 8
    else: del annotation_input.obsm['spatial']
    with pytest.raises((ValueError, KeyError)):
        model.predict(annotation_input, age=12.5, expression_scale='counts')


@pytest.mark.parametrize('change', [dict(variable_index=np.array([0, 1, 2, 3, 99])),
                                    dict(marker_positions=np.array([1, 1])),
                                    dict(std=np.zeros(5)), dict(pc_std=np.array([1., np.nan])),
                                    dict(components=np.ones((2, 6)))])
def test_invalid_frozen_transforms_fail_before_inference(annotation_resources, change):
    _replace_transform(annotation_resources, **change)
    with pytest.raises(ValueError):
        TissueClassifier.load(annotation_resources)


def test_bundle_checksums_bind_all_declared_resources(annotation_resources):
    names = ['prepared/COMPLETE.json', 'prepared/transform.npz', 'prepared/union_genes.txt',
             'prepared/normalization_anchor_genes.txt', 'spatiotemporal/classifier.pt',
             'spatiotemporal/TRAINING_COMPLETE.json']
    bundle = dict(format='spatialt_tissue_annotation_v1', sha256={
        name: hashlib.sha256((annotation_resources / name).read_bytes()).hexdigest() for name in names})
    (annotation_resources / 'bundle.json').write_text(json.dumps(bundle))
    TissueClassifier.load(annotation_resources)
    with (annotation_resources / names[-1]).open('a') as stream: stream.write(' ')
    with pytest.raises(ValueError, match='checksum mismatch'):
        TissueClassifier.load(annotation_resources)


def test_checkpoint_label_order_is_not_silently_changed(annotation_resources):
    path = annotation_resources / 'spatiotemporal/classifier.pt'
    data = torch.load(path, weights_only=True)
    data['labels'] = data['labels'][::-1]
    torch.save(data, path)
    with pytest.raises(ValueError, match='disagrees'):
        TissueClassifier.load(annotation_resources)


def test_apply_preserves_parent_expression_coordinates_and_handles_collisions(annotation_resources, annotation_input):
    result = annotate_tissues(annotation_input, model_dir=annotation_resources, age=12.5, expression_scale='counts')
    before = annotation_input.copy()
    annotated = result.apply(annotation_input)
    assert annotated is not annotation_input and 'annotation' not in annotation_input.obs
    np.testing.assert_array_equal(annotated.X, before.X)
    np.testing.assert_array_equal(annotated.layers['count'], before.layers['count'])
    np.testing.assert_array_equal(annotated.obsm['spatial'], before.obsm['spatial'])
    pd.testing.assert_series_equal(annotated.obs.source_parent_index, before.obs.source_parent_index)
    with pytest.raises(ValueError, match='Existing annotation'):
        result.apply(annotated, copy=False)
    other = result.apply(annotated, prefix='tissue')
    assert 'tissue' in other.obs and 'tissue_probabilities' in other.obsm
    result.apply(annotated, copy=False, overwrite=True)
    assert annotated.uns['spatialt_annotation']['annotation']['labels'] == list(result.labels)
    with pytest.raises(ValueError, match='row order'):
        result.apply(annotation_input[::-1].copy())


@pytest.mark.parametrize('kind', ['complex_expression', 'complex_sparse', 'complex_xy', 'complex_center'])
def test_complex_input_cannot_be_silently_projected_to_real(annotation_resources, annotation_input, kind):
    model = TissueClassifier.load(annotation_resources)
    kwargs = {}
    if kind in ('complex_expression', 'complex_sparse'):
        annotation_input.X = annotation_input.X.astype(np.complex64) + 1j
        if kind == 'complex_sparse': annotation_input.X = sparse.csr_matrix(annotation_input.X)
    elif kind == 'complex_xy': annotation_input.obsm['spatial'] = annotation_input.obsm['spatial'].astype(np.complex64) + 1j
    else: kwargs['coordinate_center'] = [1 + 1j, 2 + 0j]
    with pytest.raises((ValueError, TypeError), match='real|complex|float'):
        model.predict(annotation_input, age=12.5, expression_scale='counts', **kwargs)


def test_complex_checkpoint_cannot_be_silently_projected_to_real(annotation_resources):
    path = annotation_resources / 'spatiotemporal/classifier.pt'
    data = torch.load(path, weights_only=True)
    key = next(iter(data['state_dict']))
    data['state_dict'][key] = data['state_dict'][key].to(torch.complex64) + 1j
    torch.save(data, path)
    with pytest.raises(ValueError, match='real|complex'):
        TissueClassifier.load(annotation_resources)


@pytest.mark.parametrize('kind', ['probability_shape', 'probability_nan', 'unknown_column'])
def test_invalid_result_fails_before_inplace_writeback(annotation_resources, annotation_input, kind):
    result = TissueClassifier.load(annotation_resources).predict(annotation_input, age=12.5, expression_scale='counts')
    if kind == 'probability_shape': result.probabilities = result.probabilities[:-1]
    elif kind == 'probability_nan': result.probabilities[0, 0] = np.nan
    else: result.obs['unexpected'] = 1
    before = annotation_input.copy()
    with pytest.raises(ValueError):
        result.apply(annotation_input, copy=False)
    pd.testing.assert_frame_equal(annotation_input.obs, before.obs)
    assert list(annotation_input.obsm) == list(before.obsm)
    assert annotation_input.uns == before.uns


def test_nonselected_genes_and_existing_labels_do_not_change_predictions(annotation_resources, annotation_input):
    model = TissueClassifier.load(annotation_resources)
    expected = model.predict(annotation_input, age=12.5, expression_scale='counts')
    annotation_input.X[:, 7] *= 10000
    annotation_input.obs['annotation'] = ['Unrelated'] * 5
    annotation_input.obs['target_annotation'] = ['Not read'] * 5
    actual = model.predict(annotation_input, age=12.5, expression_scale='counts')
    np.testing.assert_array_equal(actual.probabilities, expected.probabilities)
    assert actual.metadata['source_labels_used'] is False


def test_backed_handle_ownership_and_apply_rejection(annotation_resources, annotation_input, tmp_path):
    path = tmp_path / 'source.h5ad'
    annotation_input.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        model = TissueClassifier.load(annotation_resources)
        result = model.predict(backed, age=12.5, expression_scale='counts')
        assert backed.file.is_open
        with pytest.raises(ValueError, match='backed'):
            result.apply(backed)
        assert backed.file.is_open
    finally:
        backed.file.close()


def test_internally_opened_handle_closes_on_prediction_failure(annotation_resources, annotation_input, tmp_path, monkeypatch):
    annotation_input.X[0, :2] = 0
    path = tmp_path / 'bad.h5ad'
    annotation_input.write_h5ad(path)
    original = ad.read_h5ad
    opened = []
    def record(*args, **kwargs):
        data = original(*args, **kwargs)
        opened.append(data)
        return data
    monkeypatch.setattr(ad, 'read_h5ad', record)
    model = TissueClassifier.load(annotation_resources)
    with pytest.raises(ValueError, match='anchor total'):
        model.predict(path, age=12.5, expression_scale='counts')
    assert len(opened) == 1 and not opened[0].file.is_open


@pytest.mark.parametrize('field', ['mean', 'components', 'pc_std'])
def test_complex_frozen_transform_is_rejected_before_cast(annotation_resources, field):
    with np.load(annotation_resources / 'prepared/transform.npz') as archive:
        value = archive[field].astype(np.complex64) + 1j
    _replace_transform(annotation_resources, **{field: value})
    with pytest.raises(ValueError, match='real'):
        TissueClassifier.load(annotation_resources)


@pytest.mark.parametrize('kind', ['wrong_row_sum', 'negative_probability', 'over_one_probability',
                                  'metadata_label_order', 'probability_label_order', 'metadata_not_mapping'])
def test_result_consistency_failure_keeps_adata_untouched(annotation_resources, annotation_input, kind):
    result = TissueClassifier.load(annotation_resources).predict(annotation_input, age=12.5, expression_scale='counts')
    if kind == 'wrong_row_sum': result.probabilities[0] *= .5
    elif kind == 'negative_probability': result.probabilities[0, 0] = -.1
    elif kind == 'over_one_probability': result.probabilities[0, 0] = 1.1
    elif kind == 'metadata_label_order': result.metadata['labels'] = result.metadata['labels'][::-1]
    elif kind == 'probability_label_order': result.labels = result.labels[::-1]
    else: result.metadata = None
    before = annotation_input.copy()
    with pytest.raises(ValueError):
        result.apply(annotation_input, copy=False)
    pd.testing.assert_frame_equal(annotation_input.obs, before.obs)
    np.testing.assert_array_equal(annotation_input.X, before.X)
    np.testing.assert_array_equal(annotation_input.obsm['spatial'], before.obsm['spatial'])
    assert list(annotation_input.obsm) == list(before.obsm) and annotation_input.uns == before.uns


@pytest.mark.parametrize('threshold,accepted', [(0., True), (1.01, False)])
def test_acceptance_threshold_keeps_all_cells_and_preserves_sentinel(annotation_resources, annotation_input, threshold, accepted):
    path = annotation_resources / 'spatiotemporal/TRAINING_COMPLETE.json'
    record = json.loads(path.read_text())
    record['acceptance_threshold'] = threshold
    path.write_text(json.dumps(record))
    model = TissueClassifier.load(annotation_resources)
    result = model.predict(annotation_input, age=12.5, expression_scale='counts')
    assert result.obs.annotation_accepted.tolist() == [accepted] * len(annotation_input)
    assert result.obs.index.equals(annotation_input.obs_names)
    assert not (result.obs.annotation.astype(str) == 'Uncertain').any()
    assert ((result.obs.annotation_with_uncertainty.astype(str) == 'Uncertain') == (not accepted)).all()
    output = result.apply(annotation_input)
    assert output.n_obs == annotation_input.n_obs and output.n_vars == annotation_input.n_vars


def test_finite_float64_weight_overflow_is_rejected_before_loading(annotation_resources):
    path = annotation_resources / 'spatiotemporal/classifier.pt'
    checkpoint = torch.load(path, weights_only=True)
    name = next(iter(checkpoint['state_dict']))
    checkpoint['state_dict'][name] = torch.full_like(checkpoint['state_dict'][name], 1e100, dtype=torch.float64)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='float32'):
        TissueClassifier.load(annotation_resources)


def test_applied_probabilities_and_metadata_do_not_alias_mutable_result(annotation_resources, annotation_input):
    result = TissueClassifier.load(annotation_resources).predict(annotation_input, age=12.5, expression_scale='counts')
    output = result.apply(annotation_input)
    probabilities = output.obsm['annotation_probabilities'].copy()
    result.probabilities[:] = 0
    result.metadata['labels'].reverse()
    np.testing.assert_array_equal(output.obsm['annotation_probabilities'], probabilities)
    assert output.uns['spatialt_annotation']['annotation']['labels'] == list(result.labels)
