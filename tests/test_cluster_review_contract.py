"""Offline contracts for review provenance, validation, and recoverable writes."""

import json
import os
from pathlib import Path
import shutil

import anndata as ad
import pytest

from field.data_preprocessing import cluster_review as review
from test_preprocessing_cluster_review import decision, packets


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """Never consult installed credentials or open a real network connection."""
    monkeypatch.setattr(review, '_vision_credential', lambda config: None)
    monkeypatch.setattr(
        review, 'urlopen', lambda *args, **kwargs: pytest.fail('Unexpected network request')
    )


def config(**kwargs):
    return review.VisionReviewConfig(
        'https://example.invalid/v1', 'offline-model',
        require_human_approval=False, **kwargs
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value))


def assert_review_rejected(manifest, output, cfg):
    """Either explicit rejection or an incomplete report is a safe outcome."""
    try:
        result = review.review_cluster_pairs(
            manifest, output, cfg,
            transport=lambda *args: pytest.fail('Invalid artifacts must not reach transport'),
        )
    except ValueError:
        return
    assert not result['complete']


def assert_batch_rejected(manifest, output, cfg):
    try:
        result = review.review_cluster_batch([manifest], output, cfg, apply_labels=True)
    except (ValueError, FileNotFoundError):
        return
    assert not result['complete'] or not result['labels_applied']


@pytest.mark.parametrize(('field', 'value'), [
    ('confidence_threshold', True),
    ('confidence_threshold', False),
    ('confidence_threshold', float('nan')),
    ('confidence_threshold', float('inf')),
    ('confidence_threshold', float('-inf')),
    ('timeout_seconds', True),
    ('timeout_seconds', False),
    ('timeout_seconds', float('nan')),
    ('timeout_seconds', float('inf')),
    ('timeout_seconds', float('-inf')),
    ('retries', True),
    ('retries', 1.5),
    ('retries', '2'),
    ('retries', float('nan')),
    ('retries', float('inf')),
    ('json_mode', 0),
    ('json_mode', 1),
    ('json_mode', 'true'),
    ('json_mode', None),
])
def test_config_rejects_unsafe_scalar_types(field, value):
    with pytest.raises(ValueError):
        config(**{field: value})


@pytest.mark.parametrize('pair_id', ['.', '..'])
def test_prepare_rejects_dot_pair_ids_without_output(packets, tmp_path, pair_id):
    manifest = read_json(packets)
    output = tmp_path / 'invalid_pair'
    with pytest.raises(ValueError):
        review.prepare_cluster_review(
            manifest['source'], manifest['target'], output, pair_id=pair_id
        )
    assert not output.exists()


@pytest.mark.parametrize('problem', [
    'empty_source', 'one_coordinate_column', 'duplicate_obs_names',
    'stable_cluster_identity_mismatch',
])
def test_prepare_invalid_input_leaves_no_output(packets, tmp_path, problem):
    manifest = read_json(packets)
    source = Path(manifest['source'])
    data = ad.read_h5ad(source)
    if problem == 'empty_source':
        data = data[:0].copy()
    elif problem == 'one_coordinate_column':
        data.obsm['spatial'] = data.obsm['spatial'][:, :1].copy()
    elif problem == 'duplicate_obs_names':
        names = list(data.obs_names)
        names[1] = names[0]
        data.obs_names = names
    else:
        data.obs['final_cluster'] = data.obs['final_cluster'].astype(str)
        data.obs.loc[data.obs_names[0], 'final_cluster'] = 'iter01_c0'
    data.write_h5ad(source)
    output = tmp_path / 'invalid_input'
    with pytest.raises(ValueError):
        review.prepare_cluster_review(source, manifest['target'], output, pair_id='pair')
    assert not output.exists()


@pytest.mark.parametrize('problem', [
    'empty_review', 'empty_labels', 'empty_packets', 'duplicate_labels',
    'duplicate_packets', 'packet_label_mismatch',
])
def test_manifest_requires_nonempty_unique_matching_clusters(packets, tmp_path, problem):
    manifest = read_json(packets)
    if problem == 'empty_review':
        manifest['labels'] = []
        manifest['packets'] = []
    elif problem == 'empty_labels':
        manifest['labels'] = []
    elif problem == 'empty_packets':
        manifest['packets'] = []
    elif problem == 'duplicate_labels':
        manifest['labels'].append(manifest['labels'][0])
    elif problem == 'duplicate_packets':
        manifest['packets'].append(manifest['packets'][0].copy())
    else:
        manifest['packets'][0]['cluster_id'] = 'iter99_c0'
    write_json(packets, manifest)
    output = tmp_path / 'invalid_manifest'
    assert_review_rejected(packets, output, config())
    with pytest.raises((ValueError, FileNotFoundError)):
        review.apply_cluster_review(packets, output, tmp_path / 'must_not_apply')
    assert not (tmp_path / 'must_not_apply').exists()


@pytest.mark.parametrize('problem', ['truncated_cache', 'invalid_cache', 'image_hash'])
def test_invalid_resume_artifacts_revoke_applicable_rules(packets, tmp_path, problem):
    cfg = config()
    output = tmp_path / 'review'
    result = review.review_cluster_pairs(packets, output, cfg, transport=lambda *args: decision())
    assert result['complete']
    assert read_json(output / 'automatic_label_rules.json')['approved']
    cached = output / 'iter00_c0.json'
    if problem == 'truncated_cache':
        cached.write_text('{"cluster_id":')
    elif problem == 'invalid_cache':
        value = read_json(cached)
        value['confidence'] = 2
        write_json(cached, value)
    else:
        packet = read_json(packets)['packets'][0]
        image = packets.parent / packet['image']
        image.write_bytes(image.read_bytes() + b'changed')
    assert_review_rejected(packets, output, cfg)
    with pytest.raises((ValueError, FileNotFoundError)):
        review.apply_cluster_review(packets, output, tmp_path / 'stale_labels')
    assert not (tmp_path / 'stale_labels').exists()


def test_nonempty_review_directory_without_run_is_not_adopted(packets, tmp_path):
    output = tmp_path / 'orphan_review'
    output.mkdir()
    orphan = output / 'iter00_c0.json'
    write_json(orphan, decision())
    before = orphan.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        review.review_cluster_pairs(packets, output, config(), transport=lambda *args: decision())
    assert orphan.read_bytes() == before
    assert not (output / 'RUN.json').exists()


@pytest.mark.parametrize('mode', ['fully_cached', 'minimum_cell_rule_only'])
def test_no_credential_required_when_no_api_request_is_needed(packets, tmp_path, monkeypatch, mode):
    output = tmp_path / 'review'
    cfg = config(min_cells_per_side=1000 if mode == 'minimum_cell_rule_only' else 20)
    if mode == 'fully_cached':
        assert review.review_cluster_pairs(
            packets, output, cfg, transport=lambda *args: decision()
        )['complete']
    monkeypatch.setattr(
        review, '_call_vision', lambda *args: pytest.fail('No uncached API work is required')
    )
    result = review.review_cluster_pairs(packets, output, cfg)
    assert result['complete']
    assert len(result['decisions']) == 2
    if mode == 'minimum_cell_rule_only':
        assert all(item['effective_label'] == 'label2' for item in result['decisions'])


def test_apply_second_copy_failure_rolls_back_and_allows_same_path_retry(packets, tmp_path, monkeypatch):
    output = tmp_path / 'review'
    cfg = config()
    review.review_cluster_pairs(packets, output, cfg, transport=lambda *args: decision())
    destination = tmp_path / 'labeled'
    original_copy = shutil.copy2
    calls = []

    def failing_second_copy(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise OSError('Simulated second H5AD copy failure')
        return original_copy(*args, **kwargs)

    monkeypatch.setattr(shutil, 'copy2', failing_second_copy)
    with pytest.raises(OSError, match='Simulated second H5AD'):
        review.apply_cluster_review(packets, output, destination)
    assert len(calls) == 2
    assert not destination.exists()
    monkeypatch.setattr(shutil, 'copy2', original_copy)
    paths = review.apply_cluster_review(packets, output, destination)
    assert len(paths) == 2
    assert all(Path(path).is_file() for path in paths)
    assert (destination / 'COMPLETE.json').is_file()
    assert all(ad.read_h5ad(path).obs.single_unit_train_eligible.any() for path in paths)


@pytest.mark.parametrize('problem', ['missing_labeled_h5ad', 'source_changed', 'decision_changed'])
def test_batch_reuse_revalidates_artifacts_and_final_decisions(packets, tmp_path, monkeypatch, problem):
    monkeypatch.setattr(review, '_vision_credential', lambda cfg: 'offline-test-credential')
    monkeypatch.setattr(review, '_call_vision', lambda *args: decision())
    cfg = config()
    output = tmp_path / 'batch'
    initial = review.review_cluster_batch([packets], output, cfg, apply_labels=True)
    assert initial['complete'] and initial['labels_applied']
    labeled = output / 'pair' / 'labeled'
    marker = read_json(labeled / 'COMPLETE.json')
    assert all(ad.read_h5ad(path).obs.single_unit_train_eligible.any() for path in marker['paths'])
    if problem == 'missing_labeled_h5ad':
        Path(marker['paths'][1]).unlink()
    elif problem == 'source_changed':
        source = Path(read_json(packets)['source'])
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    else:
        cached = output / 'pair' / 'review' / 'iter00_c0.json'
        value = read_json(cached)
        value['label'] = 'label2'
        write_json(cached, value)
    assert_batch_rejected(packets, output, cfg)
    if problem == 'decision_changed':
        # The original label1 output cannot silently represent the new label2 decision.
        assert ad.read_h5ad(marker['paths'][0]).obs.single_unit_train_eligible.any()


def test_apply_preserves_sparse_expression_layers_and_metadata(packets, tmp_path):
    import hashlib

    import numpy as np
    import pandas as pd
    from scipy import sparse

    initial_manifest = read_json(packets)
    sources = [Path(initial_manifest[side]) for side in ('source', 'target')]
    originals = []
    source_hashes = []
    for side_number, source in enumerate(sources):
        data = ad.read_h5ad(source)
        expression = (
            np.arange(data.n_obs * data.n_vars, dtype=np.float32).reshape(data.shape)
            - data.n_obs / 2
        ) / 7
        expression[::3, 0] = 0
        expression[1::4, 1] = 0
        data.X = sparse.csr_matrix(expression)
        counts = np.arange(data.n_obs * data.n_vars, dtype=np.int32).reshape(data.shape) % 11
        counts[::2, 1] = 0
        data.layers['counts'] = sparse.csc_matrix(counts)
        data.var_names = ['gene_z', 'gene_a']
        data.var['reference_rank'] = np.array([9, 2], dtype=np.int16)
        data.obsm['spatial'] = data.obsm['spatial'] * np.array([1.5, -0.75]) + side_number + 0.25
        data.obs['manual_training_label'] = pd.Categorical(
            ['label1' if i % 2 else 'label2' for i in range(data.n_obs)],
            categories=['label2', 'label1'], ordered=True,
        )
        data.obs['quality_score'] = np.linspace(0.125, 0.875, data.n_obs, dtype=np.float32)
        data.obs['manual_checked'] = np.arange(data.n_obs) % 3 == 0
        data.write_h5ad(source)
        originals.append(ad.read_h5ad(source))
        source_hashes.append(hashlib.sha256(source.read_bytes()).hexdigest())

    manifest = review.prepare_cluster_review(*sources, tmp_path / 'rich_packets', pair_id='rich_pair')
    output = tmp_path / 'rich_review'
    assert review.review_cluster_pairs(
        manifest, output, config(), transport=lambda *args: decision()
    )['complete']
    destinations = review.apply_cluster_review(manifest, output, tmp_path / 'rich_labels')

    for source, expected_hash, original, destination in zip(
        sources, source_hashes, originals, destinations
    ):
        written = ad.read_h5ad(destination)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_hash
        assert sparse.issparse(written.X)
        assert sparse.issparse(written.layers['counts'])
        assert written.X.dtype == original.X.dtype
        assert written.layers['counts'].dtype == original.layers['counts'].dtype
        np.testing.assert_array_equal(written.X.toarray(), original.X.toarray())
        np.testing.assert_array_equal(
            written.layers['counts'].toarray(), original.layers['counts'].toarray()
        )
        assert not np.array_equal(written.X.toarray(), written.layers['counts'].toarray())
        pd.testing.assert_frame_equal(written.var, original.var, check_exact=True)
        assert written.var_names.tolist() == ['gene_z', 'gene_a']
        np.testing.assert_array_equal(written.obsm['spatial'], original.obsm['spatial'])
        pd.testing.assert_frame_equal(
            written.obs.loc[:, original.obs.columns], original.obs, check_exact=True
        )
        assert written.obs.columns.tolist() == original.obs.columns.tolist() + [
            'auto_training_label', 'single_unit_train_eligible'
        ]
        assert written.obs.single_unit_train_eligible.any()
        assert not written.obs.single_unit_train_eligible.all()


def test_changed_cached_decision_cannot_reuse_human_approval(packets, tmp_path):
    cfg = review.VisionReviewConfig('https://example.invalid/v1', 'offline-model')
    output = tmp_path / 'human_review'
    assert review.review_cluster_pairs(
        packets, output, cfg, transport=lambda *args: decision()
    )['complete']
    assert not read_json(output / 'automatic_label_rules.json')['approved']
    review.approve_cluster_review(output, reviewer='offline-reviewer')
    approval = (output / 'HUMAN_APPROVAL.json').read_bytes()
    assert read_json(output / 'automatic_label_rules.json')['approved']

    cached = output / 'iter00_c0.json'
    changed = read_json(cached)
    changed['label'] = 'label2'
    write_json(cached, changed)
    before_resume = tmp_path / 'labels_before_resume'
    with pytest.raises((ValueError, FileNotFoundError)):
        review.apply_cluster_review(packets, output, before_resume)
    assert not before_resume.exists()

    assert_review_rejected(packets, output, cfg)
    after_resume = tmp_path / 'labels_after_resume'
    with pytest.raises((ValueError, FileNotFoundError)):
        review.apply_cluster_review(packets, output, after_resume)
    assert not after_resume.exists()
    assert (output / 'HUMAN_APPROVAL.json').read_bytes() == approval
