"""Keep whole-cloud defaults while reproducing the original human ROI inverse."""
from dataclasses import replace
import importlib
import json

import anndata as ad
import numpy as np
import pytest

from field.common.sampling import scale_shape
from field.inference.predict import predict
from test_inference_integration import tiny_prediction


@pytest.mark.parametrize('policy', ['whole_cloud', 'source_frame_affine'])
def test_explicit_geometry_policy_preserves_shared_parent_rows(tiny_prediction, tmp_path, monkeypatch, policy):
    config, _ = tiny_prediction
    frame = {'center': [100., -70.], 'rms': 25.}
    path = tmp_path / 'frame.json'
    path.write_text(json.dumps(frame))
    module = importlib.import_module('field.inference.predict')
    original = module.rollout
    captured = {}

    def record(*args, **kwargs):
        states, q, logw = original(*args, **kwargs)
        states[:, :2] += np.array([.4, -.3], dtype=np.float32)
        captured['states'] = states.copy()
        return states, q, logw

    monkeypatch.setattr(module, 'rollout', record)
    output = predict(replace(config, source_frame=str(path), geometry_policy=policy, apply_ca=False))
    data = ad.read_h5ad(output)
    parents = data.obs.source_parent_index.to_numpy()
    xy = captured['states'][:, :2]
    if policy == 'source_frame_affine':
        expected = (xy[parents] * (frame['rms'] * config.scale_ratio) + np.asarray(frame['center'])).astype(np.float32)
        recentered = scale_shape(xy, parents, frame['rms'] * config.scale_ratio, np.asarray(frame['center']))
        assert not np.allclose(expected, recentered)
    else:
        expected = scale_shape(xy, parents, frame['rms'] * config.scale_ratio, np.asarray(frame['center']))
    np.testing.assert_array_equal(data.obsm['spatial'], expected)
    assert data.uns['forecast_provenance']['configuration']['geometry_policy'] == policy


@pytest.mark.parametrize('policy', ['invalid', None, False, []])
def test_invalid_policy_is_rejected(tiny_prediction, policy):
    config, _ = tiny_prediction
    with pytest.raises(ValueError, match='geometry_policy'):
        replace(config, geometry_policy=policy)


def test_roi_policy_requires_recorded_frame_and_default_is_unchanged(tiny_prediction):
    config, _ = tiny_prediction
    assert config.geometry_policy == 'whole_cloud'
    with pytest.raises(ValueError, match='explicit source_frame'):
        replace(config, geometry_policy='source_frame_affine')
