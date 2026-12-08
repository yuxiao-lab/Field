"""Current loader compatibility with both supported checkpoint metadata forms."""
from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import torch

from field.inference.bundle import FieldModel, create_model_file
from field.inference.predict import predict
from test_inference_integration import tiny_prediction


def assert_exact_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            # Runtime duration is the only nondeterministic history field.
            if name != 'seconds':
                assert_exact_state(actual[name], expected[name])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_exact_state(a, e)
    else:
        assert actual == expected


def test_old_and_new_checkpoint_metadata_preserve_predictions_and_bundle(tiny_prediction, tmp_path):
    config, _ = tiny_prediction
    payload = torch.load(config.flow_checkpoint, map_location='cpu', weights_only=False)
    legacy = dict(payload, h3_epoch=50, h3_fixed_epoch_selection=True,
                  final50_arm='C6', deployment_rollout='full-state and gene-state H3 inference')
    modern = dict(payload, endpoint_finetuning_epoch=50, endpoint_finetuning_fixed_epoch_selection=True)
    before, after = tmp_path / 'legacy.pt', tmp_path / 'modern.pt'
    torch.save(legacy, before)
    torch.save(modern, after)
    results = []
    for checkpoint in (before, after):
        path = predict(replace(config, flow_checkpoint=str(checkpoint),
                               parent_flow_checkpoint=config.flow_checkpoint,
                               output_path=str(tmp_path / (checkpoint.stem + '.h5ad'))))
        results.append(ad.read_h5ad(path))
    np.testing.assert_array_equal(results[0].X, results[1].X)
    pd.testing.assert_frame_equal(results[0].obs, results[1].obs)
    pd.testing.assert_frame_equal(results[0].var, results[1].var)
    for name in results[0].obsm:
        np.testing.assert_array_equal(results[0].obsm[name], results[1].obsm[name])
    bundle = create_model_file(before, config.decoder_checkpoint, tmp_path / 'legacy_bundle.pt')
    with FieldModel.load(bundle).components() as components:
        assert_exact_state(components.flow.state_dict(), payload['model_state_dict'])
