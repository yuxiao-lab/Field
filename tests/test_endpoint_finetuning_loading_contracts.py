"""Complete checkpoint loading must preserve endpoint training and its RNG stream."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from field.models import SharedStageFlowModel, ResidualWideDecoder, loading
from field.training.dataset import CachedFlowDataset
from field.training.endpoint_finetuning_math import freeze_gene_only
from field.training.fm_math import loss_values
from test_endpoint_finetuning_entrypoint_contracts import resources, run


def test_shared_loaders_preserve_endpoint_construction_and_training_loss(tmp_path):
    root, flow_path, decoder_path, _, _ = resources(tmp_path)
    flow_payload = torch.load(flow_path, map_location='cpu', weights_only=False)
    decoder_payload = torch.load(decoder_path, map_location='cpu', weights_only=False)

    # Reproduce the former endpoint constructor order, including the frozen copy.
    torch.manual_seed(90210)
    old_model = SharedStageFlowModel(**flow_payload['model_config'])
    old_model.load_state_dict(flow_payload['model_state_dict'], strict=True)
    old_model.to('cpu')
    old_names = freeze_gene_only(old_model)
    old_frozen = SharedStageFlowModel(**flow_payload['model_config'])
    old_frozen.load_state_dict(flow_payload['model_state_dict'], strict=True)
    old_frozen.to('cpu').eval().requires_grad_(False)
    old_decoder = ResidualWideDecoder(**{name: int(decoder_payload[name]) for name in
        ('input_dim', 'n_genes', 'width', 'expansion', 'n_blocks')})
    old_decoder.load_state_dict(decoder_payload['model_state_dict'], strict=True)
    old_decoder.to('cpu').eval().requires_grad_(False)
    old_rng = torch.random.get_rng_state()

    torch.manual_seed(90210)
    model = loading._flow_from_payload(flow_payload, device='cpu').train()
    names = freeze_gene_only(model)
    frozen = loading._flow_from_payload(flow_payload, device='cpu')
    decoder = loading._decoder_from_payload(decoder_payload, device='cpu')
    torch.testing.assert_close(torch.random.get_rng_state(), old_rng, rtol=0, atol=0)
    assert names == old_names
    assert model.stage_embedding is model.gene_stage_embedding
    for actual, expected in ((model, old_model), (frozen, old_frozen), (decoder, old_decoder)):
        assert [module.training for module in actual.modules()] == [module.training for module in expected.modules()]
        assert [p.requires_grad for p in actual.parameters()] == [p.requires_grad for p in expected.parameters()]
        for name, value in actual.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)

    args = flow_payload['args']
    dataset = CachedFlowDataset(root, ['train'], stage_order=flow_payload['stage_order'],
        stage_time_map=flow_payload['stage_time_map'],
        **{name: args[name] for name in ('spatial_coordinate_mode', 'source_context_mode',
           'knn_context_k', 'stage_time_gamma', 'time_fourier_bands')})
    batch = dataset.complete_unit_batch(np.array([0]), np.random.default_rng(735))
    results = []
    for candidate in (old_model, model):
        torch.random.set_rng_state(old_rng)
        loss, metrics = loss_values(candidate, batch, torch.device('cpu'), SimpleNamespace(**args))
        loss.backward()
        results.append((loss.detach(), metrics, torch.random.get_rng_state()))
    for actual, expected in zip(results[1], results[0]):
        if isinstance(actual, dict):
            assert actual.keys() == expected.keys()
            for key in actual:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(model.parameters(), old_model.parameters()):
        if expected.grad is None:
            assert actual.grad is None
        else:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


@pytest.mark.parametrize('corruption', ['flow_alias', 'flow_nonfinite', 'decoder_nonfinite'])
def test_endpoint_rejects_inconsistent_complete_checkpoints(tmp_path, monkeypatch, corruption):
    res = resources(tmp_path)
    path = res[2] if corruption.startswith('decoder') else res[1]
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload['model_state_dict']
    if corruption == 'flow_alias':
        state['gene_stage_embedding.weight'] = state['stage_embedding.weight'].clone() + 1
    else:
        next(iter(state.values())).reshape(-1)[0] = float('nan')
    torch.save(payload, path)
    cls = 'ResidualWideDecoder' if corruption.startswith('decoder') else 'SharedStageFlowModel'
    monkeypatch.setattr(loading, cls, lambda *a, **kw: pytest.fail('Invalid weights allocated a model'))
    with pytest.raises(ValueError, match='Shared stage|Nonfinite'):
        run(res, tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
