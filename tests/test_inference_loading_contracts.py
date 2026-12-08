import numpy as np
import pytest
import torch

from field.models import ResidualWideDecoder
from field.models import loading
from test_inference_integration import tiny_prediction


def rewrite(path, change):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    change(payload)
    torch.save(payload, path)


def test_loaded_components_are_frozen_and_preserve_decoder_outputs(tiny_prediction):
    config, expected = tiny_prediction
    components = loading.ModelComponents.from_checkpoints(config.flow_checkpoint, config.decoder_checkpoint)
    assert not components.flow.training and not components.decoder.training
    assert not any(p.requires_grad for model in (components.flow, components.decoder) for p in model.parameters())
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 17
    with torch.inference_mode():
        torch.testing.assert_close(components.decoder(x)[0], expected.eval()(x)[0], rtol=0, atol=0)


@pytest.mark.parametrize('name,value', [('input_dim', 4.5), ('width', True), ('expansion', 0), ('n_blocks', -1)])
def test_decoder_dimensions_cannot_be_silently_coerced(tiny_prediction, name, value):
    config, _ = tiny_prediction
    rewrite(config.decoder_checkpoint, lambda payload: payload.__setitem__(name, value))
    with pytest.raises(ValueError, match='integer'):
        loading.load_decoder_checkpoint(config.decoder_checkpoint)


@pytest.mark.parametrize('kind,bad_value', [('flow', np.nan), ('decoder', np.inf)])
def test_nonfinite_weights_fail_before_model_construction(tiny_prediction, monkeypatch, kind, bad_value):
    config, _ = tiny_prediction
    path = config.flow_checkpoint if kind == 'flow' else config.decoder_checkpoint
    def change(payload):
        next(iter(payload['model_state_dict'].values())).view(-1)[0] = bad_value
    rewrite(path, change)
    cls = 'SharedStageFlowModel' if kind == 'flow' else 'ResidualWideDecoder'
    monkeypatch.setattr(loading, cls, lambda *a, **kw: pytest.fail('Malformed weights allocated a model'))
    with pytest.raises(ValueError, match='Nonfinite'):
        getattr(loading, 'load_' + kind + '_checkpoint')(path)


def test_shared_stage_aliases_cannot_overwrite_one_another(tiny_prediction, monkeypatch):
    config, _ = tiny_prediction
    def change(payload):
        state = payload['model_state_dict']
        state['gene_stage_embedding.weight'] = state['stage_embedding.weight'].clone() + 1
    rewrite(config.flow_checkpoint, change)
    monkeypatch.setattr(loading, 'SharedStageFlowModel', lambda **kw: pytest.fail('Alias mismatch allocated a model'))
    with pytest.raises(ValueError, match='Shared stage'):
        loading.load_flow_checkpoint(config.flow_checkpoint)


@pytest.mark.parametrize('change', ['fractional_config', 'missing_config', 'malformed_state'])
def test_flow_structure_is_validated(tiny_prediction, change):
    config, _ = tiny_prediction
    def alter(payload):
        if change == 'fractional_config': payload['model_config']['hidden_dim'] = 8.5
        elif change == 'missing_config': payload.pop('model_config')
        else: payload['model_state_dict'] = {'bad': 'not a tensor'}
    rewrite(config.flow_checkpoint, alter)
    with pytest.raises(ValueError):
        loading.load_flow_checkpoint(config.flow_checkpoint)


def test_endpoint_finetuning_parent_checks_key_set_mutable_shapes_and_frozen_values():
    parent = dict(model_state_dict={'spatial_head.weight': torch.ones(2), 'gene_head.weight': torch.ones(3)})
    changed = dict(model_state_dict={name: value.clone() for name, value in parent['model_state_dict'].items()})
    changed['model_state_dict']['gene_head.weight'] += 1
    loading.validate_endpoint_finetuning_parent(changed, parent)
    changed['model_state_dict']['gene_head.weight'] = torch.ones(4)
    with pytest.raises(ValueError, match='shapes'):
        loading.validate_endpoint_finetuning_parent(changed, parent)
    changed['model_state_dict'].pop('gene_head.weight')
    with pytest.raises(ValueError, match='names'):
        loading.validate_endpoint_finetuning_parent(changed, parent)


def test_components_check_latent_compatibility_before_device_transfer(tiny_prediction, tmp_path, monkeypatch):
    config, _ = tiny_prediction
    decoder = ResidualWideDecoder(3, 7, 8, 12, 0)
    checkpoint = tmp_path / 'different.pt'
    torch.save(dict(input_dim=3, n_genes=7, width=8, expansion=12, n_blocks=0,
                    model_state_dict=decoder.state_dict()), checkpoint)
    original = torch.nn.Module.to
    def transfer(self, device, *args, **kwargs):
        if str(device).startswith('cuda'):
            pytest.fail('Incompatible components reached the GPU')
        return original(self, device, *args, **kwargs)
    monkeypatch.setattr(torch.nn.Module, 'to', transfer)
    with pytest.raises(ValueError, match='latent dimensions'):
        loading.ModelComponents.from_checkpoints(config.flow_checkpoint, checkpoint, device='cuda')
    loaded, _ = loading.load_decoder_checkpoint(checkpoint)
    assert len(loaded.blocks) == 0


@pytest.mark.parametrize('kind,case', [('flow', 'complex'), ('flow', 'float32_overflow'),
                                     ('decoder', 'complex'), ('decoder', 'float32_overflow')])
def test_weights_cannot_lose_imaginary_parts_or_overflow_during_float32_loading(tiny_prediction, monkeypatch, kind, case):
    config, _ = tiny_prediction
    path = config.flow_checkpoint if kind == 'flow' else config.decoder_checkpoint
    def change(payload):
        state = payload['model_state_dict']
        name = next(iter(state))
        state[name] = state[name].to(torch.complex64 if case == 'complex' else torch.float64)
        state[name].view(-1)[0] = 1 + 2j if case == 'complex' else 1e100
    rewrite(path, change)
    cls = 'SharedStageFlowModel' if kind == 'flow' else 'ResidualWideDecoder'
    monkeypatch.setattr(loading, cls, lambda *a, **kw: pytest.fail('Invalid cast allocated a model'))
    with pytest.raises(ValueError, match='float32'):
        getattr(loading, 'load_' + kind + '_checkpoint')(path)
