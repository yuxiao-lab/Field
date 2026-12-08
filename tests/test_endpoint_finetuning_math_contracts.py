"""Endpoint finetuning numerical input and gradient safety contracts."""

import numpy as np
import pytest
import torch

from field.training import endpoint_finetuning_math as current


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(77)
    values = [rng.random((24, 32)), rng.random((28, 32)),
              rng.random(32), rng.random(32), np.ones(32),
              rng.normal(size=(32, 8)), rng.normal(size=(24, 2)),
              rng.normal(size=(28, 2))]
    return [torch.tensor(value, dtype=torch.float32) for value in values]


@pytest.mark.parametrize('enabled', [('unknown',), ('mean', 'mean'), 'mean', None])
def test_invalid_enabled_losses(inputs, enabled):
    with pytest.raises(ValueError, match='enabled'):
        current.expression_losses(*inputs, enabled, np.random.default_rng(1))


@pytest.mark.parametrize('change', ['pred_nan', 'scale_zero', 'scale_shape', 'target_shape', 'projection_shape',
                                    'coords_shape', 'nfs_cells', 'de_genes', 'css_genes', 'mmd_cells'])
def test_invalid_loss_inputs_are_rejected(inputs, change):
    enabled = current.LOSS_NAMES
    if change == 'pred_nan': inputs[0][0, 0] = np.nan
    elif change == 'scale_zero': inputs[4][0] = 0
    elif change == 'scale_shape': inputs[4] = inputs[4][None]
    elif change == 'target_shape': inputs[1] = inputs[1][:, :-1]
    elif change == 'projection_shape': inputs[5] = inputs[5][:-1]
    elif change == 'coords_shape': inputs[6] = inputs[6][:-1]
    elif change == 'nfs_cells': inputs[0], inputs[6] = inputs[0][:15], inputs[6][:15]
    elif change in ('de_genes', 'css_genes'):
        n = 31 if change == 'de_genes' else 1
        inputs[0], inputs[1] = inputs[0][:, :n], inputs[1][:, :n]
        for i in (2, 3, 4, 5): inputs[i] = inputs[i][:n]
        enabled = ('de',) if change == 'de_genes' else ('css',)
    elif change == 'mmd_cells': inputs[0], enabled = inputs[0][:1], ('mmd',)
    with pytest.raises(ValueError):
        current.expression_losses(*inputs, enabled, np.random.default_rng(1))


@pytest.mark.parametrize('a,b', [(1, 3), (3, 1), (0, 3)])
def test_mmd_rejects_undefined_unbiased_estimator(a, b):
    with pytest.raises(ValueError): current.multiscale_mmd(torch.ones(a, 4), torch.ones(b, 4))


@pytest.mark.parametrize('k', [0, -1, 1.5, True, 16])
def test_neighborhood_invalid_k(k):
    with pytest.raises(ValueError): current.neighborhood_features(torch.ones(16, 4), torch.ones(16, 2), k)


@pytest.mark.parametrize('mode', ['sum', 'css_aux_project', 'css_total_project'])
def test_nonfinite_gradient_preserves_existing_fm_gradients(mode):
    p = torch.nn.Parameter(torch.tensor([.4, .9]))
    p.grad = torch.tensor([.2, .3])
    before = p.grad.clone()
    hook = p.register_hook(lambda gradient: gradient*float('nan'))
    components = dict(mean=p.square().sum(), css=(p*torch.tensor([1., 2.])).sum())
    with pytest.raises(FloatingPointError, match='gradient'):
        current.expression_backward(components, ('mean', 'css'), [p], dict(mean=1., css=1.), 1., mode)
    hook.remove()
    torch.testing.assert_close(p.grad, before, rtol=0, atol=0)


@pytest.mark.parametrize('change', ['mode', 'loss', 'weight', 'warmup', 'empty'])
def test_invalid_backward_preserves_existing_gradients(change):
    p = torch.nn.Parameter(torch.tensor([.4, .9]))
    p.grad = torch.tensor([.2, .3])
    before = p.grad.clone()
    components, weights, enabled, mode, warmup = dict(mean=p.square().sum()), dict(mean=1.), ('mean',), 'sum', 1.
    if change == 'mode': mode = 'typo'
    elif change == 'loss': components['mean'] *= float('nan')
    elif change == 'weight': weights['mean'] = float('inf')
    elif change == 'warmup': warmup = float('nan')
    else: enabled = ()
    with pytest.raises(ValueError):
        current.expression_backward(components, enabled, [p], weights, warmup, mode)
    torch.testing.assert_close(p.grad, before, rtol=0, atol=0)


def test_calibration_rejects_nonfinite_gradient_without_mutating_grad():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    p.grad = torch.tensor([.1, .2])
    before = p.grad.clone()
    hook = p.register_hook(lambda gradient: gradient*float('inf'))
    with pytest.raises(FloatingPointError): current.gradient_norm(p.square().sum(), [p])
    hook.remove()
    torch.testing.assert_close(p.grad, before, rtol=0, atol=0)


def test_invalid_freeze_architecture_does_not_change_flags():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stage_embedding = torch.nn.Embedding(2, 3)
            self.gene_stage_embedding = self.stage_embedding
            self.gene_head = torch.nn.Linear(3, 2)
            self.separate_growth_trunk = False
    model = Model()
    flags = [p.requires_grad for p in model.parameters()]
    with pytest.raises(RuntimeError): current.freeze_gene_only(model)
    assert [p.requires_grad for p in model.parameters()] == flags
