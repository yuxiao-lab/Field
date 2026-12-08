"""Rollout validation before model calls and finite-output checks."""

import numpy as np
import pytest
import torch

from field.common.features import make_time_features
from field.inference.ode import rollout


class CoupledField:
    spatial_dim, state_dim, time_feature_dim, num_stages, training = 2, 6, 19, 4, False
    def __init__(self): self.calls = []
    def __call__(self, z, t, tf, **kwargs):
        self.calls.append((float(t[0, 0]), kwargs['t1_stage_id'][0].item(), kwargs['t2_stage_id'][0].item()))
        return dict(ds_dt=.03*z[:, :2]+.01*z[:, 2:4], dq_dt=.04*z[:, 2:]+t*.01,
                    dlogw_dt=.02*z[:, :1]+.01*z[:, 2:3]+.03)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(5)
    return dict(states=rng.normal(size=(11, 6)).astype(np.float32),
                context=rng.normal(size=(11, 4)).astype(np.float32),
                features=make_time_features(.1, .7), dt=.6,
                source_stage=1, target_stage=2, batch_size=4, device=torch.device('cpu'))


@pytest.mark.parametrize('name,value', [
    ('steps', 0), ('steps', 1.5), ('steps', True), ('batch_size', 0), ('batch_size', 2.5),
    ('source_stage', -1), ('source_stage', .5), ('target_stage', True), ('target_stage', 4),
    ('dt', np.nan), ('dt', np.inf), ('dt', True), ('dt', 0.), ('dt', -.5), ('reverse', 'false'),
])
def test_invalid_settings_fail_before_model(inputs, name, value):
    inputs[name] = value
    model = CoupledField()
    with pytest.raises(ValueError): rollout(model, **inputs)
    assert model.calls == []


@pytest.mark.parametrize('change', ['empty', 'state_width', 'context_rows', 'context_width', 'features_shape',
                                    'features_length', 'state_nan', 'state_overflow', 'context_complex', 'features_bool', 'training'])
def test_bad_inputs_and_model_contracts_fail_before_model(inputs, change):
    model = CoupledField()
    if change == 'empty': inputs['states'] = inputs['states'][:0]
    elif change == 'state_width': inputs['states'] = inputs['states'][:, :-1]
    elif change == 'context_rows': inputs['context'] = inputs['context'][:-1]
    elif change == 'context_width': inputs['context'] = inputs['context'][:, :-1]
    elif change == 'features_shape': inputs['features'] = inputs['features'][None]
    elif change == 'features_length': inputs['features'] = inputs['features'][:-1]
    elif change == 'state_nan': inputs['states'][0, 0] = np.nan
    elif change == 'state_overflow':
        inputs['states'] = inputs['states'].astype(np.float64); inputs['states'][0, 0] = 1e100
    elif change == 'context_complex': inputs['context'] = inputs['context'].astype(complex)+1j
    elif change == 'features_bool': inputs['features'] = inputs['features'].astype(bool)
    else: model.training = True
    with pytest.raises(ValueError): rollout(model, **inputs)
    assert model.calls == []


def test_nonfinite_model_output_rejected_at_boundary_without_mutating_input(inputs):
    class Broken(CoupledField):
        def __call__(self, *args, **kwargs):
            result = super().__call__(*args, **kwargs)
            result['dq_dt'] *= float('nan')
            return result
    before = inputs['states'].copy()
    model = Broken()
    with pytest.raises(ValueError, match='nonfinite'): rollout(model, **inputs, steps=3)
    assert len(model.calls) == 3*3*2
    np.testing.assert_array_equal(inputs['states'], before)
