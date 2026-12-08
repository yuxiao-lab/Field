from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from field.training.fm import FMTrainingConfig
from field.training.fm_math import REPORT_METRICS, _optimizer_step, run_split, summarize_units


def test_single_and_grid_share_original_cluster_level_summary():
    frame = pd.DataFrame([dict(pair_id='p', T1_stage='E9.5', T2_stage='E10.5',
        unit_level=level, **{metric:value for metric in REPORT_METRICS})
        for level,value in [('single',1.),('grid4',100.),('whole_slice',500.)]])
    summary = summarize_units(frame, FMTrainingConfig())
    assert summary['balanced_unit_level'] == 'cluster'
    assert summary['pair_gene_objective'] == 50.5
    assert summary['gene_objective'] == pytest.approx(601/3)


def test_nonfinite_loss_does_not_update_parameters():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    before = {k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(FloatingPointError):
        _optimizer_step(model(torch.ones(1,2)).sum()*float('nan'), model, optimizer, None, 1.)
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert not optimizer.state


def test_nonfinite_gradient_does_not_update_parameters():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    before = {k:v.clone() for k,v in model.state_dict().items()}
    handle = model.weight.register_hook(lambda grad: grad*float('nan'))
    with pytest.raises(RuntimeError, match='non-finite'):
        _optimizer_step(model(torch.ones(1,2)).sum(), model, optimizer, None, 1.)
    handle.remove()
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert not optimizer.state


@pytest.mark.parametrize('batch_size', [0,1.5,True])
def test_bad_batch_size_fails_before_compute(batch_size):
    with pytest.raises(ValueError, match='batch_size'):
        run_split(None, None, np.array([0]), batch_size, torch.device('cpu'), None, 42)


def test_empty_plan_fails_before_compute():
    with pytest.raises(ValueError, match='empty'):
        run_split(None, None, np.array([],int), 1, torch.device('cpu'), None, 42)
