from types import SimpleNamespace

import numpy as np
import pytest
import torch

from field.models import ResidualWideDecoder
from field.training.decoder_math import ResidentSplit, chunk_groups, run_epoch


def example():
    rng = np.random.default_rng(27)
    return ResidentSplit(rng.normal(size=(7, 512)).astype(np.float16),
                         rng.normal(size=(7, 4)).astype(np.float16),
                         [dict(start=0, stop=7)], [torch.ones(4, dtype=torch.bool)])


@pytest.mark.parametrize('cells,batches', [(0, 2), (2, 0), (1.5, 2), (2, True)])
def test_invalid_chunk_sizes(cells, batches):
    with pytest.raises(ValueError, match='positive integer'):
        list(chunk_groups([dict(start=0, stop=7)], cells, batches, True, 42))


@pytest.mark.parametrize('ranges', [
    [dict(start=0, stop=4), dict(start=3, stop=7)],
    [dict(start=0, stop=4), dict(start=5, stop=7)],
    [dict(start=1, stop=7)], [dict(start=0, stop=0)],
    [dict(start=0.0, stop=7)],
])
def test_incomplete_or_overlapping_ranges_rejected(ranges):
    with pytest.raises(ValueError):
        list(chunk_groups(ranges, 3, 2, False, 42))


def test_shuffling_preserves_each_cell_exactly_once():
    ranges = [dict(start=0, stop=5), dict(start=5, stop=14)]
    groups = list(chunk_groups(ranges, 3, 2, True, 43))
    cells = [i for g in groups for lo, hi, index in g for i in range(lo, hi)]
    assert sorted(cells) == list(range(14))
    assert len(groups[-1]) == 1
    assert groups == list(chunk_groups(ranges, 3, 2, True, 43))


@pytest.mark.parametrize('kind', ['bad_loss', 'bad_gradient'])
def test_invalid_loss_or_gradient_never_updates_parameters(kind):
    split = example()
    model = ResidualWideDecoder(512, 4, 8, 16, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    if kind == 'bad_loss':
        split.expression[0, 0] = np.nan
    else:
        next(model.parameters()).register_hook(lambda gradient: gradient * float('nan'))
    with pytest.raises((RuntimeError, FloatingPointError), match='finite'):
        run_epoch(model, split, torch.zeros(4, dtype=torch.float16),
                  torch.ones(4, dtype=torch.float16), 10, 2,
                  (1., .1, .1, .05), 1, 42, None, optimizer)
    assert not optimizer.state
    for k, v in initial.items():
        assert torch.equal(model.state_dict()[k], v)


def test_uncovered_tail_fails_before_optimizer_update():
    split = example()
    split.ranges[0]['stop'] = 6
    model = ResidualWideDecoder(512, 4, 8, 16, 1)
    with pytest.raises(ValueError, match='cover every'):
        run_epoch(model, split, torch.zeros(4), torch.ones(4), 3, 2,
                  (1., .1, .1, .05), 1, 42, None)
