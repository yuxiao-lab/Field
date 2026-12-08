"""Score complete cell populations independently of the expression/spatial sampling cap."""
from __future__ import annotations

import operator


def cell_number_skill(n_prediction, n_target):
    """min(Npred, Nreal)/max(Npred, Nreal); empty predictions score zero."""
    pred, target = operator.index(n_prediction), operator.index(n_target)
    if pred < 0 or target <= 0:
        raise ValueError('Prediction count must be nonnegative and target count positive')
    return min(pred, target) / max(pred, target)


