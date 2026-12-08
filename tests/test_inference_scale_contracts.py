"""Training scale fitting and duplicate-calibration input validation."""
import copy

import numpy as np
import pytest

from field.inference import calibration_core as ca
from field.inference.scales import fit_stage_scale_ratios


def records():
    return [dict(split='train', pair_id=f'pair{i}', stage1='early', stage2='late', rms1=a, rms2=b)
            for i, (a, b) in enumerate([(2., 4.), (3., 12.), (5., 15.), (1., 1.5)])]


@pytest.mark.parametrize('change', ['val', 'test', 'duplicate', 'missing', 'blank_pair', 'missing_stage',
                                    'nan_stage', 'rms_bool', 'rms_string', 'rms_nan', 'rms_negative', 'ratio_overflow', 'ratio_underflow', 'empty'])
def test_invalid_scale_inputs(change):
    rows = records()
    if change in ('val', 'test'): rows[0]['split'] = change
    elif change == 'duplicate': rows.append(copy.deepcopy(rows[0]))
    elif change == 'missing': rows[0].pop('rms1')
    elif change == 'blank_pair': rows[0]['pair_id'] = ' '
    elif change == 'missing_stage': rows[0]['stage1'] = None
    elif change == 'nan_stage': rows[0]['stage2'] = np.nan
    elif change == 'rms_bool': rows[0]['rms1'] = True
    elif change == 'rms_string': rows[0]['rms1'] = '2'
    elif change == 'rms_nan': rows[0]['rms1'] = np.nan
    elif change == 'rms_negative': rows[0]['rms1'] = -1.
    elif change == 'ratio_overflow': rows[0].update(rms1=1e-200, rms2=1e200)
    elif change == 'ratio_underflow': rows[0].update(rms1=1e200, rms2=1e-200)
    else: rows = []
    with pytest.raises(ValueError): fit_stage_scale_ratios(rows)


@pytest.fixture
def cloud():
    return np.array([[0., 0., 10.], [0., 0., 11.], [2., 0., 12.], [2., 0., 13.],
                     [2., 0., 14.], [0., 3., 15.], [4., 2., 16.], [-2., 2., 17.]])


@pytest.mark.parametrize('name,value', [('neighbors', 2.5), ('neighbors', True), ('neighbors', 1),
                                       ('alpha', 0.), ('alpha', .5), ('alpha', np.nan),
                                       ('anisotropy_floor', True), ('anisotropy_floor', np.inf), ('anisotropy_floor', 0.)])
def test_invalid_ca_settings(cloud, name, value):
    with pytest.raises(ValueError): ca.calibrate_exact_duplicates(cloud, **{name:value})


@pytest.mark.parametrize('xy', [np.empty((0, 2)), np.ones((1, 2)), np.ones((2, 1)),
                               np.array([[0., 1.], [np.nan, 2.]]), np.array([[0j, 1j], [2j, 3j]]), np.ones((3, 2))])
def test_invalid_ca_clouds(xy):
    with pytest.raises(ValueError): ca.calibrate_exact_duplicates(xy)


def test_neighbor_summary_rejects_single_point_instead_of_infinite_diagnostics():
    with pytest.raises(ValueError): ca.nearest_neighbor_summary(np.ones((1, 2)), 'one')
