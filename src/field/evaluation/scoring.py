"""Canonical scoring for the selected original-eight-plus-cell-number version."""
import json
import math
from numbers import Integral, Real
from collections.abc import Mapping
from pathlib import Path

from . import _metrics as metrics, _groups as groups, _sdd as sdd, _ods as ods, _spatial as spatial, _count as count

KEYS = {'DES':'de_score','DCS':'de_direction','MMDS':'mmd_u','CSS':'variogram',
        'SDDS':'d2_shape','ODS':'occupancy_dice','TSRS':'scale_log_ratio_abs','NFS':'neighborhood_mmd'}
CALIBRATED = ('DES','DCS','MMDS','CSS','NFS')


def load_protocol():
    return json.loads(Path(__file__).with_name('protocol.json').read_text())


def _real(value, name):
    """Reject non-real, boolean and non-finite scalar score inputs."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real scalar')
    return float(value)


def _validate_calibration(floor, ceiling):
    """Require correctly ordered finite frozen bounds for the five calibrated metrics."""
    if not isinstance(floor, Mapping) or not isinstance(ceiling, Mapping):
        raise ValueError('Calibration floor and ceiling must be mappings')
    for name in CALIBRATED:
        key = KEYS[name]
        f, c = _real(floor[key], key + ' floor'), _real(ceiling[key], key + ' ceiling')
        gap = c - f if key in metrics.HIGHER_IS_BETTER else f - c
        if not math.isfinite(gap) or gap <= 1e-12:
            raise ValueError(f'Invalid frozen reference for retained calibrated metric {name}')


def score_nine_metrics(raw, floor, ceiling, *, n_prediction, n_target):
    """Map eight raw metrics and complete cell counts to nine scores and a 0–100 total."""
    for name, value, minimum in (('n_prediction', n_prediction, 0), ('n_target', n_target, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if not isinstance(raw, Mapping):
        raise ValueError('Raw metrics must be a mapping')
    _validate_calibration(floor, ceiling)
    protocol=load_protocol()
    values={key:_real(raw[key], key) for key in KEYS.values()}
    if values['variogram'] < 0:
        raise ValueError('CSS variogram must be nonnegative')
    if protocol['group_weights']!=groups.WEIGHTS:
        raise ValueError('Protocol weights and implementation differ')
    skills={}
    for name in CALIBRATED:
        key=KEYS[name]
        f,c=float(floor[key]),float(ceiling[key])
        skills[name]=metrics.metric_skill(values[key],f,c,key)
    skills['SDDS']=sdd.exponential_sdd_skill(values['d2_shape'],protocol['SDDS']['tau'])
    skills['ODS']=ods.power_ods_skill(values['occupancy_dice'],protocol['ODS']['power'])
    skills['TSRS']=spatial.tsr_radius_ratio(values['scale_log_ratio_abs'])
    skills['cell_number_skill']=count.cell_number_skill(n_prediction,n_target)
    grouped=groups.score_group442(skills)
    return dict(protocol_version=protocol['version'],metric_count=9,
        scores={name:skills[name] for name in KEYS},cell_number_skill=skills['cell_number_skill'],
        **grouped,raw=values,n_prediction_total=int(n_prediction),n_target_total=int(n_target),
        S_spatial_included=False)
