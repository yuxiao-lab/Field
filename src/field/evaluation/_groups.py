"""Expression/spatial/cell-number grouped score with weights 0.4/0.4/0.2."""
import math

EXPRESSION = ('DES', 'DCS', 'MMDS', 'CSS')
SPATIAL = ('SDDS', 'ODS', 'TSRS', 'NFS')
WEIGHTS = {'expression': 0.4, 'spatial': 0.4, 'cell_number': 0.2}


def score_group442(scores):
    values = {}
    for key in (*EXPRESSION, *SPATIAL, 'cell_number_skill'):
        value = float(scores[key])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{key} must be a finite 0–1 score')
        values[key] = value
    expression = sum(values[k] for k in EXPRESSION) / len(EXPRESSION)
    spatial = sum(values[k] for k in SPATIAL) / len(SPATIAL)
    count = values['cell_number_skill']
    total = 100 * (0.4 * expression + 0.4 * spatial + 0.2 * count)
    return dict(expression_group_score=expression, spatial_group_score=spatial,
                cell_number_group_score=count, group442_total_score=total)


def canonical_score_names(scores):
    """Read legacy score labels without modifying stored results or accepting conflicts."""
    result = dict(scores)
    for old, new in (('MMD', 'MMDS'), ('SDD', 'SDDS'), ('TSR', 'TSRS')):
        if old in result:
            value = result.pop(old)
            if new in result and result[new] != value:
                raise ValueError(f'Conflicting score aliases: {old} and {new}')
            result[new] = value
    return result
