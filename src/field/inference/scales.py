"""Training-only stage-pair scale fitting used by the human deployment."""
from numbers import Real
import numpy as np


def fit_stage_scale_ratios(rows):
    """Fit the original median log RMS ratio from unique declared training pairs only."""
    groups = {}
    seen = set()
    for row in rows:
        required = {'split', 'pair_id', 'stage1', 'stage2', 'rms1', 'rms2'}
        if not hasattr(row, 'keys') or not required <= set(row.keys()):
            raise ValueError('Scale records require split, pair_id, stage1, stage2, rms1 and rms2')
        for name in ('pair_id', 'stage1', 'stage2'):
            value = row[name]
            if (value is None or not str(value).strip()
                    or (isinstance(value, Real) and not np.isfinite(value))):
                raise ValueError(f'Scale record requires a nonempty {name}')
        if row['split'] != 'train':
            raise ValueError('Scale fitting accepts training pairs only')
        pair = str(row['pair_id'])
        if pair in seen:
            raise ValueError('Duplicate pair in scale fit: ' + pair)
        seen.add(pair)
        if any(isinstance(row[name], (bool, np.bool_)) or not isinstance(row[name], Real) for name in ('rms1', 'rms2')):
            raise ValueError('Scale RMS values must be real numbers')
        a, b = float(row['rms1']), float(row['rms2'])
        if not np.isfinite([a, b]).all() or min(a, b) <= 0:
            raise ValueError('Scale fit requires positive finite source and target RMS')
        ratio = b / a
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError('Scale pair ratio must remain finite and positive')
        groups.setdefault((str(row['stage1']), str(row['stage2'])), []).append((pair, ratio))
    if not groups:
        raise ValueError('No training pairs supplied')
    result = {'fit_split': 'train', 'method': 'exp_median_log_rms_ratio', 'stage_pairs': [
        {'stage1': a, 'stage2': b, 'scale_ratio': float(np.exp(np.median(np.log([v for _, v in records])))),
         'fit_pair_ids': [p for p, _ in records]}
        for (a, b), records in sorted(groups.items())]}

    if any(not np.isfinite(row['scale_ratio']) or row['scale_ratio'] <= 0 for row in result['stage_pairs']):
        raise ValueError('Fitted scale ratios must remain finite and positive')
    return result
