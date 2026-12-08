"""Plot the canonical nine-metric evaluation result, without altering scores."""
from collections.abc import Mapping
from numbers import Real
import numpy as np

from field.evaluation._groups import EXPRESSION, SPATIAL, canonical_score_names
from ._common import EXPORT_RC, output_path as validate_output, save_figure


def plot_nine_metric_scores(result, output_path, *, title=None, dpi=200):
    """Plot nine 0–1 skills and Overall/100; overall remains 0–100 in source data."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    path = validate_output(output_path, dpi)
    names = (*EXPRESSION, *SPATIAL)
    if not isinstance(result, Mapping) or result.get('metric_count') != 9:
        raise ValueError('Expected a current nine-metric result')
    if not isinstance(result.get('scores'), Mapping):
        raise ValueError('scores must be a mapping')
    if title is not None and not isinstance(title, str):
        raise ValueError('title must be a string or None')
    scores = canonical_score_names(result['scores'])
    source = [result['group442_total_score'], *[scores[k] for k in names], result['cell_number_skill']]
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in source):
        raise ValueError('Scores must be real numeric scalars')
    values = np.asarray(source, float)
    values[0] /= 100
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError('Scores must be finite and within 0–1 after Overall/100')
    labels = ('Overall', *names, 'CNS')
    with mpl.rc_context(EXPORT_RC):
        fig, ax = plt.subplots(figsize=(9.2, 4.0), layout='constrained')
        try:
            bars = ax.bar(labels, values, width=.67,
                          color=['#AB4641', *['#4778A9'] * 4, *['#478E81'] * 4, '#88719F'])
            ax.set(ylim=(0, 1.10), ylabel='Score (0–1)',
                   title=title or 'Field nine-metric evaluation')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='#D9E0E7', linewidth=.7)
            ax.set_axisbelow(True)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + .014,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9)
            ax.set_xlabel('Overall is divided by 100 for display; CNS is the cell-number score.')
            save_figure(fig, path, dpi)
        finally:
            plt.close(fig)
    return path
