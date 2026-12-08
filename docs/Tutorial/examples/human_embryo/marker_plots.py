"""Compact human expression comparisons for the tutorial."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

from field.visualization._common import EXPORT_RC, output_path as validate_output, save_figure
from field.visualization.spatial import _panels, _marker_matrix, _frame

EXPRESSION_COLORS = ['#FFF5E8', '#F8C786', '#EE835B', '#C94E45', '#79243B']


def plot_marker_comparison_horizontal(datasets, markers, output_path, *, dpi=240):
    """Show gene comparisons side by side with unchanged stored expression scales."""
    path = validate_output(output_path, dpi)
    panels = _panels(datasets)
    if isinstance(markers, (str, bytes, set, dict)):
        raise ValueError('markers must be an ordered sequence')
    genes = list(markers)
    if not genes or len(set(genes)) != len(genes):
        raise ValueError('markers must contain distinct gene names')
    values = [_marker_matrix(adata, genes) for _, adata, _ in panels]
    cmap = LinearSegmentedColormap.from_list('tutorial_expression', EXPRESSION_COLORS)
    style = dict(EXPORT_RC, **{'font.family': 'DejaVu Sans', 'font.size': 9,
                             'text.color': 'black', 'axes.labelcolor': 'black',
                             'xtick.color': 'black', 'ytick.color': 'black'})
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(6.2 * len(genes), 3.4))
        try:
            for gene_index, gene in enumerate(genes):
                group_width = 1.0 / len(genes)
                left = gene_index * group_width
                panel_width = .84 * group_width / len(panels)
                gene_values = [matrix[:, gene_index] for matrix in values]
                vmax = max(float(np.quantile(np.concatenate(gene_values), .99)), 1e-6)
                norm = Normalize(vmin=0, vmax=vmax)
                for column, ((label, _, xy), expression) in enumerate(zip(panels, gene_values)):
                    x = left + .02 * group_width + column * .88 * group_width / len(panels)
                    ax = fig.add_axes([x, .04, panel_width, .85])
                    lower, upper = _frame(xy)
                    ax.scatter(xy[:, 0], xy[:, 1], c='#DEE3E6', s=.8,
                               alpha=.67, linewidths=0, rasterized=True)
                    selected = np.flatnonzero(expression > .02)
                    selected = selected[np.argsort(expression[selected], kind='stable')]
                    ax.scatter(xy[selected, 0], xy[selected, 1], c=expression[selected],
                               cmap=cmap, norm=norm, s=.8, alpha=.8,
                               linewidths=0, rasterized=True)
                    ax.set(xlim=(lower[0], upper[0]), ylim=(upper[1], lower[1]), aspect='equal')
                    ax.set_axis_off()
                    fig.text(x + panel_width / 2, .95, f'{gene} | {label}',
                             ha='center', va='top', fontsize=10, color='black')
                # A short, shared color bar for each observed/predicted gene pair.
                cax = fig.add_axes([left + .89 * group_width, .22, .016 * group_width, .50])
                colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
                colorbar.set_label('Expression', fontsize=8)
                colorbar.ax.tick_params(labelsize=8, width=.6, length=2)
                colorbar.outline.set_linewidth(.6)
            return save_figure(fig, path, dpi)
        finally:
            plt.close(fig)
