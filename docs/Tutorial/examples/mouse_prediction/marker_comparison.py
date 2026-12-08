"""Draw observed and predicted marker expression in the mouse tutorial style."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from field.visualization.spatial import _coordinates, _marker_matrix


def plot_marker_reference_style(observed, predicted, markers, output_dir,
                                observed_label='Observed E12.5', predicted_label='Predicted E12.5'):
    """Save paired expression maps with a shared scale and the original warm palette."""
    genes = list(markers)
    if not genes or len(set(genes)) != len(genes):
        raise ValueError('Provide a nonempty list of unique markers')
    panels = [observed, predicted]
    xy = [_coordinates(adata) for adata in panels]
    values = [_marker_matrix(adata, genes) for adata in panels]
    limits = np.maximum(np.quantile(np.concatenate(values, axis=0), .99, axis=0), 1e-6)
    output_dir = Path(output_dir)
    paths = {ext: output_dir / ('observed_predicted_markers.' + ext) for ext in ['svg', 'png', 'npz']}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
             'pdf.fonttype': 42, 'text.color': '#273D49', 'axes.labelcolor': '#273D49',
             'axes.edgecolor': '#273D49', 'xtick.color': '#273D49', 'ytick.color': '#273D49'}
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(7.1, 3.3 * len(genes)))
        grid = fig.add_gridspec(len(genes), 3, width_ratios=[1, 1, .035],
                               left=.08, right=.88, top=.80, bottom=.045,
                               wspace=.12, hspace=.16)
        try:
            for row, gene in enumerate(genes):
                for col, label in enumerate([observed_label, predicted_label]):
                    ax = fig.add_subplot(grid[row, col])
                    expression = values[col][:, row]
                    order = np.argsort(expression, kind='stable')
                    dots = ax.scatter(xy[col][order, 0], xy[col][order, 1],
                                      c=expression[order], cmap='YlOrRd', vmin=0, vmax=limits[row],
                                      s=1.8, linewidths=0, rasterized=True)
                    ax.set_aspect('equal')
                    ax.invert_yaxis()
                    ax.set_axis_off()
                    if row == 0:
                        ax.set_title(f'{label}\nn = {len(xy[col]):,}', fontsize=11, pad=10)
                    if col == 0:
                        ax.text(-.11, .5, gene, transform=ax.transAxes,
                                rotation=90, ha='right', va='center', fontsize=12)
                bar = fig.colorbar(dots, cax=fig.add_subplot(grid[row, 2]))
                bar.ax.set_title('Expression', fontsize=8, pad=8)
                bar.ax.tick_params(labelsize=8)
                bar.outline.set_linewidth(.5)
            for ext in ['svg', 'png']:
                fig.savefig(paths[ext], dpi=300, facecolor='white', bbox_inches='tight', pad_inches=.12)
        finally:
            plt.close(fig)
    np.savez_compressed(paths['npz'], genes=np.asarray(genes),
                        observed_cell_id=np.asarray(observed.obs_names, dtype=str),
                        predicted_cell_id=np.asarray(predicted.obs_names, dtype=str),
                        observed_xy=xy[0], predicted_xy=xy[1],
                        observed_expression=values[0], predicted_expression=values[1],
                        vmin=np.zeros(len(genes)), vmax=limits)
    return paths
