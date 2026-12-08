"""Plot the mouse tutorial stages with the original figure styles."""
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA



def display_figure(path):
    """Display a PNG or SVG at a readable notebook width."""
    from base64 import b64encode
    from IPython.display import HTML, display

    path = Path(path)
    mime = {'.png': 'image/png', '.svg': 'image/svg+xml'}[path.suffix.lower()]
    encoded = b64encode(path.read_bytes()).decode('ascii')
    display(HTML(
        f'<img src="data:{mime};base64,{encoded}" '
        'style="display:block;width:80%;height:auto;margin:0 auto;">'
    ))

def plot_annotations(panels, annotation_colors, output_stem):
    """Plot spatial annotations using the original T1 colour mapping."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'svg.fonttype': 'none', 'font.family': 'DejaVu Sans', 'font.size': 10}):
        fig, axes = plt.subplots(
            1, len(panels) + 1, figsize=(5 * len(panels) + 2.5, 5.5),
            gridspec_kw={'width_ratios': [5] * len(panels) + [2.5]},
            layout='constrained',
        )
        for ax, (title, data) in zip(axes[:-1], panels.items()):
            xy = np.asarray(data.obsm['spatial'])[:, :2]
            colours = data.obs['annotation'].astype(str).map(annotation_colors)
            ax.scatter(xy[:, 0], xy[:, 1], c=colours.to_numpy(),
                       s=0.8, alpha=0.9, linewidths=0, rasterized=True)
            low, high = xy.min(axis=0), xy.max(axis=0)
            pad = np.maximum((high - low) * 0.025, 1e-6)
            ax.set(xlim=(low[0] - pad[0], high[0] + pad[0]),
                   ylim=(high[1] + pad[1], low[1] - pad[1]), title=title)
            ax.set_aspect('equal')
            ax.set_axis_off()
        handles = [Line2D([], [], marker='o', linestyle='', markersize=5,
                          markeredgewidth=0, color=colour, label=name)
                   for name, colour in annotation_colors.items()]
        axes[-1].legend(handles=handles, title='Annotation', loc='center left',
                        frameon=False, fontsize=9)
        axes[-1].set_axis_off()
        svg, png = output_stem.with_suffix('.svg'), output_stem.with_suffix('.png')
        fig.savefig(svg, dpi=200, bbox_inches='tight')
        fig.savefig(png, dpi=200, bbox_inches='tight')
        plt.close(fig)
    return svg, png



def plot_embedding(embedding_cache, annotation_colors, output_stem):
    """Show the full embedding projection and a small matrix excerpt."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with np.load(embedding_cache, allow_pickle=False) as cache:
        embedding = cache['embedding']
        labels = cache['annotation'].astype(str)
    pca = PCA(n_components=2, svd_solver='randomized', random_state=0)
    projection = pca.fit_transform(embedding)
    variance = pca.explained_variance_ratio_ * 100

    with plt.rc_context({'svg.fonttype': 'none', 'font.family': 'DejaVu Sans', 'font.size': 9}):
        fig, axes = plt.subplots(1, 3, figsize=(12, 5), layout='constrained',
                                gridspec_kw={'width_ratios': [4, 2.7, 3.5]})
        axes[0].scatter(projection[:, 0], projection[:, 1],
                        c=[annotation_colors[label] for label in labels],
                        s=1, alpha=0.65, linewidths=0, rasterized=True)
        axes[0].set(xlabel=f'PC1 ({variance[0]:.1f}%)', ylabel=f'PC2 ({variance[1]:.1f}%)',
                    title=f'Frozen Nicheformer\n{embedding.shape[0]:,} cells × {embedding.shape[1]} dimensions')
        handles = [Line2D([], [], marker='o', linestyle='', markersize=4,
                          markeredgewidth=0, color=colour, label=name)
                   for name, colour in annotation_colors.items()]
        axes[1].legend(handles=handles, title='Annotation', loc='center', frameon=False, fontsize=8)
        axes[1].set_axis_off()
        small_matrix = embedding[:20, :32]
        limit = max(float(np.abs(small_matrix).max()), 1e-6)
        heat = axes[2].imshow(small_matrix, aspect='auto', interpolation='nearest',
                              cmap='RdBu_r', vmin=-limit, vmax=limit)
        axes[2].set(xlabel='Latent dimensions 1–32', ylabel='Source cells 1–20',
                    title='Embedding matrix')
        axes[2].set_xticks([0, 15, 31], ['1', '16', '32'])
        axes[2].set_yticks([0, 9, 19], ['1', '10', '20'])
        fig.colorbar(heat, ax=axes[2], fraction=0.045, pad=0.03, label='Embedding value')
        embedding_svg = output_stem.with_suffix('.svg')
        embedding_png = output_stem.with_suffix('.png')
        fig.savefig(embedding_svg, dpi=200, bbox_inches='tight')
        fig.savefig(embedding_png, dpi=200, bbox_inches='tight')
        plt.close(fig)
    return {'svg': embedding_svg, 'png': embedding_png}


def plot_resampling(source_path, prediction_path, output_stem):
    """Show how many predicted cells share each source parent."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    source = ad.read_h5ad(source_path, backed='r')
    prediction = ad.read_h5ad(prediction_path, backed='r')
    parent_indices = prediction.obs['source_parent_index'].to_numpy(dtype=int)
    outputs_per_source = np.bincount(parent_indices, minlength=source.n_obs)
    source_xy = np.asarray(source.obsm['spatial'])
    n_source, n_predicted = source.n_obs, prediction.n_obs
    source.file.close()
    prediction.file.close()

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), layout='constrained')
    order = np.argsort(outputs_per_source)
    points = axes[0].scatter(
        source_xy[order, 0], source_xy[order, 1], c=outputs_per_source[order],
        s=2, linewidths=0, cmap='YlOrBr', rasterized=True,
    )
    axes[0].set_aspect('equal')
    axes[0].invert_yaxis()
    axes[0].set_axis_off()
    axes[0].set_title('Resampled outputs per source cell')
    fig.colorbar(points, ax=axes[0], fraction=0.035, pad=0.02, label='Number of outputs')
    frequency = np.bincount(outputs_per_source)
    axes[1].bar(np.arange(len(frequency)), frequency, color='#356B91', width=0.75)
    axes[1].set(xlabel='Outputs per source cell', ylabel='Source cells',
                title=f'{n_source:,} inputs → {n_predicted:,} outputs',
                xticks=np.arange(len(frequency)))
    axes[1].spines[['top', 'right']].set_visible(False)
    axes[1].grid(axis='y', alpha=0.18)
    axes[1].set_axisbelow(True)
    sampling_svg = output_stem.with_suffix('.svg')
    sampling_png = output_stem.with_suffix('.png')
    fig.savefig(sampling_svg, bbox_inches='tight')
    fig.savefig(sampling_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return {'svg': sampling_svg, 'png': sampling_png}
