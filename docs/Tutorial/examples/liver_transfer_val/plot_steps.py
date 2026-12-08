"""Plot the saved liver-transfer example from the portable source-data tables."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'source_data'
SPLIT_COLORS = {'train': '#367F86', 'val': '#5477AD', 'test': '#D88945'}
T1_COLOR, T2_COLOR, PRED_COLOR = '#4C7897', '#B38449', '#A95454'
METRICS = ['DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS']


def table(name):
    return pd.read_csv(DATA / f'{name}.csv.gz', dtype={'cell_id': str})


def spatial(ax, frame, color='#858F97', size=4, title=None):
    ax.scatter(frame.x, frame.y, c=color, s=size, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.margins(0.06)
    if title:
        ax.set_title(title, fontsize=10)


def cluster_colors():
    names = sorted(set(table('T1_clusters').final_cluster) | set(table('T2_clusters').final_cluster))
    palette = plt.get_cmap('tab20')
    return {name: '#D5D9DD' if name == 'other' else palette(i % 20) for i, name in enumerate(names)}


def split_plot(meta):
    pairs = table('pair_split')
    pairs['section_order'] = pairs.source_sample.str.extract(r'S(\d+)$').astype(int)
    pairs = pairs.sort_values('section_order')
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(9.4, 4.3), gridspec_kw={'width_ratios': [2.8, 1.2]}, layout='constrained')
    for i, row in enumerate(pairs.itertuples()):
        c = SPLIT_COLORS[row.split]
        ax.plot([0, 1], [i, i], color=c, lw=2, marker='o', ms=7)
        ax.text(-.08, i, row.source_sample, ha='right', va='center', fontsize=9)
        ax.text(1.08, i, row.target_sample, va='center', fontsize=9)
        ax.text(.5, i+.12, row.split, ha='center', va='bottom', color=c, fontsize=8)
    ax.set_xlim(-.65, 1.65)
    ax.set_ylim(-.7, len(pairs)-.2)
    ax.set_axis_off()
    ax.set_title('Fixed section-pair split', fontsize=12)
    x = np.arange(3)
    bars = bar.bar(x, [6, 2, 2], color=list(SPLIT_COLORS.values()), width=.6)
    bar.bar_label(bars)
    bar.set_xticks(x, ['Train', 'Validation', 'Test'])
    bar.set_ylim(0, 7)
    bar.set_ylabel('Original pairs')
    bar.set_title('No derived-unit split', fontsize=11)
    bar.text(.5, -.2, '59 train / 16 validation units\nTest: independent T1-only input', ha='center', va='top', transform=bar.transAxes, fontsize=9)
    return fig


def roi_qc_plot(meta):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), layout='constrained')
    qc = table('qc_counts')
    for i, endpoint in enumerate(['T1', 'T2']):
        full, roi = table(f'{endpoint}_whole'), table(f'{endpoint}_roi')
        spatial(axes[i, 0], full, '#E0E3E5', size=2)
        selected = full[full.selected_roi]
        axes[i, 0].scatter(selected.x, selected.y, s=4, color=T1_COLOR if i == 0 else T2_COLOR, lw=0, rasterized=True)
        axes[i, 0].set_title(f'{endpoint}: whole section ({len(full):,} cells)')
        spatial(axes[i, 1], roi, np.where(roi.is_liver_core, '#8F559D', '#8AACB9'), size=5, title=f'Main liver + 350 margin ({len(roi):,})')
        q = qc.iloc[i]
        ax = axes[i, 2]
        vals = [q.n_genes_before_qc, q.n_genes_after_min_cells_qc]
        bars = ax.bar([0, 1], vals, color=['#B4BDC4', '#5477AD'], width=.55)
        ax.bar_label(bars, fmt='%d', padding=3, fontsize=9)
        ax.set_xticks([0, 1], ['ROI input', 'After QC'])
        ax.set_ylabel('Detected genes')
        ax.set_ylim(0, max(vals)*1.2)
        ax.set_title(f'One-pass 60 / 60 QC\nCells {q.n_cells_before_qc:,} → {q.n_cells_after_min_genes_qc:,}', fontsize=10)
    fig.suptitle('Approved whole-section coordinates are retained', fontsize=12)
    return fig


def icpc_plot(meta):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6), layout='constrained')
    palette = cluster_colors()
    label_palette = {'label1': '#4C7897', 'label2': '#D79259', 'other': '#CFD5D9'}
    label_values = set()
    for i, endpoint in enumerate(['T1', 'T2']):
        data = table(f'{endpoint}_clusters')
        spatial(axes[i, 0], data, [palette[c] for c in data.final_cluster], 6, f'{endpoint}: final ICPC clusters (n={len(data):,})')
        labels = data.manual_training_label.fillna('other').astype(str)
        label_values |= set(labels)
        spatial(axes[i, 1], data, [label_palette.get(c, '#CFD5D9') for c in labels], 6, f'{endpoint}: reviewed training labels')
        counts = labels.value_counts()
        axes[i, 1].text(.5, -.03, '   '.join(f'{k}: {v:,}' for k, v in counts.items()), transform=axes[i, 1].transAxes, ha='center', fontsize=8)
    fig.legend([Line2D([], [], marker='o', ls='', color=palette[k]) for k in palette], list(palette), loc='upper center', bbox_to_anchor=(.5, -.02), ncol=4, fontsize=8)
    return fig


def units_plot(meta):
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2), layout='constrained')
    palette = cluster_colors()
    labels = {'single': 'Single cluster', 'grid4': '4 × 4 composite', 'whole': 'Whole (saved label1)'}
    for i, endpoint in enumerate(['T1', 'T2']):
        for j, kind in enumerate(labels):
            data = table(f'{endpoint}_unit_{kind}')
            spatial(axes[i, j], data, '#E5E7E8', 3)
            selected = data[data.selected]
            axes[i, j].scatter(selected.x, selected.y, c=[palette[c] for c in selected.final_cluster], s=6, lw=0, rasterized=True)
            axes[i, j].set_title(f'{endpoint} | {labels[kind]}\nn={len(selected):,}', fontsize=10)
    fig.suptitle('Saved deduplicated unit memberships • same parent-pair split', fontsize=12)
    return fig


def encoder_plot(meta):
    data = table('embedding_pca')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    palette = cluster_colors()
    for endpoint, c in [('T1', T1_COLOR), ('T2', T2_COLOR)]:
        part = data[data.endpoint == endpoint]
        axes[0].scatter(part.PC1, part.PC2, s=5, c=c, alpha=.65, lw=0, rasterized=True, label=f'{endpoint} n={len(part):,}')
    axes[0].legend(fontsize=9)
    axes[1].scatter(data.PC1, data.PC2, s=5, c=[palette[c] for c in data.cluster], alpha=.8, lw=0, rasterized=True)
    for ax in axes:
        ax.set_xlabel(f"PC1 ({100*meta['pca_explained_variance_ratio'][0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100*meta['pca_explained_variance_ratio'][1]:.1f}%)")
    axes[0].set_title('Frozen 512-dimensional molecular states')
    axes[1].set_title('Same projection, colored by ICPC cluster')
    return fig


def transport_plot(meta):
    left, right = table('T1_transport_members'), table('T2_transport_members')
    edges = table('transport_edges')
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.8), gridspec_kw={'width_ratios': [1, 1, .8]}, layout='constrained')
    spatial(axes[0], left, T1_COLOR, 16, f'Source unit • {len(left)} cells')
    spatial(axes[1], right, T2_COLOR, 16, f'Target unit • {len(right)} cells')
    for row in edges.itertuples():
        line = ConnectionPatch((row.source_x, row.source_y), (row.target_x, row.target_y), 'data', 'data', axesA=axes[0], axesB=axes[1], color='#7B8793', alpha=.26, lw=.6)
        fig.add_artist(line)
    for data, color, name in [(left, T1_COLOR, 'Source'), (right, T2_COLOR, 'Target')]:
        axes[2].plot(np.linspace(0, 1, len(data)), np.sort(data.transport_mass), color=color, label=name, lw=1.6)
    axes[2].set_xlabel('Cell rank (within endpoint)')
    axes[2].set_ylabel('Saved transported mass')
    axes[2].set_title('Unbalanced marginals')
    axes[2].legend(fontsize=8)
    fig.suptitle('Actual cached U-FGW samples • 40 most frequent unique edges', fontsize=12)
    return fig


def training_plot(meta):
    fm, decoder, endpoint = table('fm_history'), table('decoder_history'), table('endpoint_history')
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), layout='constrained')
    axes[0].plot(fm.epoch, fm.loss_gene, label='Train gene loss', c=T1_COLOR)
    axes[0].plot(fm.epoch, fm.val_gene, label='Validation gene loss', c=PRED_COLOR)
    axes[0].set_title('Flow matching • selected epoch 50')
    axes[0].set_ylabel('Gene displacement MSE')
    axes[1].plot(decoder.epoch, decoder.train_cell, label='Train cell loss', c=T1_COLOR)
    axes[1].plot(decoder.epoch, decoder.val_cell, label='Validation cell loss', c=PRED_COLOR)
    axes[1].set_title('Decoder • selected epoch 25')
    axes[1].set_ylabel('Cellwise Huber loss')
    for split, c in [('train', T1_COLOR), ('val', PRED_COLOR)]:
        data = endpoint[endpoint.split == split]
        axes[2].plot(data.epoch, data.total, label=split.capitalize(), c=c)
    axes[2].set_title('Endpoint fine-tuning • fixed 50')
    axes[2].set_ylabel('Fine-tuning objective')
    for ax, selected in zip(axes, [50, 25, 50]):
        ax.axvline(selected, color='#68727A', ls='--', lw=1)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=.15)
    return fig


def prediction_plot(meta):
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.3), layout='constrained')
    for i in range(2):
        frames = [table(f'test{i}_{name}') for name in ['source', 'observed', 'predicted']]
        allxy = pd.concat(frames)
        lo, hi = allxy[['x', 'y']].min(), allxy[['x', 'y']].max()
        span = hi - lo
        for j, (frame, c, label) in enumerate(zip(frames, [T1_COLOR, '#4C5158', PRED_COLOR], ['Independent T1', 'Observed T2 (reference only)', 'Predicted T2'])):
            spatial(axes[i, j], frame, c, 3, f'{label}\nn={len(frame):,}')
            axes[i, j].set_xlim(lo.x-.04*span.x, hi.x+.04*span.x)
            axes[i, j].set_ylim(lo.y-.04*span.y, hi.y+.04*span.y)
        axes[i, 0].text(-.07, .5, f'Test {i+1}', rotation=90, transform=axes[i, 0].transAxes, va='center', ha='right', fontsize=11)
    fig.suptitle('Full endpoint-finetuned model • all output points • shared XY scale within each test', fontsize=12)
    return fig


def _selected_markers():
    selection = json.loads((HERE / 'source_data/selection.json').read_text())
    test = selection['selected_test_index']
    frames = [pd.read_csv(HERE / f'source_data/test{test}_{name}.csv.gz')
              for name in ('observed', 'predicted')]
    coordinates = pd.concat([frame[['x', 'y']] for frame in frames])
    lo, hi = coordinates.min(), coordinates.max()
    span = hi - lo
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.1, 5.8))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, .035],
                           left=.08, right=.88, top=.88, bottom=.045,
                           wspace=.12, hspace=.16)
    for row, gene in enumerate(selection['selected_markers']):
        vmax = max(float(np.quantile(np.concatenate([f[gene] for f in frames]), .99)), 1e-6)
        for col, frame in enumerate(frames):
            ax = fig.add_subplot(grid[row, col])
            expression = frame[gene].to_numpy()
            xy = frame[['x', 'y']].to_numpy()
            order = np.argsort(expression, kind='stable')
            dots = ax.scatter(xy[order, 0], xy[order, 1], c=expression[order],
                              cmap='YlOrRd', vmin=0, vmax=vmax, s=4.2,
                              linewidths=0, rasterized=True)
            ax.set_xlim(lo.x - .04 * span.x, hi.x + .04 * span.x)
            ax.set_ylim(lo.y - .04 * span.y, hi.y + .04 * span.y)
            ax.set_aspect('equal')
            ax.set_axis_off()
            if row == 0:
                label = 'Observed CS17 E1S6' if col == 0 else 'Predicted CS17 E1S6'
                ax.set_title(f'{label}\nn = {len(frame):,}', fontsize=11, pad=10)
            if col == 0:
                ax.text(-.11, .5, gene, transform=ax.transAxes,
                        rotation=90, ha='right', va='center', fontsize=12)
        bar = fig.colorbar(dots, cax=fig.add_subplot(grid[row, 2]))
        bar.ax.set_title('Expression', fontsize=8, pad=8)
        bar.ax.tick_params(labelsize=8)
        bar.outline.set_linewidth(.5)
    return fig


def markers_plot(meta):
    return _selected_markers()


def scores_plot(meta):
    scores = table('nine_metrics')
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), gridspec_kw={'width_ratios': [3.2, 1]}, layout='constrained')
    colors = [T1_COLOR, PRED_COLOR]
    markers = ['o', 'D']
    for i, (phase, label, c) in enumerate(zip(['base', 'endpoint_finetuning'], ['Before fine-tuning', 'After fine-tuning'], colors)):
        data = scores[scores.phase == phase].set_index('pair_key').loc[meta['independent_test_pairs']]
        x = np.arange(9) + (i-.5)*.33
        axes[0].bar(x, data[METRICS].mean(), width=.3, color=c, alpha=.78, label=label)
        for test in range(2):
            axes[0].scatter(x, data.iloc[test][METRICS], s=21, marker=markers[test], color='white', edgecolor='#36414B', lw=.7, zorder=3)
        totals = data.Total.to_numpy()
        axes[1].bar(i, totals.mean(), color=c, alpha=.78, width=.6)
        for test, total in enumerate(totals):
            axes[1].scatter(i, total, marker=markers[test], color='white', edgecolor='#36414B', s=30, zorder=3)
        axes[1].text(i, totals.max()+2.3, f'{totals.mean():.2f}', ha='center', fontsize=10)
    axes[0].set_xticks(np.arange(9), METRICS)
    axes[0].set_ylim(0, 1.04)
    axes[0].set_ylabel('Score (0–1)')
    axes[0].legend(loc='lower left', fontsize=8)
    axes[1].set_xticks([0, 1], ['Before', 'After'])
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel('Total score (0–100)')
    for ax in axes:
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Two independent test pairs • circles: test 1; diamonds: test 2', fontsize=12)
    return fig


PLOTTERS = {
    '01_split': split_plot, '02_roi_qc': roi_qc_plot,
    '03_icpc_labels': icpc_plot, '04_training_units': units_plot,
    '05_encoder': encoder_plot, '06_transport': transport_plot,
    '07_training': training_plot, '08_prediction': prediction_plot,
    '09_markers': markers_plot, '10_scores': scores_plot,
}


def plot_step(step_id, output_dir):
    """Render one saved-data step without running model training or inference."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8, 'legend.frameon': False})
    meta = json.loads((DATA / 'metadata.json').read_text())
    fig = PLOTTERS[step_id](meta)
    paths = {ext: output_dir / f'{step_id}.{ext}' for ext in ['png', 'svg']}
    for ext, path in paths.items():
        fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', choices=list(PLOTTERS))
    parser.add_argument('--output-dir', type=Path, default=HERE / 'figures')
    args = parser.parse_args()
    for step in [args.step] if args.step else PLOTTERS:
        print({k: str(v) for k, v in plot_step(step, args.output_dir).items()})
