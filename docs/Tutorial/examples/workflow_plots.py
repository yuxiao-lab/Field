"""Plot current workflow geometry, memberships, embeddings, transport and losses."""
from pathlib import Path
import json

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


STYLE = {'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 10,
         'font.family': 'DejaVu Sans', 'axes.spines.top': False,
         'axes.spines.right': False, 'legend.frameon': False}
COLORS = ['#54779B', '#B58C64']


def _save(fig, output):
    """Write an editable SVG and its PNG preview from the same figure."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, bbox_inches='tight')
        fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    finally:
        plt.close(fig)
    return path


def _read(path):
    """Read coordinates and annotations without loading the expression matrix."""
    data = ad.read_h5ad(path, backed='r')
    try:
        return data.obs.copy(), np.asarray(data.obsm['spatial'])[:, :2].copy(), data.n_vars
    finally:
        data.file.close()


def _scatter(ax, xy, color, title, size=3):
    ax.scatter(xy[:, 0], xy[:, 1], c=color, s=size, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_axis_off()
    ax.set_title(title)
    ax.margins(0.05)


def _palette(labels):
    names = sorted(set(map(str, labels)))
    cmap = plt.get_cmap('tab20')
    return {name: '#D1D5D9' if name == 'other' else cmap(i % 20)
            for i, name in enumerate(names)}


def plot_roi_qc(sections, pair, output):
    """Show the raw section, selected ROI and independent one-pass QC for both endpoints."""
    lookup = sections.set_index('section')
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
        for i, side in enumerate(['source', 'target']):
            row = lookup.loc[pair[side + '_sample']]
            raw, raw_xy, _ = _read(row['raw_h5ad'])
            roi, roi_xy, _ = _read(row['h5ad'])
            qc, qc_xy, _ = _read(row['qc_h5ad'])
            _scatter(axes[i, 0], raw_xy, '#D8DDE0', f'T{i + 1} | raw section (n = {len(raw):,})', 1)
            selected = raw.index.isin(roi.index)
            axes[i, 0].scatter(raw_xy[selected, 0], raw_xy[selected, 1],
                               color=COLORS[i], s=2, linewidths=0, rasterized=True)
            _scatter(axes[i, 1], roi_xy, COLORS[i], f'ROI before QC (n = {len(roi):,})')
            _scatter(axes[i, 2], qc_xy, COLORS[i], f'ROI after QC (n = {len(qc):,})')
        return _save(fig, output)


def plot_icpc(pair, output):
    """Show the current paired ICPC assignments and explicit reviewed labels."""
    panels = [_read(pair['T1_h5ad']), _read(pair['T2_h5ad'])]
    palette = _palette(np.concatenate([obs['final_cluster'].astype(str) for obs, _, _ in panels]))
    training = {'label1': COLORS[0], 'label2': COLORS[1]}
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), layout='constrained')
        for i, (obs, xy, _) in enumerate(panels):
            _scatter(axes[i, 0], xy, [palette[x] for x in obs['final_cluster'].astype(str)],
                     f'T{i + 1} | ICPC clusters (n = {len(obs):,})')
            _scatter(axes[i, 1], xy, [training[x] for x in obs['manual_training_label'].astype(str)],
                     f'T{i + 1} | reviewed training labels')
        axes[0, 0].legend([Line2D([], [], marker='o', ls='', color=c) for c in palette.values()],
                          list(palette), loc='upper left', bbox_to_anchor=(1, 1), fontsize=7)
        axes[0, 1].legend([Line2D([], [], marker='o', ls='', color=c) for c in training.values()],
                          list(training), loc='upper left', bbox_to_anchor=(1, 1))
        return _save(fig, output)


def plot_units(units, pair, output):
    """Highlight exact exported memberships for one available single, grid and whole unit."""
    table = units.loc[units['pair_id'].eq(pair['pair_id'])]
    chosen = []
    for kind, mask in [('Single', table['unit_level'].eq('single')),
                       ('Grid', table['unit_level'].str.startswith('grid')),
                       ('Whole', table['unit_level'].eq('whole'))]:
        candidates = table.loc[mask]
        if len(candidates):
            preferred = candidates.loc[candidates['unit_level'].eq('grid4')]
            chosen.append((kind, (preferred if len(preferred) else candidates).iloc[0]))
    if not chosen:
        raise ValueError('No units belong to the selected pair')
    panels = [_read(pair['T1_h5ad']), _read(pair['T2_h5ad'])]
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(chosen), figsize=(3.6 * len(chosen), 5.7),
                                 squeeze=False, layout='constrained')
        for j, (name, unit) in enumerate(chosen):
            with np.load(unit['membership_file'], allow_pickle=False) as members:
                for i, ((obs, xy, _), side) in enumerate(zip(panels, ['source', 'target'])):
                    selected = obs.index.isin(members[side + '_obs_names'].astype(str))
                    if selected.sum() != len(members[side + '_obs_names']):
                        raise ValueError('Unit membership IDs differ from the current paired H5AD')
                    _scatter(axes[i, j], xy, '#E0E4E6',
                             f'T{i + 1} | {unit["unit_level"]} (n = {selected.sum():,})', 1.5)
                    axes[i, j].scatter(xy[selected, 0], xy[selected, 1], color=COLORS[i],
                                       s=4, linewidths=0, rasterized=True)
        return _save(fig, output)


def _cache_ids(cache):
    """Read physical cell identifiers from an embedding cache."""
    key = 'cell_id' if 'cell_id' in cache.files else 'obs_names'
    ids = cache[key].astype(str)
    if 'cell_id' in cache.files and 'obs_names' in cache.files:
        if not np.array_equal(ids, cache['obs_names'].astype(str)):
            raise ValueError('Embedding cache cell identifiers disagree')
    return pd.Index(ids)


def _embedding_members(cache, names):
    """Map requested physical cell IDs into a fresh embedding cache."""
    with np.load(cache, allow_pickle=False) as saved:
        ids = _cache_ids(saved)
        rows = ids.get_indexer(pd.Index(names).astype(str))
        if (rows < 0).any():
            raise ValueError('An observed cell is missing from the embedding cache')
        return np.asarray(saved['embedding'][rows], dtype=np.float32)


def plot_embedding(encoded, pair, output):
    """Fit one joint PCA to the new frozen embeddings of the selected paired cells."""
    table = encoded.set_index('sample_id')
    values = []
    for side, key in [('source', 'T1_h5ad'), ('target', 'T2_h5ad')]:
        obs, _, _ = _read(pair[key])
        values.append(_embedding_members(table.loc[pair[side + '_sample'], 'cache_file'], obs.index))
    pca = PCA(n_components=2, svd_solver='randomized', random_state=42)
    projected = pca.fit_transform(np.concatenate(values))
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.5), layout='constrained')
        start = 0
        for i, value in enumerate(values):
            part = projected[start:start + len(value)]
            ax.scatter(part[:, 0], part[:, 1], color=COLORS[i], s=3, alpha=.6,
                       linewidths=0, rasterized=True, label=f'T{i + 1} (n = {len(value):,})')
            start += len(value)
        ax.set(xlabel=f'PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)',
               ylabel=f'PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)',
               title='Frozen molecular embeddings')
        ax.legend()
        return _save(fig, output)


def plot_transport(flow_dir, pair_id, output, n_links=32):
    """Draw saved OT correspondences at their cache coordinates without recomputing transport."""
    table = pd.read_csv(Path(flow_dir) / 'fm_input_manifest.csv', keep_default_na=False)
    table = table.loc[table['pair_id'].eq(pair_id)]
    preferred = table.loc[table['unit_level'].eq('single')]
    unit = (preferred if len(preferred) else table).iloc[0]
    with np.load(unit['pair_file'], allow_pickle=False) as saved:
        source_index = np.array(saved['source_obs_index'], dtype=int)
        target_index = np.array(saved['target_obs_index'], dtype=int)
    with np.load(unit['membership_file'], allow_pickle=False) as saved:
        members = [saved[side + '_obs_names'].astype(str) for side in ['source', 'target']]
    coordinates = []
    membership_rows = []
    for side, names in zip(['source', 'target'], members):
        with np.load(unit[side + '_cache_file'], allow_pickle=False) as saved:
            xy = np.array(saved['spatial'])[:, :2]
            rows = _cache_ids(saved).get_indexer(names)
            if (rows < 0).any():
                raise ValueError('OT membership IDs differ from the current cache')
            coordinates.append(xy)
            membership_rows.append(rows)
    if not np.isin(source_index, membership_rows[0]).all() or not np.isin(target_index, membership_rows[1]).all():
        raise ValueError('Saved OT draws extend outside their unit membership')
    edges = np.unique(np.column_stack([source_index, target_index]), axis=0)
    edges = edges[np.linspace(0, len(edges) - 1, min(n_links, len(edges)), dtype=int)]
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout='constrained')
        for i, (xy, rows) in enumerate(zip(coordinates, membership_rows)):
            _scatter(axes[i], xy[rows], COLORS[i], f'T{i + 1} | {unit["unit_level"]} (n = {len(rows):,})', 5)
        for source, target in edges:
            line = ConnectionPatch(coordinates[0][source], coordinates[1][target],
                                   'data', 'data', axesA=axes[0], axesB=axes[1],
                                   color='#748596', alpha=.3, lw=.6)
            fig.add_artist(line)
        return _save(fig, output)


def plot_training(output_dir, selection, output):
    """Plot this run's saved training and validation objectives and selected checkpoints."""
    root = Path(output_dir)
    fm = pd.read_csv(root / 'fm/metrics.csv')
    decoder = pd.read_csv(root / 'decoder/decoder_train_log.csv')
    endpoint = pd.read_csv(root / 'endpoint/history.csv')
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained')
        for data, ax, columns in [(fm, axes[0], ['train_gene_objective', 'val_gene_objective']),
                                  (decoder, axes[1], ['train_cell', 'val_cell'])]:
            for column, color, label in zip(columns, COLORS, ['Train', 'Validation']):
                ax.plot(data['epoch'], data[column], '-o', ms=3, color=color, label=label)
        for split, color in zip(['train', 'val'], COLORS):
            data = endpoint.loc[endpoint['split'].eq(split)]
            axes[2].plot(data['epoch'], data['total'], '-o', ms=3, color=color, label=split)
        titles = [f'Flow matching | selected {selection["fm_epoch"]}',
                  f'Decoder | selected {selection["decoder_epoch"]}', 'Endpoint fine-tuning']
        labels = ['Gene objective', 'Cell loss', 'Total objective']
        for ax, title, label in zip(axes, titles, labels):
            ax.set(xlabel='Epoch', ylabel=label, title=title)
            ax.legend(fontsize=8)
            ax.grid(axis='y', alpha=.15)
        return _save(fig, output)
