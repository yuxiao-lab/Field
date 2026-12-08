"""Extract verified training-unit coordinates and redraw the human embryo process panels."""
from pathlib import Path
import argparse
import hashlib
import json

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PAIR = 'CS12-13_E2S2__CS14-15_E2S9'


def extract(run_root, destination):
    """Verify all cell indices before exporting the small plotting dataset."""
    destination.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(run_root / '02_manifests/unit_manifest_all.csv')
    rows = manifest[manifest.pair_id.eq(PAIR)]
    assert rows.inner_split.eq('train').all()
    chosen = [rows[rows.unit_level.eq('single') & rows.cluster_id.eq('iter00_c0')].iloc[0],
              rows[rows.unit_level.eq('grid4') & rows.unit_id.str.endswith('::M003')].iloc[0],
              rows[rows.unit_level.eq('whole')].iloc[0]]
    chosen = pd.DataFrame(chosen)
    chosen.to_csv(destination / 'selected_units.csv', index=False)
    arrays, sources = {}, []
    for side, prefix in [('T1', 'source'), ('T2', 'target')]:
        path = Path(chosen.iloc[0][side + '_h5ad'])
        obj = ad.read_h5ad(path, backed='r')
        names = obj.obs_names.to_numpy().astype(str)
        arrays[side + '_xy'] = np.asarray(obj.obsm['spatial'])[:, :2]
        arrays[side + '_cluster'] = obj.obs.final_cluster.to_numpy().astype(str)
        arrays[side + '_label'] = obj.obs.manual_training_label.to_numpy().astype(str)
        arrays[side + '_obs_names'] = names
        for kind, (_, row) in zip(['single', 'grid4', 'whole'], chosen.iterrows()):
            with np.load(row.membership_file, allow_pickle=False) as members:
                ix = members[prefix + '_member_index_in_h5ad']
                assert np.array_equal(names[ix], members[prefix + '_obs_names'])
                assert len(ix) == row['n_' + side]
            arrays[side + '_' + kind] = ix
        assert np.array_equal(arrays[side + '_whole'], np.arange(len(names)))
        obj.file.close()
        sources.append(str(path))

    flow_path = run_root / '10_ot_auto_filter/groups/scratch_inner42/flow/fm_input_manifest.csv'
    flow = pd.read_csv(flow_path)
    row = flow[flow.unit_id.eq(chosen.iloc[0].unit_id)].iloc[0]
    assert row['split'] == 'train'
    sources += [str(flow_path), row.pair_file, row.source_cache_file, row.target_cache_file]
    with np.load(row.pair_file, allow_pickle=False) as p:
        pair_arrays = {k: p[k] for k in p.files}
    embeddings = []
    for side, prefix in [('T1', 'source'), ('T2', 'target')]:
        with np.load(row[prefix + '_cache_file'], allow_pickle=False) as cache:
            member_ix = pair_arrays[prefix + '_member_index']
            pair_ix = pair_arrays[prefix + '_obs_index']
            assert np.array_equal(cache['obs_names'][pair_ix], pair_arrays[prefix + '_obs_names'])
            member_names = arrays[side + '_obs_names'][arrays[side + '_single']]
            assert np.array_equal(cache['obs_names'][member_ix], member_names)
            embeddings.append(cache['embedding'][member_ix])
            arrays[side + '_ot_xy'] = cache['spatial'][member_ix]
            reverse = {int(x): i for i, x in enumerate(member_ix)}
            arrays[side + '_pair_member_index'] = np.array([reverse[int(x)] for x in pair_ix])
            arrays[side + '_transport_mass'] = pair_arrays[prefix + '_transport_mass']
    pca = PCA(n_components=2, svd_solver='randomized', random_state=42)
    projected = pca.fit_transform(np.concatenate(embeddings))
    arrays['T1_pca'], arrays['T2_pca'] = np.split(projected, [len(embeddings[0])])
    arrays['pca_variance'] = pca.explained_variance_ratio_
    arrays['pair_weight'] = pair_arrays['pair_weight']
    np.savez_compressed(destination / 'process_arrays.npz', **arrays)
    metadata = {
        'pair_id': PAIR, 'split': 'train', 'group': 'scratch_inner42',
        'units': chosen.unit_id.tolist(), 'n_source': int(chosen.iloc[0].n_T1),
        'n_target': int(chosen.iloc[0].n_T2), 'sources': sources,
        'checks': {'membership_ids_match_h5ad': True, 'pair_ids_match_cache': True,
                   'whole_contains_every_qc_cell': True, 'unit_is_train': True},
        'sampling': 'All unit cells; OT lines are 24 deterministic samples of the 32,768 stored OT draws.',
        'pca': 'Joint PCA of the selected single-unit frozen 512-dimensional embeddings; visualization only.',
        'xy_display': 'Unit panels retain stored coordinates; OT side panels are centered and scaled separately for readability.',
        'sha256': hashlib.sha256((destination / 'process_arrays.npz').read_bytes()).hexdigest(),
    }
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2))


def save(fig, stem):
    for ext in ['svg', 'png', 'pdf']:
        fig.savefig(stem.with_suffix('.' + ext), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot(source_data, output):
    """Plot genuine unit memberships, frozen embeddings and stored OT draws."""
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source_data / 'process_arrays.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    clusters = sorted(set(a['T1_cluster']) | set(a['T2_cluster']))
    categorical = np.vstack([plt.get_cmap(name)(np.arange(20)) for name in ['tab20', 'tab20b', 'tab20c']])
    palette = np.array([categorical[i % len(categorical)].copy() for i in range(len(clusters))])
    palette[60:, :3] *= .8
    colours = dict(zip(clusters, palette))
    pd.DataFrame({'cluster': clusters, 'colour': [matplotlib.colors.to_hex(x) for x in palette]}).to_csv(
        output / 'cluster_colours.csv', index=False)
    fig, axs = plt.subplots(2, 4, figsize=(11, 6.5), layout='constrained')
    for row, side in enumerate(['T1', 'T2']):
        xy, labels = a[side + '_xy'], a[side + '_cluster']
        for col, kind in enumerate(['icpc', 'single', 'grid4', 'whole']):
            ax = axs[row, col]
            ix = np.arange(len(xy)) if kind == 'icpc' else a[side + '_' + kind]
            if kind in ['single', 'grid4']:
                ax.scatter(*xy.T, s=.5, c='#e7e9eb', linewidths=0, rasterized=True)
            ax.scatter(*xy[ix].T, s=1.0, c=[colours[x] for x in labels[ix]], linewidths=0, rasterized=True)
            ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_axis_off()
            labels2 = a[side + '_label'][ix]
            suffix = ('  |  label2: ' + str(int((labels2 == 'label2').sum()))) if kind in ['grid4', 'whole'] else ''
            ax.text(.5, -.04, f'n = {len(ix):,}{suffix}', transform=ax.transAxes, ha='center', fontsize=8)
            if row == 0:
                title = {'icpc': 'ICPC clusters', 'single': 'Single: iter00_c0', 'grid4': 'Grid 4 × 4: M003', 'whole': 'Whole unit'}[kind]
                ax.set_title(title, pad=12, fontweight='bold')
            if col == 0:
                ax.text(-.09, .5, side + '\n' + ('CS12–13 E2S2' if row == 0 else 'CS14–15 E2S9'),
                        transform=ax.transAxes, ha='right', va='center', fontsize=9)
    fig.suptitle('Training-unit construction', fontsize=13, fontweight='bold')
    fig.supxlabel('All QC-retained cells; matching cluster colours across T1 and T2. Grey: cells outside the selected unit.', fontsize=8)
    save(fig, output / '02_training_units')

    fig = plt.figure(figsize=(11, 4.7), layout='constrained')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    for side, color in [('T1', '#4d799b'), ('T2', '#bf7e5b')]:
        xy = a[side + '_pca']
        ax.scatter(*xy.T, s=3, alpha=.45, color=color, linewidths=0, rasterized=True, label=f'{side} (n = {len(xy):,})')
    ax.set(xlabel=f'PC1 ({a["pca_variance"][0]:.1%})', ylabel=f'PC2 ({a["pca_variance"][1]:.1%})', title='Frozen molecular embeddings')
    ax.legend(frameon=False, loc='lower left', fontsize=8)
    ot_axes = [fig.add_subplot(gs[0, i]) for i in [1, 2]]
    coords = []
    for ax, side, color in zip(ot_axes, ['T1', 'T2'], ['#4d799b', '#bf7e5b']):
        xy = a[side + '_ot_xy']; xy = (xy - xy.mean(0)) / np.ptp(xy, axis=0).max()
        xy[:, 1] *= -1
        coords.append(xy)
        mass = a[side + '_transport_mass']
        sizes = 3 + 10 * np.clip(mass / mass.mean(), 0, 3)
        ax.scatter(*xy.T, s=sizes, color=color, alpha=.55, linewidths=0, rasterized=True)
        ax.set_aspect('equal'); ax.set_axis_off(); ax.set_title(f'{side}: {len(xy):,} cells')
    draw = np.linspace(0, len(a['pair_weight']) - 1, 24).astype(int)
    for k in draw:
        s = coords[0][a['T1_pair_member_index'][k]]
        t = coords[1][a['T2_pair_member_index'][k]]
        edge = ConnectionPatch(s, t, 'data', 'data', axesA=ot_axes[0], axesB=ot_axes[1],
                               color='#687b86', alpha=.23, linewidth=.65, clip_on=False, zorder=0)
        fig.add_artist(edge)
    fig.suptitle('Encoding and U-FGW | single unit iter00_c0', fontsize=13, fontweight='bold')
    fig.supxlabel('Joint PCA of all 2,820 unit cells. Right: 24 stored OT draws; point size shows transport mass, not cell count.', fontsize=8)
    save(fig, output / '03_encoding_transport')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.output_root
    if args.run_root is not None:
        extract(args.run_root, root / 'source_data')
    plot(root / 'source_data', root / 'figures')


if __name__ == '__main__':
    main()
