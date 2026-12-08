"""Extract and redraw one saved original-scratch test example without resampling cells."""

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


def extract(run_root, destination):
    """Store full-point geometry and two marker columns from the highest-total test case."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from examples.human_embryo import workflow
    arm = 'original_scratch_inner42'
    scores = workflow.read_scores(run_root)
    scores = scores[scores.arm == arm].sort_values(['Overall', 'pair_index'], ascending=[False, True])
    pair_id = scores.iloc[0].pair_id
    config = workflow.load_run(run_root)
    pair = next(p for p in config['pairs'] if p['pair_id'] == pair_id)
    genes = ['MYL4', 'ITIH2']
    paths = {
        'source': pair['prediction_config']['source_h5ad'],
        'predicted': pair['prediction_config']['output_path'],
        'observed': pair['observed_h5ad'],
    }
    if not Path(paths['predicted']).is_file():
        raise FileNotFoundError(
            'Full saved prediction matrices are an optional archive. The release '
            'includes the original compact plotting arrays; omit --run-root to redraw them.')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    arrays, provenance = {}, []
    for role, path in paths.items():
        print('Read', role, flush=True)
        with h5py.File(path, 'r') as handle:
            xy = handle['obsm/spatial'][:, :2]
            names = handle['var'][handle['var'].attrs['_index']].asstr()[:].tolist()
            indices = [names.index(g) for g in genes]
            x = handle['X']
            expression = np.zeros((len(xy), len(genes)), dtype=np.float32)
            if isinstance(x, h5py.Dataset):
                sorted_indices = np.argsort(indices)
                for start in range(0, len(xy), 1024):
                    stop = min(start + 1024, len(xy))
                    expression[start:stop, sorted_indices] = x[start:stop, sorted(indices)]
            else:
                assert x.attrs['encoding-type'] == 'csr_matrix'
                pointer = x['indptr'][:]
                for start in range(0, len(xy), 1024):
                    stop = min(start + 1024, len(xy))
                    lo, hi = int(pointer[start]), int(pointer[stop])
                    chunk = sparse.csr_matrix((x['data'][lo:hi], x['indices'][lo:hi],
                                               pointer[start:stop + 1] - lo),
                                              shape=(stop - start, len(names)))
                    expression[start:stop] = chunk[:, indices].toarray()
            assert np.isfinite(xy).all() and np.isfinite(expression).all()
            assert (expression >= 0).all()
            arrays[f'{role}_xy'] = xy
            arrays[f'{role}_expression'] = expression
            provenance.append({'role': role, 'source': str(path), 'n_cells': len(xy),
                               'bytes': Path(path).stat().st_size})
    arrays['genes'] = np.asarray(genes)
    np.savez_compressed(destination / 'prediction_arrays.npz', **arrays)
    scores.iloc[:1].to_csv(destination / 'illustrative_test_score.csv', index=False)
    metadata = {
        'arm': arm, 'pair_id': pair_id, 'markers': genes,
        'selection': 'Post-hoc illustrative test case with highest recorded Overall among 12 tests.',
        'marker_selection': 'MYL4 and ITIH2 chosen as heart/liver examples, not optimized over this model.',
        'expression': 'Stored log1p(CP10K); no renormalization.',
        'geometry': 'All saved cells; independent axes, equal aspect, original coordinates; no alignment fitted.',
        'counts': {r: len(arrays[f'{r}_xy']) for r in paths},
        'CNS_target_raw_cells': pair['reference_config']['n_target_total'],
        'sources': provenance,
    }
    (destination / 'prediction_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def plot(source, output):
    """Draw full-cell geometry and comparable expression scales from compact saved arrays."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((source / 'prediction_metadata.json').read_text())
    with np.load(source / 'prediction_arrays.npz', allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    from field.visualization import plot_spatial_comparison
    source_name, target_name = meta['pair_id'].split('__')
    labels = [f'Input {source_name}', f'Predicted {target_name}', f'Observed {target_name}']
    roles = ['source', 'predicted', 'observed']
    datasets = {}
    for role, label in zip(roles, labels):
        lite = ad.AnnData(X=arrays[f'{role}_expression'],
                          var=pd.DataFrame(index=arrays['genes']))
        lite.obsm['spatial'] = arrays[f'{role}_xy']
        datasets[f'{label}\nn = {lite.n_obs:,}'] = lite
    for ext in ['png', 'svg', 'pdf']:
        plot_spatial_comparison(datasets, output / f'04_prediction.{ext}', dpi=200)

    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout='constrained')
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('expression', ['#f3f3f0', '#f7cf99', '#d86a4b', '#8b2036'])
    for row, gene in enumerate(arrays['genes']):
        vmax = max(float(np.quantile(np.concatenate([
            arrays[f'{r}_expression'][:, row] for r in roles]), .99)), 1e-6)
        for col, (role, label) in enumerate(zip(roles, labels)):
            ax = axes[row, col]
            xy = arrays[f'{role}_xy']; values = arrays[f'{role}_expression'][:, row]
            order = np.argsort(values, kind='stable')
            artist = ax.scatter(xy[order, 0], xy[order, 1], c=values[order],
                                s=.65, cmap=cmap, vmin=0, vmax=vmax,
                                linewidths=0, rasterized=True)
            ax.invert_yaxis(); ax.set_aspect('equal'); ax.set_axis_off()
            ax.set_title(label, fontsize=9)
            if col == 0:
                ax.text(-.04, .5, gene, transform=ax.transAxes, rotation=90,
                        ha='right', va='center', fontstyle='italic', fontsize=12)
        fig.colorbar(artist, ax=axes[row].tolist(), shrink=.65,
                     label='Expression: log1p(CP10K)', extend='max')
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(output / f'05_markers.{ext}', dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('Saved prediction figures', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--source', type=Path, default=Path(__file__).parent / 'source_data')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'figures')
    args = parser.parse_args()
    if args.run_root:
        extract(args.run_root, args.source)
    plot(args.source, args.output)
