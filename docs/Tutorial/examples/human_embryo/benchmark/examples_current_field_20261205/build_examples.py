"""Render current Field predictions in the original human benchmark example layout."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import wasserstein_distance

BASE = Path(__file__).resolve().parent
BENCHMARK = BASE.parent
METHODS = ('Observed T2', 'stVCR', 'STODE', 'Moscot', 'Spateo', 'Field')
SLUGS = {'stVCR': 'stvcr', 'STODE': 'stode', 'Moscot': 'moscot', 'Spateo': 'spateo', 'Field': 'field'}
COLORS = dict(zip(METHODS, ['#30363B', '#355C8A', '#86A8D1', '#8E6A9E', '#C49A55', '#C65D57']))
GENES = ('MYL4', 'ITIH2')
REFERENCE = Path(__file__).resolve().parents[6] / 'resources/human_reference'
RUN = REFERENCE / '17_independent_test_completed_20261204'
OLD = REFERENCE / 'external/SpatialT/finetune/human_embryos/human_multistage_63pairs_sixarms_20261123'
FULL_CACHE = OLD / 'figures/F3_human63_benchmark_examples_20261125/marker_mapping01_MYL4_ITIH2/single_gene_allpoints_Sspatial_20261126'
CMAP = LinearSegmentedColormap.from_list('expression', ['#FFF5E8', '#F8C786', '#EE835B', '#C94E45', '#79243B'])


def read_json(path):
    return json.loads(Path(path).read_text())


def xy(path, key='spatial'):
    with h5py.File(path) as handle:
        value = handle['obsm'][key][:, :2].astype(np.float64)
    assert value.ndim == 2 and value.shape[1] == 2 and np.isfinite(value).all()
    return value


def physical_xy(method, path, anchor):
    """Recover benchmark coordinates from the frozen source-only frame."""
    value = xy(path, 'X_spatial_aligned' if method == 'stVCR' else 'spatial')
    if method == 'stVCR':
        frame = read_json(Path(path).parent / 'native_coordinate_frame.json')
        assert not frame['scale_fitted'] and not frame['target_used']
        assert frame['inverse_QA_max_abs_error'] < 1e-5
        value = ((value * frame['native_spatial_scale_factor'] -
                  np.asarray(frame['aligned_CS19_mean_after_native_unscale'])) @
                 np.asarray(frame['inverse_rotation_to_shared']) +
                 np.asarray(frame['original_CS19_mean_shared']))
    frame = read_json(OLD / 'independent_test/frames' / f'{anchor}.json')
    assert frame['ROI_rescaled'] is False and frame['target_section_used'] is False
    return value * float(frame['rms']) + np.asarray(frame['center'])


def marker_columns(path):
    """Read the two requested gene columns from the current dense Field output."""
    with h5py.File(path) as handle:
        genes = [v.decode() if isinstance(v, bytes) else str(v) for v in handle['var/_index'][:]]
        columns = [genes.index(gene) for gene in GENES]
        matrix = handle['X']
        assert isinstance(matrix, h5py.Dataset)
        values = np.empty((matrix.shape[0], 2), dtype=np.float32)
        for start in range(0, len(values), 1024):
            stop = min(start + 1024, len(values))
            for j, col in enumerate(columns):
                values[start:stop, j] = matrix[start:stop, col]
        assert np.isfinite(values).all() and (values >= 0).all()
    return values


def prepare():
    """Cache all plotted points and record their exact prediction and score sources."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from examples.human_embryo import workflow
    if not FULL_CACHE.is_dir():
        raise FileNotFoundError(
            '--prepare needs the optional full benchmark prediction archive. '
            'Run without --prepare to redraw the exact compact arrays included in the release.')
    data_dir = BASE / 'source_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    provenance = pd.read_csv(BENCHMARK / 'source_data/score_provenance.csv')
    mappings = pd.read_csv(BENCHMARK / 'source_data/common_mappings.csv')
    config = workflow.load_run(REFERENCE)
    pairs = {p['pair_id']: p for p in config['pairs']}
    plan = pd.read_csv(OLD / 'benchmark_fourtools_input_plan_20261124/input_plan.csv')
    geometry, gene_records, sources = [], [], []
    for kind, index in [('geometry', 7), ('expression', 1)]:
        mapping = mappings.loc[mappings.mapping_index.eq(index)].iloc[0]
        key = mapping.pair_key
        expected = ('CS14-15_E2S5__CS18_E1S6' if kind == 'geometry' else 'CS12-13_E2S6__CS17_E1S5')
        assert key == expected
        original_plan = plan.iloc[index]
        assert original_plan.spatialt_pair == key
        truth_path = Path(workflow._resolve(REFERENCE, original_plan.evaluation_truth_qc))
        truth_hash = pairs[key]['reference_config']['truth_reference_sha256']
        previous = pd.read_csv(FULL_CACHE / 'full_point_gene_scores.csv') if kind == 'expression' else None
        for method in METHODS:
            print('Prepare', kind, method, flush=True)
            metric = None
            if method == 'Observed T2':
                path = truth_path
            else:
                entry = provenance.loc[provenance.mapping_index.eq(index) & provenance.method.eq(SLUGS[method])].iloc[0]
                path = Path(workflow._resolve(REFERENCE, entry.prediction_path))
                score_path = Path(workflow._resolve(REFERENCE, entry.metrics_path))
                assert hashlib.sha256(score_path.read_bytes()).hexdigest() == entry.metrics_sha256
                metric = read_json(score_path)
                assert metric['pair_key'] == key
                reference_hash = (metric['reference_provenance']['truth_reference_sha256'] if method == 'Field'
                                  else metric['truth_reference_sha256'])
                assert reference_hash == truth_hash
            if kind == 'expression' and method != 'Field':
                cache = FULL_CACHE / f'full_points_{method.replace(" ", "_")}.npz'
                with np.load(cache, allow_pickle=False) as archive:
                    assert list(archive['gene_names']) == list(GENES)
                    positions = archive['xy_centered_native'].copy()
                    values = archive['expression_log1p_CP10K'].copy()
                old_rows = previous.loc[previous.method.eq(method)].set_index('gene')
                assert Path(workflow._resolve(REFERENCE, old_rows.iloc[0].source_h5ad)) == path
                with h5py.File(path) as handle:
                    assert len(handle['obs/_index']) == len(values)
                present = [bool(old_rows.loc[gene, 'gene_in_export']) for gene in GENES]
                assert all(present) or (method == 'STODE' and present == [True, False])
                if not present[1]:
                    assert np.count_nonzero(values[:, 1]) == 0
            else:
                positions = physical_xy(method, path, mapping.benchmark_input_1) if method in SLUGS and method != 'Field' else xy(path)
                positions -= positions.mean(0)
                values = marker_columns(path) if kind == 'expression' else None
                present = [True, True]
            assert np.isfinite(positions).all()
            if metric is not None:
                assert len(positions) == metric['n_prediction_total']
            slug = 'observed' if method == 'Observed T2' else SLUGS[method]
            cached = data_dir / f'{kind}_{slug}.npz'
            arrays = {'xy_centered_native': positions}
            if values is not None:
                assert len(positions) == len(values)
                arrays.update(expression_log1p_CP10K=values, gene_names=np.array(GENES))
            np.savez_compressed(cached, **arrays)
            stat = path.stat()
            sources.append(dict(kind=kind, mapping_index=index, pair_key=key, method=method,
                                prediction_path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                n_points=len(positions), cache=cached.name,
                                metrics_path=str(score_path) if method != 'Observed T2' else '',
                                cache_sha256=hashlib.sha256(cached.read_bytes()).hexdigest()))
            if kind == 'geometry':
                scores = metric['scores'] if metric else {}
                geometry.append(dict(method=method, n_points=len(positions),
                                     W1=metric['raw']['d2_shape'] if metric else np.nan,
                                     SDDS=scores.get('SDDS', scores.get('SDD', np.nan)),
                                     Overall=metric['group442_total_score'] if metric else np.nan))
            else:
                gene_records.extend(dict(method=method, gene=gene, gene_in_export=present[j],
                                         absent_in_export_imputed_zero=not present[j]) for j, gene in enumerate(GENES))
    counts = pd.DataFrame(geometry)
    n_true = int(counts.iloc[0].n_points)
    counts['n_target_QC'] = n_true
    counts['count_error_pct'] = (counts.n_points / n_true - 1) * 100
    counts.to_csv(data_dir / 'geometry_scores.csv', index=False)
    pd.DataFrame(gene_records).to_csv(data_dir / 'gene_presence.csv', index=False)
    pd.DataFrame(sources).to_csv(data_dir / 'provenance.csv', index=False)


def load(kind):
    records = {}
    for method in METHODS:
        slug = 'observed' if method == 'Observed T2' else SLUGS[method]
        with np.load(BASE / 'source_data' / f'{kind}_{slug}.npz', allow_pickle=False) as archive:
            records[method] = {name: archive[name].copy() for name in archive.files}
    return records


def expression_scores(records):
    """Apply the original full-point shared-grid S_spatial and expression W1 definitions."""
    extent = max(float(np.abs(d['xy_centered_native']).max()) for d in records.values())
    step = 2 * extent / 48
    edges = np.linspace(-32 * step, 32 * step, 65)
    fields = {}
    presence = pd.read_csv(BASE / 'source_data/gene_presence.csv')
    rows = []
    for method, record in records.items():
        position, values = record['xy_centered_native'], record['expression_log1p_CP10K']
        fields[method] = np.stack([gaussian_filter(
            np.histogram2d(position[:, 0], position[:, 1], bins=(edges, edges), weights=values[:, j])[0] / len(values),
            sigma=1, mode='constant', truncate=4) for j in range(2)])
    for method, record in records.items():
        for j, gene in enumerate(GENES):
            truth = fields['Observed T2'][j]
            predicted = fields[method][j]
            denominator = float((truth + predicted).sum())
            spatial = 1 - float(np.abs(predicted - truth).sum()) / max(denominator, 1e-30)
            value = record['expression_log1p_CP10K'][:, j]
            present = bool(presence.loc[presence.method.eq(method) & presence.gene.eq(gene), 'gene_in_export'].iloc[0])
            rows.append(dict(method=method, gene=gene, n_points=len(value), S_spatial=spatial,
                             expression_W1=wasserstein_distance(records['Observed T2']['expression_log1p_CP10K'][:, j], value),
                             positive_fraction_gt0p02=float((value > .02).mean()),
                             mean_expression_log1p_CP10K=float(value.mean()), gene_in_export=present,
                             absent_in_export_imputed_zero=not present))
    frame = pd.DataFrame(rows)
    frame.to_csv(BASE / 'source_data/expression_scores.csv', index=False)
    np.savez_compressed(BASE / 'source_data/expression_grid_fields.npz', edges=edges, **fields)
    assert np.allclose(frame.loc[frame.method.eq('Observed T2'), 'S_spatial'], 1)
    missing = frame.loc[frame.method.eq('STODE') & frame.gene.eq('ITIH2')].iloc[0]
    assert missing.S_spatial == 0 and missing.positive_fraction_gt0p02 == 0
    return frame


def setup_style():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 6, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.linewidth': .5, 'axes.spines.top': False, 'axes.spines.right': False})


def header(ax, label, method):
    ax.set_title(label, fontsize=7.2, color='#263640', pad=9)
    ax.plot([.25, .75], [1.08, 1.08], transform=ax.transAxes, color=COLORS[method], lw=1.7, clip_on=False)


def draw_geometry(fig, rect, records, scores, chords=False, headings=True):
    x0, y0, width, height = rect
    lim = 1.05 * max(float(np.abs(d['xy_centered_native']).max()) for d in records.values())
    truth = records['Observed T2']['xy_centered_native']
    low, high = truth.min(0), truth.max(0)
    padding = .05 * (high - low)
    xe = np.linspace(low[0] - padding[0], high[0] + padding[0], 129)
    ye = np.linspace(low[1] - padding[1], high[1] + padding[1], 129)
    hist = np.histogram2d(truth[:, 0], truth[:, 1], bins=(xe, ye))[0]
    mask = gaussian_filter((hist > 0).astype(float), sigma=1).T
    for j, method in enumerate(METHODS):
        ax = fig.add_axes([x0 + j * width / 6, y0, width / 6 * .95, height])
        points = records[method]['xy_centered_native']
        ax.scatter(points[:, 0], points[:, 1], s=.12, c=COLORS[method], alpha=.43,
                   marker='.', linewidths=0, rasterized=True)
        if chords:
            rng = np.random.default_rng(20261125 + 101 + j)
            a = rng.integers(0, len(points), size=12)
            b = rng.integers(0, len(points) - 1, size=12)
            b += b >= a
            for left, right in zip(a, b):
                ax.plot(points[[left, right], 0], points[[left, right], 1], color='#202020', lw=.4, alpha=.7, zorder=4)
                ax.scatter(points[[left, right], 0], points[[left, right], 1], s=2.1, facecolor='white', edgecolor='#202020', linewidth=.3, zorder=5)
        elif method != 'Observed T2':
            ax.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, mask,
                       levels=[.2], colors=['#30363B'], linewidths=.4, zorder=4)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        ax.axis('off')
        if headings:
            header(ax, 'Observed CS18' if j == 0 else method, method)
        row = scores.loc[scores.method.eq(method)].iloc[0]
        label = ('Reference' if j == 0 else f'W1 = {row.W1:.3f}') if chords else (
            f'n = {int(row.n_points):,}' + (f'\nΔN = {row.count_error_pct:+.1f}%' if j else ''))
        ax.text(.5, -.04, label, transform=ax.transAxes, ha='center', va='top', fontsize=5.4, linespacing=1.1)


def draw_gene(fig, rect, gene, records, scores, headings=True):
    x0, y0, width, height = rect
    index = GENES.index(gene)
    truth = records['Observed T2']['expression_log1p_CP10K'][:, index]
    vmax = max(1., float(np.quantile(truth, .995)))
    bins = np.linspace(0, max(vmax * 1.15, 2.5), 38)
    lim = 1.04 * max(float(np.abs(d['xy_centered_native']).max()) for d in records.values())
    for j, method in enumerate(METHODS):
        left, column = x0 + j * width / 6, width / 6 * .92
        ax = fig.add_axes([left, y0 + height * .40, column, height * .60])
        record = records[method]
        points, value = record['xy_centered_native'], record['expression_log1p_CP10K'][:, index]
        ax.scatter(points[:, 0], points[:, 1], c='#DEE3E6', s=.15, alpha=.67, linewidths=0, marker='.', rasterized=True)
        selected = np.flatnonzero(value > .02)
        selected = selected[np.argsort(value[selected], kind='stable')]
        ax.scatter(points[selected, 0], points[selected, 1], c=value[selected], cmap=CMAP, vmin=0, vmax=vmax,
                   s=.40, alpha=.80, marker='.', linewidths=0, rasterized=True)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        ax.axis('off')
        if headings:
            header(ax, 'Observed CS17' if j == 0 else method, method)
        row = scores.loc[scores.method.eq(method) & scores.gene.eq(gene)].iloc[0]
        ax.text(.5, -.03, 'Reference' if j == 0 else f'S_spatial={row.S_spatial:.3f}',
                transform=ax.transAxes, ha='center', va='top', fontsize=4.7)
        hx = fig.add_axes([left, y0, column, height * .25])
        hx.hist(value, bins=bins, density=True, histtype='stepfilled', color=COLORS[method], alpha=.60)
        hx.hist(truth, bins=bins, density=True, histtype='step', color='#262B30', lw=.8)
        hx.set_xlim(0, bins[-1])
        hx.set_yscale('log')
        hx.set_ylim(.002, 12)
        hx.tick_params(labelsize=4.8, length=2, pad=1.5)
        if j:
            hx.set_yticklabels([])
            hx.text(.98, .92, f'W1={row.expression_W1:.2f}', transform=hx.transAxes, ha='right', va='top', fontsize=4.8)
        hx.grid(axis='y', color='#E5E8EB', lw=.35)
    fig.text(x0 - .012, y0 + height * .70, gene, rotation=90, ha='center', va='center', fontsize=7.5, weight='semibold')
    cax = fig.add_axes([x0 + width + .002, y0 + height * .47, .004, height * .44])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap=CMAP), cax=cax)
    ticks = sorted(set([0., 1., 2., 3., round(vmax, 2)]))
    ticks = [t for t in ticks if t <= vmax + .005]
    colorbar.set_ticks(ticks)
    colorbar.ax.tick_params(labelsize=4.6, length=1.7, pad=1.3)
    colorbar.outline.set_visible(False)
    cax.set_title('Expression', fontsize=5.3, pad=4)


def save(fig, stem):
    """Check text bounds and preserve all numeric labels as editable SVG text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    rendered_text = list(fig.texts)
    for axis in fig.axes:
        rendered_text += [*axis.texts, axis.title, axis._left_title, axis._right_title]
        if axis.axison:
            for scale in (axis.xaxis, axis.yaxis):
                rendered_text += [scale.label, scale.offsetText]
                for tick in scale._update_ticks():
                    rendered_text += [tick.label1, tick.label2]
    for text in rendered_text:
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            outside.append(text.get_text())
    if outside:
        raise ValueError(f'Text outside canvas: {outside}')
    figures = BASE / 'figures'
    figures.mkdir(exist_ok=True)
    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(figures / f'{stem}.{extension}', dpi=350, facecolor='white')
    plt.close(fig)
    return stem


def plot():
    geometry, expression = load('geometry'), load('expression')
    counts = pd.read_csv(BASE / 'source_data/geometry_scores.csv')
    scores = expression_scores(expression)
    setup_style()
    figures = []
    fig = plt.figure(figsize=(240 / 25.4, 86 / 25.4))
    draw_geometry(fig, (.012, .610, .474, .34), geometry, counts, headings=True)
    draw_geometry(fig, (.012, .140, .474, .34), geometry, counts, chords=True, headings=False)
    draw_gene(fig, (.525, .535, .445, .35), 'MYL4', expression, scores, headings=True)
    draw_gene(fig, (.525, .065, .445, .35), 'ITIH2', expression, scores, headings=False)
    figures.append(save(fig, 'Human_embryo_current_Field_benchmark_examples_combined'))
    for chords in (False, True):
        fig = plt.figure(figsize=(120 / 25.4, 45 / 25.4))
        draw_geometry(fig, (.025, .18, .95, .61), geometry, counts, chords=chords)
        figures.append(save(fig, 'Human_embryo_CS18_spatial_structure_chords' if chords else 'Human_embryo_CS18_cell_number_outline'))
    for gene in GENES:
        fig = plt.figure(figsize=(123 / 25.4, 47 / 25.4))
        draw_gene(fig, (.055, .13, .87, .64), gene, expression, scores)
        figures.append(save(fig, f'Human_embryo_{gene}_expression'))
    qa = {'status': 'PASS', 'model': 'original_scratch_inner42', 'epochs': {'fm': 50, 'decoder': 97, 'endpoint': 50},
          'geometry_pair': 'CS14-15_E2S5__CS18_E1S6', 'expression_pair': 'CS12-13_E2S6__CS17_E1S5',
          'all_points': True, 'geometry_counts': dict(zip(counts.method, counts.n_points.astype(int))),
          'expression_counts': {m: len(v['xy_centered_native']) for m, v in expression.items()},
          'geometry_metric': 'Current frozen-evaluator raw d2_shape W1, reused without recomputation; chords are illustrative only.',
          'expression_metric': 'Full-point expression Wasserstein-1; S_spatial uses the original shared 64x64 expression-mass grid, sigma=1.',
          'coordinate_policy': 'Source-frame recovery for benchmark tools; per-cloud centroid translation only. No target-fitted scale/rotation.',
          'count_denominator': 'Full post-QC observed target (108689), matching original plate; official CNS uses pre-QC 108726.',
          'missing_gene': 'STODE ITIH2 absent in export; displayed and scored as zero by user convention, not a true zero prediction.',
          'editable_numeric_labels': True, 'text_outside_canvas': False, 'figures': figures,
          'original_figures_preserved': True, 'combined_mm': [240, 86]}
    (BASE / 'FIGURE_QA.json').write_text(json.dumps(qa, indent=2) + '\n')
    print(counts.to_string(index=False))
    print(scores[['method', 'gene', 'n_points', 'S_spatial', 'expression_W1']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Re-extract plotting caches from the optional full prediction archive')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    plot()
