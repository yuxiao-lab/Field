"""Draw matched human embryo benchmark scores with the original scratch Field model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


METHODS = ('stvcr', 'stode', 'moscot', 'spateo', 'field')
TASKS = ('extrapolation', 'interpolation')
METRICS = ('Overall', 'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS')
LABELS = {'stvcr': 'stVCR', 'stode': 'STODE', 'moscot': 'Moscot',
          'spateo': 'Spateo', 'field': 'Field'}
COLORS = {'stvcr': '#355C8A', 'stode': '#86A8D1', 'moscot': '#8E6A9E',
          'spateo': '#C49A55', 'field': '#C65D57'}
DARK = {'stvcr': '#27496F', 'stode': '#4D79A8', 'moscot': '#70507E',
        'spateo': '#9C713A', 'field': '#AB4641'}
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
         'font.size': 7, 'axes.linewidth': .65, 'svg.fonttype': 'none',
         'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
         'legend.frameon': False, 'savefig.facecolor': 'white'}


def load_scores(source_data):
    """Validate equal matched cohorts and native score scales before plotting."""
    source_data = Path(source_data)
    path = source_data / 'matched_per_mapping_scores.csv' if source_data.is_dir() else source_data
    frame = pd.read_csv(path, float_precision='round_trip')
    required = {'method', 'task', 'mapping_index', 'pair_key', *METRICS}
    if not required.issubset(frame):
        raise ValueError(f'Missing plotting columns: {sorted(required - set(frame))}')
    if set(frame.method) != set(METHODS) or set(frame.task) != set(TASKS):
        raise ValueError('Expected the four benchmark tools and Field in both tasks')
    if frame.duplicated(['task', 'method', 'mapping_index']).any():
        raise ValueError('Repeated method/task/mapping rows')
    numeric = frame[list(METRICS)].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError('Nonfinite score')
    if ((numeric[:, 0] < 0) | (numeric[:, 0] > 100)).any():
        raise ValueError('Overall must retain its native 0–100 scale')
    if ((numeric[:, 1:] < 0) | (numeric[:, 1:] > 1)).any():
        raise ValueError('Nine component scores must be in [0, 1]')
    for task, expected in [('extrapolation', 9), ('interpolation', 8)]:
        subset = frame[frame.task.eq(task)]
        keys = None
        for method in METHODS:
            rows = subset[subset.method.eq(method)].sort_values('mapping_index')
            current = list(zip(rows.mapping_index.tolist(), rows.pair_key.tolist()))
            if len(current) != expected or (keys is not None and current != keys):
                raise ValueError(f'Inconsistent matched mappings for {task}/{method}')
            keys = current
    field = frame[frame.method.eq('field')]
    if field.pair_key.nunique() != 12 or len(field) != 17:
        raise ValueError('Field must cover 12 test pairs across the 17 task mappings')
    for _, group in field.groupby('pair_key'):
        if not np.allclose(group[list(METRICS)], group[list(METRICS)].iloc[0], rtol=0, atol=1e-12):
            raise ValueError('The same Field forecast has inconsistent scores across tasks')
    return path, frame


def draw_axis(ax, frame, task):
    """Draw 50 grouped boxes with every paired score and an arithmetic-mean diamond."""
    data = frame[frame.task.eq(task)]
    offsets = np.linspace(-.30, .30, len(METHODS))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E3E7EA', linewidth=.35)
    records = []
    for index, metric in enumerate(METRICS):
        divisor = 100 if metric == 'Overall' else 1
        for method, offset in zip(METHODS, offsets):
            rows = data[data.method.eq(method)].sort_values('mapping_index')
            values = rows[metric].to_numpy(float) / divisor
            location = index + offset
            color = COLORS[method]
            box = ax.boxplot([values], positions=[location], widths=.125,
                             patch_artist=True, showfliers=False, whis=1.5, manage_ticks=False,
                             medianprops={'color': '#33414A', 'linewidth': .55},
                             whiskerprops={'color': '#61717A', 'linewidth': .48},
                             capprops={'color': '#61717A', 'linewidth': .48})
            box['boxes'][0].set(facecolor=color, edgecolor=color, linewidth=.45, alpha=.33)
            ax.scatter(location + np.linspace(-.026, .026, len(values)), values,
                       s=2.8, marker='o', facecolors='white', edgecolors=color,
                       linewidths=.48, zorder=3)
            ax.scatter([location], [values.mean()], s=6.5, marker='D', color=DARK[method],
                       edgecolors='white', linewidths=.25, zorder=4)
            records.extend({'task': task, 'method': method, 'mapping_index': int(row.mapping_index),
                            'pair_key': row.pair_key, 'metric': metric,
                            'original_score': float(getattr(row, metric)),
                            'plotted_score': float(value), 'axis_divisor': divisor}
                           for row, value in zip(rows.itertuples(), values))
    for x in (.5, 4.5, 8.5):
        ax.axvline(x, color='#BFC8CE', linewidth=.55, linestyle=(0, (2, 2)), zorder=0)
    ax.set(xlim=(-.55, 9.55), ylim=(-.025, 1.025), ylabel='Score (0–1)')
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_xticks(range(len(METRICS)), METRICS)
    ax.tick_params(axis='y', labelsize=6.5, width=.6, length=2.5)
    ax.tick_params(axis='x', labelsize=7, pad=6, length=0)
    return records


def legend(fig, *, anchor, size=7):
    """Use dark, opaque legend colours consistent with the previous benchmark figures."""
    result = fig.legend([Patch(facecolor=DARK[method], edgecolor='none') for method in METHODS],
                        [LABELS[method] for method in METHODS], ncol=5, loc='upper right',
                        bbox_to_anchor=anchor, fontsize=size, columnspacing=1.1,
                        handlelength=1, handletextpad=.35, borderaxespad=0)
    for label, method in zip(result.get_texts(), METHODS):
        label.set_color(DARK[method])
    return result


def save(fig, output, stem):
    """Save editable vectors and a PNG after checking all visible text stays on canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            outside.append(text.get_text())
    if outside:
        raise ValueError(f'Text outside canvas: {outside}')
    paths = {}
    for ext in ['svg', 'png', 'pdf']:
        path = output / f'{stem}.{ext}'
        fig.savefig(path, dpi=300, facecolor='white')
        paths[ext] = path
    plt.close(fig)
    svg = ET.parse(paths['svg']).getroot()
    labels = [''.join(node.itertext()).strip() for node in svg.iter('{http://www.w3.org/2000/svg}text')]
    if not all(label in labels for label in [*METRICS, *LABELS.values()]):
        raise ValueError('Missing editable SVG labels')
    return paths


def plot(source_data, output):
    """Render both task panels and their combined overview from one portable score table."""
    source, frame = load_scores(source_data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    products, records = {}, []
    with plt.rc_context(rc=plt.rcParamsDefault):
        plt.rcParams.update(STYLE)
        for task in TASKS:
            n = frame[frame.task.eq(task)].mapping_index.nunique()
            fig, ax = plt.subplots(figsize=(160 / 25.4, 70 / 25.4))
            fig.subplots_adjust(left=.075, right=.985, bottom=.235, top=.72)
            records.extend(draw_axis(ax, frame, task))
            fig.text(.075, .97, f'{task.capitalize()} · shared test comparisons',
                     ha='left', va='top', fontsize=9.5, weight='semibold', color='#1E2A32')
            legend(fig, anchor=(.985, .85), size=7)
            stem = f'{task.capitalize()}_nine_metrics_combined_boxplots'
            products[task] = save(fig, output, stem)

        fig, axes = plt.subplots(2, 1, figsize=(183 / 25.4, 130 / 25.4))
        fig.subplots_adjust(left=.08, right=.985, bottom=.13, top=.80, hspace=.62)
        for ax, task in zip(axes, TASKS):
            draw_axis(ax, frame, task)
            n = frame[frame.task.eq(task)].mapping_index.nunique()
            ax.set_title(f'{task.capitalize()}  |  {n} matched pair mappings',
                         loc='left', fontsize=8.5, pad=8)
        fig.text(.08, .975, 'Human embryo shared tests | Field and four benchmark tools',
                 ha='left', va='top', fontsize=10, weight='semibold', color='#1E2A32')
        legend(fig, anchor=(.985, .88), size=7.2)
        products['combined'] = save(fig, output, 'Common_test_five_methods_nine_metrics')

    pd.DataFrame(records).to_csv(output / 'plot_source_data.csv', index=False)
    qa = {
        'status': 'PASS', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'model': 'original_scratch_inner42', 'methods': METHODS,
        'pair_mappings': {'extrapolation': 9, 'interpolation': 8},
        'shared_test_pairs': 12, 'plotted_score_records': len(records),
        'score_policy': 'Native Overall is 0–100; only display divides it by 100. Other scores unchanged.',
        'center': 'Box median; diamond arithmetic mean', 'spread': 'IQR; whiskers 1.5 IQR',
        'individual_points': 'Every matched pair score shown, including outliers.',
        'editable_svg_text': True, 'text_outside_canvas': False,
        'limitations': [
            'Field uses one observed input; comparator methods use two.',
            'Five Field pairs occur in both task panels; these are not new forecasts.',
            'Extrapolation mappings 3 and 4 share a benchmark prediction but use distinct source/reference pairs.',
            'Some pairs share sections; no independence, significance or equivalence claim.',
        ],
        'files': {name: {ext: str(path.name) for ext, path in paths.items()} for name, paths in products.items()},
    }
    (output / 'FIGURE_QA.json').write_text(json.dumps(qa, indent=2) + '\n')
    return products


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-data', type=Path, default=Path(__file__).parent / 'source_data')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'figures')
    args = parser.parse_args()
    paths = plot(args.source_data, args.output)
    print(json.dumps({name: {ext: str(path) for ext, path in item.items()} for name, item in paths.items()}, indent=2))
