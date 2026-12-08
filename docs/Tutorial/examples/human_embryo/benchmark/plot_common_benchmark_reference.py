#!/usr/bin/env python3
"""Draw current Human embryo scores in the reference compact combined-boxplot style."""
from pathlib import Path
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source_data/matched_per_mapping_scores.csv'
OUT = ROOT / 'figures_reference_narrow_20261205'
STEM = 'Human_embryo_five_methods_nine_metrics_combined_boxplots'
METHODS = ['stVCR', 'STODE', 'Moscot', 'Spateo', 'Field']
COLORS = {'stVCR': '#27496F', 'STODE': '#4D79A8', 'Moscot': '#70507E',
          'Spateo': '#9C713A', 'Field': '#AB4641'}
SCORES = [('Overall', 'Overall', 100),
          ('DES', 'DES', 1), ('DCS', 'DCS', 1), ('MMDS', 'MMDS', 1),
          ('CSS', 'CSS', 1), ('SDDS', 'SDDS', 1), ('ODS', 'ODS', 1),
          ('TSRS', 'TSRS', 1), ('NFS', 'NFS', 1), ('CNS', 'CNS', 1)]
GROUPS = [('extrapolation', 'Extrapolation'),
          ('interpolation', 'Interpolation')]


def main():
    from plot_common_benchmark import load_scores
    _, data = load_scores(SOURCE)
    data = data.rename(columns={'task': 'comparison', 'mapping_index': 'case_id'})
    data['method'] = data['method'].map({'stvcr': 'stVCR', 'stode': 'STODE',
                                       'moscot': 'Moscot', 'spateo': 'Spateo', 'field': 'Field'})
    assert len(data) == 85 and data.method.notna().all()

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'axes.linewidth': .65, 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'legend.frameon': False,
                         'savefig.facecolor': 'white', 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(145/25.4, 105/25.4))
    fig.subplots_adjust(left=.105, right=.992, bottom=.075, top=.86, hspace=.42)
    fig.text(.105, .975, 'Human embryo benchmark',
             ha='left', va='top', fontsize=10, weight='semibold', color='#1E2A32')
    handles = [Patch(facecolor=COLORS[m], edgecolor='none') for m in METHODS]
    legend = fig.legend(handles, METHODS, ncol=5, loc='upper right',
                        bbox_to_anchor=(.992, .978), fontsize=7.5,
                        columnspacing=.9, handlelength=.9, handletextpad=.35,
                        borderaxespad=0)
    for label in legend.get_texts():
        label.set_color(COLORS[label.get_text()])

    rows = []
    for ax, (group, title) in zip(axes, GROUPS):
        sub = data.loc[data.comparison.eq(group)]
        cases = sorted(sub.case_id.unique())
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E3E7EA', linewidth=.35)
        for i, (key, label, scale) in enumerate(SCORES):
            for method, offset in zip(METHODS, np.linspace(-.30, .30, 5)):
                part = sub.loc[sub.method.eq(method)].set_index('case_id').loc[cases]
                raw = part[key].to_numpy(float)
                values = raw / scale
                assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
                x = i + offset
                color = COLORS[method]
                box = ax.boxplot([values], positions=[x], widths=.125,
                                 patch_artist=True, showfliers=False, whis=1.5,
                                 manage_ticks=False,
                                 medianprops={'color': '#33414A', 'linewidth': .55},
                                 whiskerprops={'color': '#61717A', 'linewidth': .48},
                                 capprops={'color': '#61717A', 'linewidth': .48})
                box['boxes'][0].set(facecolor=color, edgecolor=color,
                                    linewidth=.45, alpha=.33)
                for j, (case, value) in enumerate(zip(cases, values)):
                    ax.scatter(x + np.linspace(-.026, .026, len(cases))[j], value,
                               s=4.5, marker='o', facecolors='white',
                               edgecolors=color, linewidths=.46, zorder=3)
                ax.scatter(x, values.mean(), s=10, marker='D', color=color,
                           edgecolors='white', linewidths=.22, zorder=4)
                for case, r, v in zip(cases, raw, values):
                    rows.append({'task': group, 'method': method, 'case_id': case,
                                 'metric': label, 'original_score': float(r),
                                 'plotted_score': float(v), 'axis_divisor': scale})
        for x in (.5, 4.5, 8.5):
            ax.axvline(x, color='#BFC8CE', linewidth=.55,
                       linestyle=(0, (2, 2)), zorder=0)
        ax.set_xlim(-.55, 9.55)
        ax.set_ylim(-.025, 1.025)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_xticks(range(10), [x[1] for x in SCORES])
        ax.tick_params(axis='y', labelsize=8.5, width=.6, length=2.5)
        ax.tick_params(axis='x', labelsize=9, pad=4, length=0)
        ax.set_ylabel('Score (0–1)', fontsize=8.5)
        ax.set_title(title, loc='left', pad=5, fontsize=9,
                     weight='semibold', color='#1E2A32')

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts) + list(legend.get_texts())
    for ax in axes:
        labels += [ax.title, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    outside = [t.get_text() for t in labels if t.get_visible() and
               (t.get_window_extent(renderer).x0 < 0 or
                t.get_window_extent(renderer).y0 < 0 or
                t.get_window_extent(renderer).x1 > fig.bbox.width or
                t.get_window_extent(renderer).y1 > fig.bbox.height)]
    assert not outside, outside
    assert len(rows) == 850
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(OUT / f'{STEM}.{ext}', dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / f'{STEM}_source_data.csv', index=False)
    data.to_csv(OUT / 'included_method_case_scores.csv', index=False)
    svg = ET.parse(OUT / f'{STEM}.svg').getroot()
    texts = [''.join(node.itertext()).strip() for node in
             svg.iter('{http://www.w3.org/2000/svg}text')]
    assert all(name in texts for _, name, _ in SCORES)
    assert all(method in texts for method in METHODS)
    qa = {'status': 'PASS', 'source': str(SOURCE),
          'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          'figure_mm': [145, 105], 'rows': len(data), 'boxplots': 100,
          'individual_points': 850, 'editable_svg_text': True,
          'excluded_case': None,
          'n_cases': {'extrapolation': 9, 'interpolation': 8},
          'text_outside_canvas': outside,
          'note': 'Current Human embryo original scratch scores are unchanged; no cases excluded.',
          'model': 'original_scratch_inner42', 'selected_epochs': {'fm': 50, 'decoder': 97, 'endpoint': 50},
          'shared_test_pairs': 12,
          'reference_code_sha256': 'a2cb1bdfc203cd4bd8be2b5950a66b0884ed6708ace5cc0587b1c921beacde8a'}
    (OUT / 'figure_QA.json').write_text(json.dumps(qa, indent=2) + '\n')
    (OUT / 'caption.txt').write_text(
        'Human embryo shared tests: nine extrapolation and eight interpolation mappings per method, covering 12 test pairs. '
        'Field uses the original scratch model, FM50 / decoder97 / endpoint50, with one observed source; '
        'comparators use two observed inputs. All current scores are retained; Overall alone is divided by 100 for display. '
        'Boxes show median and IQR, whiskers 1.5 IQR, open points individual mappings, diamonds arithmetic means. '
        'Five Field pairs recur across task panels; some mappings share sections or comparator predictions. '
        'No independence or significance claim is made.\n')
    print(OUT / f'{STEM}.svg')


if __name__ == '__main__':
    main()
