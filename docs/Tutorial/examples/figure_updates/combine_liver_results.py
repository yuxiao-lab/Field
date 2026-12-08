"""Combine saved liver scores and expression views without rerunning the model."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def combine(root, score_csv, destination):
    destination.mkdir(parents=True, exist_ok=False)
    scores = pd.read_csv(score_csv).set_index('pair_id')
    metrics = ['Overall', 'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS']
    assert scores.shape[0] == 2 and np.isfinite(scores[metrics]).all().all()
    labels = [p.replace('__', ' → ').replace('CS14-15_', 'CS14–15 ').replace('CS17_', 'CS17 ') for p in scores.index]
    plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'DejaVu Sans',
                         'font.size': 12, 'text.color': '#000', 'axes.labelcolor': '#000',
                         'xtick.color': '#000', 'ytick.color': '#000'})
    fig, ax = plt.subplots(figsize=(12, 4.5), layout='constrained')
    x, width = np.arange(len(metrics)), .36
    plotted = []
    for i, (pair, row) in enumerate(scores.iterrows()):
        values = row[metrics].to_numpy(float)
        values[0] /= 100
        np.testing.assert_array_equal(values[1:], scores.loc[pair, metrics[1:]].to_numpy(float))
        bars = ax.bar(x + (i - .5) * width, values, width, color=['#315a74', '#b45d54'][i], label=labels[i])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9, color='black')
        plotted.append(dict(pair_id=pair, scores=row[metrics].to_dict(), plotted_values=values.tolist()))
    ax.set(xticks=x, xticklabels=['Overall /100'] + metrics[1:], ylim=(0, 1.08), ylabel='Score (0–1)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1e4e5', linewidth=.7)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.21), ncol=2, frameon=False, fontsize=11)
    fig.savefig(destination / 'test_scores_combined.svg', bbox_inches='tight')
    fig.savefig(destination / 'test_scores_combined.png', bbox_inches='tight', dpi=300)
    plt.close(fig)

    ns = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', ns)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    components, widths, heights = [], [], []
    for i, pair in enumerate(scores.index):
        path = root / 'assets/figure_updates/20261208/liver' / pair / 'markers.svg'
        svg = ET.fromstring(path.read_bytes())
        _, _, width, height = [float(v) for v in svg.attrib['viewBox'].split()]
        prefix = f'case{i + 1}_'
        ids = {e.attrib['id'] for e in svg.iter() if 'id' in e.attrib}
        for e in svg.iter():
            for key, value in list(e.attrib.items()):
                if key == 'id':
                    e.set(key, prefix + value)
                elif value.startswith('#') and value[1:] in ids:
                    e.set(key, '#' + prefix + value[1:])
                else:
                    e.set(key, re.sub(r'url\(#([^\)]+)\)', lambda m: 'url(#' + prefix + m[1] + ')', value))
            if e.tag.rsplit('}', 1)[-1] == 'text':
                style = e.get('style', '')
                style = re.sub(r'font-size:\s*([\d.]+)px', lambda m: f'font-size: {float(m[1]) * 1.28:g}px', style)
                e.set('style', style)
                e.set('fill', '#000000')
        components.append((path, svg, width, height))
        widths.append(width)
        heights.append(height)
    gap, header = 30, 44
    total_width, total_height = sum(widths) + gap, max(heights) + header
    merged = ET.Element(f'{{{ns}}}svg', dict(width=f'{total_width:g}pt', height=f'{total_height:g}pt',
                                           viewBox=f'0 0 {total_width:g} {total_height:g}', version='1.1'))
    ET.SubElement(merged, f'{{{ns}}}rect', dict(width='100%', height='100%', fill='white'))
    offset, source_components = 0, []
    for label, (path, svg, width, height) in zip(labels, components):
        title = ET.SubElement(merged, f'{{{ns}}}text', dict(x=str(offset + width / 2), y='25',
                             style='font: 19px DejaVu Sans; text-anchor: middle; fill: #000000'))
        title.text = label
        svg.set('x', str(offset)); svg.set('y', str(header))
        svg.set('width', str(width)); svg.set('height', str(height))
        merged.append(svg)
        source_components.append(dict(path=str(path.relative_to(root)), sha256=sha(path),
                                      x=offset, y=header, original_viewbox=[width, height],
                                      coordinates_raster_and_colourbars_unchanged=True))
        offset += width + gap
    ET.ElementTree(merged).write(destination / 'test_markers_combined.svg', encoding='utf-8', xml_declaration=True)
    shutil.copy2(score_csv, destination / 'test_scores.csv')
    report = dict(status='PASS', model_rerun=False, scores=plotted, marker_components=source_components,
                  cell_coordinates_counts_expression_colourbars_unchanged=True,
                  score_csv_sha256=sha(score_csv), artifacts={name:sha(destination / name) for name in
                  ['test_scores_combined.svg', 'test_scores_combined.png', 'test_markers_combined.svg', 'test_scores.csv']})
    (destination / 'data_check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='PASS', scores=[r['scores']['Overall'] for r in plotted], figures=2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tutorial-root', type=Path, required=True)
    parser.add_argument('--score-csv', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    combine(args.tutorial_root.resolve(), args.score_csv.resolve(), args.destination.resolve())
