"""Refresh five mouse tutorial figures from saved data without changing Field functions."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sys
import weakref

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np

STEPS = ('02_qc', '10_trajectories', '11_tissue_dynamics', '12_cell_numbers', '13_state_transitions')


def sha(content):
    return hashlib.sha256(content).hexdigest()


def file_receipt(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path.read_bytes()), 'bytes': path.stat().st_size}


def array_receipt(value):
    array = np.asarray(value)
    payload = json.dumps(array.tolist(), separators=(',', ':'), ensure_ascii=False).encode() if array.dtype.kind in 'OUS' else np.ascontiguousarray(array).tobytes()
    return {'shape': list(array.shape), 'dtype': str(array.dtype), 'sha256': sha(payload)}


def scientific_artists(fig):
    result = []
    for ax in fig.axes:
        rows = {'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()), 'lines': [], 'collections': [], 'patches': []}
        for line in ax.lines:
            rows['lines'].append({'x': array_receipt(line.get_xdata()), 'y': array_receipt(line.get_ydata()), 'colour': str(line.get_color())})
        for collection in ax.collections:
            colour = collection.get_facecolors()
            rows['collections'].append({'offsets': array_receipt(collection.get_offsets()), 'rgb': array_receipt(colour[:, :3]),
                                        'paths': [array_receipt(path.vertices) for path in collection.get_paths()]})
        for patch in ax.patches:
            item = {'path': array_receipt(patch.get_path().vertices), 'rgb': list(patch.get_facecolor())[:3]}
            if hasattr(patch, 'get_xy'):
                item['xy'] = array_receipt(patch.get_xy())
            if hasattr(patch, 'get_width'):
                item.update(width=float(patch.get_width()), height=float(patch.get_height()))
            rows['patches'].append(item)
        result.append(rows)
    return result


def larger_text(fig, scale):
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_fontsize(text.get_fontsize() * scale)


def refine(fig, step, palette):
    changes = []
    if step == '02_qc':
        for ax in fig.axes[:2]:
            for collection in ax.collections:
                if isinstance(collection, PathCollection):
                    changes.append({'marker_area_before': collection.get_sizes().tolist(), 'marker_area_after': 2.0,
                                    'alpha_before': collection.get_alpha(), 'alpha_after': 1.0})
                    collection.set_sizes([2.0])
                    collection.set_alpha(1.0)
    elif step == '10_trajectories':
        larger_text(fig, 1.4)
        labels = [text for text in fig.texts if text.get_text() in palette]
        handles = [artist for artist in fig.artists if isinstance(artist, Line2D) and artist.get_marker() == 'o']
        if len(labels) != len(handles):
            raise ValueError('Trajectory legend labels and markers differ')
        for index, (text, handle) in enumerate(zip(labels, handles)):
            row, col = divmod(index, 4)
            x, y = .04 + .24 * col, .285 - .026 * row
            text.set_position((x + .014, y))
            handle.set_data([x], [y])
            handle.set_markersize(3.5)
        for text in fig.texts:
            if text.get_text() == 'Tissue-state changes across spatial time planes':
                text.set_text('Cell trajectories')
            elif text.get_text() == 'Tracked-region zooms':
                text.set_text('Detail')
        changes.append({'font_scale': 1.4, 'legend_columns': 4, 'legend_items': len(labels)})
    elif step == '11_tissue_dynamics':
        larger_text(fig, 1.4)
        fig.tight_layout(pad=.8, w_pad=.35, h_pad=1.5)
        changes.append({'font_scale': 1.4, 'subplot_layout': 'tight, with larger row spacing'})
    elif step == '12_cell_numbers':
        larger_text(fig, 1.35)
        main, band = fig.axes
        bounds = main.get_position()
        center = bounds.x0 + bounds.width / 2
        old_band = band.get_position()
        band.set_position([bounds.x0, old_band.y0, bounds.width, old_band.height])
        for text in fig.texts:
            if text.get_text() == 'Cell-number trajectories':
                text.set_position((center, .91))
            elif text.get_text() == 'Embryonic stage (E)':
                text.set_x(center)
        legend = main.get_legend()
        for text in legend.get_texts():
            if text.get_text().startswith('Generated\n'):
                text.set_text(text.get_text().replace('Generated\n', 'Predicted\n', 1))
        main.yaxis.labelpad = 5
        changes.append({'font_scale': 1.35, 'main_band_title_xlabel_center': center,
                        'main_band_left': bounds.x0, 'main_band_width': bounds.width})
    elif step == '13_state_transitions':
        removed = []
        for text in list(fig.texts):
            if text.get_text() == 'Dermomyotome source cohort':
                removed.append(text.get_text())
                text.remove()
        if removed != ['Dermomyotome source cohort']:
            raise ValueError('Expected exactly one source-cohort subheading')
        changes.append({'removed_exact_text': removed[0]})
    return changes


def text_geometry(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            labels.append({'text': text.get_text(), 'fontsize': text.get_fontsize(),
                           'bbox_px': [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]})
    return labels


@contextmanager
def presentation_save(step, directory, palette, records):
    original = Figure.savefig
    processed = weakref.WeakKeyDictionary()

    def save(fig, filename, *args, **kwargs):
        destination = Path(filename).resolve()
        if not destination.is_relative_to(directory):
            raise ValueError('Refusing to write outside the new figure folder')
        if fig not in processed:
            before = scientific_artists(fig)
            baseline = directory / (step + '_baseline.png')
            if not baseline.exists():
                original(fig, baseline, dpi=180, bbox_inches='tight')
            changes = refine(fig, step, palette)
            after = scientific_artists(fig)
            if before != after:
                raise AssertionError('Plot coordinates, counts, geometry or category RGB values changed')
            record = {'step': step, 'changes': changes, 'scientific_data_before_sha256': sha(json.dumps(before, sort_keys=True).encode()),
                      'scientific_data_after_sha256': sha(json.dumps(after, sort_keys=True).encode()),
                      'scientific_artists_identical': True, 'text_geometry': text_geometry(fig)}
            if step == '12_cell_numbers':
                main, band = fig.axes
                title = next(t for t in fig.texts if t.get_text() == 'Cell-number trajectories')
                xlabel = next(t for t in fig.texts if t.get_text() == 'Embryonic stage (E)')
                centers = [main.get_position().x0 + main.get_position().width/2,
                           band.get_position().x0 + band.get_position().width/2, title.get_position()[0], xlabel.get_position()[0]]
                assert max(centers)-min(centers) < 1e-12
                record['four_centers_aligned'] = centers
            records.append(record)
            processed[fig] = True
        kwargs['dpi'] = 240
        kwargs['bbox_inches'] = 'tight'
        with plt.rc_context({'svg.fonttype': 'none', 'text.usetex': False}):
            return original(fig, filename, *args, **kwargs)

    Figure.savefig = save
    try:
        yield
    finally:
        Figure.savefig = original


def archived_image_receipts(tutorial):
    manifest = json.loads((tutorial / 'examples/mouse_prediction/execution/latest.json').read_text())
    notebook_path = tutorial / manifest['notebook']
    cells = {cell['metadata']['field_step']: cell for cell in json.loads(notebook_path.read_text())['cells'] if cell['cell_type'] == 'code'}
    mapping = {'02_qc': ('prepare', 0), '10_trajectories': ('downstream_spatial', 1),
               '11_tissue_dynamics': ('downstream_population', 0), '12_cell_numbers': ('downstream_population', 1),
               '13_state_transitions': ('downstream_population', 2)}
    result = {}
    for step, (cell_step, ordinal) in mapping.items():
        rich = [o for o in cells[cell_step]['outputs'] if o['output_type'] != 'stream']
        data = rich[ordinal]['data']
        html = ''.join(data['text/html']) if isinstance(data['text/html'], list) else data['text/html']
        match = re.search(r'src="data:(image/(?:png|svg\+xml));base64,([^\"]+)"', html)
        if match is None:
            raise ValueError('Cannot locate the original recorded figure')
        mime, payload = match.groups()
        raw = base64.b64decode(payload)
        result[step] = {'notebook': str(notebook_path.resolve()), 'notebook_sha256': sha(notebook_path.read_bytes()),
                        'cell_step': cell_step, 'rich_output_index': ordinal, 'mime': mime, 'sha256': sha(raw), 'bytes': len(raw)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tutorial-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resource-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    tutorial = args.tutorial_root.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    project = tutorial.parents[1]
    sys.path[:0] = [str(project / 'src'), str(tutorial)]
    from examples.mouse_prediction.replay_current import MouseReplay
    replay = MouseReplay(args.run_dir, args.resource_dir, args.config)
    source_steps = json.loads((tutorial / 'examples/mouse_prediction/steps.json').read_text())['steps']
    old_sources = {}
    for step in STEPS:
        source = next(row for row in source_steps if row['id'] == step)
        old_sources[step] = {kind: file_receipt(tutorial / 'examples/mouse_prediction' / source[kind]) for kind in ('svg', 'png')}
    archives = archived_image_receipts(tutorial)
    sources = [Path(__file__).resolve(), tutorial / 'examples/mouse_prediction/replay_current.py',
               tutorial / 'examples/mouse_prediction/tutorial_plots.py', tutorial / 'examples/mouse_prediction/developmental_run.py',
               project / 'src/field/visualization/development.py', project / 'src/field/visualization/_common.py']
    code_receipts = [file_receipt(path) for path in sources]
    plot_inputs = [file_receipt(path) for path in sorted((args.run_dir / 'developmental_data/plot_data').glob('*')) if path.is_file()]
    protected = {item['path']: item['sha256'] for group in old_sources.values() for item in group.values()}
    protected.update({item['path']: item['sha256'] for item in code_receipts[1:] + plot_inputs})
    records = []
    for step in STEPS:
        print('Replotting', step, flush=True)
        with presentation_save(step, output, replay.development['palette'], records):
            replay.plot_step(step, output)
    figures = []
    for step in STEPS:
        for kind in ('svg', 'png'):
            if not (output / f'{step}.{kind}').is_file():
                raise FileNotFoundError(output / f'{step}.{kind}')
        svg = (output / f'{step}.svg').read_text()
        if '<text ' not in svg:
            raise ValueError('SVG text must remain editable')
        if step == '13_state_transitions' and 'Dermomyotome source cohort' in svg:
            raise ValueError('Source-cohort subheading remains visible')
        figures.append({'step': step, 'original_files': old_sources[step], 'original_recorded_image': archives[step],
                        'new_svg': file_receipt(output / f'{step}.svg'), 'new_png': file_receipt(output / f'{step}.png'),
                        'baseline_preview': file_receipt(output / f'{step}_baseline.png'),
                        'editable_svg_text': True, 'artist_invariants': [row for row in records if row['step'] == step]})
    for path, checksum in protected.items():
        if sha(Path(path).read_bytes()) != checksum:
            raise ValueError('An original source changed: ' + path)
    report = {'status': 'PASS', 'mode': 'presentation-only replot from saved current-run data',
              'model_executed': False, 'original_functions_modified': False, 'original_sources_unchanged': True,
              'run_dir': str(args.run_dir.resolve()), 'plot_input_receipts': plot_inputs,
              'plotting_code_receipts': code_receipts, 'figures': figures}
    (output / 'refresh_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'figures': len(figures), 'manifest': str(output / 'refresh_manifest.json')}, indent=2))


if __name__ == '__main__':
    main()
