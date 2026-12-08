"""Restyle saved liver predictions through the existing Field plotting functions."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.text import Text
from scipy.spatial import cKDTree
import numpy as np
import pandas as pd


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def state(artist):
    values = artist.get_array()
    return dict(offsets_sha256=array_sha(np.asarray(artist.get_offsets())),
                values_sha256=None if values is None else array_sha(np.asarray(values)),
                cell_count=len(artist.get_offsets()), clim=list(artist.get_clim()),
                xlim=list(artist.axes.get_xlim()), ylim=list(artist.axes.get_ylim()))


def expectations(datasets, markers, spatial_module):
    expected = []
    panels = [(label, data, spatial_module._coordinates(data)) for label, data in datasets.items()]
    if markers is None:
        for label, _, xy in panels:
            expected.append(dict(label=label, xy=xy, values=None, clim=(None, None)))
    else:
        matrices = [spatial_module._marker_matrix(data, markers) for _, data, _ in panels]
        for row, gene in enumerate(markers):
            values = [matrix[:, row] for matrix in matrices]
            vmax = max(float(np.quantile(np.concatenate(values), .99)), 1e-6)
            for (label, _, xy), value in zip(panels, values):
                order = np.argsort(value, kind='stable')
                expected.append(dict(label=f'{gene} | {label}', gene=gene,
                                     xy=xy[order], values=value[order], clim=(0., vmax)))
    return expected


@contextmanager
def restyled_save(expected, png_path, record):
    """Adjust artist appearance immediately before export and assert numerical identity."""
    original_savefig = Figure.savefig
    def savefig(fig, filename, *args, **kwargs):
        artists = [artist for ax in fig.axes for artist in ax.collections
                   if isinstance(artist, PathCollection)]
        if len(artists) != len(expected):
            raise AssertionError('Unexpected number of spatial scatter panels')
        before = []
        fig.canvas.draw()
        for artist, panel in zip(artists, expected):
            np.testing.assert_array_equal(np.asarray(artist.get_offsets()), panel['xy'])
            if panel['values'] is not None:
                np.testing.assert_array_equal(np.asarray(artist.get_array()), panel['values'])
                np.testing.assert_array_equal(artist.get_clim(), panel['clim'])
            baseline = state(artist)
            baseline.update(label=panel['label'], point_sizes=artist.get_sizes().tolist(), alpha=artist.get_alpha())
            before.append(baseline)
            # Size a uniform circular marker from physical spacing in this panel.
            xy = np.unique(np.asarray(artist.get_offsets()), axis=0)
            display_xy = artist.axes.transData.transform(xy)
            neighbour_rank = 8 if panel["label"].startswith(("Predicted", "ALB | Field", "AFP | Field")) else 2
            neighbours = cKDTree(display_xy).query(display_xy, k=neighbour_rank)[0][:, -1]
            positive = neighbours[neighbours > 1e-8]
            diameter_px = float(np.quantile(positive, .90)) * 1.12
            diameter_pt = diameter_px * 72 / fig.dpi
            marker_area = max(diameter_pt ** 2, float(artist.get_sizes().max()) * 3)
            baseline['spacing_rule'] = dict(neighbour_rank=neighbour_rank, quantile=.90, diameter_to_spacing=1.12,
                                          spacing_px_quantile=float(np.quantile(positive, .90)),
                                          diameter_pt=diameter_pt)
            artist.set_sizes([marker_area])
            artist.set_alpha(1.0)
            if panel['values'] is None:
                artist.set_facecolor('#264b63')
            else:
                palette = artist.get_cmap()(np.linspace(0, 1, 256))
                palette[:, :3] *= .94
                artist.set_cmap(ListedColormap(palette, name='magma_tutorial_emphasis'))
        for text in fig.findobj(match=Text):
            if text.get_text().strip():
                text.set_fontsize(text.get_fontsize() * 1.16)
                text.set_color("#000000")
        after = [state(artist) for artist in artists]
        for old, new in zip(before, after):
            assert all(old[key] == new[key] for key in new), 'Numerical plotting state changed'
        record.update(panels=[dict(before=old, after=dict(new, point_sizes=artist.get_sizes().tolist(),
                                                        alpha=artist.get_alpha()))
                              for old, new, artist in zip(before, after, artists)],
                      plotted_values_coordinates_order_and_limits_identical=True,
                      figure_size_inches=fig.get_size_inches().tolist())
        result = original_savefig(fig, filename, *args, **kwargs)
        original_savefig(fig, png_path, format='png', dpi=300, bbox_inches='tight')
        return result
    Figure.savefig = savefig
    try:
        yield
    finally:
        Figure.savefig = original_savefig


def main(project, output):
    project = project.resolve()
    root = project / 'docs/Tutorial'
    run = root / 'outputs/liver'
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project / 'src'))
    import field
    from field.visualization import plot_spatial_comparison, plot_marker_comparison
    import field.visualization.spatial as spatial_module
    assert Path(field.__file__).resolve().is_relative_to(project / 'src')
    source_files = list((project / 'src/field').rglob('*.py'))
    source_before = {str(p.relative_to(project)):file_sha(p) for p in source_files}
    manifest_path = root / 'examples/liver_quickstart/execution/latest.json'
    execution = json.loads(manifest_path.read_text())
    snapshot = root / execution['notebook']
    assert file_sha(snapshot) == execution['notebook_sha256']
    archive = snapshot.parent
    config_path = root / 'configs/liver_quickstart.json'
    genes = json.loads(config_path.read_text())['markers']
    assert genes == ['ALB', 'AFP']
    sections_path = run / 'preprocessing/sections.csv'
    sections = pd.read_csv(sections_path, keep_default_na=False).set_index('section')
    predictions_path = run / 'prediction/predictions.csv'
    predictions = pd.read_csv(predictions_path)
    assert len(predictions) == 2
    datasets_hashes, source_svg_hashes, artifacts = {}, {}, []
    for entry in predictions.to_dict('records'):
        pair = entry['pair_id']
        source_id, target_id = pair.split('__')
        pair_dir = output / pair
        pair_dir.mkdir(exist_ok=False)
        paths = dict(source=Path(sections.loc[source_id, 'qc_h5ad']),
                     observed=run / 'prediction' / pair / 'evaluation/target_cp10k.h5ad',
                     prediction=Path(entry['prediction_path']))
        for path in paths.values():
            datasets_hashes[str(path.relative_to(project))] = file_sha(path)
        objects = {name: ad.read_h5ad(path, backed='r') for name, path in paths.items()}
        try:
            for kind in ('spatial', 'markers'):
                archived = archive / 'figures/test' / pair / (kind + '.svg')
                current = run / 'prediction' / pair / 'figures' / (kind + '.svg')
                source_svg_hashes[str(archived.relative_to(project))] = file_sha(archived)
                source_svg_hashes[str(current.relative_to(project))] = file_sha(current)
                svg, png = pair_dir / (kind + '.svg'), pair_dir / (kind + '.png')
                record = dict(pair_id=pair, figure=kind,
                              source_svg=str(archived.relative_to(root)), source_svg_sha256=file_sha(archived),
                              current_svg=str(current.relative_to(root)), current_svg_sha256=file_sha(current),
                              svg=str(svg.relative_to(output)), png=str(png.relative_to(output)),
                              svg_metadata_kind='presentation-only', executed_model=False)
                if kind == 'spatial':
                    panels = {'Input CS14–15': objects['source'], 'Predicted CS17': objects['prediction']}
                    expected = expectations(panels, None, spatial_module)
                    with restyled_save(expected, png, record):
                        plot_spatial_comparison(panels, svg, dpi=300)
                else:
                    panels = {'Observed CS17': objects['observed'], 'Field CS17': objects['prediction']}
                    expected = expectations(panels, genes, spatial_module)
                    with restyled_save(expected, png, record):
                        plot_marker_comparison(panels, genes, svg, dpi=300)
                record.update(svg_sha256=file_sha(svg), png_sha256=file_sha(png))
                artifacts.append(record)
                print(pair, kind, [(p['before']['label'],p['before']['cell_count']) for p in record['panels']], flush=True)
        finally:
            for data in objects.values():
                data.file.close()
    for relative, digest in datasets_hashes.items():
        assert file_sha(project / relative) == digest
    for relative, digest in source_svg_hashes.items():
        assert file_sha(project / relative) == digest
    assert source_before == {str(p.relative_to(project)):file_sha(p) for p in source_files}
    assert file_sha(snapshot) == execution['notebook_sha256']
    report = dict(status='PASS', project=str(project), output=str(output),
                  script_sha256=file_sha(Path(__file__)), matplotlib_version=matplotlib.__version__,
                  field_source_unchanged=True, input_h5ad_unchanged=True, original_svg_unchanged=True,
                  raw_execution_snapshot_sha256=execution['notebook_sha256'],
                  cell_counts_coordinates_expression_limits_and_order_unchanged=True,
                  styles=dict(point_size_rule="1.12 times panel 90th-percentile neighbour spacing; rank 8 for predicted clustered points, rank 2 otherwise", alpha=1, font_multiplier=1.16, text_colour="#000000",
                              spatial_colour='#264b63', marker_palette_rgb_multiplier=.94),
                  source_data_sha256=datasets_hashes, original_svg_sha256=source_svg_hashes,
                  field_source_sha256=source_before, artifacts=artifacts)
    (output / 'refresh_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    fig, axes = plt.subplots(2,2,figsize=(14,11),layout='constrained')
    for ax, artifact in zip(axes.flat, artifacts):
        ax.imshow(plt.imread(output / artifact['png']))
        ax.set_axis_off()
        ax.set_title(artifact['pair_id'] + ' | ' + artifact['figure'],fontsize=11)
    fig.savefig(output / 'preview.png',dpi=150,facecolor='white')
    plt.close(fig)
    print('PASS:', output / 'refresh_manifest.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.project, args.output.resolve())
