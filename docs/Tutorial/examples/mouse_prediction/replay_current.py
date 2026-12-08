"""Redraw mouse figures from one completed tutorial run."""
from functools import cached_property
import json
from pathlib import Path

import anndata as ad

from field.visualization import (
    plot_cell_number_trajectories,
    plot_cell_trajectories,
    plot_gene_expression_trajectories,
    plot_nine_metric_scores,
    plot_spatial_comparison,
    plot_state_transitions,
)
from examples.mouse_prediction.developmental_run import load_development, plot_tissue_dynamics
from examples.mouse_prediction.marker_comparison import plot_marker_reference_style
from examples.mouse_prediction.tutorial_plots import plot_annotations, plot_embedding, plot_resampling
from examples.mouse_prediction.velocity_small_view import plot_velocity_small_view


STEPS = (
    '02_qc', '03_embedding', '04_prediction', '07_sampling', '05_markers',
    '06_scores', '09_velocity', '10_trajectories', '11_tissue_dynamics',
    '12_cell_numbers', '13_state_transitions', '14_gene_trajectories',
)


class MouseReplay:
    """Read current run outputs and regenerate figures without model execution."""

    def __init__(self, run_dir, resource_dir, config_path):
        self.run_dir = Path(run_dir).resolve()
        self.resource_dir = Path(resource_dir).resolve()
        self.config = json.loads(Path(config_path).read_text())
        self.source_path = self.resource_dir / 'data/mouse/E11.5_E1S4.MOSTA.h5ad'
        self.observed_path = self.resource_dir / 'data/mouse/E12.5_E1S2.MOSTA.h5ad'
        self.prepared_source = self.run_dir / 'source_preparation/source.h5ad'
        self.embedding_cache = self.run_dir / 'source_encoded.npz'
        self.prediction_path = self.run_dir / 'field_prediction.h5ad'
        self.score_path = self.run_dir / 'evaluation/nine_metrics.json'
        self.development_root = self.run_dir / 'developmental_data'
        required = (
            self.source_path, self.observed_path, self.prepared_source,
            self.embedding_cache, self.prediction_path, self.score_path,
        )
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        for completion in (self.prediction_path.with_suffix('.complete.json'),
                           self.development_root / 'COMPLETE.json'):
            if json.loads(completion.read_text()).get('status') != 'COMPLETE':
                raise ValueError(f'Complete the mouse tutorial before replay: {completion}')
        raw = ad.read_h5ad(self.source_path, backed='r')
        try:
            self.annotation_colors = dict(zip(
                raw.obs['annotation'].cat.categories, raw.uns['annotation_colors'],
            ))
        finally:
            raw.file.close()

    @cached_property
    def development(self):
        """Load this run's plotting arrays and tables once."""
        return load_development(self.development_root / 'plot_data')

    def plot_step(self, step_id, output_dir):
        """Redraw one tutorial figure from the selected run's data."""
        if step_id not in STEPS:
            raise ValueError(f'Unknown current-run figure: {step_id}')
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        stem = root / step_id
        paths = {ext: stem.with_suffix('.' + ext) for ext in ('svg', 'png')}
        for path in paths.values():
            if path.exists():
                raise FileExistsError(path)
        if step_id == '02_qc':
            raw = ad.read_h5ad(self.source_path, backed='r')
            source = ad.read_h5ad(self.prepared_source, backed='r')
            try:
                plot_annotations(
                    {f'Before QC (n={raw.n_obs:,})': raw,
                     f'After QC (n={source.n_obs:,})': source},
                    self.annotation_colors, stem,
                )
            finally:
                raw.file.close()
                source.file.close()
        elif step_id == '03_embedding':
            return plot_embedding(self.embedding_cache, self.annotation_colors, stem)
        elif step_id == '04_prediction':
            source = ad.read_h5ad(self.prepared_source, backed='r')
            result = ad.read_h5ad(self.prediction_path, backed='r')
            try:
                panels = {f'Input E11.5\nn = {source.n_obs:,}': source,
                          f'Predicted E12.5\nn = {result.n_obs:,}': result}
                for path in paths.values():
                    plot_spatial_comparison(panels, path)
            finally:
                source.file.close()
                result.file.close()
        elif step_id == '07_sampling':
            return plot_resampling(self.prepared_source, self.prediction_path, stem)
        elif step_id == '05_markers':
            observed = ad.read_h5ad(self.observed_path, backed='r')
            result = ad.read_h5ad(self.prediction_path, backed='r')
            try:
                return plot_marker_reference_style(observed, result, self.config['markers'], stem)
            finally:
                observed.file.close()
                result.file.close()
        elif step_id == '06_scores':
            scores = json.loads(self.score_path.read_text())
            for path in paths.values():
                plot_nine_metric_scores(scores, path, title='Field | independent test')
        else:
            development = self.development
            calls = {
                '09_velocity': (plot_velocity_small_view, (development,), {}),
                '10_trajectories': (plot_cell_trajectories,
                    (development['frames'], development['trajectory']),
                    dict(palette=development['palette'], show_notes=False, show_panel_labels=False)),
                '11_tissue_dynamics': (plot_tissue_dynamics, (development,),
                    dict(tissues=['Dermomyotome', 'Muscle'])),
                '12_cell_numbers': (plot_cell_number_trajectories, (development['counts'],),
                    dict(palette=development['palette'], groups=[['Dermomyotome', 'Muscle']],
                         show_notes=False, show_panel_labels=False)),
                '13_state_transitions': (plot_state_transitions,
                    (development['nodes'], development['edges']),
                    dict(palette=development['state_palette'], origins=['Dermomyotome'],
                         show_notes=False, show_panel_labels=False)),
                '14_gene_trajectories': (plot_gene_expression_trajectories,
                    (development['expression'],),
                    dict(scope='Dermomyotome_origin', show_notes=False, show_panel_labels=False)),
            }
            function, args, kwargs = calls[step_id]
            for path in paths.values():
                function(*args, path, **kwargs)
        return paths
