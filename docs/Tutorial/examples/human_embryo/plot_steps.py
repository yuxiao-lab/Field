"""Redraw the bundled original-scratch tutorial figures from compact source tables."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def module(path):
    spec = importlib.util.spec_from_file_location('human_embryo_' + path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def _plot_step(step_id, output_dir):
    """Render one documented step without running training, prediction or evaluation."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if step_id == 'benchmark':
        return module(ROOT / 'benchmark/plot_common_benchmark.py').plot(
            ROOT / 'benchmark/source_data', output / 'benchmark')['combined']
    summary_steps = {'inputs': '01_split_and_valid_units',
                     'training': '02_training_and_checkpoints',
                     'scores': '03_test12_nine_metrics_and_overall'}
    if step_id in summary_steps:
        return module(ROOT / 'summary/plot_summary.py').plot_step(
            summary_steps[step_id], output, tables_root=ROOT / 'summary/source_data')
    families = {'units': ('process', '02_training_units'),
                'encoding': ('process', '03_encoding_transport'),
                'prediction': ('prediction', '04_prediction'),
                'markers': ('prediction', '05_markers')}
    family, stem = families[step_id]
    destination = output / step_id
    module(ROOT / family / f'plot_{family}.py').plot(ROOT / family / 'source_data', destination)
    return {ext: destination / f'{stem}.{ext}' for ext in ['png', 'svg', 'pdf']}


def plot_step(step_id, output_dir):
    """Redraw one step with isolated figure styles and unchanged bundled source data."""
    import matplotlib as mpl
    with mpl.rc_context(rc=mpl.rcParamsDefault):
        return _plot_step(step_id, output_dir)
