import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from field.cli import run


def slices(tmp_path):
    for name in ('source', 'target'):
        a = ad.AnnData(np.arange(15, dtype=np.float32).reshape(5, 3))
        a.obs_names = [f'{name}_{i}' for i in range(5)]
        a.var_names = ['a', 'b', 'c']
        a.obsm['spatial'] = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]], float)
        a.obs['final_cluster'] = ['c0', 'c0', 'c1', 'c1', 'reject']
        a.obs['single_unit_train_eligible'] = [True, True, True, True, False]
        a.obs['manual_training_label'] = ['label1'] * 4 + ['label2']
        a.obs['three_sample_filter_status'] = ['stable'] * 5
        a.write_h5ad(tmp_path / (name + '.h5ad'))


def config(tmp_path, name, values):
    path = tmp_path / (name + '.json')
    path.write_text(json.dumps(values))
    return path


@pytest.mark.parametrize('command', ['plot-spatial', 'plot-markers'])
def test_plot_cli_opens_relative_h5ad_paths_and_closes_them(tmp_path, monkeypatch, command):
    slices(tmp_path)
    original = ad.read_h5ad
    opened = []
    def track(*args, **kwargs):
        value = original(*args, **kwargs); opened.append(value); return value
    monkeypatch.setattr(ad, 'read_h5ad', track)
    values = dict(datasets={'T1': 'source.h5ad', 'T2': 'target.h5ad'}, output_path='plot.svg')
    if command == 'plot-markers':
        values['markers'] = ['a']
    path = config(tmp_path, 'plot', values)
    cwd = Path.cwd()
    output = run(command, path)
    assert output == tmp_path / 'plot.svg' and output.is_file()
    assert Path.cwd() == cwd
    assert len(opened) == 2 and all(not x.file.is_open for x in opened)
    with pytest.raises(FileExistsError):
        run(command, path)


def test_plot_cli_closes_handles_after_plot_error(tmp_path, monkeypatch):
    slices(tmp_path)
    original = ad.read_h5ad
    opened = []
    def track(*args, **kwargs):
        value = original(*args, **kwargs); opened.append(value); return value
    monkeypatch.setattr(ad, 'read_h5ad', track)
    path = config(tmp_path, 'bad', dict(datasets={'T1': 'source.h5ad'}, markers=['absent'], output_path='bad.svg'))
    cwd = Path.cwd()
    with pytest.raises(KeyError, match='Markers absent'):
        run('plot-markers', path)
    assert all(not x.file.is_open for x in opened)
    assert Path.cwd() == cwd and not (tmp_path / 'bad.svg').exists()


def test_augment_and_units_cli_write_reviewable_memberships(tmp_path):
    slices(tmp_path)
    common = dict(source='source.h5ad', target='target.h5ad', pair_id='p',
                  min_cells_per_grid=1, min_cells_per_unit=1)
    aug = config(tmp_path, 'augment', dict(common, grid_size=4, output_dir='grid_output'))
    destination = run('augment', aug)
    assert sorted(x.name for x in destination.iterdir()) == [
        'source_cells.csv', 'source_grids.csv', 'target_cells.csv', 'target_grids.csv', 'units.csv']
    assert len(pd.read_csv(destination / 'units.csv')) > 0
    units = config(tmp_path, 'units', dict(common, grid_sizes=[4], output_dir='units_output'))
    destination = run('units', units)
    frame = pd.read_csv(destination / 'all_units_unique_membership.csv')
    assert len(frame) == 3
    assert all(Path(path).is_file() for path in frame.membership_file)
    with pytest.raises(FileExistsError): run('units', units)
    with pytest.raises(FileExistsError): run('augment', aug)


def test_prepare_flow_cli_delegates_typed_transport_config(tmp_path, monkeypatch):
    import field.data_preprocessing as preprocessing
    from field.transport import TransportConfig
    calls = {}
    def capture(**kwargs):
        calls.update(kwargs)
        assert Path.cwd() == tmp_path
        assert isinstance(kwargs['transport_config'], TransportConfig)
        return {'status': 'delegated'}
    monkeypatch.setattr(preprocessing, 'prepare_flow_manifest', capture)
    path = config(tmp_path, 'flow', dict(units='units.csv', pairs='pairs.csv', sections='sections.csv',
        output_dir='flow', normalization_path='normalization.npz', normalization_metadata='normalization.json',
        transport_config={'n_pairs': 128}))
    assert run('prepare-flow', path) == {'status': 'delegated'}
    assert calls['transport_config'].n_pairs == 128


def test_endpoint_finetuning_cli_builds_store_and_preserves_training_settings(tmp_path, monkeypatch):
    import field.training as training
    import field.training.endpoint_data as endpoint_data
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    plan = {'training_pairs': ['p'], 'validation_pairs': []}
    (prepared / 'PLAN.json').write_text(json.dumps(plan))
    store = object()
    calls = {}

    def prepare_store(root, received_plan, checkpoint):
        assert root.resolve() == prepared and received_plan == plan
        assert checkpoint == 'decoder.pt'
        return store

    def train(**kwargs):
        calls.update(kwargs)
        assert Path.cwd() == tmp_path
        assert isinstance(kwargs['config'], training.EndpointFinetuningConfig)
        assert kwargs['endpoint_store'] is store
        return {'epochs': kwargs['config'].epochs}

    monkeypatch.setattr(endpoint_data, 'PreparedEndpointStore', prepare_store)
    monkeypatch.setattr(training, 'train_endpoint_finetuning', train)
    path = config(tmp_path, 'finetuning', dict(prepared_root='prepared', manifest_dir='prepared/views',
        output_dir='finetuning', fm_checkpoint='fm.pt', decoder_checkpoint='decoder.pt',
        config={'epochs': 7, 'device': 'cpu', 'gpu_resident_cache': False}))
    cwd = Path.cwd()
    assert run('train-endpoint-finetuning', path) == {'epochs': 7}
    assert calls['fm_checkpoint'] == 'fm.pt' and calls['manifest_dir'] == 'prepared/views'
    assert calls['config'].learning_rate == 5e-5 and not calls['config'].gpu_resident_cache
    assert Path.cwd() == cwd
