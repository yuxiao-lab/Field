from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from field.training.dataset import CachedFlowDataset
from field.training import train_fm
from test_training_entrypoints import prepared


def dataset(root, **kwargs):
    return CachedFlowDataset(root, ['train'], stage_order=['E9.5', 'E10.5'], **kwargs)


@pytest.mark.parametrize('stored,requested', [('single','cluster'), ('grid4','cluster'), ('multi','cluster'), ('composite','cluster'), ('whole','whole_slice'), ('whole_slice','whole')])
def test_unit_aliases_work_before_validation_filter(tmp_path, stored, requested):
    root, _, _, _, table = prepared(tmp_path)
    table['unit_level'] = stored
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    actual = dataset(root, unit_levels=[requested])
    assert actual.num_units == 1
    assert actual.units[0]['unit_level_id'] == int(stored.startswith('whole'))


def test_grid_retains_historical_nonwhole_loss_classification(tmp_path):
    root, _, _, _, table = prepared(tmp_path)
    table['unit_level'] = 'grid4'
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    assert dataset(root).units[0]['unit_level_id'] == 0


@pytest.mark.parametrize('column,value', [('n_pairs',0),('n_pairs',2.5),('n_T1',-1),('n_T2',np.nan)])
def test_invalid_population_counts_fail(tmp_path, column, value):
    root, _, _, _, table = prepared(tmp_path)
    table[column] = value
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    with pytest.raises(ValueError, match='integer counts'):
        dataset(root)


def test_actual_pair_count_must_match_manifest(tmp_path):
    root, _, _, _, table = prepared(tmp_path)
    table['n_pairs'] = 9
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    with pytest.raises(ValueError, match='pair count'):
        dataset(root).unit_pair_count(0)


@pytest.mark.parametrize('kwargs', [dict(stage_time_gamma=0),dict(stage_time_gamma=np.nan),
    dict(time_fourier_bands=1.5),dict(knn_context_k=2.5),dict(units_per_epoch=-1),
    dict(stage_time_map={'E9.5':0,'E10.5':np.inf}),dict(stage_time_map={'E9.5':0}),
    dict(stage_time_map={'E9.5':1,'E10.5':0})])
def test_invalid_time_and_context_options_fail(tmp_path, kwargs):
    root, *_ = prepared(tmp_path)
    with pytest.raises(ValueError):
        dataset(root, **kwargs)


@pytest.mark.parametrize('indices', [np.array([.5]),np.array([[0]]),np.array([],int)])
def test_unit_indices_are_not_silently_truncated(tmp_path, indices):
    root, *_ = prepared(tmp_path)
    with pytest.raises(ValueError):
        dataset(root).complete_unit_batch(indices)


def test_source_knn_ignores_target_and_uses_full_source(tmp_path):
    root, _, source, target, _ = prepared(tmp_path)
    norm = np.load(root/'normalization.npz')
    first = dataset(root).source_slice_cluster_context(str(root/'source.npz'))[0]
    np.testing.assert_allclose(first, np.tile(source['embedding'].mean(0), (20,1)), atol=1e-6)
    np.savez(root/'target.npz', spatial=target['spatial']+100, embedding=target['embedding']*50)
    second = dataset(root).source_slice_cluster_context(str(root/'source.npz'))[0]
    np.testing.assert_array_equal(first, second)
    norm.close()


def test_val_only_data_cannot_enter_formal_training(tmp_path):
    root, cfg, _, _, table = prepared(tmp_path)
    table['split'] = 'val'
    table['unit_level'] = 'single'
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    with pytest.raises(ValueError, match='No cached UOT units'):
        train_fm(root, tmp_path/'formal', cfg, stage_order=['E9.5','E10.5'])
    assert not (tmp_path/'formal/COMPLETE.json').exists()


def test_versioned_transport_cache_cannot_bypass_payload_check(tmp_path):
    from field.transport import UnitTransport, save_transport_cache
    root, _, _, _, table = prepared(tmp_path)
    path = root/'verified_pairs.npz'
    identity = {key:'fixture' for key in ['membership','normalization','source_frame','target_frame',
        'eligibility','encoder','source_embedding','target_embedding']}
    save_transport_cache(path, UnitTransport({'source_obs_index':np.arange(8),'target_obs_index':np.arange(8)}, {}, {}), input_identity=identity)
    table['pair_file'] = str(path)
    table.to_csv(root/'fm_input_manifest.csv', index=False)
    with path.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        dataset(root).unit_pair_count(0)
