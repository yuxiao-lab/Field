import json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from field.data_preprocessing import build_training_units, prepare_flow_manifest
from field.transport import TransportConfig
from field.training.dataset import CachedFlowDataset

def make_inputs(tmp_path):
    rng = np.random.default_rng(8)
    sections, adatas, caches = [], [], {}
    for sample, n in [('source', 20), ('target', 24)]:
        full_n = n+6
        ids = np.array([f'{sample}_{i}' for i in range(full_n)])
        # Full encoder rows have a different order from the reviewed unit H5AD.
        order = rng.permutation(full_n)
        xy = rng.normal(size=(full_n, 2)).astype(np.float32)
        q = rng.normal(size=(full_n, 512)).astype(np.float32)
        file = tmp_path/f'{sample}.npz'
        np.savez(file, obs_names=ids[order], cell_id=ids[order], spatial=xy[order], embedding=q[order])
        file.with_suffix('.metadata.json').write_text(json.dumps({'embedding_dim':512, 'frozen_model':True,'target_T2_used':False}))
        sections.append(dict(sample_id=sample, cache_file=str(file)))
        caches[sample] = dict(ids=ids[order], spatial=xy[order], embedding=q[order], path=file)
        a = ad.AnnData(np.ones((n, 2)), obs=pd.DataFrame(index=ids[:n]))
        a.obs['final_cluster'] = 'C0'
        a.obs['single_unit_train_eligible'] = True
        a.obs['manual_training_label'] = 'label1'
        a.obsm['spatial'] = xy[:n]
        adatas.append(a)
    units = build_training_units(*adatas, pair_id='pair', grid_sizes=(), include_whole=False, include_single=True)
    pairs = pd.DataFrame([dict(pair_id='pair',source_sample='source',target_sample='target',split='train',T1_stage='E11.5',T2_stage='E12.5')])
    normalization = tmp_path/'norm.npz'
    np.savez(normalization, q_mean=np.zeros(512,np.float32), q_std=np.ones(512,np.float32), spatial_mean=np.zeros(2,np.float32), spatial_std=np.ones(2,np.float32))
    return units, pairs, pd.DataFrame(sections), caches, normalization

def test_units_to_real_transport_to_complete_fm_batch(tmp_path):
    units, pairs, sections, caches, normalization = make_inputs(tmp_path)
    output = tmp_path/'flow'
    report = prepare_flow_manifest(units, pairs, sections, output, normalization_path=normalization,
        normalization_metadata={'fit_split':'train','frozen':True}, transport_config=TransportConfig(n_pairs=16))
    manifest = pd.read_csv(output/'fm_input_manifest.csv')
    assert len(manifest) == 1 and manifest.iloc[0].split == 'train'
    with np.load(manifest.iloc[0].pair_file, allow_pickle=False) as z:
        for side in ['source', 'target']:
            np.testing.assert_array_equal(z[side+'_obs_names'], caches[side]['ids'][z[side+'_obs_index']])
            assert set(z[side+'_obs_names']) <= set(units.memberships[units.units.iloc[0].unit_id][side+'_obs_names'])
    dataset = CachedFlowDataset(**report['dataset_kwargs'], splits=['train'], source_context_mode='cluster')
    batch = dataset.complete_unit_batch(np.array([0]), rng=np.random.default_rng(1))
    assert batch['zt'].shape == (16, 514)
    assert batch['target_dq'].shape == (16, 512)
    assert batch['source_cluster_mean'].shape[1] == 512
    assert batch['target_growth'][0].item() == pytest.approx(np.log(25/21))
    assert report['parent_splits_preserved'] and not report['test_transport_used']

def test_human_fixed_original_frames_and_test_exclusion(tmp_path, monkeypatch):
    units, pairs, sections, caches, normalization = make_inputs(tmp_path)
    # Add a test pair without needing to produce encoder caches for its inputs.
    test_pair = dict(pair_id='heldout',source_sample='test_source',target_sample='test_target',split='test',T1_stage='E12.5',T2_stage='E13.5')
    pairs = pd.concat([pairs, pd.DataFrame([test_pair])], ignore_index=True)
    test_unit = units.units.iloc[0].copy()
    test_unit['pair_id'], test_unit['unit_id'] = 'heldout', 'heldout_unit'
    units.units = pd.concat([units.units, test_unit.to_frame().T], ignore_index=True)
    frames = tmp_path/'frames'
    frames.mkdir()
    for sample in ['source', 'target']:
        # Deliberately different from QC-cache fitted coordinates.
        (frames/f'{sample}.json').write_text(json.dumps({'center':[10.123456789, 20.987654321], 'rms':3.4567890123,'scale_basis':'all original approved whole-section points'}))
    output = tmp_path/'humanflow'
    report = prepare_flow_manifest(units, pairs, sections, output, normalization_path=normalization,
        normalization_metadata={'fit_split':'train','frozen':True}, frame_policy='human_fixed_frames', frames_dir=frames,
        transport_config=TransportConfig(n_pairs=8))
    assert report['n_test_units_excluded'] == 1
    assert pd.read_csv(output/'excluded_test_units.csv').unit_id.tolist() == ['heldout_unit']
    dataset = CachedFlowDataset(**report['dataset_kwargs'], splits=['train'])
    actual = dataset._state(str(caches['source']['path']))[:, :2]
    expected = ((caches['source']['spatial'].astype(np.float64)-np.array([10.123456789,20.987654321]))/3.4567890123).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)

def test_manifest_refuses_ambiguous_inputs_before_commit(tmp_path):
    units, pairs, sections, caches, normalization = make_inputs(tmp_path)
    with pytest.raises(ValueError, match='frames_dir'):
        prepare_flow_manifest(units,pairs,sections,tmp_path/'bad',normalization_path=normalization,
            normalization_metadata={'fit_split':'train','frozen':True},frame_policy='human_fixed_frames')
    units.memberships[units.units.iloc[0].unit_id]['source_obs_names'][0] = 'missing'
    with pytest.raises(ValueError, match='missing from its full encoder cache'):
        prepare_flow_manifest(units,pairs,sections,tmp_path/'bad',normalization_path=normalization,
            normalization_metadata={'fit_split':'train','frozen':True})
    assert not (tmp_path/'bad').exists()
