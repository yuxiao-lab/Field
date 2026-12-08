"""Exercise six selection policies with synthetic CPU training and genuine checkpoints."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from field.common.features import default_stage_time_map
from field.common.io import sha256
from field.training import DecoderTrainingConfig, FMTrainingConfig, train_decoder, train_fm
from field.training.checkpoints import restore_rng, rng_state
from field.training.decoder_math import ResidentSplit
from field.training.select import select_training_checkpoints, six_arm_specs


STAGES = ['E9.5', 'E10.5']
STAGE_TIMES = default_stage_time_map(.6, STAGES)
ARMS = [(mode, strategy) for mode in ('scratch', 'mouse_pretrained')
        for strategy in ('mouse_epochs', 'fixed_50_100', 'internal_val')]


def _synthetic_inputs(root, *, seed, validation=False):
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    for split in ('train', 'val') if validation else ('train',):
        pair = f'{split}_pair'
        for endpoint, cells in (('source', 8), ('target', 9)):
            np.savez(root/f'{split}_{endpoint}.npz',
                     spatial=rng.normal(size=(cells, 2)).astype(np.float32),
                     embedding=rng.normal(size=(cells, 512)).astype(np.float32))
        np.savez(root/f'{pair}.npz', source_obs_index=np.arange(4), target_obs_index=np.arange(4))
        rows.append(dict(unit_id=f'{pair}::cluster1', pair_id=pair,
                         pair_file=str(root/f'{pair}.npz'),
                         source_cache_file=str(root/f'{split}_source.npz'),
                         target_cache_file=str(root/f'{split}_target.npz'),
                         T1_stage=STAGES[0], T2_stage=STAGES[1], n_T1=8, n_T2=9,
                         n_pairs=4, unit_level='cluster', split=split,
                         T1_h5ad=f'{split}_source', T2_h5ad=f'{split}_target'))
    pd.DataFrame(rows).to_csv(root/'fm_input_manifest.csv', index=False)
    np.savez(root/'normalization.npz', q_mean=np.zeros(512), q_std=np.ones(512),
             spatial_mean=np.zeros(2), spatial_std=np.ones(2))
    genes = np.array([f'gene_{i}' for i in range(12)])
    np.save(root/'genes.npy', genes)
    np.savez(root/'statistics.npz', genes=genes, mean=np.zeros(12, np.float32),
             std=np.ones(12, np.float32))

    def decoder_split(name):
        return ResidentSplit(rng.normal(size=(8, 512)).astype(np.float16),
                             rng.random((8, 12)).astype(np.float16),
                             [dict(start=0, stop=8, sample_id=f'{name}_section')],
                             [torch.ones(12, dtype=torch.bool)])

    return dict(root=root, train_split=decoder_split('train'),
                val_split=decoder_split('val') if validation else None)


def _file_hashes(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


@pytest.fixture(scope='module')
def trained_six_arms(tmp_path_factory):
    root = tmp_path_factory.mktemp('synthetic_six_arm_training')
    state, threads = rng_state(), torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        fm_config = FMTrainingConfig(
            epochs=1, device='cpu', gpu_resident_cache=False, amp_dtype='none',
            hidden_dim=8, depth=1, flow_time_dim=8, stage_emb_dim=4, dropout=0.,
            growth_hidden_dims=(8, 4), spatial_gene_dim=4, spatial_hidden_dims=(8, 4),
            spatial_dropout=0., cluster_context_dim=4, cluster_context_hidden_dim=8,
            cluster_context_dropout=0., batch_size=1, checkpoint_every=1000)
        decoder_config = DecoderTrainingConfig(
            epochs=1, device='cpu', amp_dtype='none', width=8, expansion=16, n_blocks=1,
            cells_per_slice=8, slices_per_batch=1, workers=1, subchunk_rows=8,
            torch_threads=1, checkpoint_every=1000)
        source = _synthetic_inputs(root/'seed_inputs', seed=17)
        fixed = _synthetic_inputs(root/'fixed_inputs', seed=75)
        validation = _synthetic_inputs(root/'validation_inputs', seed=75, validation=True)

        def fit(inputs, output, fm_cfg, decoder_cfg, pretrained=None):
            fm = train_fm(inputs['root'], output/'fm', fm_cfg,
                          stage_order=STAGES, stage_time_map=STAGE_TIMES,
                          pretrained_checkpoint=pretrained['fm'] if pretrained else None)
            decoder = train_decoder(
                inputs['root'], output/'decoder', decoder_cfg,
                gene_panel=inputs['root']/'genes.npy', statistics_path=inputs['root']/'statistics.npz',
                train_split=inputs['train_split'], val_split=inputs['val_split'],
                pretrained_checkpoint=pretrained['decoder'] if pretrained else None)
            return dict(fm=output/'fm', decoder=output/'decoder', fm_result=fm,
                        decoder_result=decoder, inputs=inputs)

        seed_run = fit(source, root/'pretraining_seed', fm_config, decoder_config)
        seeds = dict(fm=seed_run['fm_result']['last_checkpoint'],
                     decoder=seed_run['decoder_result']['last_checkpoint'])
        seed_hashes = {key: sha256(path) for key, path in seeds.items()}
        arms = {}
        for mode, strategy in ARMS:
            fm_epochs, decoder_epochs = ((49, 85) if strategy == 'mouse_epochs' else
                                         (50, 100) if strategy == 'fixed_50_100' else (3, 3))
            name = f'{mode}_{strategy}'
            arms[name] = fit(
                validation if strategy == 'internal_val' else fixed, root/name,
                replace(fm_config, epochs=fm_epochs, initialization=mode),
                replace(decoder_config, epochs=decoder_epochs, initialization=mode),
                seeds if mode == 'mouse_pretrained' else None)
        assert seed_hashes == {key: sha256(path) for key, path in seeds.items()}
        return dict(root=root, arms=arms, seeds=seeds)
    finally:
        restore_rng(state)
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)


def test_six_arm_budgets_remain_prespecified():
    expected = [dict(name=f'{mode}_{strategy}', initialization=mode, strategy=strategy,
                     fm_epochs=49 if strategy == 'mouse_epochs' else 50,
                     decoder_epochs=85 if strategy == 'mouse_epochs' else 100,
                     endpoint_finetuning_epochs=50, validation_used=strategy == 'internal_val')
                for mode, strategy in ARMS]
    assert six_arm_specs() == expected


@pytest.mark.parametrize('mode,strategy', ARMS)
def test_real_training_selects_each_arm_without_mutation(trained_six_arms, mode, strategy):
    runs = trained_six_arms
    arm = runs['arms'][f'{mode}_{strategy}']
    before = _file_hashes(runs['root'])
    selected = select_training_checkpoints(arm['fm'], arm['decoder'], strategy)
    assert _file_hashes(runs['root']) == before
    fm, decoder = _load(selected['fm_checkpoint']), _load(selected['decoder_checkpoint'])
    fm_history = pd.read_csv(arm['fm']/'metrics.csv')
    decoder_history = pd.read_csv(arm['decoder']/'decoder_train_log.csv')
    fm_protocol = json.loads((arm['fm']/'config.json').read_text())
    decoder_protocol = json.loads((arm['decoder']/'protocol.json').read_text())
    assert fm_protocol['config']['initialization'] == decoder_protocol['config']['initialization'] == mode
    assert fm['stage_order'] == STAGES and fm['stage_time_map'] == STAGE_TIMES
    assert fm['model_config']['gene_latent_dim'] == decoder['input_dim'] == 512
    assert fm['model_state_dict'] and decoder['model_state_dict']
    assert all(torch.isfinite(t).all() for state in (fm['model_state_dict'], decoder['model_state_dict'])
               for t in state.values())
    assert fm_history.epoch.tolist() == list(range(1, len(fm_history) + 1))
    assert decoder_history.epoch.tolist() == list(range(1, len(decoder_history) + 1))
    assert (decoder_history.train_processed_cells == 8).all()
    assert selected['fm_sha256'] == sha256(selected['fm_checkpoint'])
    assert selected['decoder_sha256'] == sha256(selected['decoder_checkpoint'])
    assert selected['endpoint_finetuning_epochs'] == 50
    assert selected['test_used_for_selection'] is False

    if strategy == 'internal_val':
        assert len(fm_history) == len(decoder_history) == 3
        expected_fm = int(fm_history.loc[fm_history.val_pair_gene_objective.idxmin(), 'epoch'])
        expected_decoder = int(decoder_history.loc[decoder_history.val_cell.idxmin(), 'epoch'])
        assert Path(selected['fm_checkpoint']).name == 'best_gene.pt'
        assert Path(selected['decoder_checkpoint']).name == 'best_decoder_checkpoint.pt'
        manifest = pd.read_csv(arm['fm']/'fm_input_manifest_snapshot.csv')
        train, val = manifest[manifest.split.eq('train')], manifest[manifest.split.eq('val')]
        assert set(train.pair_id).isdisjoint(val.pair_id)
        assert (set(train.source_cache_file) | set(train.target_cache_file)).isdisjoint(
            set(val.source_cache_file) | set(val.target_cache_file))
        assert decoder_protocol['population_identity']['train'] != decoder_protocol['population_identity']['val']
        assert (decoder_history.val_processed_cells == 8).all()
    else:
        expected_fm, expected_decoder = (49, 85) if strategy == 'mouse_epochs' else (50, 100)
        assert (len(fm_history), len(decoder_history)) == (expected_fm, expected_decoder)
        assert not any(c.startswith('val_') for c in fm_history.columns)
        assert not any(c.startswith('val_') for c in decoder_history.columns)
        assert Path(selected['fm_checkpoint']).name == f'epoch_{expected_fm:04d}.pt'
        assert Path(selected['decoder_checkpoint']).name == f'decoder_epoch_{expected_decoder:03d}.pt'
    assert (selected['fm_epoch'], selected['decoder_epoch']) == (expected_fm, expected_decoder)
    assert (fm['epoch'], decoder['epoch']) == (expected_fm, expected_decoder)
    complete_fm = json.loads((arm['fm']/'COMPLETE.json').read_text())
    complete_decoder = json.loads((arm['decoder']/'COMPLETE.json').read_text())
    assert complete_fm['epochs_completed'] == len(fm_history)
    assert complete_decoder['epochs'] == len(decoder_history)
    if mode == 'mouse_pretrained':
        assert arm['decoder_result']['initial_body_sha256'] == arm['decoder_result']['final_body_sha256']
        assert decoder['body_frozen']
    else:
        assert arm['decoder_result']['initial_body_sha256'] != arm['decoder_result']['final_body_sha256']
        assert not decoder['body_frozen']

    weights_before = [{k: v.clone() for k, v in payload['model_state_dict'].items()}
                      for payload in (fm, decoder)]
    assert select_training_checkpoints(arm['fm'], arm['decoder'], strategy) == selected
    for original, path in zip(weights_before, (selected['fm_checkpoint'], selected['decoder_checkpoint'])):
        loaded = _load(path)['model_state_dict']
        for key, value in original.items():
            torch.testing.assert_close(value, loaded[key], rtol=0, atol=0)
    assert _file_hashes(runs['root']) == before


