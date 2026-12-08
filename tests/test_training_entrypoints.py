from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import torch
from field.training import FMTrainingConfig, DecoderTrainingConfig, EndpointFinetuningConfig, train_fm, train_decoder, train_endpoint_finetuning
from field.training.decoder_math import ResidentSplit
from field.training.checkpoints import training_signature


def prepared(tmp_path):
    root=tmp_path/'views';root.mkdir()
    rng=np.random.default_rng(75)
    source=dict(spatial=rng.normal(size=(20,2)).astype(np.float32),embedding=rng.normal(size=(20,512)).astype(np.float32))
    target=dict(spatial=rng.normal(size=(22,2)).astype(np.float32),embedding=rng.normal(size=(22,512)).astype(np.float32))
    for name,arrays in [('source',source),('target',target)]:np.savez(root/(name+'.npz'),**arrays)
    np.savez(root/'normalization.npz',q_mean=np.zeros(512),q_std=np.ones(512),spatial_mean=np.zeros(2),spatial_std=np.ones(2))
    np.savez(root/'pairs.npz',source_obs_index=np.arange(8),target_obs_index=np.arange(8))
    table=pd.DataFrame([dict(unit_id='p::cluster1',pair_id='p',pair_file=str(root/'pairs.npz'),
        source_cache_file=str(root/'source.npz'),target_cache_file=str(root/'target.npz'),
        T1_stage='E9.5',T2_stage='E10.5',n_T1=20,n_T2=22,n_pairs=8,unit_level='cluster',split='train',T1_h5ad='source',T2_h5ad='target')])
    table.to_csv(root/'fm_input_manifest.csv',index=False)
    cfg=FMTrainingConfig(epochs=1,device='cpu',gpu_resident_cache=False,amp_dtype='none',hidden_dim=8,depth=1,
        flow_time_dim=8,stage_emb_dim=4,dropout=0.,growth_hidden_dims=(8,4),spatial_gene_dim=4,
        spatial_hidden_dims=(8,4),spatial_dropout=0.,cluster_context_dim=4,cluster_context_hidden_dim=8,cluster_context_dropout=0.,batch_size=1)
    return root,cfg,source,target,table


def test_fm_checkpoint_resume_and_source_knn(tmp_path,monkeypatch):
    root,cfg,_,_,_=prepared(tmp_path)
    cfg=replace(cfg,epochs=2)
    original=train_fm.__globals__['run_split'];calls=[0]
    def interrupted(*args,**kwargs):
        calls[0]+=1
        if calls[0]==2:raise RuntimeError('simulated interruption')
        return original(*args,**kwargs)
    monkeypatch.setitem(train_fm.__globals__,'run_split',interrupted)
    with pytest.raises(RuntimeError,match='simulated'):
        train_fm(root,tmp_path/'resumed',cfg,stage_order=['E9.5','E10.5'])
    monkeypatch.setitem(train_fm.__globals__,'run_split',original)
    resumed=train_fm(root,tmp_path/'resumed',cfg,stage_order=['E9.5','E10.5'])
    baseline=train_fm(root,tmp_path/'baseline',cfg,stage_order=['E9.5','E10.5'])
    a=torch.load(resumed['last_checkpoint'],weights_only=False,map_location='cpu')
    b=torch.load(baseline['last_checkpoint'],weights_only=False,map_location='cpu')
    assert len(a['logs'])==2
    for key,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][key],rtol=0,atol=0)
    assert a['best_gene_epoch'] is None


def test_decoder_checkpoint_and_resume(tmp_path):
    rng=np.random.default_rng(5);genes=np.array([f'g{i}' for i in range(32)])
    panel=tmp_path/'genes.npy';np.save(panel,genes)
    stats=tmp_path/'stats.npz';np.savez(stats,genes=genes,mean=np.zeros(32,np.float32),std=np.ones(32,np.float32))
    split=ResidentSplit(rng.normal(size=(20,512)).astype(np.float16),rng.random((20,32)).astype(np.float16),
                        [dict(start=0,stop=20)],[torch.ones(32,dtype=torch.bool)])
    cfg=DecoderTrainingConfig(epochs=1,device='cpu',amp_dtype='none',width=8,expansion=16,n_blocks=1,
                              cells_per_slice=7,slices_per_batch=2,workers=2,subchunk_rows=4,torch_threads=1)
    result=train_decoder(tmp_path,tmp_path/'decoder',cfg,gene_panel=panel,statistics_path=stats,train_split=split)
    again=train_decoder(tmp_path,tmp_path/'decoder',cfg,gene_panel=panel,statistics_path=stats,train_split=split)
    assert result['signature']==again['signature']
    assert pd.read_csv(tmp_path/'decoder/decoder_train_log.csv').shape[0]==1
    assert result['initial_body_sha256']!=result['final_body_sha256']


class EndpointStore:
    def __init__(self,table,source,target,decoder_payload):
        self.table=table;self.genes=decoder_payload['genes'];self.mean=decoder_payload['mean'];self.std=decoder_payload['std']
        self.xy=dict(source=source['spatial'],target=target['spatial'])
        rng=np.random.default_rng(891)
        self.values={key:rng.random((len(xy),len(self.genes))).astype(np.float32)+.1 for key,xy in self.xy.items()}
    def rows(self,key,indices):return self.values[key][indices]
    def indices(self,key):return np.arange(len(self.values[key]))
    def coordinates(self,key):return self.xy[key]
    def slice_stats(self,a,b):return self.values[a].mean(0),self.values[b].mean(0),np.ones(len(self.genes),bool),len(self.values[b])


def test_endpoint_finetuning_complete_cpu_micro_epoch(tmp_path):
    root,cfg,source,target,table=prepared(tmp_path)
    fm=train_fm(root,tmp_path/'fm',cfg,stage_order=['E9.5','E10.5'])
    from field.models import ResidualWideDecoder
    model=ResidualWideDecoder(512,32,8,16,1)
    dp=dict(input_dim=512,n_genes=32,width=8,expansion=16,n_blocks=1,
            model_state_dict=model.state_dict(),genes=np.array([f'g{i}' for i in range(32)]),
            mean=np.full(32,1.,np.float32),std=np.ones(32,np.float32),epoch=1)
    checkpoint=tmp_path/'decoder.pt';torch.save(dp,checkpoint)
    store=EndpointStore(table,source,target,dp)
    result=train_endpoint_finetuning(root,tmp_path/'endpoint_finetuning',fm['last_checkpoint'],checkpoint,store,
        EndpointFinetuningConfig(epochs=1,device='cpu',gpu_resident_cache=False,batch_units=1,calibration_units=1,
                         aux_cells=20,torch_threads=1),stage_order=['E9.5','E10.5'])
    assert result['frozen_parameters_unchanged'] and result['decoder_unchanged']
    audit=json.loads((tmp_path/'endpoint_finetuning/gradient_audit.json').read_text())
    assert audit['calibration_split']=='train' and set(audit['lambdas'])=={'mean','de','mmd','css','nfs'}
    payload=torch.load(result['last_checkpoint'],weights_only=False,map_location='cpu')
    assert payload['endpoint_finetuning_fixed_epoch_selection'] and payload['endpoint_finetuning_epoch']==1


def test_fm_rejects_incompatible_output_without_overwriting(tmp_path):
    root,cfg,_,_,_=prepared(tmp_path)
    out=tmp_path/'fm';train_fm(root,out,cfg,stage_order=['E9.5','E10.5'])
    original=(out/'config.json').read_bytes()
    with pytest.raises(ValueError,match='different configuration'):
        train_fm(root,out,replace(cfg,lambda_growth=.5),stage_order=['E9.5','E10.5'])
    assert (out/'config.json').read_bytes()==original
    with pytest.raises(FileExistsError):
        train_fm(root,out,replace(cfg,resume=False),stage_order=['E9.5','E10.5'])
    assert (out/'config.json').read_bytes()==original


def test_transport_indices_reject_negative_and_out_of_bounds(tmp_path):
    from field.training.dataset import CachedFlowDataset
    root,_,_,_,_=prepared(tmp_path)
    for invalid in (-1,999):
        np.savez(root/'pairs.npz',source_obs_index=np.array([invalid]),target_obs_index=np.array([0]))
        dataset=CachedFlowDataset(root,['train'],stage_order=['E9.5','E10.5'])
        with pytest.raises(IndexError):dataset.unit_pair_count(0)


def test_decoder_population_identity_changes_for_cell_order_or_values():
    from field.training.decoder import split_identity
    q=np.arange(16,dtype=np.float16).reshape(4,4);x=np.arange(12,dtype=np.float16).reshape(4,3)
    a=ResidentSplit(q,x,[dict(start=0,stop=4)],[torch.ones(3,dtype=torch.bool)])
    b=ResidentSplit(q[::-1],x[::-1],[dict(start=0,stop=4)],[torch.ones(3,dtype=torch.bool)])
    assert split_identity(a)!=split_identity(b)
    b=ResidentSplit(q,x+1,[dict(start=0,stop=4)],[torch.ones(3,dtype=torch.bool)])
    assert split_identity(a)!=split_identity(b)
