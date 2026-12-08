"""Small real-network inference, index integrity, full genes and bundle contract."""
import json
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import torch
import anndata as ad

from field.models import SharedStageFlowModel, ResidualWideDecoder
from field.models.loading import validate_endpoint_finetuning_parent
from field.inference.predict import PredictionConfig, predict
from field.inference.decode import decode_batches
from field.inference.bundle import create_model_file, FieldModel
from field.inference.scales import fit_stage_scale_ratios


@pytest.fixture
def tiny_prediction(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(25)
    config = dict(spatial_dim=2, gene_latent_dim=4, time_feature_dim=19,
        hidden_dim=8, depth=1, time_dim=4, dropout=0., num_stages=3,
        stage_emb_dim=2, spatial_gene_dim=4, spatial_hidden_dims=(8,),
        spatial_dropout=0., separate_growth_trunk=True, growth_hidden_dims=(8,),
        growth_dropout=0., cluster_context_dim=4, cluster_context_hidden_dim=8,
        cluster_context_dropout=0.)
    flow = SharedStageFlowModel(**config)
    # Nonzero population growth tests shared resampling indices.
    with torch.no_grad():
        flow.growth_head.bias.fill_(1.)
    f = tmp_path/'flow.pt'
    torch.save(dict(model_config=config, model_state_dict=flow.state_dict()), f)
    decoder = ResidualWideDecoder(4, 7, 8, 12, 1)
    d = tmp_path/'decoder.pt'
    torch.save(dict(input_dim=4,n_genes=7,width=8,expansion=12,n_blocks=1,
        model_state_dict=decoder.state_dict(), genes=[f'G{i}' for i in range(7)],
        mean=np.arange(7,dtype=np.float32)/10, std=np.ones(7,dtype=np.float32)), d)
    xy = np.array([[0,0],[1,0],[0,1],[1,1],[2,0],[2,1]],dtype=np.float32)
    embedding = np.random.default_rng(2).normal(size=(6,4)).astype(np.float32)
    names = np.array([f'cell_{i}' for i in range(6)])
    a = ad.AnnData(np.ones((6,7),dtype=np.float32),obs=pd.DataFrame(index=names),var=pd.DataFrame(index=[f'G{i}' for i in range(7)]))
    a.obsm['spatial']=xy
    a.write_h5ad(tmp_path/'source.h5ad')
    np.savez(tmp_path/'encoded.npz',obs_names=names,spatial=xy,embedding=embedding)
    np.savez(tmp_path/'normalization.npz',q_mean=np.zeros(4,dtype=np.float32),q_std=np.ones(4,dtype=np.float32))
    return PredictionConfig(str(tmp_path/'source.h5ad'),str(tmp_path/'encoded.npz'),str(f),str(d),
        str(tmp_path/'normalization.npz'),str(tmp_path/'prediction.h5ad'),'tiny',.1,.7,0,1,
        1.2,'training-pair-only scale fixture',steps=3,rollout_batch_size=4,
        decoder_batch_size=4,device='cpu'), decoder


def test_complete_prediction_indices_and_expression(tiny_prediction):
    config, decoder = tiny_prediction
    path=predict(config)
    result=ad.read_h5ad(path)
    assert result.n_vars == 7 and result.n_obs == 11
    assert result.var_names.tolist()==[f'G{i}' for i in range(7)]
    indices=result.obs.source_parent_index.to_numpy()
    assert result.obs.source_parent_cell.tolist()==[f'cell_{i}' for i in indices]
    assert result.obsm['spatial'].shape==(11,2)
    assert len(np.unique(result.obsm['spatial'],axis=0))==11
    with torch.inference_mode():
        expected = decoder.eval()(torch.from_numpy(result.obsm['nicheformer_predicted']))[0].numpy()
    expected=np.maximum(expected + np.arange(7,dtype=np.float32)/10,0)
    # Dense CPU matmul can differ slightly with batch shape; weights/semantics are identical.
    np.testing.assert_allclose(result.X,expected,rtol=1e-6,atol=1e-6)
    assert result.uns['forecast_provenance']['target_T2_used']==False
    assert path.with_suffix('.complete.json').exists()
    with pytest.raises(FileExistsError): predict(config)


def test_source_cell_order_and_target_fields_rejected(tiny_prediction,tmp_path):
    config,_=tiny_prediction
    with np.load(config.source_cache) as z:
        values={k:z[k] for k in z.files}
    values['obs_names']=values['obs_names'][::-1]
    np.savez(tmp_path/'bad.npz',**values)
    with pytest.raises(ValueError,match='cell order'):
        predict(replace(config,source_cache=str(tmp_path/'bad.npz')))
    p=tmp_path/'bad.json';p.write_text(json.dumps({'target_h5ad':'not-allowed'}))
    with pytest.raises(TypeError):PredictionConfig.load(p)


def test_bundle_and_full_decoder_contract(tiny_prediction,tmp_path):
    config,_=tiny_prediction
    path=create_model_file(config.flow_checkpoint,config.decoder_checkpoint,tmp_path/'model.pt')
    with FieldModel.load(path).components() as model:
        assert model.decoder.nonlinear_head.out_features==7
        assert model.flow.gene_latent_dim==4
    with pytest.raises(FileExistsError):create_model_file(config.flow_checkpoint,config.decoder_checkpoint,path)


def test_recorded_aligned_spatial_key(tiny_prediction,tmp_path):
    config,_=tiny_prediction
    source=ad.read_h5ad(config.source_h5ad)
    source.obsm['spatial_aligned']=source.obsm['spatial'].copy()
    source.obsm['spatial']=source.obsm['spatial']+20
    source.write_h5ad(tmp_path/'aligned.h5ad')
    result=predict(replace(config,source_h5ad=str(tmp_path/'aligned.h5ad'),spatial_key='spatial_aligned'))
    assert ad.read_h5ad(result).uns['forecast_provenance']['configuration']['spatial_key']=='spatial_aligned'


def test_normalization_resource_identity(tiny_prediction,tmp_path):
    config,_=tiny_prediction
    payload=torch.load(config.flow_checkpoint,map_location='cpu',weights_only=False)
    payload['normalization_sha256']='0'*64
    torch.save(payload,tmp_path/'bound.pt')
    with pytest.raises(ValueError,match='normalization differs'):
        predict(replace(config,flow_checkpoint=str(tmp_path/'bound.pt')))


def test_endpoint_finetuning_frozen_and_scale_fit():
    base={'model_state_dict':{'spatial_head.weight':torch.ones(2), 'gene_head.weight':torch.ones(2)}}
    good={'model_state_dict':{k:v.clone() for k,v in base['model_state_dict'].items()}}
    good['model_state_dict']['gene_head.weight']+=1
    validate_endpoint_finetuning_parent(good,base)
    good['model_state_dict']['spatial_head.weight']+=1
    with pytest.raises(ValueError,match='frozen'):validate_endpoint_finetuning_parent(good,base)
    rows=[dict(split='train',pair_id=str(i),stage1='A',stage2='B',rms1=2,rms2=v) for i,v in enumerate((4,8,6))]
    scale=fit_stage_scale_ratios(rows)
    assert np.isclose(scale['stage_pairs'][0]['scale_ratio'],3.)
    rows[0]['split']='test'
    with pytest.raises(ValueError,match='training'):fit_stage_scale_ratios(rows)
