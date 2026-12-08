"""Fine-tune endpoint expression after FM and decoder training."""
from dataclasses import asdict, dataclass
from numbers import Real
import hashlib
from pathlib import Path
from types import SimpleNamespace
import json
import math
import time
import numpy as np
import pandas as pd
import torch
from field.models.loading import _flow_from_payload, _decoder_from_payload
from field.common.features import make_time_features
from field.common.io import sha256
from .dataset import CachedFlowDataset, _integer, require_training_ready
from .fm import _input_identity
from .fm_math import loss_values
from .endpoint_finetuning_math import LOSS_NAMES, freeze_gene_only, param_hash, gradient_norm, expression_backward
from .endpoint import cache_endpoint, gene_rollout, auxiliary
from .checkpoints import atomic_checkpoint, write_json, seed_all, rng_state, restore_rng, training_signature, ensure_output_compatible


@dataclass(frozen=True)
class EndpointFinetuningConfig:
    epochs: int = 50
    device: str = 'cuda'
    gpu_resident_cache: bool = True
    batch_units: int = 16
    calibration_units: int = 16
    aux_cells: int = 512
    aux_every: int = 4
    warmup_epochs: int = 5
    checkpoint_every: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.
    seed: int = 42
    mean_gradient_ratio: float = .25
    de_gradient_ratio: float = .9
    mmd_gradient_ratio: float = .45
    css_gradient_ratio: float = .75
    nfs_gradient_ratio: float = .075
    gradient_combine: str = 'sum'
    torch_threads: int = 8
    resume: bool = True

    def __post_init__(self):
        """Validate endpoint fine-tuning runtime settings while retaining the original scientific defaults."""
        for name in ('epochs', 'batch_units', 'calibration_units', 'aux_every',
                     'checkpoint_every', 'torch_threads'):
            _integer(getattr(self, name), name, 1)
        _integer(self.aux_cells, 'aux_cells', 16)
        _integer(self.warmup_epochs, 'warmup_epochs')
        _integer(self.seed, 'seed')
        if self.seed > np.iinfo(np.uint32).max:
            raise ValueError('seed must fit uint32')
        for name in ('learning_rate', 'weight_decay', 'grad_clip',
                     *(n+'_gradient_ratio' for n in LOSS_NAMES)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0
                    or (name in ('learning_rate', 'grad_clip') and value == 0)):
                raise ValueError(f'Invalid endpoint fine-tuning {name}')
        for name in ('gpu_resident_cache', 'resume'):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f'{name} must be boolean')
        if self.gradient_combine not in ('sum', 'css_aux_project', 'css_total_project'):
            raise ValueError('Unknown endpoint gradient combination')
        try:
            device = torch.device(self.device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError('Invalid endpoint fine-tuning device') from exc
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Endpoint fine-tuning device must be cpu or cuda')


def _endpoint_identity(store, table):
    """Bind endpoint populations and measured statistics without caching dense expression."""
    if hasattr(store, 'resource_identity'):
        return store.resource_identity()
    digest = hashlib.sha256()
    def update(name, value):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise ValueError('Endpoint resource arrays must be numeric')
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    for key in sorted(set(table.T1_h5ad) | set(table.T2_h5ad)):
        ids = np.asarray(store.indices(key))
        if ids.ndim != 1 or len(ids) <= 15 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids) or (ids < 0).any():
            raise ValueError('Endpoint populations require >15 unique nonnegative integer indices')
        xy = np.asarray(store.coordinates(key))
        if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
            raise ValueError('Endpoint coordinates must be finite and follow population order')
        update(str(key)+'/indices', ids)
        update(str(key)+'/spatial', xy)
        for begin in range(0, len(ids), 512):
            values = np.asarray(store.rows(key, np.arange(begin, min(begin+512, len(ids)))))
            if values.shape != (min(512, len(ids)-begin), len(store.genes)) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Endpoint expression rows must be finite, nonnegative and match decoder genes')
            update(str(key)+f'/rows/{begin}', values)
    for row in table.itertuples():
        source, target, mask, count = store.slice_stats(row.T1_h5ad, row.T2_h5ad)
        for name, value in [('source_mean', source), ('target_mean', target), ('mask', mask)]:
            update(str(row.pair_id)+'/'+name, value)
        update(str(row.pair_id)+'/target_count', np.asarray(count))
    return digest.hexdigest()


def train_endpoint_finetuning(manifest_dir, output_dir, fm_checkpoint, decoder_checkpoint, endpoint_store,
             config=None, *, stage_order=None, stage_time_map=None, normalization_path=None,
             frames_dir=None, section_loader=None, cache_dir=None):
    """Refine gene/context fields with frozen geometry and the original 200-step endpoint loss."""
    cfg = config or EndpointFinetuningConfig()
    root, output = Path(manifest_dir), Path(output_dir)
    require_training_ready(root)
    cache_root = Path(cache_dir or output/'endpoint_cache')
    norm = Path(normalization_path or root/'normalization.npz')
    device = torch.device(cfg.device)
    if cfg.gpu_resident_cache and device.type != 'cuda':
        raise ValueError('CPU runs must explicitly disable gpu_resident_cache')
    payload = torch.load(fm_checkpoint, map_location='cpu', weights_only=False)
    if Path(payload['args']['uot_dir']).resolve() != root.resolve():
        raise ValueError('Endpoint fine-tuning must use the same prepared manifest as its parent FM checkpoint')
    parent_norm_hash = payload.get('normalization_sha256')
    if parent_norm_hash is None and payload.get('normalization_path'):
        parent_norm_hash = sha256(payload['normalization_path'])
    if parent_norm_hash is not None and parent_norm_hash != sha256(norm):
        raise ValueError('Endpoint fine-tuning normalization differs from parent FM')
    decoder_payload = torch.load(decoder_checkpoint, map_location='cpu', weights_only=False)
    store = endpoint_store
    table = store.table.copy()
    manifest = pd.read_csv(root/'fm_input_manifest.csv', dtype=str)
    required = {'pair_id', 'split', 'T1_h5ad', 'T2_h5ad', 'source_cache_file',
                'target_cache_file', 'T1_stage', 'T2_stage'}
    if not required <= set(table.columns) or not required <= set(manifest.columns):
        raise ValueError('Endpoint and FM tables lack required pair, state or stage columns')
    if (table[list(required)].isna().any().any() or manifest[list(required)].isna().any().any()
            or not set(table.split.astype(str)) <= {'train', 'val'} or table.pair_id.duplicated().any()):
        raise ValueError('Endpoint table must have unique nonmissing train/val pairs and exclude test')
    if not set(manifest.split.astype(str)) <= {'train', 'val'}:
        raise ValueError('FM manifest includes independent test data')
    if set(manifest.loc[manifest.split.eq('train'), 'pair_id']) & set(manifest.loc[manifest.split.eq('val'), 'pair_id']):
        raise ValueError('Endpoint train/val pair overlap')
    for split in ('train', 'val'):
        if set(table.loc[table.split.eq(split), 'pair_id']) != set(manifest.loc[manifest.split.eq(split), 'pair_id']):
            raise ValueError(f'Endpoint and FM parent-pair split mismatch: {split}')
    common = ['source_cache_file', 'target_cache_file', 'T1_stage', 'T2_stage']
    for row in table.itertuples():
        listed = manifest.loc[manifest.pair_id.eq(row.pair_id)]
        for name in common:
            if listed[name].astype(str).nunique() != 1 or str(getattr(row, name)) != str(listed[name].iloc[0]):
                raise ValueError(f'Endpoint and FM pair metadata differ: {row.pair_id}/{name}')
    genes = np.asarray(store.genes).astype(str)
    if genes.ndim != 1 or not len(genes) or len(set(genes)) != len(genes) or any(not g.strip() for g in genes):
        raise ValueError('Endpoint decoder gene panel must be unique nonempty names')
    if not np.array_equal(np.asarray(decoder_payload['genes']).astype(str), genes):
        raise ValueError('Endpoint expression genes differ from decoder output order')
    if any(np.asarray(v).shape != genes.shape or not np.isfinite(v).all() for v in [store.mean, store.std]) or (np.asarray(store.std) <= 0).any():
        raise ValueError('Endpoint expression statistics must be finite with positive std')
    if not np.array_equal(decoder_payload['mean'], store.mean) or not np.array_equal(decoder_payload['std'], store.std):
        raise ValueError('Endpoint expression statistics differ from decoder')
    if int(decoder_payload['n_genes']) != len(genes) or int(decoder_payload['input_dim']) != 512:
        raise ValueError('Endpoint decoder dimensions differ from the molecular state or gene panel')
    for argument, requested in [('stage_order', stage_order), ('stage_time_map', stage_time_map)]:
        if requested is not None and payload.get(argument) is not None and requested != payload[argument]:
            raise ValueError(f'Endpoint fine-tuning {argument} differs from parent FM')
    parent_args = payload['args']
    dataset_kwargs = dict(
        stage_order=stage_order if stage_order is not None else payload.get('stage_order'),
        stage_time_map=stage_time_map if stage_time_map is not None else payload.get('stage_time_map'),
        normalization_path=norm, frames_dir=frames_dir, section_loader=section_loader,
        spatial_coordinate_mode=parent_args.get('spatial_coordinate_mode', 'slice_center_rms'),
        source_context_mode=parent_args.get('source_context_mode', 'cluster'),
        knn_context_k=parent_args.get('knn_context_k', 32),
        stage_time_gamma=parent_args.get('stage_time_gamma', .6),
        time_fourier_bands=parent_args.get('time_fourier_bands', 4))
    datasets={split:CachedFlowDataset(root,[split],unit_levels=['cluster'] if split=='val' else None,**dataset_kwargs)
              for split in ('train','val') if manifest.split.eq(split).any()}
    if 'train' not in datasets or datasets['train'].num_units<cfg.calibration_units:
        raise ValueError('Insufficient train units for the explicitly configured calibration batch')
    train=datasets['train']
    def batch(ds,indices,rng):
        return ds.complete_unit_batch_device(indices,device,rng) if cfg.gpu_resident_cache else ds.complete_unit_batch(indices,rng)
    def features(row):
        t1,t2=train.stage_time_map[row.T1_stage],train.stage_time_map[row.T2_stage]
        return make_time_features(t1,t2,train.time_fourier_bands),t2-t1,train.stage_to_id[row.T1_stage],train.stage_to_id[row.T2_stage]
    with np.load(norm,allow_pickle=False) as normalized:
        qm,qs=normalized['q_mean'].astype(np.float32),normalized['q_std'].astype(np.float32)
    endpoint_identity = _endpoint_identity(store, table)
    identity = dict(endpoint_population=endpoint_identity,
        endpoint_table=table.to_json(orient='split', index=False),
        fm_sha256=sha256(fm_checkpoint), decoder_sha256=sha256(decoder_checkpoint),
        normalization_sha256=sha256(norm), stage_order=train.stage_values, stage_time_map=train.stage_time_map,
        input_identity=_input_identity(manifest, frames_dir, section_loader),
        manifest_sha256=sha256(root/'fm_input_manifest.csv'),
        validation_unit_ids=[] if 'val' not in datasets else datasets['val'].manifest.unit_id.astype(str).tolist(),
        validation_policy='original_nonwhole_cluster_level_monitor_v1',
        endpoint_contract='checksummed_200step_source_path_v1')
    signature = training_signature(dict(config=asdict(cfg), identity=identity))
    ensure_output_compatible(output, signature, cfg.resume)
    if cfg.resume and (output/'config.json').exists() and not (output/'resume_full.pt').exists() and any((output/name).exists() for name in ['history.csv', 'COMPLETE.json']):
        raise FileNotFoundError('Endpoint fine-tuning output has training history but no resume_full.pt checkpoint')
    seed_all(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    torch.set_float32_matmul_precision('highest')
    # Preserve constructor order/RNG consumption and the original train/eval modes.
    model = _flow_from_payload(payload, device=device).train()
    names = freeze_gene_only(model)
    params = [p for p in model.parameters() if p.requires_grad]
    frozen_hash = param_hash(model)
    frozen = _flow_from_payload(payload, device=device)
    decoder = _decoder_from_payload(decoder_payload, device=device)
    decoder_hash = param_hash(decoder)
    if cfg.gpu_resident_cache:
        shared = train.prepare_device_cache(device)
        if 'val' in datasets:
            datasets['val'].prepare_device_cache(device, shared_states=shared)
    qmean, qstd = torch.tensor(qm, device=device), torch.tensor(qs, device=device)
    output.mkdir(parents=True, exist_ok=True)
    (output/'checkpoints').mkdir(exist_ok=True)
    def cache(row):
        return cache_endpoint(row, cache_root, store, frozen, datasets[row.split], features, identity)
    loss_args = SimpleNamespace(**payload['args'])
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    enabled = LOSS_NAMES
    ratios = {name: getattr(cfg, name+'_gradient_ratio') for name in enabled}
    protocol = dict(config=asdict(cfg), signature=signature, resources=identity,
        trainable_names=names, frozen_parameter_sha256=frozen_hash, decoder_parameter_sha256=decoder_hash,
        endpoint_steps=200, enabled_losses=enabled, target_gradient_ratios=ratios,
        selection='fixed final endpoint fine-tuning epoch; val monitoring only', source_context='full-source spatial kNN',
        endpoint_input='source only; target expression and coordinates in training loss only')
    resume_path=output/'resume_full.pt';history=[];start_epoch=1
    lambdas={name:0. for name in LOSS_NAMES}
    if cfg.resume and resume_path.exists():
        saved=torch.load(resume_path,map_location='cpu',weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('Endpoint fine-tuning resume resources/configuration differ')
        _integer(saved['epoch'], 'Endpoint fine-tuning resume epoch', 1)
        if saved['epoch'] > cfg.epochs:
            raise ValueError('Endpoint fine-tuning resume epoch exceeds the configured final epoch')
        if saved['epoch'] == cfg.epochs and not (output/'checkpoints'/f'epoch_{cfg.epochs:04d}.pt').is_file():
            raise FileNotFoundError('Completed endpoint fine-tuning resume is missing its fixed final checkpoint')
        if set(saved['lambdas']) != set(LOSS_NAMES) or any(not math.isfinite(v) or v < 0 for v in saved['lambdas'].values()):
            raise ValueError('Endpoint fine-tuning resume calibration weights are invalid')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        if param_hash(model) != frozen_hash:
            raise ValueError('Endpoint fine-tuning resume changed frozen FM parameters')
        optimizer.load_state_dict(saved['optimizer_state_dict']);lambdas=saved['lambdas']
        history=saved['history'];start_epoch=saved['epoch']+1;restore_rng(saved['rng'])
    else:
        model.train()
        calibration=batch(train,np.arange(cfg.calibration_units),np.random.default_rng(42))
        base_loss,_=loss_values(model,calibration,device,loss_args)
        base_norm=gradient_norm(base_loss,params,retain=False)
        if not math.isfinite(base_norm) or base_norm <= 0:
            raise RuntimeError('Endpoint fine-tuning calibration requires a finite positive base gradient')
        del calibration,base_loss
        row=table.loc[table.split.eq('train')].iloc[0];cached=cache(row)
        model.eval()
        with torch.no_grad():
            ids=np.arange(min(32,len(np.load(cached/'logw.npy'))))
            recreated=gene_rollout(model,cached,ids,row,features=features).cpu().numpy()
            original=np.load(cached/'gene_endpoint.npy')[ids]
            np.testing.assert_allclose(recreated,original,rtol=2e-4,atol=2e-4)
            baseline_error=float(np.max(np.abs(recreated-original)))
        components=auxiliary(model,decoder,store,cached,row,qmean,qstd,np.random.default_rng(421),
                             cfg.aux_cells,enabled=enabled,features=features)
        norms={}
        for name in enabled:
            norms[name]=gradient_norm(components[name],params)
            if norms[name]<=0 or not math.isfinite(norms[name]):raise RuntimeError(f'Invalid {name} gradient')
            lambdas[name]=min(1000.,ratios[name]*base_norm/norms[name])
        del components
        write_json(output/'gradient_audit.json',dict(base_gradient_norm=base_norm,component_gradient_norms=norms,
            lambdas=lambdas,target_gradient_ratios=ratios,initial_gene_endpoint_max_error=baseline_error,
            calibration_split='train',auxiliary_every=cfg.aux_every,warmup_epochs=cfg.warmup_epochs))
    write_json(output/'config.json',protocol)
    table.to_csv(output/'pair_split_audit.csv',index=False)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch,cfg.epochs+1):
        for split,ds in datasets.items():
            training=split=='train';model.train(training)
            rng=np.random.default_rng(cfg.seed+epoch if training else cfg.seed+100)
            plan=rng.permutation(ds.num_units) if training else np.arange(ds.num_units)
            pair_rows=table.loc[table.split.eq(split)].reset_index(drop=True)
            pair_plan=rng.permutation(len(pair_rows));accum={};count=aux_count=0;started=time.monotonic()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            for batch_index,begin in enumerate(range(0,len(plan),cfg.batch_units)):
                model.train(training);optimizer.zero_grad(set_to_none=True)
                values_batch=batch(ds,plan[begin:begin+cfg.batch_units],rng)
                with torch.set_grad_enabled(training):
                    loss,metrics=loss_values(model,values_batch,device,loss_args)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite endpoint fine-tuning base loss; optimizer step was not applied')
                    if training:loss.backward()
                values=dict(fm_total=float(loss.detach()),fm_gene=float(metrics['gene_objective'].mean().detach()),
                    fm_gene_mean=float(metrics['gene_cluster_mean'].mean().detach()),
                    fm_spatial=float(metrics['spatial_objective'].mean().detach()),fm_growth=float(metrics['growth'].mean().detach()))
                values.update({f'expression_{name}':0. for name in LOSS_NAMES})
                values.update({f'weighted_{name}':0. for name in LOSS_NAMES})
                values.update(css_cosine_before=0.,css_cosine_after=0.,css_projection_fraction=0.,css_conflict=0.)
                del values_batch,loss,metrics
                if batch_index%cfg.aux_every==0:
                    row=pair_rows.iloc[pair_plan[aux_count%len(pair_rows)]];cached=cache(row)
                    aux_seed=cfg.seed*10_000_019+epoch*100_003+batch_index*101+(0 if training else 1)
                    with torch.set_grad_enabled(training):
                        components=auxiliary(model,decoder,store,cached,row,qmean,qstd,np.random.default_rng(aux_seed),
                                             cfg.aux_cells,enabled=enabled,gradients=training,features=features)
                        warmup=min(1.,epoch/max(cfg.warmup_epochs,1))
                        if training:
                            extra,diagnostics=expression_backward(components,enabled,params,lambdas,warmup,cfg.gradient_combine)
                            values.update(diagnostics)
                        for name in enabled:
                            values['expression_'+name]=float(components[name].detach())
                            values['weighted_'+name]=lambdas[name]*warmup*float(components[name].detach())
                        del components
                    aux_count+=1
                values['total']=values['fm_total']+sum(values['weighted_'+name] for name in LOSS_NAMES)
                if not all(math.isfinite(v) for v in values.values()):raise RuntimeError(f'Nonfinite endpoint fine-tuning losses: {values}')
                if training:
                    torch.nn.utils.clip_grad_norm_(params,cfg.grad_clip,error_if_nonfinite=True);optimizer.step()
                count+=1
                for key,value in values.items():accum[key]=accum.get(key,0.)+value
                if batch_index%20==0:print(f'ENDPOINT_FINETUNING_STEP epoch={epoch} split={split} step={batch_index} total={values["total"]}',flush=True)
            if device.type=='cuda':torch.cuda.synchronize(device)
            record=dict(epoch=epoch,split=split,seconds=time.monotonic()-started,steps=count,auxiliary_steps=aux_count,
                        max_memory_gb=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.,
                        **{k:v/count for k,v in accum.items()})
            for key in [*('expression_'+n for n in LOSS_NAMES),'css_cosine_before','css_cosine_after','css_projection_fraction','css_conflict']:
                record[key]=accum[key]/max(aux_count,1)
            history.append(record);print('ENDPOINT_FINETUNING_EPOCH',json.dumps(record),flush=True)
        if param_hash(model)!=frozen_hash:raise RuntimeError('Frozen FM parameters changed during endpoint fine-tuning')
        if any(p.grad is not None for p in decoder.parameters()):raise RuntimeError('Frozen decoder received parameter gradients')
        if epoch%cfg.checkpoint_every==0 or epoch==cfg.epochs:
            result=dict(payload,model_state_dict=model.state_dict(),epoch=epoch,baseline_epoch=payload['epoch'],
                endpoint_finetuning_config=asdict(cfg),fm_parent_checkpoint=str(fm_checkpoint),decoder_checkpoint=str(decoder_checkpoint),
                normalization_path=str(norm),endpoint_finetuning_epoch=epoch,endpoint_finetuning_fixed_epoch_selection=True,
                training_rollout_parent='frozen FM spatial/growth path; differentiable 200-step gene rollout',
                deployment_rollout='full-state and gene-state endpoint fine-tuning inference; deployment policy is explicit',training_stage='endpoint_finetuning')
            atomic_checkpoint(output/'checkpoints'/f'epoch_{epoch:04d}.pt',result)
            atomic_checkpoint(resume_path,dict(epoch=epoch,signature=signature,model_state_dict=model.state_dict(),
                optimizer_state_dict=optimizer.state_dict(),history=history,lambdas=lambdas,rng=rng_state()))
        pd.DataFrame(history).to_csv(output/'history.csv',index=False)
    if param_hash(decoder)!=decoder_hash:raise RuntimeError('Frozen decoder parameters changed')
    completion=dict(epochs=cfg.epochs,signature=signature,frozen_parameters_unchanged=True,decoder_unchanged=True,
                    fixed_epoch_selection=True,last_checkpoint=str(output/'checkpoints'/f'epoch_{cfg.epochs:04d}.pt'))
    write_json(output/'COMPLETE.json',completion)
    return completion
