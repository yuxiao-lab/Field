"""Complete-unit FM training, with one canonical objective and shared stages."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from field.models import SharedStageFlowModel
from field.common.io import sha256
from .dataset import CachedFlowDataset, require_training_ready
from .fm_math import run_split, state_dict_sha256
from .checkpoints import atomic_checkpoint, write_json, seed_all, rng_state, restore_rng, training_signature, ensure_output_compatible


@dataclass(frozen=True)
class FMTrainingConfig:
    epochs: int = 50
    initialization: str = 'scratch'
    batch_size: int = 16
    hidden_dim: int = 512
    depth: int = 3
    flow_time_dim: int = 64
    stage_emb_dim: int = 16
    dropout: float = .5
    separate_growth_trunk: bool = True
    growth_hidden_dims: tuple = (128,64)
    growth_dropout: float = 0.
    cluster_context_dim: int = 128
    cluster_context_hidden_dim: int = 256
    cluster_context_dropout: float = .2
    source_context_mode: str = 'cluster'
    knn_context_k: int = 32
    spatial_gene_dim: int = 64
    spatial_hidden_dims: tuple = (256,128)
    spatial_dropout: float = .2
    spatial_coordinate_mode: str = 'slice_center_rms'
    spatial_loss: str = 'velocity_mse'
    gene_loss: str = 'displacement_mse'
    smooth_l1_beta: float = .5
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    lambda_spatial: float = 1.
    lambda_gene: float = 1.
    lambda_gene_cluster_mean: float = 1.
    lambda_growth: float = .25
    lambda_cluster_center: float = 0.
    lambda_cluster_cov: float = 0.
    grad_clip: float = 1.
    early_stop_patience: int = 4
    early_stop_min_epochs: int = 5
    early_stop_min_delta: float = .2
    disable_early_stopping: bool = True
    gene_checkpoint_min_delta: float = 0.
    validation_unit_level: str = 'cluster'
    seed: int = 42
    device: str = 'cuda'
    amp_dtype: str = 'bfloat16'
    gpu_resident_cache: bool = True
    checkpoint_every: int = 50
    stage_time_gamma: float = .6
    time_fourier_bands: int = 4
    resume: bool = True

    def __post_init__(self):
        """Reject invalid training settings before allocating models or changing outputs."""
        for name in ('epochs', 'batch_size', 'hidden_dim', 'depth', 'flow_time_dim',
                     'stage_emb_dim', 'cluster_context_hidden_dim', 'knn_context_k',
                     'spatial_gene_dim', 'early_stop_patience', 'early_stop_min_epochs'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('cluster_context_dim', 'time_fourier_bands', 'checkpoint_every', 'seed'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if self.seed > np.iinfo(np.uint32).max or self.knn_context_k < 2:
            raise ValueError('seed must fit uint32 and knn_context_k must be at least 2')
        for name in ('growth_hidden_dims', 'spatial_hidden_dims'):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or not values
                    or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1 for v in values)):
                raise ValueError(f'{name} must contain positive integer widths')
        for name in ('separate_growth_trunk', 'disable_early_stopping', 'gpu_resident_cache', 'resume'):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f'{name} must be boolean')
        for name in ('learning_rate', 'smooth_l1_beta', 'stage_time_gamma'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('weight_decay', 'lambda_spatial', 'lambda_gene', 'lambda_gene_cluster_mean',
                     'lambda_growth', 'lambda_cluster_center', 'lambda_cluster_cov', 'grad_clip',
                     'early_stop_min_delta', 'gene_checkpoint_min_delta'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('dropout', 'growth_dropout', 'cluster_context_dropout', 'spatial_dropout'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f'{name} must lie in [0, 1)')
        if self.initialization not in ('scratch', 'mouse_pretrained'):
            raise ValueError('initialization must be scratch or mouse_pretrained')
        if self.source_context_mode != 'cluster':
            raise ValueError('Current workflow requires source-only kNN context')
        if self.spatial_coordinate_mode not in ('slice_center_rms', 'global_zscore'):
            raise ValueError('Unknown spatial_coordinate_mode')
        if self.spatial_loss not in ('velocity_mse', 'displacement_smooth_l1') or self.gene_loss not in ('velocity_mse', 'displacement_mse'):
            raise ValueError('Unknown spatial_loss or gene_loss')
        if self.amp_dtype not in ('none', 'float16', 'bfloat16'):
            raise ValueError('amp_dtype must be none, float16 or bfloat16')
        if not isinstance(self.validation_unit_level, str) or not self.validation_unit_level.strip():
            raise ValueError('validation_unit_level must be a nonempty string')


def _input_identity(frame, frames_dir, section_loader=None):
    """Bind actual transport, section and frame contents used by a training view."""
    files = set()
    caches = sorted(set(frame.source_cache_file.astype(str)) | set(frame.target_cache_file.astype(str)))
    for value in frame.pair_file.astype(str):
        path = Path(value).resolve(strict=True)
        files.add(path)
        if path.with_suffix('.json').is_file():
            files.add(path.with_suffix('.json'))
    for value in caches:
        path = Path(value).resolve(strict=True)
        files.add(path)
        if path.with_suffix('.metadata.json').is_file():
            files.add(path.with_suffix('.metadata.json'))
        if frames_dir is not None:
            files.add((Path(frames_dir)/(Path(value).stem+'.json')).resolve(strict=True))
    identity = {'files': {str(path): sha256(path) for path in sorted(files)}}
    if section_loader is not None:
        loaded = {}
        for path in caches:
            arrays = section_loader(path, ['spatial', 'embedding'])
            digest = hashlib.sha256()
            for name in ('spatial', 'embedding'):
                values = np.ascontiguousarray(arrays[name])
                if values.dtype.hasobject:
                    raise ValueError('Section loader must return numeric arrays')
                digest.update(json.dumps([name, str(values.dtype), list(values.shape)]).encode())
                digest.update(values.tobytes())
            loaded[path] = digest.hexdigest()
        identity['loaded_section_arrays'] = loaded
    return identity


def initialize_flow(model_config, cfg, pretrained_checkpoint=None):
    """Preserve original shared-growth/context-control initialization order."""
    if cfg.separate_growth_trunk:
        reference = SharedStageFlowModel(**{**model_config,'separate_growth_trunk':False})
        after_shared = torch.random.get_rng_state()
        model = SharedStageFlowModel(**model_config)
        state = model.state_dict()
        for name,value in reference.state_dict().items():
            if not name.startswith('growth_') and name in state and state[name].shape == value.shape:
                state[name].copy_(value)
        model.load_state_dict(state)
        torch.random.set_rng_state(after_shared)
    else:
        model = SharedStageFlowModel(**model_config)
    before_reference = torch.random.get_rng_state()
    torch.manual_seed(cfg.seed + 49_000_003)
    reference = SharedStageFlowModel(**{**model_config,'cluster_context_dim':0})
    state = model.state_dict()
    for name,value in reference.state_dict().items():
        if name in state and state[name].shape == value.shape:
            state[name].copy_(value)
    model.load_state_dict(state)
    torch.random.set_rng_state(before_reference)
    if cfg.initialization == 'scratch':
        if pretrained_checkpoint is not None:
            raise ValueError('Scratch FM must not load a pretrained checkpoint')
    elif cfg.initialization == 'mouse_pretrained':
        if pretrained_checkpoint is None:
            raise ValueError('Pretrained FM requires an explicit checkpoint')
        payload = torch.load(pretrained_checkpoint,map_location='cpu',weights_only=False)
        weights = payload['model_state_dict']
        stage_keys = {'stage_embedding.weight','gene_stage_embedding.weight'}
        missing,unexpected = model.load_state_dict({k:v for k,v in weights.items() if k not in stage_keys},strict=False)
        if set(missing) != stage_keys or unexpected:
            raise ValueError(f'FM transfer shape/key mismatch: {missing}, {unexpected}')
        with torch.no_grad():
            center = weights['stage_embedding.weight'].mean(0,keepdim=True)
            model.stage_embedding.weight.copy_(center + .01 * torch.randn_like(model.stage_embedding.weight))
    else:
        raise ValueError('initialization must be scratch or mouse_pretrained')
    model.requires_grad_(True)
    if model.gene_stage_embedding is not model.stage_embedding:
        raise ValueError('The three fields must share the stage embedding')
    return model


def train_fm(manifest_dir, output_dir, config=None, *, stage_order=None,
             stage_time_map=None, normalization_path=None, frames_dir=None,
             section_loader=None, pretrained_checkpoint=None):
    """Train complete transport units with fixed inputs and resumable epoch-boundary state."""
    cfg = config or FMTrainingConfig()
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError('epochs/batch_size must be positive')
    if cfg.source_context_mode != 'cluster':
        raise ValueError('Current workflow requires source-only kNN context')
    root, output = Path(manifest_dir), Path(output_dir)
    require_training_ready(root)
    norm = Path(normalization_path or root/'normalization.npz')
    frame = pd.read_csv(root/'fm_input_manifest.csv', dtype=str)
    if not set(frame.split.astype(str)) <= {'train','val'}:
        raise ValueError('FM training manifest must exclude independent test pairs')
    if set(frame.loc[frame.split.eq('train'),'pair_id']) & set(frame.loc[frame.split.eq('val'),'pair_id']):
        raise ValueError('The same parent pair appears in train and val')
    kwargs = dict(stage_order=stage_order,stage_time_map=stage_time_map,normalization_path=norm,
                  frames_dir=frames_dir,section_loader=section_loader,knn_context_k=cfg.knn_context_k,
                  stage_time_gamma=cfg.stage_time_gamma,time_fourier_bands=cfg.time_fourier_bands,
                  spatial_coordinate_mode=cfg.spatial_coordinate_mode,source_context_mode=cfg.source_context_mode)
    train = CachedFlowDataset(root,['train'],**kwargs)
    val = (CachedFlowDataset(root,['val'],unit_levels=None if cfg.validation_unit_level=='all' else [cfg.validation_unit_level],**kwargs)
           if frame.split.eq('val').any() else None)
    if cfg.initialization == 'scratch' and pretrained_checkpoint is not None:
        raise ValueError('Scratch FM must not load a pretrained checkpoint')
    if cfg.initialization == 'mouse_pretrained' and pretrained_checkpoint is None:
        raise ValueError('Pretrained FM requires an explicit checkpoint')
    signature_config = dict(config=asdict(cfg),stage_order=train.stage_values,stage_time_map=train.stage_time_map,
                            frames_dir=str(frames_dir) if frames_dir else None,
                            input_identity=_input_identity(frame, frames_dir, section_loader),
                            validation_unit_ids=[] if val is None else val.manifest.unit_id.astype(str).tolist(),
                            validation_summary_policy='original_nonwhole_cluster_level_v1')
    signature = training_signature(signature_config, root/'fm_input_manifest.csv', norm,
                                   *([pretrained_checkpoint] if pretrained_checkpoint else []))
    ensure_output_compatible(output,signature,cfg.resume)
    device = torch.device(cfg.device)
    if cfg.gpu_resident_cache and device.type != 'cuda':
        raise ValueError('CPU runs must explicitly disable gpu_resident_cache')
    seed_all(cfg.seed)
    model_config = dict(spatial_dim=2,gene_latent_dim=512,time_feature_dim=train.time_feature_dim,
        hidden_dim=cfg.hidden_dim,depth=cfg.depth,time_dim=cfg.flow_time_dim,dropout=cfg.dropout,
        num_stages=len(train.stage_values),stage_emb_dim=cfg.stage_emb_dim,output_init_scale=1e-2,
        spatial_gene_dim=cfg.spatial_gene_dim,spatial_hidden_dims=cfg.spatial_hidden_dims,
        spatial_dropout=cfg.spatial_dropout,separate_growth_trunk=cfg.separate_growth_trunk,
        growth_hidden_dims=cfg.growth_hidden_dims,growth_dropout=cfg.growth_dropout,
        cluster_context_dim=cfg.cluster_context_dim,cluster_context_hidden_dim=cfg.cluster_context_hidden_dim,
        cluster_context_dropout=cfg.cluster_context_dropout)
    model = initialize_flow(model_config,cfg,pretrained_checkpoint)
    initial_hash = state_dict_sha256(model)
    model = model.to(device)
    if cfg.gpu_resident_cache:
        shared = train.prepare_device_cache(device)
        if val is not None:
            val.prepare_device_cache(device,shared_states=shared)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and cfg.amp_dtype=='float16')
    checkpoints = output/'checkpoints';checkpoints.mkdir(parents=True,exist_ok=True)
    output_args = dict(asdict(cfg),uot_dir=str(root),out_dir=str(output))
    protocol = dict(**signature_config,signature=signature,model_config=model_config,
                    initial_model_state_sha256=initial_hash,normalization_path=str(norm),
                    source_context='full-source normalized-embedding spatial kNN mean',
                    validation_selection='pair-balanced gene objective' if val is not None else 'prespecified epoch')
    history, start, bad_epochs = [],1,0
    best_score=best_gene=float('inf'); best_delta=float('-inf')
    best_epoch=best_gene_epoch=best_delta_epoch=None
    last = checkpoints/'last.pt'
    if cfg.resume and last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('FM resume config, manifest or normalization changed')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scaler.load_state_dict(saved['scaler_state_dict'])
        history=saved['logs'];start=saved['epoch']+1
        best_score,best_gene,best_delta=saved['best_score'],saved['best_gene_score'],saved['best_delta_r2']
        best_epoch,best_gene_epoch,best_delta_epoch=saved['best_epoch'],saved['best_gene_epoch'],saved['best_delta_epoch']
        bad_epochs=saved['bad_epochs'];restore_rng(saved['rng'])
    write_json(output/'config.json',protocol)
    frame.to_csv(output/'fm_input_manifest_snapshot.csv',index=False)
    stop_reason='maximum_epochs';started=time.perf_counter()
    already_stopped = (val is not None and not cfg.disable_early_stopping
        and start > cfg.early_stop_min_epochs and bad_epochs >= cfg.early_stop_patience)
    if already_stopped:
        stop_reason='pair-balanced internal-validation patience'
    for epoch in range(start, start if already_stopped else cfg.epochs+1):
        plan=np.random.default_rng(cfg.seed+epoch).permutation(train.num_units)
        tr=run_split(model,train,plan,cfg.batch_size,device,cfg,cfg.seed+epoch*100_000,optimizer,scaler)
        va=run_split(model,val,np.arange(val.num_units),cfg.batch_size,device,cfg,cfg.seed+9_000_000) if val is not None else None
        improved=improved_gene=improved_delta=False
        if va is not None:
            improved=va['pair_score'] < best_score-cfg.early_stop_min_delta
            improved_gene=va['pair_gene_objective'] < best_gene-cfg.gene_checkpoint_min_delta
            improved_delta=va['pair_gene_delta_r2'] > best_delta
            if improved: best_score,best_epoch,bad_epochs=va['pair_score'],epoch,0
            else: bad_epochs+=1
            if improved_gene: best_gene,best_gene_epoch=va['pair_gene_objective'],epoch
            if improved_delta: best_delta,best_delta_epoch=va['pair_gene_delta_r2'],epoch
        row=dict(epoch=epoch,**{'train_'+k:v for k,v in tr.items()})
        if va is not None:row.update({'val_'+k:v for k,v in va.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(output/'metrics.csv',index=False)
        payload=dict(epoch=epoch,model_type='SharedStageFlowModel',model_config=model_config,
            model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scaler_state_dict=scaler.state_dict(),
            args=output_args,signature=signature,logs=history,best_score=best_score,best_epoch=best_epoch,
            best_gene_score=best_gene,best_gene_epoch=best_gene_epoch,best_delta_r2=best_delta,best_delta_epoch=best_delta_epoch,
            bad_epochs=bad_epochs,rng=rng_state(),initial_model_state_sha256=initial_hash,
            stage_order=train.stage_values,stage_time_map=train.stage_time_map,normalization_path=str(norm),
            normalization_sha256=sha256(norm))
        atomic_checkpoint(last,payload)
        for condition,name in ((improved,'best.pt'),(improved_gene,'best_gene.pt'),(improved_delta,'best_delta_r2.pt')):
            if condition:atomic_checkpoint(checkpoints/name,payload)
        if epoch in (49,50) or epoch==cfg.epochs or (cfg.checkpoint_every>0 and epoch%cfg.checkpoint_every==0):
            atomic_checkpoint(checkpoints/f'epoch_{epoch:04d}.pt',payload)
        print('FM_EPOCH',json.dumps(row),flush=True)
        if val is not None and not cfg.disable_early_stopping and epoch>=cfg.early_stop_min_epochs and bad_epochs>=cfg.early_stop_patience:
            stop_reason='pair-balanced internal-validation patience';break
    summary=dict(status='completed',epochs_completed=len(history),best_epoch=best_epoch,best_gene_epoch=best_gene_epoch,
                 best_delta_epoch=best_delta_epoch,last_checkpoint=str(last),signature=signature,stop_reason=stop_reason,
                 total_seconds=time.perf_counter()-started,validation_used=val is not None)
    write_json(output/'COMPLETE.json',summary)
    return summary
