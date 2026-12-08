"""Decoder training with exact sparse I/O, canonical losses and resumable epochs."""
from dataclasses import asdict, dataclass
from pathlib import Path
from numbers import Integral, Real
import hashlib
import json
import resource
import numpy as np
import pandas as pd
import torch
from field.models import ResidualWideDecoder
from . import decoder_math as core
from .reader import SectionReader, load_split
from .batching import (SparseBatchPreparer as FastBatchPreparer,
                       SparsePreloadedSectionReader as PreloadedSectionReader)
from .checkpoints import atomic_checkpoint, write_json, seed_all, rng_state, restore_rng, training_signature, ensure_output_compatible


@dataclass(frozen=True)
class DecoderTrainingConfig:
    epochs: int = 100
    initialization: str = 'scratch'
    device: str = 'cuda'
    amp_dtype: str = 'bfloat16'
    input_dim: int = 512
    width: int = 4608
    expansion: int = 9216
    n_blocks: int = 4
    cells_per_slice: int = 2048
    slices_per_batch: int = 8
    loss_weights: tuple = (1., .1, .1, .05)
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42
    workers: int = 8
    subchunk_rows: int = 2048
    torch_threads: int = 4
    checkpoint_every: int = 10
    resume: bool = True

    def __post_init__(self):
        """Reject invalid runtime settings without changing the scientific defaults."""
        for name in ('epochs', 'input_dim', 'width', 'expansion', 'cells_per_slice',
                     'slices_per_batch', 'workers', 'torch_threads', 'checkpoint_every'):
            _integer(getattr(self, name), name, minimum=1)
        _integer(self.n_blocks, 'n_blocks')
        _integer(self.seed, 'seed')
        if self.seed > np.iinfo(np.uint32).max:
            raise ValueError('seed must fit uint32')
        if self.subchunk_rows is not None:
            _integer(self.subchunk_rows, 'subchunk_rows', minimum=1)
        for name in ('learning_rate', 'weight_decay'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0
                    or (name == 'learning_rate' and value == 0)):
                raise ValueError(f'Invalid {name}')
        if (not isinstance(self.loss_weights, (tuple, list)) or len(self.loss_weights) != 4
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                       or not np.isfinite(v) or v < 0 for v in self.loss_weights)
                or not any(self.loss_weights)):
            raise ValueError('loss_weights must contain four finite nonnegative values with a positive weight')
        if not isinstance(self.resume, (bool, np.bool_)):
            raise ValueError('resume must be boolean')
        if self.initialization not in ('scratch', 'mouse_pretrained'):
            raise ValueError('initialization must be scratch or mouse_pretrained')
        if self.amp_dtype not in ('none', 'float16', 'bfloat16'):
            raise ValueError('amp_dtype must be none, float16 or bfloat16')
        try:
            device = torch.device(self.device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError('Invalid decoder device') from exc
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Decoder device must be cpu or cuda')


def _integer(value, name, minimum=0):
    """Require an exact integer instead of silently truncating a runtime setting."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _normalization(panel, statistics):
    """Validate gene order and the float16 statistics used by the frozen objective."""
    raw_genes = np.load(panel, allow_pickle=False)
    if raw_genes.ndim != 1 or not len(raw_genes) or raw_genes.dtype.kind not in 'US':
        raise ValueError('Decoder gene panel must be a nonempty string vector')
    genes = raw_genes.astype(str)
    if len(set(genes)) != len(genes) or any(not g.strip() for g in genes):
        raise ValueError('Decoder gene panel must contain unique nonempty genes')
    with np.load(statistics, allow_pickle=False) as stats:
        if not {'genes', 'mean', 'std'} <= set(stats.files):
            raise ValueError('Decoder statistics require genes, mean and std')
        if not np.array_equal(genes, stats['genes'].astype(str)):
            raise ValueError('Statistics gene order differs from decoder panel')
        arrays = [stats[name] for name in ('mean', 'std')]
    if any(a.shape != genes.shape or a.dtype.kind not in 'fiu' for a in arrays):
        raise ValueError('Decoder statistics must be numeric vectors matching the gene panel')
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        mean, std = (a.astype(np.float32) for a in arrays)
        half_mean, half_std = mean.astype(np.float16), std.astype(np.float16)
    if (not all(np.isfinite(a).all() for a in (mean, std, half_mean, half_std))
            or (std <= 0).any() or (half_std <= 0).any()):
        raise ValueError('Decoder normalization statistics must remain finite with positive std in float16')
    return genes, mean, std


def _validate_split(split, name, input_dim, n_genes):
    """Check complete cell coverage, masks and source identities before model allocation."""
    if split is None:
        if name == 'train':
            raise ValueError('No training cells')
        return set()
    embedding, expression = split.embedding, split.expression
    if (len(getattr(embedding, 'shape', ())) != 2 or len(getattr(expression, 'shape', ())) != 2
            or embedding.shape != (expression.shape[0], input_dim)
            or expression.shape[1] != n_genes or expression.shape[0] < 1
            or np.dtype(embedding.dtype) != np.float16 or np.dtype(expression.dtype) != np.float16):
        raise ValueError(f'{name}: decoder inputs must be nonempty float16 matrices with matching cell and feature dimensions')
    if not split.ranges or len(split.ranges) != len(split.measured_masks):
        raise ValueError(f'{name}: ranges and measured masks must correspond')
    offset, sections = 0, set()
    for row, mask in zip(split.ranges, split.measured_masks):
        if not isinstance(row, dict) or not {'start', 'stop'} <= row.keys():
            raise ValueError(f'{name}: each range requires start and stop')
        _integer(row['start'], 'range start')
        _integer(row['stop'], 'range stop', minimum=1)
        if row['start'] != offset or not offset < row['stop'] <= len(expression):
            raise ValueError(f'{name}: ranges must cover each cell exactly once in order')
        if 'n_cells' in row:
            _integer(row['n_cells'], 'n_cells', minimum=1)
            if row['n_cells'] != row['stop'] - offset:
                raise ValueError(f'{name}: n_cells differs from its range')
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or tuple(mask.shape) != (n_genes,) or not mask.any().item()):
            raise ValueError(f'{name}: each section needs a nonempty boolean gene mask')
        if 'sample_id' in row:
            section = row['sample_id']
            if not isinstance(section, str) or not section.strip() or section in sections:
                raise ValueError(f'{name}: sample_id must be nonempty and unique')
            sections.add(section)
        offset = row['stop']
    if offset != len(expression):
        raise ValueError(f'{name}: ranges must cover each cell exactly once in order')
    lazy = [hasattr(array, 'rows') and hasattr(array, 'reader') for array in (embedding, expression)]
    if any(lazy):
        if not all(lazy) or len(embedding.rows) != len(split.ranges) or len(expression.rows) != len(split.ranges):
            raise ValueError(f'{name}: lazy embedding and expression rows must correspond to ranges')
        seen = set()
        for qrow, xrow, row, mask in zip(embedding.rows, expression.rows, split.ranges, split.measured_masks):
            if any(not isinstance(r, dict) or not {'section', 'start', 'stop', 'indices'} <= r.keys()
                   for r in (qrow, xrow)):
                raise ValueError(f'{name}: invalid lazy row metadata')
            section, ids = xrow['section'], np.asarray(xrow['indices'])
            if (not isinstance(section, str) or not section.strip() or section in seen
                    or qrow['section'] != section or not np.array_equal(qrow['indices'], ids)
                    or any(r['start'] != row['start'] or r['stop'] != row['stop'] for r in (qrow, xrow))
                    or ('sample_id' in row and row['sample_id'] != section)
                    or ids.ndim != 1 or ids.dtype.kind not in 'iu'
                    or len(ids) != row['stop'] - row['start'] or (ids < 0).any()
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f'{name}: lazy cell indices and section ranges disagree or repeat')
            seen.add(section)
            for array in (embedding, expression):
                if not hasattr(array.reader, 'paths'):
                    raise ValueError('Custom lazy readers must expose immutable cache identities')
            data = expression.reader.get(section)
            qdata = embedding.reader.get(section)
            columns = np.asarray(data['columns'])
            if (getattr(data['counts'], 'format', None) != 'csr'
                    or np.asarray(data['library_size']).ndim != 1
                    or np.asarray(qdata['embedding']).ndim != 2):
                raise ValueError(f'{name}: lazy inputs require CSR counts, a library vector and embedding matrix')
            if (columns.shape != (n_genes,) or columns.dtype.kind not in 'iu'
                    or (columns < -1).any() or (columns >= data['counts'].shape[1]).any()
                    or not np.array_equal(columns >= 0, mask.detach().cpu().numpy())
                    or len(np.unique(columns[columns >= 0])) != (columns >= 0).sum()
                    or data['counts'].shape[0] != len(data['library_size'])
                    or qdata['embedding'].shape != (data['counts'].shape[0], input_dim)
                    or ids.max() >= data['counts'].shape[0]):
                raise ValueError(f'{name}: invalid lazy source dimensions, indices or measured columns')
            for start in range(0, len(ids), 512):
                selected = ids[start:start+512]
                q = np.asarray(qdata['embedding'][selected])
                libraries = np.asarray(data['library_size'][selected])
                counts = data['counts'][selected]
                if q.dtype.kind not in 'fiu' or libraries.dtype.kind not in 'fiu' or counts.dtype.kind not in 'fiu':
                    raise ValueError(f'{name}: lazy inputs must be real numeric arrays')
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    scales = 10000 / libraries
                    half_q = q.astype(np.float16)
                    float_counts = counts.data.astype(np.float32)
                    float_counts *= np.repeat(scales, np.diff(counts.indptr))
                if (libraries.shape != (len(selected),)
                        or not np.isfinite(half_q).all() or not np.isfinite(libraries).all()
                        or (libraries <= 0).any() or not np.isfinite(scales).all()
                        or not np.isfinite(counts.data).all() or (counts.data < 0).any()
                        or not np.isfinite(float_counts).all()):
                    raise ValueError(f'{name}: invalid lazy embedding, library size or counts')
        sections.update(seen)
    else:
        for array in (embedding, expression):
            for start in range(0, len(array), 512):
                block = np.asarray(array[start:start+512])
                if not np.isfinite(block).all():
                    raise ValueError(f'{name}: decoder inputs must be finite')
    return sections


def _resume_payload(output, signature, cfg, validation):
    """Validate checkpoint metadata before seeding or modifying an existing run."""
    path = output/'resume_full_model_optimizer.pt'
    has_artifacts = (any(output.glob('decoder_epoch_*.pt'))
                     or (output/'best_decoder_checkpoint.pt').exists()
                     or (output/'COMPLETE.json').exists() or (output/'decoder_train_log.csv').exists())
    if not cfg.resume and has_artifacts:
        raise FileExistsError('Output already contains decoder results')
    if not cfg.resume or not path.exists():
        if cfg.resume and has_artifacts:
            raise ValueError('Existing decoder results require a full resume checkpoint')
        return None
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = {'signature', 'initial_body_sha256', 'model_state_dict', 'optimizer',
                'scheduler', 'history', 'best', 'best_epoch', 'epoch', 'rng'}
    if not isinstance(saved, dict) or not required <= saved.keys() or saved['signature'] != signature:
        raise ValueError('Decoder resume configuration/resources or checkpoint fields differ')
    _integer(saved['epoch'], 'resume epoch', minimum=1)
    if saved['epoch'] > cfg.epochs:
        raise ValueError('Decoder resume epoch exceeds configured epochs')
    history = saved['history']
    if (not isinstance(history, list) or len(history) != saved['epoch']
            or any(not isinstance(row, dict) or row.get('epoch') != i for i, row in enumerate(history, 1))
            or (validation and not isinstance(saved['scheduler'], dict))
            or (not validation and saved['scheduler'] is not None)
            or not isinstance(saved['rng'], dict) or not {'python', 'numpy', 'torch'} <= saved['rng'].keys()
            or not isinstance(saved['optimizer'], dict) or not {'state', 'param_groups'} <= saved['optimizer'].keys()
            or not isinstance(saved['model_state_dict'], dict)):
        raise ValueError('Decoder resume checkpoint has inconsistent training state')
    if any(not isinstance(value, torch.Tensor) or not value.is_floating_point()
           or not torch.isfinite(value.float()).all().item() for value in saved['model_state_dict'].values()):
        raise ValueError('Decoder resume contains invalid model weights')
    if validation:
        _integer(saved['best_epoch'], 'best_epoch', minimum=1)
        if (saved['best_epoch'] > saved['epoch'] or not isinstance(saved['best'], Real)
                or not np.isfinite(saved['best'])):
            raise ValueError('Decoder resume checkpoint has invalid validation selection')
    elif saved['best_epoch'] is not None or saved['best'] != float('inf'):
        raise ValueError('Fixed-schedule decoder checkpoint must not contain validation selection')
    return saved


def initialize_decoder(model, initialization='scratch', checkpoint=None):
    """Initialize scratch weights or train only new expression heads on a frozen body."""
    if initialization == 'scratch':
        if checkpoint is not None:
            raise ValueError('Scratch initialization cannot use a pretrained checkpoint')
        model.requires_grad_(True)
        return
    if initialization != 'mouse_pretrained' or checkpoint is None:
        raise ValueError('mouse_pretrained initialization requires an explicit checkpoint')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (not isinstance(ck, dict) or not isinstance(ck.get('model_state_dict'), dict)
            or any(not isinstance(key, str) for key in ck['model_state_dict'])):
        raise ValueError('Decoder checkpoint requires model_state_dict')
    heads = ('nonlinear_head.', 'linear_skip.')
    state = {k: v for k, v in ck['model_state_dict'].items() if not k.startswith(heads)}
    expected_state = {k: v for k, v in model.state_dict().items() if not k.startswith(heads)}
    if (state.keys() != expected_state.keys()
            or any(not isinstance(v, torch.Tensor) or v.shape != expected_state[k].shape
                   or not v.is_floating_point() or not torch.isfinite(v.to(expected_state[k].dtype)).all().item()
                   for k, v in state.items())):
        raise ValueError('Decoder transfer architecture or weights mismatch')
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected = {'nonlinear_head.weight','nonlinear_head.bias','linear_skip.weight','linear_skip.bias'}
    if set(missing) != expected or unexpected:
        raise ValueError(f'Decoder transfer architecture mismatch: {missing}, {unexpected}')
    with torch.no_grad():
        model.nonlinear_head.weight.normal_(std=1e-4)
        model.linear_skip.weight.normal_(std=1e-4)
        model.nonlinear_head.bias.zero_()
        model.linear_skip.bias.zero_()
    model.requires_grad_(False)
    model.nonlinear_head.requires_grad_(True)
    model.linear_skip.requires_grad_(True)


def decoder_body_hash(model):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not name.startswith(('nonlinear_head.', 'linear_skip.')):
            h.update(name.encode())
            h.update(parameter.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def split_identity(split):
    """Hash actual selected cell order/masks and immutable cache identities."""
    if split is None:
        return None
    h = hashlib.sha256(json.dumps(split.ranges, sort_keys=True, default=str).encode())
    for mask in split.measured_masks:
        h.update(mask.detach().cpu().numpy().tobytes())
    for kind in ('embedding', 'expression'):
        array = getattr(split, kind)
        h.update(kind.encode())
        h.update(str(array.shape).encode())
        h.update(str(array.dtype).encode())
        if hasattr(array, 'rows') and hasattr(array, 'reader'):
            for row in array.rows:
                h.update(str(row['section']).encode())
                h.update(np.asarray(row['indices'], np.int64).tobytes())
                if hasattr(array.reader, 'paths'):
                    for directory in array.reader.paths(row['section']):
                        h.update((Path(directory)/'COMPLETE.json').read_bytes())
                else:
                    raise ValueError('Custom lazy readers must expose immutable cache identities')
        else:
            for start in range(0, len(array), 512):
                h.update(np.ascontiguousarray(array[start:start+512]).tobytes())
    return h.hexdigest()


def train_decoder(prepared_root, output_dir, config=None, *, gene_panel=None,
                  statistics_path=None, pretrained_checkpoint=None,
                  train_split=None, val_split=None):
    """Train the unchanged decoder objective with validated inputs and resumable epoch state."""
    cfg = config or DecoderTrainingConfig()
    if not isinstance(cfg, DecoderTrainingConfig):
        raise TypeError('config must be DecoderTrainingConfig')
    cfg.__post_init__()
    root, output = Path(prepared_root), Path(output_dir)
    if output.exists() and not output.is_dir():
        raise FileExistsError('Decoder output must be a directory')
    if cfg.initialization == 'scratch' and pretrained_checkpoint is not None:
        raise ValueError('Scratch initialization cannot use a pretrained checkpoint')
    if cfg.initialization == 'mouse_pretrained' and pretrained_checkpoint is None:
        raise ValueError('mouse_pretrained initialization requires an explicit checkpoint')
    gene_panel = Path(gene_panel or root/'resources/gene_panel.npy')
    statistics_path = Path(statistics_path or root/'decoder/train_gene_statistics.npz')
    genes, mean, std = _normalization(gene_panel, statistics_path)
    if train_split is None:
        if val_split is not None:
            raise ValueError('An explicit val_split requires an explicit train_split')
        sections = json.loads((root/'sections.json').read_text())
        if (not isinstance(sections, list) or any(not isinstance(r, dict)
                or not isinstance(r.get('section'), str) or not r['section'].strip()
                or r.get('split') not in ('train', 'val', 'test') for r in sections)):
            raise ValueError('Invalid decoder section manifest')
        selected = [r['section'] for r in sections if r['split'] in ('train', 'val')]
        if len({r['section'] for r in sections}) != len(sections):
            raise ValueError('Decoder sections must be unique across train, val and test')
        if not any(r['split'] == 'train' for r in sections):
            raise ValueError('No training cells')
        reader = PreloadedSectionReader(root, genes, selected, SectionReader)
        train_split = load_split(root, 'train', genes, core, reader)
        val_split = load_split(root, 'val', genes, core, reader)
    train_sections = _validate_split(train_split, 'train', cfg.input_dim, len(genes))
    val_sections = _validate_split(val_split, 'val', cfg.input_dim, len(genes))
    if train_sections & val_sections:
        raise ValueError('The same section appears in train and val')
    if val_split is not None:
        for name in ('embedding', 'expression'):
            train_array, val_array = getattr(train_split, name), getattr(val_split, name)
            if (train_array is val_array or (isinstance(train_array, np.ndarray)
                    and isinstance(val_array, np.ndarray) and np.shares_memory(train_array, val_array))):
                raise ValueError('Training and validation cells share input storage')
    population_identity = dict(train=split_identity(train_split), val=split_identity(val_split))
    extra_resources = [root/'sections.json'] if (root/'sections.json').exists() else []
    signature = training_signature(dict(config=asdict(cfg), population_identity=population_identity),
                                   gene_panel, statistics_path, *extra_resources,
                                   *([pretrained_checkpoint] if pretrained_checkpoint else []))
    ensure_output_compatible(output, signature, cfg.resume, protocol='protocol.json')
    saved = _resume_payload(output, signature, cfg, val_split is not None)
    device = torch.device(cfg.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    seed_all(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    torch.set_float32_matmul_precision('high')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    model_config = dict(input_dim=cfg.input_dim,n_genes=len(genes),width=cfg.width,
                        expansion=cfg.expansion,n_blocks=cfg.n_blocks)
    model = ResidualWideDecoder(**model_config)
    initialize_decoder(model, cfg.initialization, pretrained_checkpoint)
    initial_hash = decoder_body_hash(model)
    model = model.to(device)
    mean_t = torch.from_numpy(mean.astype(np.float16)).to(device)
    std_t = torch.from_numpy(std.astype(np.float16)).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.3,patience=8,min_lr=1e-6)
                 if val_split is not None else None)
    history, best, best_epoch, start = [], float('inf'), None, 1
    resume_path = output/'resume_full_model_optimizer.pt'
    if saved is not None:
        if saved['initial_body_sha256'] != initial_hash:
            raise ValueError('Decoder resume initial body differs')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        if cfg.initialization == 'mouse_pretrained' and decoder_body_hash(model) != initial_hash:
            raise ValueError('Decoder resume frozen body differs')
        if any(not torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise ValueError('Decoder resume contains nonfinite weights')
        optimizer.load_state_dict(saved['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(saved['scheduler'])
        history, best, best_epoch = saved['history'], saved['best'], saved['best_epoch']
        start = saved['epoch'] + 1
        restore_rng(saved['rng'])
    write_json(output/'protocol.json',dict(config=asdict(cfg), signature=signature,population_identity=population_identity,
        validation_selection='minimum_internal_val_cell_huber' if val_split is not None else 'prespecified_epoch',
        fixed_schedule={1:cfg.learning_rate,80:3e-5,95:9e-6},
        every_cell_consumed_once=True,expression='float32 counts -> CP10K -> log1p -> float16',
        statistics_path=str(statistics_path),pretrained_checkpoint=str(pretrained_checkpoint) if pretrained_checkpoint else None))
    amp = {'bfloat16':torch.bfloat16,'float16':torch.float16,'none':None}[cfg.amp_dtype]
    names = ('total','cell','cosine','mean','std')
    with FastBatchPreparer(workers=cfg.workers,pin_memory=device.type=='cuda',
                           combine='preallocate',subchunk_rows=cfg.subchunk_rows) as preparer:
        for epoch in range(start, cfg.epochs+1):
            lr_used = optimizer.param_groups[0]['lr']
            tr = core.run_epoch(model,train_split,mean_t,std_t,cfg.cells_per_slice,cfg.slices_per_batch,
                                cfg.loss_weights,epoch,cfg.seed,amp,optimizer,prepare_batch=preparer.prepare_batch)
            va = core.run_epoch(model,val_split,mean_t,std_t,cfg.cells_per_slice,cfg.slices_per_batch,
                                cfg.loss_weights,epoch,cfg.seed,amp,prepare_batch=preparer.prepare_batch) if val_split is not None else None
            for split,result in ((train_split,tr),(val_split,va)):
                if result is not None and (not np.isfinite(result[0]).all() or result[3] != len(split.expression)):
                    raise RuntimeError('Decoder epoch failed finite-loss or complete-cell coverage check')
            if va is not None:
                scheduler.step(float(va[0][1]))
            elif epoch in (79,94):
                for group in optimizer.param_groups:
                    group['lr'] = 3e-5 if epoch == 79 else 9e-6
            row = dict(epoch=epoch,learning_rate_used=lr_used,learning_rate=optimizer.param_groups[0]['lr'],
                       train_seconds=tr[1],train_steps=tr[2],train_processed_cells=tr[3],
                       max_rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
            row.update({'train_'+k:float(v) for k,v in zip(names,tr[0])})
            if va is not None:
                row.update({'val_'+k:float(v) for k,v in zip(names,va[0])})
                row.update(val_seconds=va[1],val_steps=va[2],val_processed_cells=va[3])
            history.append(row)
            pd.DataFrame(history).to_csv(output/'decoder_train_log.csv',index=False)
            payload = dict(**model_config,genes=genes,mean=mean,std=std,epoch=epoch,
                           model_state_dict=model.state_dict(),initialization=cfg.initialization,
                           body_frozen=cfg.initialization=='mouse_pretrained',
                           validation_used_for_checkpoint_selection=va is not None,
                           training_stage='decoder', signature=signature,
                           selection_metric=row['val_cell'] if va is not None else None)
            if va is not None and row['val_cell'] < best:
                best,best_epoch = row['val_cell'],epoch
                atomic_checkpoint(output/'best_decoder_checkpoint.pt',payload)
            if epoch in (85,100) or epoch == cfg.epochs:
                atomic_checkpoint(output/f'decoder_epoch_{epoch:03d}.pt',payload)
            if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
                atomic_checkpoint(resume_path,dict(epoch=epoch,signature=signature,initial_body_sha256=initial_hash,
                    model_state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler else None,history=history,
                    best=best,best_epoch=best_epoch,rng=rng_state()))
            print('DECODER_EPOCH',json.dumps(row),flush=True)
    final_hash = decoder_body_hash(model)
    if cfg.initialization == 'mouse_pretrained' and final_hash != initial_hash:
        raise RuntimeError('Frozen decoder body changed')
    result = dict(epochs=cfg.epochs,best_epoch=best_epoch,initial_body_sha256=initial_hash,
                  final_body_sha256=final_hash,signature=signature,
                  last_checkpoint=str(output/f'decoder_epoch_{cfg.epochs:03d}.pt'),
                  validation_used_for_checkpoint_selection=val_split is not None)
    write_json(output/'COMPLETE.json', result)
    return result
