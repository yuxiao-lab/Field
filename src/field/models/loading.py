"""Load complete, finite flow and decoder checkpoints with strict parameter matching."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import torch

from .decoder import ResidualWideDecoder
from .shared_stage import SharedStageFlowModel
from ..common.io import sha256


def _dimension(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _state(payload, kind):
    if not isinstance(payload, Mapping):
        raise ValueError(f'{kind} checkpoint must contain a mapping')
    state = payload.get('model_state_dict')
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f'{kind} checkpoint lacks a nonempty model_state_dict')
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f'{kind} state_dict must map parameter names to tensors')
        if not value.is_floating_point() or not bool(torch.isfinite(value.float()).all()):
            raise ValueError(f'Nonfinite or non-real float32 {kind} parameter: {name}')
    return state


def load_decoder_checkpoint(path: str | Path, *, device: str = 'cpu'):
    """Load a frozen complete decoder; expression inverse normalization remains separate."""
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    return _decoder_from_payload(payload, device=device), payload


def _decoder_from_payload(payload, *, device='cpu'):
    """Construct a frozen decoder from an already-read complete checkpoint."""
    if isinstance(payload, Mapping) and 'adapter_state_dict' in payload:
        raise ValueError('An adapter checkpoint is not a complete decoder checkpoint')
    state = _state(payload, 'decoder')
    names = ('input_dim', 'n_genes', 'width', 'expansion', 'n_blocks')
    missing = [name for name in names if name not in payload]
    if missing:
        raise ValueError(f'Incomplete decoder checkpoint: missing {missing}')
    dimensions = [_dimension(payload[name], name, 0 if name == 'n_blocks' else 1) for name in names]
    decoder = ResidualWideDecoder(*dimensions)
    decoder.load_state_dict(state, strict=True)
    return decoder.to(device).eval().requires_grad_(False)


def load_flow_checkpoint(path, *, device='cpu'):
    """Load a frozen shared-stage flow without silently overwriting aliased weights."""
    payload = torch.load(path, map_location='cpu', weights_only=False)
    return _flow_from_payload(payload, device=device), payload


def _flow_from_payload(payload, *, device='cpu'):
    """Construct a frozen flow while validating configuration and shared weights."""
    state = _state(payload, 'flow')
    config = payload.get('model_config')
    if not isinstance(config, Mapping):
        raise ValueError('Flow checkpoint lacks model_config')
    required = ('spatial_dim', 'gene_latent_dim', 'time_feature_dim')
    if any(name not in config for name in required):
        raise ValueError('Flow model_config lacks required state or time dimensions')
    for name in (*required, 'hidden_dim', 'depth', 'time_dim', 'spatial_gene_dim', 'cluster_context_hidden_dim'):
        if name in config:
            _dimension(config[name], name)
    for name in ('num_stages', 'stage_emb_dim', 'cluster_context_dim'):
        if name in config:
            _dimension(config[name], name, 0)
    for name in ('spatial_hidden_dims', 'growth_hidden_dims'):
        if name in config:
            widths = config[name]
            if not isinstance(widths, (tuple, list)) or not widths:
                raise ValueError(f'{name} must contain positive integer widths')
            for width in widths:
                _dimension(width, name)
    stage, gene_stage = state.get('stage_embedding.weight'), state.get('gene_stage_embedding.weight')
    if stage is not None and gene_stage is not None and not torch.equal(stage, gene_stage):
        raise ValueError('Shared stage embedding checkpoint entries disagree')
    model = SharedStageFlowModel(**config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def validate_endpoint_finetuning_parent(payload, parent_payload):
    """Validate fine-tuned flow against its parent and require unchanged frozen parameters."""
    state, parent = _state(payload, 'endpoint fine-tuning'), _state(parent_payload, 'parent flow')
    if set(state) != set(parent):
        raise ValueError('Endpoint fine-tuning and parent parameter names differ')
    if ('model_config' in payload and 'model_config' in parent_payload
            and payload['model_config'] != parent_payload['model_config']):
        raise ValueError('Endpoint fine-tuning and parent model configurations differ')
    mutable = ('cluster_context_encoder.', 'gene_trunk.', 'gene_head.')
    for name, value in parent.items():
        if state[name].shape != value.shape:
            raise ValueError(f'Endpoint fine-tuning and parent parameter shapes differ: {name}')
        if not name.startswith(mutable) and not torch.equal(value, state[name]):
            raise ValueError(f'Endpoint fine-tuning changed a frozen parameter: {name}')


@dataclass(frozen=True)
class ModelComponents:
    flow: SharedStageFlowModel
    decoder: ResidualWideDecoder
    flow_checkpoint: Path
    decoder_checkpoint: Path

    @classmethod
    def from_checkpoints(cls, flow_checkpoint, decoder_checkpoint, *, device='cpu', expected_sha256=(None, None)):
        """Validate both checkpoints and their latent dimensions before device allocation."""
        paths = tuple(Path(path).resolve() for path in (flow_checkpoint, decoder_checkpoint))
        if len(expected_sha256) != 2:
            raise ValueError('Expected flow and complete decoder checksums')
        for path, expected in zip(paths, expected_sha256):
            if not path.is_file():
                raise FileNotFoundError(path)
            if expected is not None and sha256(path) != expected:
                raise ValueError(f'Checkpoint SHA256 mismatch: {path}')
        flow, fp = load_flow_checkpoint(paths[0], device='cpu')
        decoder, dp = load_decoder_checkpoint(paths[1], device='cpu')
        if int(fp['model_config']['gene_latent_dim']) != int(dp['input_dim']):
            raise ValueError('Flow and decoder latent dimensions differ')
        return cls(flow.to(device), decoder.to(device), *paths)
