"""Forecast from one independently prepared source with explicit resources."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os
import gc
import tempfile
from collections.abc import Mapping
from numbers import Integral, Real
import numpy as np
import torch

from ..common.features import make_time_features, slice_center_rms_spatial, knn_mean_context
from ..common.sampling import population_sample, scale_shape
from ..common.schema import EncodedSlice, Normalization, validate_decoder_panel
from ..common.io import sha256, dump_json, resolve_path
from ..models.loading import load_flow_checkpoint, load_decoder_checkpoint, validate_endpoint_finetuning_parent
from .ode import rollout
from .decode import decode_batches
from .calibration import calibrate_prediction


@dataclass(frozen=True)
class PredictionConfig:
    source_h5ad: str
    source_cache: str
    flow_checkpoint: str
    decoder_checkpoint: str
    normalization: str
    output_path: str
    pair_id: str
    conditioning_t1: float
    conditioning_t2: float
    source_stage_id: int
    target_stage_id: int
    scale_ratio: float
    # The ratio must come from a declared training-only scale fit.
    scale_provenance: str
    source_frame: str | None = None
    decoder_genes: str | None = None
    decoder_mean: str | None = None
    decoder_std: str | None = None
    parent_flow_checkpoint: str | None = None
    spatial_key: str = 'spatial'
    reverse: bool = False
    apply_ca: bool = True
    seed: int = 42
    steps: int = 200
    rollout_batch_size: int = 4096
    decoder_batch_size: int = 128
    device: str = 'cuda'
    context_k: int = 32
    geometry_policy: str = 'whole_cloud'

    def __post_init__(self):
        for name in ('steps', 'rollout_batch_size', 'decoder_batch_size', 'context_k',
                     'source_stage_id', 'target_stage_id', 'seed'):
            value = getattr(self, name)
            minimum = 1 if name in ('steps', 'rollout_batch_size', 'decoder_batch_size', 'context_k') else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        for name in ('conditioning_t1', 'conditioning_t2', 'scale_ratio'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f'{name} must be finite and real')
        if self.conditioning_t2 <= self.conditioning_t1 or self.scale_ratio <= 0:
            raise ValueError('Use chronological conditioning endpoints and a positive scale ratio')
        for name in ('pair_id', 'scale_provenance', 'spatial_key'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f'{name} must be a nonempty string')
        if type(self.reverse) is not bool or type(self.apply_ca) is not bool:
            raise ValueError('reverse and apply_ca must be booleans')
        if self.geometry_policy not in ('whole_cloud', 'source_frame_affine'):
            raise ValueError('geometry_policy must be whole_cloud or source_frame_affine')
        if self.geometry_policy == 'source_frame_affine' and not self.source_frame:
            raise ValueError('source_frame_affine requires an explicit source_frame')
        if torch.device(self.device).type not in ('cpu', 'cuda'):
            raise ValueError('Prediction supports CPU or CUDA devices')

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        values = json.loads(path.read_text())
        for key in ('source_h5ad', 'source_cache', 'flow_checkpoint', 'decoder_checkpoint',
                    'normalization', 'output_path', 'source_frame', 'decoder_genes',
                    'decoder_mean', 'decoder_std', 'parent_flow_checkpoint'):
            if values.get(key) is not None:
                values[key] = str(resolve_path(values[key], path.parent))
        # Unknown fields (including target H5AD) are rejected by the constructor.
        return cls(**values)


def _decoder_panel(payload, config):
    import pandas as pd
    if config.decoder_genes is not None:
        genes = pd.read_csv(config.decoder_genes)['gene'].astype(str).to_numpy()
        if 'genes' in payload and not np.array_equal(genes, np.asarray(payload['genes']).astype(str)):
            raise ValueError('Configured gene order differs from the decoder checkpoint')
    else:
        genes = payload.get('genes')
    statistics = []
    for name in ('mean', 'std'):
        path = getattr(config, 'decoder_' + name)
        value = np.load(path, allow_pickle=False) if path else payload.get(name)
        statistics.append(value)
    mean, std = statistics
    if genes is None or mean is None or std is None:
        raise ValueError('Supply full decoder gene panel and training mean/std')
    if any(np.iscomplexobj(value) for value in (mean, std)):
        raise ValueError('Decoder statistics must be real')
    result = validate_decoder_panel(genes, mean, std, int(payload['n_genes']))
    for index, name in enumerate(('mean', 'std'), start=1):
        if getattr(config, 'decoder_' + name) and name in payload:
            recorded_mean, recorded_std = payload.get('mean', mean), payload.get('std', std)
            if np.iscomplexobj(recorded_mean) or np.iscomplexobj(recorded_std):
                raise ValueError('Decoder statistics must be real')
            recorded = validate_decoder_panel(genes, recorded_mean, recorded_std, int(payload['n_genes']))
            if not np.array_equal(result[index], recorded[index]):
                raise ValueError(f'Configured decoder {name} differs from the checkpoint')
    return result



def _time_features(payload, config):
    """Use the checkpoint's time features and reject incompatible spatial or context settings."""
    architecture = payload['model_config']
    width = architecture['time_feature_dim']
    if width < 3 or (width - 3) % 4:
        raise ValueError('Unsupported flow time-feature dimension')
    bands = (width - 3) // 4
    arguments = payload.get('args', payload.get('config', {}))
    if not isinstance(arguments, Mapping):
        raise ValueError('Flow training settings must be a mapping')
    if arguments.get('time_fourier_bands', bands) != bands:
        raise ValueError('Flow time-feature dimension disagrees with training settings')
    if arguments.get('spatial_coordinate_mode', 'slice_center_rms') != 'slice_center_rms':
        raise ValueError('Prediction requires a slice_center_rms checkpoint')
    if arguments.get('source_context_mode', 'cluster') != 'cluster':
        raise ValueError('Unsupported source context mode')
    if arguments.get('knn_context_k', config.context_k) != config.context_k:
        raise ValueError('Prediction context_k differs from the flow training setting')
    stage_count = architecture.get('num_stages', 0)
    if stage_count and max(config.source_stage_id, config.target_stage_id) >= stage_count:
        raise ValueError('Prediction stage ID exceeds the checkpoint stage embeddings')
    return make_time_features(config.conditioning_t1, config.conditioning_t2, bands)


def _validate_cache_provenance(observed, config):
    """Verify versioned embedding provenance while retaining explicit legacy-cache compatibility."""
    metadata_path = Path(config.source_cache).with_suffix('.metadata.json')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError('Embedding cache metadata must be a JSON object')
    for name, expected in (('target_T2_used', False), ('frozen_model', True)):
        if name in metadata and metadata[name] is not expected:
            raise ValueError('Embedding cache violates the frozen source-only policy')
    if 'spatial_key' in metadata and metadata['spatial_key'] != config.spatial_key:
        raise ValueError('Embedding cache spatial key differs from the prediction configuration')
    with np.load(config.source_cache, allow_pickle=False) as cache:
        versioned = 'embedding_schema_version' in cache or 'embedding_schema_version' in metadata
    if versioned:
        from ..encoder.validation import validate_source_embedding
        validate_source_embedding(observed, config.source_cache)
        return 'versioned_source_content_and_cache_hash'
    return 'legacy_cell_order_and_coordinates'


def predict(config: PredictionConfig | str | Path):
    """Write a source-only forecast with shared resampling indices and the full decoder gene panel."""
    import anndata as ad
    import pandas as pd
    import h5py
    from scipy import sparse
    if not isinstance(config, PredictionConfig):
        config = PredictionConfig.load(config)
    c = config
    target = Path(c.output_path).resolve()
    legacy_partial = target.with_name(target.name + '.partial')
    complete = target.with_suffix('.complete.json')
    if any(p.exists() for p in (target, legacy_partial, complete)):
        raise FileExistsError(target)
    dt = float(c.conditioning_t2 - c.conditioning_t1)
    if c.reverse:
        dt = -dt
    device = torch.device(c.device)
    model, payload = load_flow_checkpoint(c.flow_checkpoint, device='cpu')
    features = _time_features(payload, c)
    expected_normalization = payload.get('normalization_sha256')
    if expected_normalization is not None and sha256(c.normalization) != expected_normalization:
        raise ValueError('Prediction normalization differs from the flow training resource')
    latent_dim = int(payload['model_config']['gene_latent_dim'])
    if c.parent_flow_checkpoint is not None:
        parent_payload = torch.load(c.parent_flow_checkpoint, map_location='cpu', weights_only=False)
        validate_endpoint_finetuning_parent(payload, parent_payload)
        del parent_payload
    source = EncodedSlice.load(c.source_cache, latent_dim=latent_dim)
    observed = ad.read_h5ad(c.source_h5ad, backed='r')
    try:
        if not np.array_equal(source.obs_names, observed.obs_names.astype(str).to_numpy()):
            raise ValueError('Source embedding cell order differs from source H5AD')
        if c.spatial_key not in observed.obsm:
            raise ValueError('Configured source spatial key is absent: ' + c.spatial_key)
        if not np.array_equal(source.spatial, np.asarray(observed.obsm[c.spatial_key])[:, :2].astype(np.float32)):
            raise ValueError('Source coordinates differ from embedding cache')
        cache_validation = _validate_cache_provenance(observed, c)
        prep = observed.uns.get('independent_test_preparation', {})
        if not isinstance(prep, Mapping):
            raise ValueError('Source preparation metadata must be a mapping')
        if any(bool(prep.get(k, False)) for k in ('other_section_used_for_selection', 'paired_ICPC_used', 'paired_label1_used')):
            raise ValueError('Source was selected jointly with another section')
    finally:
        observed.file.close()
    norm = Normalization.load(c.normalization, latent_dim=latent_dim)
    q = norm.transform(source.embedding)
    if c.source_frame:
        frame = json.loads(Path(c.source_frame).read_text())
        center = np.asarray(frame['center'])
        radius = float(frame['rms'])
        if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError('Invalid source coordinate frame')
        normalized_xy = ((source.spatial - center) / radius).astype(np.float32)
    else:
        center = source.spatial.mean(axis=0, dtype=np.float64)
        radius = float(np.sqrt(np.square(source.spatial.astype(np.float64) - center).sum(axis=1).mean()))
        normalized_xy = slice_center_rms_spatial(source.spatial)
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid source coordinate frame')
    context = knn_mean_context(source.spatial, q, k=c.context_k)
    initial = np.c_[normalized_xy, q].astype(np.float32)
    model = model.to(device)
    states, predicted_q, logw = rollout(model, initial, context, features, dt,
        c.source_stage_id, c.target_stage_id, c.rollout_batch_size, device, steps=c.steps, reverse=c.reverse)
    if not all(np.isfinite(x).all() for x in (states, predicted_q, logw)):
        raise ValueError('Non-finite flow output')
    parent, weights, growth_ratio = population_sample(logw, c.pair_id, c.seed)
    if c.geometry_policy == 'source_frame_affine':
        # Preserve the ROI offset within its recorded whole-section frame.
        with np.errstate(over='ignore', invalid='ignore'):
            xy = (states[parent, :2] * (radius * c.scale_ratio) + center).astype(np.float32)
        if not np.isfinite(xy).all():
            raise ValueError('Restored ROI coordinates are not finite in float32')
    else:
        xy = scale_shape(states[:, :2], parent, radius * c.scale_ratio, center)
    latent = (predicted_q[parent] * norm.q_std + norm.q_mean).astype(np.float32)
    del model, payload, initial, context, q, states
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    decoder, dp = load_decoder_checkpoint(c.decoder_checkpoint, device=device)
    if int(dp['input_dim']) != latent_dim:
        raise ValueError('Decoder and flow latent dimensions differ')
    genes, mean, std = _decoder_panel(dp, c)
    n = len(parent)
    obs = pd.DataFrame(dict(source_parent_cell=source.obs_names[parent], source_parent_index=parent,
        growth_weight=weights[parent].astype(np.float32), log_growth=logw[parent].astype(np.float32)),
        index=[f'pred_{i:07d}' for i in range(n)])
    metadata = ad.AnnData(X=sparse.csr_matrix((n, len(genes)), dtype=np.float32), obs=obs, var=pd.DataFrame(index=genes))
    metadata.obsm['spatial'] = xy
    metadata.obsm['nicheformer_predicted'] = latent
    metadata.obsm['fm_gene_latent_standardized'] = predicted_q[parent]
    if c.apply_ca:
        metadata = calibrate_prediction(metadata, alpha=.0625, require_no_exact_overlap=True)
    provenance = dict(configuration=asdict(c), no_gene_affine=True, all_decoder_genes_exported=True,
        source_only=True, target_T2_used=False, source_cache_validation=cache_validation, n_source=len(source.obs_names), n_predicted=n,
        n_genes=len(genes), growth_ratio=growth_ratio, flow_sha256=sha256(c.flow_checkpoint),
        decoder_sha256=sha256(c.decoder_checkpoint), normalization_sha256=sha256(c.normalization),
        source_h5ad_sha256=sha256(c.source_h5ad), source_cache_sha256=sha256(c.source_cache),
        rollout='evolving_full_state_and_gene_state', flow_precision='float32',
        decoder_precision='bfloat16' if device.type == 'cuda' else 'float32')
    # AnnData cannot serialize None in nested mappings across all supported versions.
    provenance['configuration'] = {
        k: v.item() if isinstance(v, np.generic) else str(v) if isinstance(v, (Path, torch.device)) else v
        for k, v in provenance['configuration'].items() if v is not None
    }
    metadata.uns['forecast_provenance'] = provenance
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + '.', suffix='.partial', delete=False) as stream:
        partial = Path(stream.name)
    published = False
    try:
        metadata.write_h5ad(partial, compression='gzip')
        with h5py.File(partial, 'r+') as handle:
            del handle['X']
            matrix = handle.create_dataset('X', shape=(n, len(genes)), dtype=np.float32,
                chunks=(min(n, c.decoder_batch_size), min(len(genes), 1024)), compression='gzip', compression_opts=4, shuffle=True)
            matrix.attrs['encoding-type'] = 'array'
            matrix.attrs['encoding-version'] = '0.2.0'
            for start, stop, values in decode_batches(decoder, predicted_q, parent, norm.q_mean, norm.q_std,
                    mean, std, batch_size=c.decoder_batch_size, device=device):
                matrix[start:stop] = values
        os.link(partial, target)
        published = True
        dump_json(complete, dict(status='COMPLETE', output=str(target), **provenance), overwrite=False)
    except BaseException:
        if published and target.exists() and os.path.samefile(partial, target):
            target.unlink()
        raise
    finally:
        partial.unlink(missing_ok=True)
    return target
