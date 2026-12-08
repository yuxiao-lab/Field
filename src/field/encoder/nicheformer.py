"""Frozen local Nicheformer encoding with species-specific preprocessing and verifiable caches."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
from importlib.metadata import version

from .mapping import _gene_map, gene_mapping
from .tokenization import _tokenize, tokenize_human
from .preparation import align_human_counts, validate_technology_mean
from ._integrity import input_data, source_content_digest


def _publish_cache(output, arrays, metadata):
    """Publish metadata before the NPZ commit and remove only this call's artifacts on failure."""
    import numpy as np
    from ..common.io import sha256, dump_json

    sidecar = output.with_suffix('.metadata.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + output.stem + '-', dir=output.parent) as folder:
        temporary = Path(folder) / 'cache.npz'
        staged_metadata = Path(folder) / 'metadata.json'
        np.savez(temporary, **arrays, embedding_schema_version=np.int64(1))
        metadata['cache_sha256'] = sha256(temporary)
        dump_json(staged_metadata, metadata, overwrite=False)
        linked = False
        try:
            os.link(staged_metadata, sidecar)
            linked = True
            os.link(temporary, output)
        except BaseException:
            if linked and sidecar.exists() and os.path.samefile(sidecar, staged_metadata):
                sidecar.unlink()
            raise
    return output


def embed_source(source, output_path, *, model_dir, ortholog_table=None, species='mouse',
                 count_layer='count', spatial_key='spatial', device='cuda',
                 batch_size=64, max_length=1500, precision='bfloat16',
                 min_mapped_gene_fraction=None, gtf_path=None, hgnc_path=None,
                 technology_mean=None, technology_mean_metadata=None, min_encoder_gene_cells=60):
    """Encode every input cell with frozen Nicheformer and save an identity-checked cache."""
    import numpy as np
    import torch
    try:
        from transformers import AutoModelForMaskedLM
    except ImportError as error:
        raise ImportError('Embedding requires the fields[embedding] dependencies.') from error

    output = Path(output_path).expanduser().resolve()
    metadata_path = output.with_suffix('.metadata.json')
    if output.exists() or metadata_path.exists():
        raise FileExistsError(output)
    if (isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    if isinstance(max_length, (bool, np.bool_)) or not isinstance(max_length, (int, np.integer)) or max_length != 1500:
        raise ValueError('This Field model requires integer max_length=1500')
    batch_size, max_length = int(batch_size), int(max_length)
    if species not in {'mouse', 'human'}:
        raise ValueError('species must be mouse or human')
    if precision not in {'float32', 'float16', 'bfloat16'}:
        raise ValueError('Invalid precision')
    if min_mapped_gene_fraction is None:
        min_mapped_gene_fraction = .45 if species == 'mouse' else 0.
    if (isinstance(min_mapped_gene_fraction, (bool, np.bool_))
            or not isinstance(min_mapped_gene_fraction, (int, float, np.integer, np.floating))
            or not np.isfinite(min_mapped_gene_fraction) or not 0 <= min_mapped_gene_fraction <= 1):
        raise ValueError('Invalid mapped-gene threshold')
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; run embedding in a GPU session.')
    if dev.type != 'cuda' and precision != 'float32':
        raise ValueError('Use precision="float32" for CPU embedding.')

    model_path = Path(model_dir).expanduser().resolve()
    ortholog_path = Path(ortholog_table).expanduser().resolve() if ortholog_table is not None else None
    if species == 'mouse' and ortholog_path is None:
        raise ValueError('Mouse encoding requires ortholog_table')
    if species == 'human' and any(x is None for x in [gtf_path, hgnc_path, technology_mean, technology_mean_metadata]):
        raise ValueError('Human encoding requires gtf_path, hgnc_path, technology_mean and its metadata')
    resources = [model_path / 'config.json', model_path / 'vocab.json']
    resources += sorted(set(model_path.glob('*.py')) | set(model_path.glob('*.bin')) |
                        set(model_path.glob('*.safetensors')) | set(model_path.glob('*.index.json')))
    resources += [ortholog_path] if species == 'mouse' else [model_path / 'model.h5ad', Path(gtf_path), Path(hgnc_path)]
    for path in resources:
        if not path.is_file():
            raise FileNotFoundError(path)

    model = None
    try:
        with input_data(source, count_layer, spatial_key) as data:
            if not data.n_obs or not data.n_vars:
                raise ValueError('Source is empty')
            if not data.obs_names.is_unique or not data.var_names.is_unique:
                raise ValueError('Source cell and gene names must be unique')
            if any(not str(x).strip() or '\n' in str(x) or '\r' in str(x)
                   for x in list(data.obs_names) + list(data.var_names)):
                raise ValueError('Source cell and gene IDs must be nonempty and single-line')
            if spatial_key not in data.obsm:
                raise KeyError(f'Missing obsm[{spatial_key!r}]')
            spatial = np.asarray(data.obsm[spatial_key])
            if spatial.ndim != 2 or spatial.shape[0] != data.n_obs or spatial.shape[1] < 2:
                raise ValueError('Invalid source XY')
            xy = np.asarray(spatial[:, :2], dtype=np.float32)
            if not np.isfinite(xy).all():
                raise ValueError('Invalid source XY')
            if count_layer is not None and count_layer not in data.layers:
                raise KeyError(f'Missing raw-count layer {count_layer!r}')
            counts = data.X if count_layer is None else data.layers[count_layer]
            source_identity = source_content_digest(data, count_layer, spatial_key)
            vocab = json.loads((model_path / 'vocab.json').read_text())
            normalization = None
            if species == 'mouse':
                columns, tokens = _gene_map(data.var_names, ortholog_path, vocab)
            else:
                mapping = gene_mapping(data.var_names, model_dir=model_path, gtf_path=gtf_path, hgnc_path=hgnc_path)
                mapped = {r['gene'] for r in mapping if r['token_id'] >= 30}
                columns = np.asarray([i for i, gene in enumerate(data.var_names) if str(gene) in mapped], dtype=np.int64)
                raw = counts.to_memory() if hasattr(counts, 'to_memory') else counts[:]
                counts = align_human_counts(raw, data.var_names, mapping, min_cells=min_encoder_gene_cells)
                mean, normalization = validate_technology_mean(technology_mean, technology_mean_metadata)
            mapped_fraction = len(columns) / data.n_vars
            if mapped_fraction < min_mapped_gene_fraction or not len(columns):
                raise ValueError(f'Mapped gene fraction {mapped_fraction:.3f} is below {min_mapped_gene_fraction:.3f}')

            model = AutoModelForMaskedLM.from_pretrained(
                model_path, trust_remote_code=True, local_files_only=True).to(dev).eval()
            model.requires_grad_(False)
            embeddings, token_counts = [], []
            dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}.get(precision)
            with torch.inference_mode():
                for start in range(0, data.n_obs, batch_size):
                    block = counts[start:start + batch_size]
                    if species == 'mouse':
                        block = block[:, columns]
                    ids, mask = (_tokenize(block, tokens, max_length) if species == 'mouse'
                                 else tokenize_human(block, mean, max_length))
                    with torch.autocast(device_type=dev.type, dtype=dtype,
                                        enabled=dev.type == 'cuda' and dtype is not None):
                        result = model.get_embeddings(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                                                      layer=-1, with_context=False)
                    embeddings.append(result.float().cpu().numpy())
                    token_counts.append(mask.sum(1).numpy().astype(np.int32) - 2)
                    if start == 0 or (start // batch_size + 1) % 25 == 0 or start + batch_size >= data.n_obs:
                        print(f'[embedding] {min(start + batch_size, data.n_obs):,}/{data.n_obs:,} cells', flush=True)
            embedding = np.concatenate(embeddings).astype(np.float32)
            if embedding.shape != (data.n_obs, 512) or not np.isfinite(embedding).all():
                raise ValueError('Invalid source embedding')
            annotation = (np.asarray(data.obs['annotation'].astype(str), dtype=str) if 'annotation' in data.obs
                          else np.full(data.n_obs, '', dtype=str))
            arrays = dict(embedding=embedding, spatial=xy, cell_id=np.asarray(data.obs_names, dtype=str),
                          obs_names=np.asarray(data.obs_names, dtype=str), token_count=np.concatenate(token_counts),
                          cluster=annotation, annotation=annotation)
            from ..common.io import sha256
            metadata = dict(embedding_schema_version=1, source_content_sha256=source_identity,
                n_cells=data.n_obs, n_genes=data.n_vars, n_mapped_genes=len(columns),
                mapped_gene_fraction=mapped_fraction, embedding_dim=512, pooling='official_mean',
                max_length=max_length, batch_size=batch_size, precision=precision, device=str(dev),
                torch_version=torch.__version__, transformers_version=version('transformers'),
                model_dir=str(model_path), ortholog_table=str(ortholog_path) if ortholog_path else None,
                count_layer=count_layer, cell_order_preserved=True, target_T2_used=False,
                cell_ids_sha256=hashlib.sha256('\n'.join(map(str, data.obs_names)).encode()).hexdigest(),
                species=species, frozen_model=True, spatial_key=spatial_key,
                context_tokens=[6, 0, 4] if species == 'mouse' else [5, 0, 4],
                ranking_policy='stable_raw_counts' if species == 'mouse' else 'official_CP10K_technology_mean',
                technology_normalization=normalization,
                min_encoder_gene_cells=int(min_encoder_gene_cells) if species == 'human' else None,
                resource_sha256={str(path): sha256(path) for path in resources})
            return _publish_cache(output, arrays, metadata)
    finally:
        if model is not None:
            del model
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
