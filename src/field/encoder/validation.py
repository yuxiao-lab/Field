"""Validate identity, coordinates, embeddings, and optional versioned cache provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def validate_source_embedding(source_adata, source_cache: str | Path) -> tuple[Path, Path]:
    """Validate cell-aligned embeddings and recorded source provenance when supplied."""
    import numpy as np

    source_name = getattr(source_adata, "filename", None)
    if source_name is None:
        raise ValueError("source_adata must be loaded from an on-disk H5AD")
    source_path = Path(source_name).expanduser().resolve()
    cache_path = Path(source_cache).expanduser().resolve()
    if not source_path.is_file() or not cache_path.is_file():
        raise FileNotFoundError("Source H5AD or embedding cache is missing")
    metadata_path = cache_path.with_suffix(".metadata.json")
    metadata = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Invalid embedding cache metadata JSON") from error
        if not isinstance(metadata, dict):
            raise ValueError("Embedding cache metadata must be a JSON object")
    versioned = "embedding_schema_version" in metadata
    if versioned and (type(metadata["embedding_schema_version"]) is not int or metadata["embedding_schema_version"] != 1):
        raise ValueError("Unsupported embedding cache schema version")
    spatial_key = metadata.get("spatial_key", "spatial")
    if not isinstance(spatial_key, str) or not spatial_key.strip():
        raise ValueError("Embedding cache spatial_key must be a nonempty string")
    if spatial_key not in source_adata.obsm:
        raise ValueError(f"source_adata.obsm[{spatial_key!r}] is required")
    source_xy = np.asarray(source_adata.obsm[spatial_key])
    n_cells = source_adata.n_obs
    if source_xy.ndim != 2 or source_xy.shape[0] != n_cells or source_xy.shape[1] < 2 or not n_cells:
        raise ValueError("Invalid source spatial coordinates")
    try:
        xy = source_xy[:, :2].astype(np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid source spatial coordinates") from error
    if not np.isfinite(xy).all():
        raise ValueError("Invalid source spatial coordinates")
    source_ids = np.asarray(source_adata.obs_names, dtype=str)
    if (source_ids.shape != (n_cells,) or len(set(source_ids)) != n_cells or
            any(not value.strip() or "\n" in value or "\r" in value for value in source_ids)):
        raise ValueError("Source cell IDs must be unique, nonempty, and single-line")
    with np.load(cache_path, allow_pickle=False) as cache:
        if "embedding_schema_version" in cache:
            marker = cache["embedding_schema_version"]
            if marker.shape != () or marker.dtype.kind not in "iu" or marker.item() != 1:
                raise ValueError("Unsupported embedding cache array schema version")
            if not versioned:
                raise ValueError("Versioned embedding cache requires its matching metadata sidecar")
        elif versioned:
            raise ValueError("Versioned embedding metadata requires the cache schema marker")
        if "embedding" not in cache or "spatial" not in cache:
            raise ValueError("Cache requires embedding and spatial arrays")
        if "cell_id" not in cache:
            raise ValueError("Cache requires cell_id for identity-safe validation")
        embedding = cache["embedding"]
        cache_xy = cache["spatial"]
        cache_ids = cache["cell_id"]
        if "obs_names" in cache:
            alias_ids = cache["obs_names"]
            if alias_ids.shape != (n_cells,) or not np.array_equal(alias_ids.astype(str), source_ids):
                raise ValueError("Embedding cache obs_names and source cell IDs/order differ")
        if cache_ids.shape != (n_cells,) or not np.array_equal(cache_ids.astype(str), source_ids):
            raise ValueError("Source H5AD and embedding cache have different cell IDs/order")
    if embedding.shape != (n_cells, 512):
        raise ValueError("Expected one 512D embedding per source cell")
    if not np.issubdtype(embedding.dtype, np.number) or not np.isfinite(embedding).all():
        raise ValueError("Source embedding contains non-finite or nonnumeric values")
    if (cache_xy.shape != xy.shape or not np.issubdtype(cache_xy.dtype, np.number) or
            not np.isfinite(cache_xy).all() or not np.allclose(cache_xy, xy, atol=1e-4, rtol=0)):
        raise ValueError("Source H5AD and embedding cache have different cell order/XY")
    if versioned:
        from ..common.io import sha256
        from ._integrity import source_content_digest

        required = {"n_cells", "embedding_dim", "frozen_model", "target_T2_used", "cell_ids_sha256",
                    "cache_sha256", "source_content_sha256", "count_layer", "spatial_key"}
        if required - metadata.keys():
            raise ValueError(f"Versioned embedding metadata lacks fields: {sorted(required - metadata.keys())}")
        if (type(metadata["n_cells"]) is not int or metadata["n_cells"] != n_cells or
                type(metadata["embedding_dim"]) is not int or metadata["embedding_dim"] != 512 or
                metadata["frozen_model"] is not True or metadata["target_T2_used"] is not False):
            raise ValueError("Versioned embedding metadata has invalid dimensions or frozen-source policy")
        count_layer = metadata["count_layer"]
        if count_layer is not None and (not isinstance(count_layer, str) or not count_layer.strip()):
            raise ValueError("Embedding cache count_layer must be a nonempty string or null")
        for key in ("cell_ids_sha256", "cache_sha256", "source_content_sha256"):
            digest = metadata[key]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Invalid versioned embedding {key}")
        if metadata["cell_ids_sha256"] != hashlib.sha256("\n".join(source_ids).encode()).hexdigest():
            raise ValueError("Source cell IDs do not match the versioned embedding hash")
        if metadata["cache_sha256"] != sha256(cache_path):
            raise ValueError("Embedding cache does not match its recorded hash")
        if metadata["source_content_sha256"] != source_content_digest(source_adata, count_layer, spatial_key):
            raise ValueError("Source counts, genes, IDs, or coordinates differ from the versioned embedding input")
    return source_path, cache_path


__all__ = ["validate_source_embedding"]
