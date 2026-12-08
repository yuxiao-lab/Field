"""Read selected count data and identify encoder inputs without annotation-dependent hashes."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from .preparation import _validate_counts


def canonical_counts(counts):
    """Return an independent, sorted CSR matrix with duplicate counts summed and zeros removed."""
    _validate_counts(counts)
    result = sparse.csr_matrix(counts, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result


@contextmanager
def input_data(source, count_layer, spatial_key):
    """Read only the requested count matrix, annotations and coordinates from an input."""
    import anndata as ad
    import h5py
    from anndata._io.specs import read_elem
    from anndata.io import sparse_dataset

    if not isinstance(source, (str, Path)):
        if not isinstance(source, ad.AnnData):
            raise TypeError('source must be AnnData or an H5AD path')
        yield source
        return
    with h5py.File(Path(source).expanduser().resolve(), 'r') as handle:
        obs, var = read_elem(handle['obs']), read_elem(handle['var'])
        key = 'X' if count_layer is None else f'layers/{count_layer}'
        if key not in handle:
            raise KeyError(f'Missing raw-count matrix {key!r}')
        if f'obsm/{spatial_key}' not in handle:
            raise KeyError(f'Missing obsm[{spatial_key!r}]')
        node = handle[key]
        counts = sparse_dataset(node) if isinstance(node, h5py.Group) else node
        yield SimpleNamespace(obs=obs, var=var, obs_names=obs.index, var_names=var.index,
            n_obs=len(obs), n_vars=len(var), X=counts if count_layer is None else None,
            layers={} if count_layer is None else {count_layer: counts},
            obsm={spatial_key: read_elem(handle[f'obsm/{spatial_key}'])})


def source_content_digest(data, count_layer, spatial_key, block_size=1024):
    """Hash ordered IDs, genes, float32 XY and raw counts independently of storage or batch size."""
    counts = data.X if count_layer is None else data.layers[count_layer]
    if counts.shape != (len(data.obs_names), len(data.var_names)):
        raise ValueError('Raw-count matrix dimensions disagree with cell and gene IDs')
    header = {'cells': list(map(str, data.obs_names)), 'genes': list(map(str, data.var_names))}
    digest = hashlib.sha256(json.dumps(header, ensure_ascii=False, separators=(',', ':')).encode())
    digest.update(np.ascontiguousarray(data.obsm[spatial_key][:, :2], dtype='<f4').tobytes())
    for start in range(0, len(data.obs_names), block_size):
        block = canonical_counts(counts[start:start + block_size])
        for row in range(block.shape[0]):
            a, b = block.indptr[row:row + 2]
            digest.update(np.asarray([b - a], dtype='<i8').tobytes())
            digest.update(np.asarray(block.indices[a:b], dtype='<i8').tobytes())
            digest.update(np.asarray(block.data[a:b], dtype='<f8').tobytes())
    return digest.hexdigest()
