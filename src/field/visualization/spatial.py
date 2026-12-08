"""Plot stored coordinates and expression with independent frames and per-gene scales."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from ._common import EXPORT_RC, output_path as validate_output, save_figure


def _coordinates(adata) -> np.ndarray:
    """Preserve the first two coordinate columns without discarding precision or complex values."""
    if 'spatial' not in adata.obsm:
        raise KeyError("AnnData is missing obsm['spatial']")
    values = np.asarray(adata.obsm['spatial'])
    if values.ndim != 2 or values.shape[0] != adata.n_obs or values.shape[1] < 2 or not len(values):
        raise ValueError('AnnData must have finite, nonempty 2D spatial coordinates')
    xy = values[:, :2]
    if xy.dtype.kind not in 'fiu' or not np.isfinite(xy).all():
        raise ValueError('Spatial coordinates must be finite and real numeric values')
    return xy


def _frame(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame each slice independently without registering or rescaling its coordinates."""
    low, high = xy.min(axis=0).astype(float), xy.max(axis=0).astype(float)
    with np.errstate(over='ignore', invalid='ignore'):
        pad = np.maximum((high - low) * 0.025, 1e-6)
        lower, upper = low - pad, high + pad
    if not np.isfinite([lower, upper]).all():
        raise ValueError('Coordinate range cannot be represented by finite plot limits')
    return lower, upper


def _expression(values):
    """Validate nonnegative expression before the historical float32 plotting conversion."""
    values = np.asarray(values)
    if values.dtype.kind not in 'fiu' or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Selected expression must be finite, nonnegative and real')
    with np.errstate(over='ignore', invalid='ignore'):
        result = values.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Selected expression overflows the float32 plotting range')
    return result


def _backed_indices(adata, columns):
    """Resolve AnnData's backed-view indices once against its unsliced parent matrix."""
    if adata.is_view:
        parent = adata._adata_ref
        rows = np.arange(parent.n_obs)[adata._oidx]
        cols = np.arange(parent.n_vars)[adata._vidx][columns]
    else:
        parent = adata
        rows, cols = np.arange(adata.n_obs), np.asarray(columns)
    return rows, cols, (parent.n_obs, parent.n_vars)


def _marker_matrix(adata, genes: Sequence[str]) -> np.ndarray:
    """Read requested genes in exact cell order without loading the complete expression matrix."""
    if not adata.var_names.is_unique:
        raise ValueError('Marker plotting requires unique gene names')
    columns = [int(adata.var_names.get_loc(gene)) for gene in genes]
    if not getattr(adata, 'isbacked', False):
        if adata.X is None:
            raise ValueError('Marker plotting requires AnnData.X')
        selected = adata.X[:, columns]
        return _expression(selected.toarray() if sparse.issparse(selected) else selected)
    rows, cols, shape = _backed_indices(adata, columns)
    output = np.empty((len(rows), len(cols)), dtype=np.float32)
    with h5py.File(adata.filename, 'r') as handle:
        if 'X' not in handle:
            raise ValueError('Marker plotting requires AnnData.X')
        x = handle['X']
        if isinstance(x, h5py.Dataset):
            if x.shape != shape:
                raise ValueError('Backed expression dimensions differ from AnnData')
            for j, column in enumerate(cols):
                output[:, j] = _expression(x[:, column][rows])
        else:
            if tuple(x.attrs['shape']) != shape:
                raise ValueError('Backed expression dimensions differ from AnnData')
            encoding = x.attrs.get('encoding-type')
            if encoding == 'csc_matrix':
                from anndata.io import sparse_dataset
                selected = sparse_dataset(x)[:, cols].toarray()[rows]
                output[:] = _expression(selected)
            elif encoding == 'csr_matrix':
                indptr = np.asarray(x['indptr'][:], dtype=np.int64)
                unique, inverse = np.unique(rows, return_inverse=True)
                selected = np.empty((len(unique), len(cols)), dtype=np.float32)
                blocks = unique // 1024
                for block in np.unique(blocks):
                    positions = np.flatnonzero(blocks == block)
                    start, stop = int(block * 1024), min(int((block + 1) * 1024), shape[0])
                    lo, hi = int(indptr[start]), int(indptr[stop])
                    chunk = sparse.csr_matrix(
                        (x['data'][lo:hi], x['indices'][lo:hi], indptr[start:stop + 1] - lo),
                        shape=(stop - start, shape[1]))
                    selected[positions] = _expression(chunk[unique[positions] - start][:, cols].toarray())
                output[:] = selected[inverse]
            else:
                raise ValueError('Backed H5AD X must be dense, CSR or CSC for marker plotting')
    return output


def _panels(datasets: Mapping[str, object]):
    """Validate named panels and coordinates before allocating a figure."""
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError('datasets must be a nonempty mapping of names to AnnData objects')
    if any(not isinstance(label, str) or not label.strip() for label in datasets):
        raise ValueError('Panel names must be nonempty strings')
    return [(label, adata, _coordinates(adata)) for label, adata in datasets.items()]


def plot_spatial_comparison(
    datasets: Mapping[str, object], output_path: str | Path, *, dpi: int = 200
) -> Path:
    """Save all spatial points in independently framed panels with the original y-axis convention."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    path = validate_output(output_path, dpi)
    panels = _panels(datasets)
    with mpl.rc_context(EXPORT_RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.5),
                                 squeeze=False, layout='constrained')
        try:
            for ax, (label, _, xy) in zip(axes[0], panels):
                lower, upper = _frame(xy)
                ax.scatter(xy[:, 0], xy[:, 1], s=0.8, alpha=0.7, c='#315a74',
                           linewidths=0, rasterized=True)
                ax.set(xlim=(lower[0], upper[0]), ylim=(upper[1], lower[1]), title=label)
                ax.set_aspect('equal')
                ax.set_axis_off()
            return save_figure(fig, path, dpi)
        finally:
            plt.close(fig)


def plot_marker_comparison(
    datasets: Mapping[str, object], markers: Sequence[str], output_path: str | Path,
    *, dpi: int = 180,
) -> Path:
    """Plot stored nonnegative expression with a shared 99th-percentile scale within each gene."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    path = validate_output(output_path, dpi)
    panels = _panels(datasets)
    if isinstance(markers, (str, bytes, Mapping, set)):
        raise ValueError('markers must be an ordered sequence of gene names')
    try:
        genes = list(markers)
    except TypeError as error:
        raise ValueError('markers must be an ordered sequence of gene names') from error
    if not genes or any(not isinstance(gene, str) or not gene.strip() for gene in genes):
        raise ValueError('markers must contain nonempty gene names')
    if len(set(genes)) != len(genes):
        raise ValueError('markers must contain unique gene names')
    missing = {label: [g for g in genes if g not in adata.var_names]
               for label, adata, _ in panels}
    missing = {label: values for label, values in missing.items() if values}
    if missing:
        raise KeyError(f'Markers absent from AnnData: {missing}')
    values = []
    for label, adata, _ in panels:
        try:
            values.append(_marker_matrix(adata, genes))
        except ValueError as error:
            raise ValueError(f'{label}, markers {genes}: {error}') from error
    with mpl.rc_context(EXPORT_RC):
        fig, axes = plt.subplots(len(genes), len(panels),
                                 figsize=(4.9 * len(panels), 4.5 * len(genes)),
                                 squeeze=False, layout='constrained')
        try:
            for row, gene in enumerate(genes):
                gene_values = [matrix[:, row] for matrix in values]
                vmax = max(float(np.quantile(np.concatenate(gene_values), 0.99)), 1e-6)
                for col, ((label, _, xy), value) in enumerate(zip(panels, gene_values)):
                    ax = axes[row, col]
                    lower, upper = _frame(xy)
                    order = np.argsort(value, kind='stable')
                    artist = ax.scatter(xy[order, 0], xy[order, 1], c=value[order], s=0.8,
                                        cmap='magma', vmin=0, vmax=vmax, linewidths=0,
                                        rasterized=True)
                    ax.set(xlim=(lower[0], upper[0]), ylim=(upper[1], lower[1]),
                           title=f'{gene} | {label}')
                    ax.set_aspect('equal')
                    ax.set_axis_off()
                    if col == len(panels) - 1:
                        fig.colorbar(artist, ax=axes[row].tolist(), shrink=0.68,
                                     label=f'{gene} expression')
            return save_figure(fig, path, dpi)
        finally:
            plt.close(fig)
