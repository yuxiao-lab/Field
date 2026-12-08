"""Apply one frozen display normalization to observed and predicted expression."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse

PANEL_PATH = Path(__file__).resolve().parents[4] / 'resources/visualization/mouse_display_normalization_genes.csv'


def display_expression(adata, genes, *, cell_ids=None, batch_size=512):
    """Return log1p(CP10K) using the same 22,603-gene denominator for every frame."""
    panel = pd.read_csv(PANEL_PATH)['gene'].to_numpy(str)
    denominator_columns = adata.var_names.get_indexer(panel)
    marker_columns = adata.var_names.get_indexer(genes)
    if (denominator_columns < 0).any() or (marker_columns < 0).any():
        raise ValueError('The complete display panel and requested markers must be present')
    rows = np.arange(adata.n_obs) if cell_ids is None else adata.obs_names.get_indexer(cell_ids)
    if (rows < 0).any() or len(np.unique(rows)) != len(rows):
        raise ValueError('Display cells must be present once in the expression reference')
    # Read sequential blocks, preserving the requested cell order in the result.
    destination = np.full(adata.n_obs, -1, dtype=np.int64)
    destination[rows] = np.arange(len(rows))
    values = np.empty((len(rows), len(genes)), dtype=np.float32)
    for start in range(0, adata.n_obs, batch_size):
        stop = min(start + batch_size, adata.n_obs)
        selected = destination[start:stop] >= 0
        if not selected.any():
            continue
        x = adata.X[start:stop][selected]
        numer = x[:, marker_columns]
        numer = numer.toarray() if sparse.issparse(numer) else np.asarray(numer)
        denominator = x[:, denominator_columns].astype(np.float32)
        if sparse.issparse(denominator):
            denominator.sum_duplicates()
            np.expm1(denominator.data, out=denominator.data)
            total = np.asarray(denominator.sum(1, dtype=np.float64)).ravel()
        else:
            np.expm1(denominator, out=denominator)
            total = denominator.sum(1, dtype=np.float64)
        if not np.isfinite(total).all() or (total < 0).any():
            raise ValueError('Invalid display normalization total')
        scale = np.divide(10000., total, out=np.zeros_like(total), where=total > 0)
        block = np.log1p(np.expm1(numer) * scale[:, None]).astype(np.float32)
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError('Invalid normalized marker expression')
        values[destination[start:stop][selected]] = block
    return values


def observed_display_expression(adata, genes):
    """Use the unfiltered source gene panel while retaining the tutorial's QC cell IDs."""
    import anndata as ad
    original = adata.uns.get('spatialt_source_qc', {}).get('source_h5ad')
    if original is None:
        return display_expression(adata, genes)
    reference = ad.read_h5ad(original, backed='r')
    try:
        return display_expression(reference, genes, cell_ids=adata.obs_names)
    finally:
        reference.file.close()


def normalization_provenance():
    """Describe the frozen display panel without changing model outputs."""
    return dict(gene_panel=str(PANEL_PATH), genes=22603,
                sha256=hashlib.sha256(PANEL_PATH.read_bytes()).hexdigest(),
                expression='log1p(10000 * expm1(X_marker) / sum_panel(expm1(X)))',
                model_outputs_modified=False)
