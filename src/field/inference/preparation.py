"""Prepare an independent source using the shared QC, ROI and encoder functions."""
from collections.abc import Mapping
from pathlib import Path

from ..common.io import dump_json, sha256


def prepare_source(source_h5ad, output_dir, *, min_genes=60, min_cells=60,
                   roi=None, encoder=None):
    """Prepare one source without using a paired target, ICPC labels or paired selection."""
    import anndata as ad
    from ..data_preprocessing import filter_source, select_tissue_roi

    for name, value in (('roi', roi), ('encoder', encoder)):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f'{name} must be a keyword mapping or None')
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    source = Path(source_h5ad).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output.mkdir(parents=True)
    qc = filter_source(source, output / 'source_qc.h5ad', min_genes=min_genes, min_cells=min_cells)
    data = ad.read_h5ad(qc)
    metadata = dict(other_section_used_for_selection=False, paired_ICPC_used=False,
                    paired_label1_used=False, source_sha256=sha256(source), roi_used=roi is not None)
    if roi is not None:
        result = select_tissue_roi(data, **roi)
        data = data[result.selected_rows].copy()
        data.uns['spatialt_source_roi'] = result.metadata
        result.components.to_csv(output / 'roi_components.csv', index=False)
    data.uns['independent_test_preparation'] = metadata
    prepared = output / 'source.h5ad'
    data.write_h5ad(prepared, compression='gzip')
    del data
    paths = dict(source_h5ad=str(prepared), source_qc_h5ad=str(qc))
    if encoder is not None:
        from ..encoder import embed_source
        paths['source_cache'] = str(embed_source(prepared, output / 'source_encoded.npz', **encoder))
    dump_json(output / 'PREPARATION.json', dict(status='COMPLETE', **paths, **metadata), overwrite=False)
    return paths
