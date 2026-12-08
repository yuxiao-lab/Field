"""Source-only quality control before embedding and forecasting."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def filter_source(source_path, output_path, *, min_genes=60, min_cells=60):
    """Filter source cells, then genes, and return the saved H5AD path.

    Use X > 0 and one pass per axis; evaluate genes on retained cells.
    Preserve expression values and spatial coordinates.
    """
    import anndata as ad
    import numpy as np

    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in (min_genes, min_cells)
    ):
        raise TypeError("min_genes and min_cells must be integers, not booleans")
    if min_genes < 1 or min_cells < 1:
        raise ValueError("min_genes and min_cells must be positive")

    source_path = Path(source_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    metadata_path = output_path.with_suffix(".qc.json")
    if output_path.exists() or metadata_path.exists():
        raise FileExistsError(output_path)

    source = ad.read_h5ad(source_path)
    if not source.obs_names.is_unique or not source.var_names.is_unique:
        raise ValueError("Source cell and gene names must be unique")
    before = list(map(int, source.shape))
    detected_per_cell = np.asarray((source.X > 0).sum(axis=1)).reshape(-1)
    cells = np.flatnonzero(detected_per_cell >= min_genes)
    detected_per_gene = np.asarray((source.X[cells] > 0).sum(axis=0)).reshape(-1)
    genes = np.flatnonzero(detected_per_gene >= min_cells)
    if not len(cells) or not len(genes):
        raise ValueError("No cells or genes remain after source QC")

    retained = source[cells, genes].copy()
    # Scanpy stores pre-subsetting detection counts on the corresponding axes.
    retained.obs["n_genes"] = detected_per_cell[cells]
    retained.var["n_cells"] = detected_per_gene[genes]
    audit = {
        "source_h5ad": str(source_path),
        "output_h5ad": str(output_path),
        "shape_before": before,
        "shape_after": list(map(int, retained.shape)),
        "min_genes": min_genes,
        "min_cells": min_cells,
        "detection_matrix": "X > 0",
        "filter_order": "cells_then_genes",
        "second_cell_pass": False,
        "gene_filter_population": "retained_T1_cells_only",
        "target_T2_used": False,
        "renormalized": False,
        "values_and_coordinates_preserved": True,
        "removed_cells": before[0] - retained.n_obs,
        "removed_genes": before[1] - retained.n_vars,
        "retained_cell_ids_sha256": hashlib.sha256(
            "\n".join(retained.obs_names).encode()
        ).hexdigest(),
        "retained_gene_names_sha256": hashlib.sha256(
            "\n".join(retained.var_names).encode()
        ).hexdigest(),
    }
    retained.uns["spatialt_source_qc"] = audit
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".source-qc-") as tmp:
        temporary = Path(tmp) / "source.h5ad"
        temporary_metadata = Path(tmp) / "source.qc.json"
        retained.write_h5ad(temporary, compression="gzip")
        temporary_metadata.write_text(json.dumps(audit, indent=2) + "\n")
        # Hard links refuse overwrites; undo this H5AD if metadata publication fails.
        os.link(temporary, output_path)
        try:
            os.link(temporary_metadata, metadata_path)
        except OSError:
            output_path.unlink()
            raise

    print(
        f"[source QC] {tuple(before)} -> {retained.shape}; "
        f"cells >= {min_genes} genes, genes >= {min_cells} cells",
        flush=True,
    )
    return output_path
