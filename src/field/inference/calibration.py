"""Apply deterministic target-free coordinate calibration and publish a new H5AD."""

from __future__ import annotations

from ..common.io import sha256 as _sha256

import os
import tempfile
from numbers import Integral, Real
from ..common.io import dump_json
from pathlib import Path
from typing import Any

from .calibration_core import (
    ALGORITHM,
    calibrate_exact_duplicates,
    nearest_neighbor_summary,
    ods16_occupancy_signature,
    rms_radius,
)




def calibrate_prediction(
    prediction: Any,
    *,
    output_path: str | Path | None = None,
    spatial_key: str = "spatial",
    alpha: float = 0.0625,
    neighbors: int = 8,
    anisotropy_floor: float = 0.35,
    require_no_exact_overlap: bool = False,
    require_ods16_occupancy_preserved: bool = False,
) -> Any:
    """Calibrate a copy without changing expression, growth or cell order."""
    import anndata as ad
    import numpy as np

    if not isinstance(spatial_key, str) or not spatial_key.strip():
        raise ValueError('spatial_key must be a nonempty string')
    if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, Integral) or neighbors < 2:
        raise ValueError('neighbors must be an integer >= 2')
    for name, value in (('alpha', alpha), ('anisotropy_floor', anisotropy_floor)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be finite and numeric')
    for name, value in (('require_no_exact_overlap', require_no_exact_overlap),
                        ('require_ods16_occupancy_preserved', require_ods16_occupancy_preserved)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    alpha, anisotropy_floor, neighbors = float(alpha), float(anisotropy_floor), int(neighbors)
    require_no_exact_overlap = bool(require_no_exact_overlap)
    require_ods16_occupancy_preserved = bool(require_ods16_occupancy_preserved)
    source_path: Path | None = None
    if isinstance(prediction, (str, Path)):
        source_path = Path(prediction).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        destination = (Path(output_path).expanduser().resolve()
                       if output_path is not None
                       else source_path.with_name(source_path.stem + "_ca.h5ad"))
        if destination == source_path:
            raise ValueError("CA output must differ from the input H5AD")
        if destination.exists():
            raise FileExistsError(destination)
        data = ad.read_h5ad(source_path)
    elif isinstance(prediction, ad.AnnData):
        data = prediction.to_memory() if prediction.isbacked else prediction.copy()
        destination = (Path(output_path).expanduser().resolve()
                       if output_path is not None else None)
        if destination is not None and destination.exists():
            raise FileExistsError(destination)
    else:
        raise TypeError("prediction must be an H5AD path or AnnData object")

    if destination is not None and destination.with_suffix('.calibration_audit.json').exists():
        raise FileExistsError(destination.with_suffix('.calibration_audit.json'))
    if spatial_key not in data.obsm:
        raise KeyError(f"Missing obsm[{spatial_key!r}] coordinates")
    coordinates = np.asarray(data.obsm[spatial_key])
    if coordinates.dtype.kind not in 'fiu':
        raise ValueError('Coordinates must contain real numeric values')
    raw = np.asarray(coordinates, dtype=np.float64)
    calibrated, metadata, audit = calibrate_exact_duplicates(
        raw, alpha=alpha, neighbors=neighbors,
        anisotropy_floor=anisotropy_floor,
    )
    stored = calibrated.astype(np.float32)
    stored_xy = stored[:, :2].astype(np.float64)
    audit.update(nearest_neighbor_summary(stored_xy, "stored"))
    occupancy_preserved = bool(
        ods16_occupancy_signature(raw[:, :2])
        == ods16_occupancy_signature(stored_xy)
    )
    audit["ods16_occupancy_signature_preserved_after_float32"] = occupancy_preserved
    if require_no_exact_overlap and audit["stored_exact_overlap_fraction"] > 0:
        raise RuntimeError("float32 CA output still contains exact overlaps")
    if require_ods16_occupancy_preserved and not occupancy_preserved:
        raise RuntimeError("CA changes the prediction ODS16 occupancy signature")
    audit["stored_global_rms_radius_ratio"] = float(
        rms_radius(stored_xy) / max(rms_radius(raw[:, :2]), 1e-12)
    )
    raw_covariance = np.cov(raw[:, :2], rowvar=False, bias=True)
    stored_covariance = np.cov(stored_xy, rowvar=False, bias=True)
    audit["stored_covariance_relative_frobenius_change"] = float(
        np.linalg.norm(stored_covariance - raw_covariance)
        / max(np.linalg.norm(raw_covariance), 1e-12)
    )

    data.obsm[f"{spatial_key}_raw"] = raw.astype(np.float32)
    data.obsm[spatial_key] = stored
    data.obsm["spatial_calibration_offset"] = metadata["offset"].astype(np.float32)
    data.obs["calibration_group_id"] = metadata["group_id"]
    data.obs["calibration_clone_rank"] = metadata["clone_rank"]
    data.obs["calibration_clone_count"] = metadata["clone_count"]
    provenance = {
        "algorithm": ALGORITHM,
        "training_performed": False,
        "target_T2_used": False,
        "changes_expression": False,
        "changes_growth": False,
        "changes_only_exact_duplicate_groups": True,
        "input": str(source_path) if source_path is not None else "<in_memory>",
        "input_sha256": _sha256(source_path) if source_path is not None else "",
        "parameters": {
            "alpha": alpha, "neighbors": neighbors,
            "anisotropy_floor": anisotropy_floor,
            "spatial_key": spatial_key,
        },
        "hard_qa": {
            "require_no_exact_overlap": require_no_exact_overlap,
            "require_ods16_occupancy_preserved": require_ods16_occupancy_preserved,
            "passed": True,
        },
        "audit": audit,
    }
    data.uns["deterministic_deoverlap_calibration"] = provenance
    if destination is None:
        return data
    destination.parent.mkdir(parents=True, exist_ok=True)
    audit_path = destination.with_suffix('.calibration_audit.json')
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.' + destination.name + '.',
                                     suffix='.tmp.h5ad', delete=False) as stream:
        temporary = Path(stream.name)
    published = False
    try:
        data.write_h5ad(temporary, compression='gzip')
        os.link(temporary, destination)
        published = True
        dump_json(audit_path, provenance, overwrite=False)
    except BaseException:
        if published and destination.exists() and os.path.samefile(temporary, destination):
            destination.unlink()
        raise
    finally:
        temporary.unlink(missing_ok=True)
    return destination
