"""Validate curated pairs, inherit splits, and apply recorded spatial transforms."""

from pathlib import Path


def _frame(value):
    """Read a CSV or copy a DataFrame without changing the supplied table."""
    import pandas as pd

    if isinstance(value, (str, Path)):
        return pd.read_csv(value, dtype=str, keep_default_na=False)
    return value.copy()


def _ids(values, name):
    """Require nonmissing, nonempty, single-line IDs without surrounding whitespace."""
    if values.isna().any():
        raise ValueError(f"{name} contains missing IDs")
    values = values.astype(str)
    if values.str.strip().eq("").any() or values.str.contains(r"[\r\n]", regex=True).any():
        raise ValueError(f"{name} must contain nonempty, single-line IDs")
    if values.ne(values.str.strip()).any():
        raise ValueError(f"{name} must not contain surrounding whitespace")
    return values


def _require_boolean(value, name):
    """Reject truthy nonboolean values used as configuration flags."""
    import numpy as np

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")


def validate_pair_manifest(manifest, *, available_slices=None, require_one_to_one=False):
    """Validate curated pairs and optional within-transition one-to-one constraints."""
    _require_boolean(require_one_to_one, "require_one_to_one")
    frame = _frame(manifest)
    required = {"pair_id", "source_sample", "target_sample"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Pair manifest lacks {sorted(required - set(frame.columns))}")
    if frame.empty:
        raise ValueError("Pair manifest is empty")
    for name in required:
        frame[name] = _ids(frame[name], name)
    if frame.pair_id.duplicated().any():
        raise ValueError("pair_id must be unique")
    if frame.source_sample.eq(frame.target_sample).any():
        raise ValueError("A pair cannot use the same slice at both endpoints")
    if frame.duplicated(["source_sample", "target_sample"]).any():
        raise ValueError("Duplicate source/target pairs")
    if "split" in frame and not frame.split.isin(["train", "val", "test"]).all():
        raise ValueError("split must be train, val, or test")
    if available_slices is not None:
        unknown = (
            set(frame.source_sample) | set(frame.target_sample)
        ) - set(map(str, available_slices))
        if unknown:
            raise ValueError(f"Unknown slices: {sorted(unknown)}")
    if require_one_to_one:
        if "transition" in frame:
            frame["transition"] = _ids(frame["transition"], "transition")
            groups = frame.groupby("transition", sort=False, dropna=False)
        else:
            groups = [(None, frame)]
        for transition, rows in groups:
            if rows.source_sample.duplicated().any() or rows.target_sample.duplicated().any():
                raise ValueError(f"Slices are reused within transition {transition!r}")
    return frame


def inherit_unit_splits(units, pairs, *, parent_column="pair_id"):
    """Attach fixed parent-pair splits and reject conflicting unit assignments."""
    parents = validate_pair_manifest(pairs)
    if "split" not in parents:
        raise ValueError("Parent pair manifest needs fixed split assignments")
    result = _frame(units)
    if parent_column not in result:
        raise ValueError(f"Units lack parent column {parent_column!r}")
    parent_ids = _ids(result[parent_column], parent_column)
    lookup = parents.set_index("pair_id").split
    expected = parent_ids.map(lookup)
    if expected.isna().any():
        unknown = sorted(set(parent_ids[expected.isna()]))
        raise ValueError(f"Units refer to unknown parent pairs: {unknown}")
    if "split" in result and not result.split.eq(expected).fillna(False).all():
        raise ValueError("Unit split conflicts with its parent pair")
    result["split"] = expected
    return result


def audit_slice_split_overlap(pairs):
    """Report slices shared across pair splits, counting both endpoints."""
    import pandas as pd

    frame = validate_pair_manifest(pairs)
    if "split" not in frame:
        raise ValueError("Pair manifest needs split assignments")
    records = []
    for row in frame.itertuples(index=False):
        for endpoint in ("source_sample", "target_sample"):
            records.append({
                "slice_id": getattr(row, endpoint),
                "split": row.split,
                "pair_id": row.pair_id,
                "endpoint": endpoint,
            })
    long = pd.DataFrame(records)
    overlaps = long.groupby("slice_id").split.nunique()
    return long[long.slice_id.isin(overlaps[overlaps > 1].index)].reset_index(drop=True)


def apply_spatial_transform(
    adata,
    matrix,
    *,
    input_key="spatial",
    output_key="spatial_aligned",
    copy=True,
    description="curated orientation",
):
    """Apply a recorded 2D affine transform to a new key, preserving original data."""
    import numpy as np

    _require_boolean(copy, "copy")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Cell and gene IDs must be unique")
    if input_key not in adata.obsm:
        raise KeyError(input_key)
    if output_key == input_key or output_key in adata.obsm:
        raise ValueError("output_key must be a new key; original coordinates are preserved")
    xy = np.asarray(adata.obsm[input_key])
    transform = np.array(matrix, dtype=float, copy=True)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite N×2 spatial coordinates")
    if (
        transform.shape != (3, 3)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[2], [0, 0, 1])
    ):
        raise ValueError("matrix must be a finite 3×3 affine transform")
    if abs(np.linalg.det(transform[:2, :2])) < 1e-12:
        raise ValueError("Affine transform must be invertible")
    key = f"spatialt_transform_{output_key}"
    if key in adata.uns:
        raise ValueError(f"Transform metadata {key!r} already exists")
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = (np.column_stack([xy, np.ones(len(xy))]) @ transform.T)[:, :2]
    if not np.isfinite(transformed).all():
        raise ValueError("Affine transform produced nonfinite coordinates")
    result = adata.copy() if copy else adata
    result.obsm[output_key] = transformed
    result.uns[key] = {
        "input_key": input_key,
        "output_key": output_key,
        "matrix": transform,
        "description": str(description),
        "coordinate_convention": "column_homogeneous_xy",
        "registration_inferred": False,
    }
    return result
