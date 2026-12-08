"""Build reusable truth-only references for nine-metric AnnData or H5AD evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .scoring import KEYS as METRIC_KEYS


@dataclass(frozen=True)
class EvaluationReference:
    """Reuse one T1/T2-only reference across predictions for the same biological pair."""

    pair_key: str
    genes: Any
    source_x: Any
    target_x: Any
    target_xy: Any
    main_anchor: dict[str, Any]
    nfs_anchor: dict[str, Any]
    truth_up: Any
    truth_down: Any
    floor: dict[str, float]
    ceiling: dict[str, float]
    cell_cap: int
    min_genes: int
    min_cells: int
    n_source_total: int
    n_target_total: int
    reference_kind: str = "new_truth_only"
    sampling_key: str | None = None
    population_definition: str = "complete supplied H5AD before internal QC/sampling"
    source_provenance: dict | None = None


def _validate_integer(name: str, value: Any, *, minimum: int) -> None:
    """Reject fractional and boolean counts before they affect sampling or scores."""
    from numbers import Integral

    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_reference(reference: EvaluationReference) -> None:
    """Check reference shapes, numeric values and index identities without refitting."""
    import numpy as np

    if not isinstance(reference, EvaluationReference):
        raise TypeError("Expected an EvaluationReference")
    for name in ("pair_key", "population_definition", "reference_kind"):
        value = getattr(reference, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Reference {name} must be a nonempty string")
    if reference.sampling_key is not None and (
            not isinstance(reference.sampling_key, str) or not reference.sampling_key.strip()):
        raise ValueError("Reference sampling_key must be a nonempty string")
    for name, minimum in (("cell_cap", 16), ("min_genes", 0), ("min_cells", 0),
                          ("n_source_total", 1), ("n_target_total", 1)):
        _validate_integer(name, getattr(reference, name), minimum=minimum)

    def array(name, value, shape):
        if not isinstance(value, np.ndarray) and shape:
            raise ValueError(f"Reference {name} must be a NumPy array")
        values = np.asarray(value)
        if (values.ndim != len(shape)
                or any(size is not None and actual != size for actual, size in zip(values.shape, shape))
                or values.dtype.kind not in "biuf" or (not shape and values.dtype.kind == "b")):
            raise ValueError(f"Reference {name} has invalid numeric shape or dtype")
        blocks = (values[start:start + 1024] for start in range(0, len(values), 1024)) if shape else (values,)
        if any(not np.isfinite(block).all() for block in blocks):
            raise ValueError(f"Reference {name} must contain finite values")
        return values

    def indices(name, value, upper, *, empty=False, unique=False):
        values = array(name, value, (None,))
        if (values.dtype.kind not in "iu" or (not empty and not len(values))
                or np.any(values < 0) or np.any(values >= upper)
                or (unique and len(np.unique(values)) != len(values))):
            raise ValueError(f"Reference {name} must contain valid integer indices")
        return values

    genes = np.asarray(reference.genes)
    if (not isinstance(reference.genes, np.ndarray) or genes.ndim != 1 or len(genes) < 2
            or genes.dtype.kind not in "US" or any(not str(gene).strip() for gene in genes)
            or len(np.unique(genes)) != len(genes)):
        raise ValueError("Reference genes must be a unique nonempty string vector with at least two genes")
    n_genes = len(genes)
    for name, total in (("source_x", reference.n_source_total), ("target_x", reference.n_target_total)):
        values = array(name, getattr(reference, name), (None, n_genes))
        if not 16 <= len(values) <= total:
            raise ValueError(f"Reference {name} sample size must be >=16 and within its full population")
        if any(np.any(values[start:start + 1024] < 0) for start in range(0, len(values), 1024)):
            raise ValueError(f"Reference {name} must be nonnegative")
    n_target = len(reference.target_x)
    target_xy = array("target_xy", reference.target_xy, (n_target, 2))
    up = indices("truth_up", reference.truth_up, n_genes, empty=True, unique=True)
    down = indices("truth_down", reference.truth_down, n_genes, empty=True, unique=True)
    if np.intersect1d(up, down).size:
        raise ValueError("Reference truth_up and truth_down must be disjoint")

    for prefix, anchor in (("main_anchor", reference.main_anchor), ("nfs_anchor", reference.nfs_anchor)):
        if not isinstance(anchor, dict):
            raise ValueError(f"Reference {prefix} must be a mapping")
        required = {"pca_mean", "pca_components", "anchor_seed"}
        required |= ({"target_features", "mmd_gamma", "nfs_target", "nfs_gamma", "target_distances",
                      "target_xy", "target_radius", "css_left", "css_right"}
                     if prefix == "main_anchor" else {"target_nb", "gamma"})
        if not required <= anchor.keys():
            raise ValueError(f"Reference {prefix} is missing fields: {sorted(required - anchor.keys())}")
        array(f"{prefix}.pca_mean", anchor["pca_mean"], (n_genes,))
        components = array(f"{prefix}.pca_components", anchor["pca_components"], (None, n_genes))
        if not 1 <= len(components) <= n_genes:
            raise ValueError(f"Reference {prefix}.pca_components has invalid component count")
        anchor_seed = array(f"{prefix}.anchor_seed", anchor["anchor_seed"], ())
        _validate_integer(f"{prefix}.anchor_seed", anchor_seed.item(), minimum=0)
        for name in (("mmd_gamma", "nfs_gamma", "target_radius") if prefix == "main_anchor" else ("gamma",)):
            if array(f"{prefix}.{name}", anchor[name], ()) <= 0:
                raise ValueError(f"Reference {prefix}.{name} must be positive")
        if "target_xy" in anchor:
            anchored_xy = array(f"{prefix}.target_xy", anchor["target_xy"], (n_target, 2))
            if not np.array_equal(anchored_xy, target_xy):
                raise ValueError(f"Reference {prefix}.target_xy differs from truth coordinates")
        feature_names = (("target_features", len(components)), ("nfs_target", n_genes)) if prefix == "main_anchor" else (("target_nb", len(components)),)
        for name, width in feature_names:
            features = array(f"{prefix}.{name}", anchor[name], (None, width))
            if not 2 <= len(features) <= n_target:
                raise ValueError(f"Reference {prefix}.{name} has invalid sample count")
        for name, feature_name in (("mmd_indices", "target_features"), ("nfs_centers", "nfs_target" if prefix == "main_anchor" else "target_nb")):
            if name in anchor:
                selected = indices(f"{prefix}.{name}", anchor[name], n_target, unique=True)
                if feature_name not in anchor or len(selected) != len(anchor[feature_name]):
                    raise ValueError(f"Reference {prefix}.{name} differs from feature sample count")
        if prefix == "main_anchor":
            left = indices("main_anchor.css_left", anchor["css_left"], n_genes)
            right = indices("main_anchor.css_right", anchor["css_right"], n_genes)
            if left.shape != right.shape or np.any(left == right):
                raise ValueError("Reference CSS gene-pair indices must be paired and distinct")
            distances = array("main_anchor.target_distances", anchor["target_distances"], (None,))
            if not len(distances) or np.any(distances < 0):
                raise ValueError("Reference target distances must be nonempty and nonnegative")
            for name in ("distance_left", "distance_right"):
                if name in anchor and len(indices(f"main_anchor.{name}", anchor[name], n_target)) != len(distances):
                    raise ValueError("Reference distance indices differ from target distance count")
    for name in ("floor", "ceiling"):
        values = getattr(reference, name)
        if not isinstance(values, dict) or not set(METRIC_KEYS.values()) <= values.keys():
            raise ValueError(f"Reference {name} must contain all eight metric keys")
        for key in METRIC_KEYS.values():
            array(f"{name}.{key}", values[key], ())


@contextmanager
def _open_adata(value: Any) -> Iterator[tuple[Any, Any]]:
    import anndata as ad
    import h5py

    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        adata = ad.read_h5ad(path, backed="r")
        try:
            with h5py.File(path, "r") as handle:
                yield adata, handle
        finally:
            adata.file.close()
    elif isinstance(value, ad.AnnData):
        yield value, None
    else:
        raise TypeError("Expected an AnnData object or an H5AD path")


def _block(adata: Any, handle: Any, rows: Any) -> Any:
    import numpy as np
    from scipy import sparse
    from . import _engine as engine

    if handle is not None:
        node = handle["X"]
        dtype = node.dtype if hasattr(node, "dtype") else node["data"].dtype
        if dtype.kind not in "biuf":
            raise ValueError("Expression must contain real numeric values")
        values = engine.slice_x(node, rows)
    else:
        values = adata.X[rows]
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    if values.dtype.kind not in "biuf":
        raise ValueError("Expression must contain real numeric values")
    return values


def _qc(adata: Any, handle: Any, min_genes: int, min_cells: int) -> tuple[Any, Any]:
    """Cells-first X>0 QC, identical to the selected strict protocol."""
    import numpy as np

    if len(set(map(str, adata.var_names))) != adata.n_vars:
        raise ValueError("Duplicate gene names are not supported")
    cell_counts = np.zeros(adata.n_obs, dtype=np.int64)
    gene_counts = np.zeros(adata.n_vars, dtype=np.int64)
    for start in range(0, adata.n_obs, 1024):
        stop = min(start + 1024, adata.n_obs)
        values = _block(adata, handle, np.arange(start, stop))
        if not np.isfinite(values).all():
            raise ValueError("Non-finite expression before QC")
        positive = values > 0
        counts = np.asarray(positive.sum(axis=1)).ravel()
        cell_counts[start:stop] = counts
        gene_counts += np.asarray(positive[counts >= min_genes].sum(axis=0)).ravel()
    cells = np.flatnonzero(cell_counts >= min_genes)
    genes = np.asarray(adata.var_names, dtype=str)[gene_counts >= min_cells]
    if len(cells) < 64 or len(genes) < 2:
        raise ValueError("Fewer than 64 QC cells or 2 QC genes remain")
    return cells, genes


def _read(
    adata: Any, handle: Any, rows: Any, genes: Any,
    *, spatial_key: str, label_key: str | None = None,
) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    if len(set(map(str, adata.var_names))) != adata.n_vars:
        raise ValueError("Duplicate gene names are not supported")
    lookup = {str(name): i for i, name in enumerate(adata.var_names)}
    available = np.asarray([str(gene) in lookup for gene in genes], dtype=bool)
    columns = np.asarray([lookup[str(gene)] for gene in genes[available]], dtype=np.int64)
    values = _block(adata, handle, rows)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite expression before clipping")
    expression = np.zeros((len(rows), len(genes)), dtype=np.float32)
    expression[:, available] = np.maximum(values[:, columns], 0).astype(np.float32)
    if spatial_key not in adata.obsm:
        raise KeyError(f"Missing obsm[{spatial_key!r}] spatial coordinates")
    coordinates = np.asarray(adata.obsm[spatial_key])
    if coordinates.ndim != 2 or coordinates.shape[0] != adata.n_obs or coordinates.shape[1] < 2:
        raise ValueError("Spatial coordinates must have at least two columns")
    if coordinates.dtype.kind not in "biuf":
        raise ValueError("Spatial coordinates must be real numeric values")
    xy = np.asarray(coordinates[rows, :2], dtype=np.float32)
    labels = (adata.obs[label_key].astype(str).to_numpy()[rows]
              if label_key is not None and label_key in adata.obs
              else np.repeat("all", len(rows)))
    if not np.isfinite(expression).all() or not np.isfinite(xy).all():
        raise ValueError("Non-finite expression or spatial coordinates")
    return expression, xy, available, labels


def _retained_nfs_raw(x: Any, xy: Any, anchor: dict[str, Any]) -> float:
    import numpy as np
    from . import _nfs as retained_nfs
    from . import _engine as engine

    features = ((x - anchor["pca_mean"]) @ anchor["pca_components"].T).astype(np.float32)
    centers = engine.choose(
        len(x), 2000,
        np.random.default_rng(int(anchor["anchor_seed"]) + 11),
    )
    neighborhoods = engine.nb(features, xy, centers)
    return retained_nfs.mmd(neighborhoods, anchor["target_nb"], float(anchor["gamma"]))


def build_evaluation_reference(
    source: Any,
    target: Any,
    *,
    pair_key: str = "user_pair",
    spatial_key: str = "spatial",
    label_key: str = "manual_filter_cluster",
    cell_cap: int = 15000,
    min_genes: int = 60,
    min_cells: int = 60,
) -> EvaluationReference:
    """Build a new T1/T2-only reference, distinct from historical frozen artifacts."""
    import numpy as np
    from scipy.spatial.distance import cdist
    from . import _metrics as metrics
    from . import _nfs as retained_nfs
    from . import _engine as engine

    if not isinstance(pair_key, str) or not pair_key.strip():
        raise ValueError("pair_key must be a nonempty string")
    _validate_integer("cell_cap", cell_cap, minimum=64)
    _validate_integer("min_genes", min_genes, minimum=0)
    _validate_integer("min_cells", min_cells, minimum=0)
    with _open_adata(source) as (sdata, sh), _open_adata(target) as (tdata, th):
        source_cells, source_genes = _qc(sdata, sh, min_genes, min_cells)
        target_cells, target_genes = _qc(tdata, th, min_genes, min_cells)
        genes = np.asarray(sorted(set(source_genes) & set(target_genes)), dtype=str)
        if len(genes) < 2:
            raise ValueError("T1/T2 have fewer than two shared QC genes")
        source_rows = source_cells[engine.choose(
            len(source_cells), cell_cap,
            np.random.default_rng(engine.seed(pair_key + "source")),
        )]
        target_rows = target_cells[engine.choose(
            len(target_cells), cell_cap,
            np.random.default_rng(engine.seed(pair_key + "target")),
        )]
        source_x, source_xy, _, _ = _read(
            sdata, sh, source_rows, genes, spatial_key=spatial_key,
        )
        target_x, target_xy, _, target_labels = _read(
            tdata, th, target_rows, genes, spatial_key=spatial_key,
            label_key=label_key,
        )
        n_source_total, n_target_total = sdata.n_obs, tdata.n_obs

    pair_rng = np.random.default_rng(engine.seed(pair_key + "CSS"))
    n_pairs = min(20000, len(genes) * (len(genes) - 1))
    left = pair_rng.integers(0, len(genes), size=n_pairs)
    right = pair_rng.integers(0, len(genes) - 1, size=n_pairs)
    right += right >= left
    main = engine.anchor(
        metrics, target_x, target_xy, engine.seed(pair_key + "main"),
        (left, right),
    )
    truth_up, truth_down = engine.truth_stats(metrics, target_x, source_x)
    available = np.ones(len(genes), dtype=bool)
    floor = engine.raw(
        metrics, source_x, source_xy, target_x, source_x,
        main, truth_up, truth_down, available,
    )
    target_projected = ((target_x - main["pca_mean"])
                        @ main["pca_components"].T).astype(np.float32)
    target_nb = engine.nb(target_projected, target_xy, main["nfs_centers"])
    distances = cdist(target_nb, target_nb, "sqeuclidean")
    upper = distances[np.triu_indices(len(target_nb), 1)]
    positive = upper[upper > 0]
    if not len(positive):
        raise ValueError("T2 neighborhood features are degenerate; NFS reference is undefined")
    gamma = 1 / max(float(np.median(positive)), 1e-12)
    nfs_anchor = {
        "pca_mean": main["pca_mean"],
        "pca_components": main["pca_components"],
        "target_nb": target_nb,
        "gamma": gamma,
        "anchor_seed": int(main["anchor_seed"]),
    }
    floor["occupancy_dice"] = metrics.occupancy_dice_2d(
        source_xy, target_xy, grid_size=64,
    )
    floor["neighborhood_mmd"] = _retained_nfs_raw(
        source_x, source_xy, nfs_anchor,
    )

    ceiling_runs: list[dict[str, float]] = []
    split_rng = np.random.default_rng(engine.seed(pair_key + "ceiling"))
    for repeat in range(5):
        first, second = metrics.target_halves(target_labels, split_rng)
        split_seed = engine.seed(pair_key + f"ceiling{repeat}")
        split_anchor = engine.anchor(
            metrics, target_x[second], target_xy[second], split_seed,
            (left, right),
        )
        split_up, split_down = engine.truth_stats(
            metrics, target_x[second], source_x,
        )
        values = engine.raw(
            metrics, target_x[first], target_xy[first],
            target_x[second], source_x, split_anchor,
            split_up, split_down, available,
        )
        values["occupancy_dice"] = metrics.occupancy_dice_2d(
            target_xy[first], target_xy[second], grid_size=64,
        )
        first_centers = engine.choose(
            len(first), 2000, np.random.default_rng(split_seed + 11),
        )
        second_centers = engine.choose(
            len(second), 2000, np.random.default_rng(split_seed + 21),
        )
        first_nb = engine.nb(target_projected[first], target_xy[first], first_centers)
        second_nb = engine.nb(target_projected[second], target_xy[second], second_centers)
        values["neighborhood_mmd"] = retained_nfs.mmd(first_nb, second_nb, gamma)
        ceiling_runs.append(values)
    ceiling = {
        key: float(np.mean([run[key] for run in ceiling_runs]))
        for key in METRIC_KEYS.values()
    }
    return EvaluationReference(
        pair_key=pair_key, genes=genes, source_x=source_x, target_x=target_x,
        target_xy=target_xy, main_anchor=main, nfs_anchor=nfs_anchor,
        truth_up=truth_up, truth_down=truth_down,
        floor=floor, ceiling=ceiling, cell_cap=cell_cap,
        min_genes=min_genes, min_cells=min_cells,
        n_source_total=n_source_total, n_target_total=n_target_total,
    )

