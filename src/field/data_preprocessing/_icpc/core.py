import os
import json
import re
import gc
from pathlib import Path
from itertools import permutations
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple, Optional
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
from scipy import sparse

try:
    import scanpy.external as sce
except Exception:
    sce = None

try:
    from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match
    from scSLAT.viz import hist
except Exception:
    Cal_Spatial_Net = load_anndatas = run_SLAT = spatial_match = hist = None

@dataclass
class IterativeSLATConfig:
    co_key: str = "co_leiden_r0_8"
    feature_key: str = "DPCA"
    sample_key: str = "sample"
    spatial_key: str = "spatial"
    resolution: float = 0.8
    resolutions: Sequence[float] = field(default_factory=lambda: [0.8])
    n_top_genes: int = 2000
    n_pcs: int = 30
    neighbors_within_batch: int = 5
    use_bbknn: bool = True
    normal_n_neighbors: int = 15
    slat_k_cutoff: int = 10
    final_projection_k_cutoff: int = 20
    final_projection_lgcn_layer: int = 4
    # Per-side minimum for optional final-other projection, independent of iteration stop.
    min_final_projection_cells: int = 200
    quality_cutoff: float = 0.1
    quality_quantile: Optional[float] = None
    distance_quantile: float = 0.95
    distance_quantile_on_all_cells: bool = False
    min_genes_qc: Optional[int] = None
    min_cells_qc: Optional[int] = None
    # Step1 support controls stopping; max_iter is an optional safety cap.
    max_iter: Optional[int] = None
    min_remaining_cells_stop: Optional[int] = None
    min_remaining_cells_per_sample_stop: Optional[int] = None
    step1_match_stop_ratio: float = 0.10
    stop_when_step1_match_below_cutoff: bool = True
    accept_low_step1_round_stable_cells: bool = False
    stop_if_no_new_stable: bool = True
    strict_quality: bool = True
    strict_distance: bool = False
    save_plots: bool = True
    save_intermediate: bool = True
    overwrite: bool = True

def safe_res_name(res: float) -> str:
    return str(res).replace(".", "_")

def get_count_matrix(adata):
    if "count" in adata.layers:
        return adata.layers["count"].copy()
    if "counts" in adata.layers:
        return adata.layers["counts"].copy()
    if "raw_input" in adata.layers:
        return adata.layers["raw_input"].copy()
    return adata.X.copy()


def _nonzero_count(matrix, axis: int) -> np.ndarray:
    if sparse.issparse(matrix) and not getattr(matrix, "has_canonical_format", True):
        # Sparse comparisons can merge duplicate entries in place.
        matrix = matrix.copy()
    return np.asarray((matrix != 0).sum(axis=axis)).ravel()

def apply_pre_iteration_qc(
    adatas: Dict[str, ad.AnnData],
    out_root: str,
    cfg: IterativeSLATConfig,
) -> Tuple[Dict[str, ad.AnnData], Dict[str, pd.DataFrame], pd.DataFrame]:
    """Apply optional cell/gene QC once before the first iteration."""
    if cfg.min_genes_qc is None and cfg.min_cells_qc is None:
        return adatas, {sample: pd.DataFrame() for sample in adatas}, pd.DataFrame()

    qc_dir = os.path.join(out_root, "qc")
    os.makedirs(qc_dir, exist_ok=True)
    filtered_adatas = {}
    qc_filtered_obs = {}
    rows = []

    for sample, x in adatas.items():
        y = x.copy()
        y.var_names_make_unique()
        n_obs_before = y.n_obs
        n_vars_before = y.n_vars

        counts = get_count_matrix(y)
        n_genes_by_cell = _nonzero_count(counts, axis=1)
        y.obs["pre_iteration_n_genes_by_counts"] = n_genes_by_cell
        y.obs["pre_iteration_min_genes_qc"] = (
            int(cfg.min_genes_qc) if cfg.min_genes_qc is not None else np.nan
        )

        if cfg.min_genes_qc is None:
            cell_pass = np.ones(y.n_obs, dtype=bool)
        else:
            cell_pass = n_genes_by_cell >= int(cfg.min_genes_qc)

        failed_obs = y.obs.loc[~cell_pass].copy()
        if not failed_obs.empty:
            failed_obs["pre_iteration_qc_status"] = "filtered"
            failed_obs["pre_iteration_qc_fail_reason"] = "min_genes_qc"
            failed_obs["final_label"] = "other"
            failed_obs["three_sample_filter_status"] = "other"

        y = y[cell_pass].copy()
        n_vars_after_min_cells = y.n_vars
        n_genes_removed = 0

        if cfg.min_cells_qc is not None and y.n_vars:
            counts_after_cells = get_count_matrix(y)
            n_cells_by_gene = _nonzero_count(counts_after_cells, axis=0)
            y.var["pre_iteration_n_cells_by_counts"] = n_cells_by_gene
            y.var["pre_iteration_min_cells_qc"] = int(cfg.min_cells_qc)
            gene_pass = n_cells_by_gene >= int(cfg.min_cells_qc)
            n_genes_removed = int((~gene_pass).sum())
            y = y[:, gene_pass].copy()
            n_vars_after_min_cells = y.n_vars

        y.obs["pre_iteration_qc_status"] = "passed"
        y.obs["pre_iteration_qc_fail_reason"] = ""
        ensure_spatial_numeric(y, spatial_key=cfg.spatial_key)
        filtered_adatas[sample] = y
        qc_filtered_obs[sample] = failed_obs

        rows.append(
            {
                "sample": sample,
                "min_genes_qc": cfg.min_genes_qc,
                "min_cells_qc": cfg.min_cells_qc,
                "n_cells_before_qc": int(n_obs_before),
                "n_cells_after_min_genes_qc": int(y.n_obs),
                "n_cells_filtered_min_genes_qc": int((~cell_pass).sum()),
                "n_genes_before_qc": int(n_vars_before),
                "n_genes_after_min_cells_qc": int(n_vars_after_min_cells),
                "n_genes_filtered_min_cells_qc": n_genes_removed,
            }
        )
        print(
            f"[pre-iteration QC] {sample}: cells {n_obs_before}->{y.n_obs} "
            f"(min_genes_qc={cfg.min_genes_qc}); genes {n_vars_before}->{n_vars_after_min_cells} "
            f"(min_cells_qc={cfg.min_cells_qc})"
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(qc_dir, "pre_iteration_qc_summary.csv"), index=False)
    return filtered_adatas, qc_filtered_obs, summary

def ensure_spatial_numeric(adata, spatial_key="spatial"):
    if spatial_key not in adata.obsm:
        raise KeyError(f"obsm['{spatial_key}'] not found")
    x = adata.obsm[spatial_key]
    if isinstance(x, pd.DataFrame):
        x = x.values
    adata.obsm[spatial_key] = np.ascontiguousarray(x).astype(float)
    return adata

def clear_slat_memory():
    """Release Python objects and common GPU memory pools between SLAT pairs."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    gc.collect()

def _sample_cache_filename(sample: str, iteration: int, suffix: str) -> str:
    return f"iter{iteration:02d}.{_plot_slug(sample)}.{suffix}.h5ad"

def _validate_sample_cache_names(samples: Sequence[str]) -> None:
    """Reject unsafe sample paths and names that would share a cache filename."""
    seen = {}
    for sample in samples:
        if (
            not isinstance(sample, str)
            or not sample
            or sample != sample.strip()
            or sample in {".", ".."}
            or re.search(r"[\x00-\x1f\x7f-\x9f/\\]", sample)
        ):
            raise ValueError(
                "Sample names must be non-empty strings without surrounding whitespace, "
                "path separators, control characters, or '.'/'..' path components"
            )
        slug = _plot_slug(sample)
        if slug in seen:
            raise ValueError(
                f"Sample names {seen[slug]!r} and {sample!r} produce the same cache name "
                f"{slug!r}; use names with distinct filename forms"
            )
        seen[slug] = sample

def save_clustered_adatas(adatas: Dict[str, ad.AnnData], out_dir: str, iteration: int) -> Dict[str, str]:
    """Persist co-clustered per-sample AnnData objects for memory-safe SLAT reloads."""
    _validate_sample_cache_names(adatas)
    cache_dir = os.path.join(out_dir, "clustered_adatas")
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for sample, x in adatas.items():
        path = os.path.join(cache_dir, _sample_cache_filename(sample, iteration, "after_coclustering"))
        x.write_h5ad(path)
        x.uns["_iter_clustered_h5ad_path"] = path
        paths[sample] = path
        print(f"[iter {iteration}] saved co-clustered adata for {sample}: {path}")
    return paths

def _clustered_cache_paths(adatas: Dict[str, ad.AnnData], out_dir: str, iteration: int) -> Dict[str, str]:
    """Return existing co-cluster cache paths, writing them if needed."""
    _validate_sample_cache_names(adatas)
    paths = {}
    missing = {}
    for sample, x in adatas.items():
        path = x.uns.get("_iter_clustered_h5ad_path") if hasattr(x, "uns") else None
        if path and os.path.exists(path):
            paths[sample] = path
        else:
            missing[sample] = x
    if missing:
        paths.update(save_clustered_adatas(missing, out_dir, iteration))
    return paths

def _plot_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))

def _save_spatial_plot(adata, color: str, outfile: str, title: Optional[str] = None, spot_size: float = 1):
    if color not in adata.obs.columns or "spatial" not in adata.obsm:
        return
    try:
        sc.pl.spatial(adata, color=color, spot_size=spot_size, title=title or color, show=False)
        plt.savefig(outfile, bbox_inches="tight")
        plt.close()
    except Exception as e:
        plt.close()
        print(f"[WARN] spatial plot failed for {color}: {e}")

def _save_umap_plot(adata, color: str, outfile: str, title: Optional[str] = None):
    if color not in adata.obs.columns or "X_umap" not in adata.obsm:
        return
    try:
        sc.pl.umap(adata, color=color, title=title or color, show=False)
        plt.savefig(outfile, bbox_inches="tight")
        plt.close()
    except Exception as e:
        plt.close()
        print(f"[WARN] UMAP plot failed for {color}: {e}")

def read_input_adatas(sample_files: Dict[str, str], spatial_key="spatial") -> Dict[str, ad.AnnData]:
    out = {}
    for sample, path in sample_files.items():
        x = sc.read_h5ad(path)
        x.obs_names_make_unique()
        x.obs["Sample"] = sample
        x.obs["_iter_original_obs_name"] = x.obs_names.astype(str)
        ensure_spatial_numeric(x, spatial_key=spatial_key)
        out[sample] = x
    return out

def run_bbknn_coclustering(adatas: Dict[str, ad.AnnData], out_dir: str, cfg: IterativeSLATConfig, iteration: int) -> Dict[str, ad.AnnData]:
    os.makedirs(out_dir, exist_ok=True)
    pieces = []
    for sample, x0 in adatas.items():
        x = x0.copy()
        x.obs_names_make_unique()
        x.obs["_iter_sample"] = sample
        x.obs["_iter_obs_name"] = x.obs_names.astype(str)
        x.obs["_iter_join_key"] = [f"iter{iteration}|{sample}|{i}" for i in x.obs_names.astype(str)]
        x.obs_names = x.obs["_iter_join_key"].astype(str).tolist()
        pieces.append(x)
    merged = ad.concat(pieces, join="inner", label=None, index_unique=None, merge="same")
    del pieces
    gc.collect()
    merged.obs[cfg.sample_key] = merged.obs["_iter_sample"].astype("category")
    merged.X = get_count_matrix(merged)
    merged.layers["raw_input"] = merged.X.copy()
    sc.pp.normalize_total(merged, target_sum=1e4)
    sc.pp.log1p(merged)
    merged.raw = merged.copy()
    sc.pp.highly_variable_genes(merged, n_top_genes=cfg.n_top_genes, batch_key=cfg.sample_key, flavor="seurat", subset=True)
    sc.pp.scale(merged, max_value=10)
    sc.tl.pca(merged, n_comps=cfg.n_pcs, svd_solver="arpack")
    if cfg.use_bbknn:
        if sce is None:
            raise ImportError("scanpy.external is unavailable; cannot run bbknn")
        sce.pp.bbknn(merged, batch_key=cfg.sample_key, use_rep="X_pca", n_pcs=cfg.n_pcs, neighbors_within_batch=cfg.neighbors_within_batch, trim=None)
    else:
        sc.pp.neighbors(merged, n_neighbors=cfg.normal_n_neighbors, n_pcs=cfg.n_pcs, use_rep="X_pca")
    try:
        import rapids_singlecell as rsc
        rsc.tl.umap(merged)
        for res in cfg.resolutions:
            key = f"co_leiden_r{safe_res_name(res)}"
            rsc.tl.leiden(merged, resolution=res, key_added=key)
            merged.obs[key] = merged.obs[key].astype("category")
    except Exception:
        sc.tl.umap(merged)
        for res in cfg.resolutions:
            key = f"co_leiden_r{safe_res_name(res)}"
            sc.tl.leiden(merged, resolution=res, key_added=key)
            merged.obs[key] = merged.obs[key].astype("category")
    if cfg.co_key not in merged.obs.columns:
        raise KeyError(f"{cfg.co_key} was not generated. Check cfg.resolutions; current keys: {[c for c in merged.obs.columns if c.startswith('co_leiden')]}")
    if cfg.save_intermediate:
        merged.write_h5ad(os.path.join(out_dir, f"iter{iteration:02d}.merged_with_bbknn_co_leiden.h5ad"))
    co_keys = [c for c in merged.obs.columns if c.startswith("co_leiden")]
    if cfg.save_plots:
        plot_dir = os.path.join(out_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        _save_umap_plot(merged, cfg.sample_key, os.path.join(plot_dir, f"iter{iteration:02d}.merged.umap_sample.pdf"), title=f"iter{iteration:02d} merged sample")
        for key in co_keys:
            _save_umap_plot(merged, key, os.path.join(plot_dir, f"iter{iteration:02d}.merged.umap_{_plot_slug(key)}.pdf"), title=f"iter{iteration:02d} merged {key}")
    co_table = merged.obs[["_iter_join_key"] + co_keys].copy()
    co_table.index = co_table["_iter_join_key"].astype(str)
    umap_table = None
    if "X_umap" in merged.obsm:
        umap_table = pd.DataFrame(merged.obsm["X_umap"], index=merged.obs["_iter_join_key"].astype(str))
    result = {}
    for sample, x in adatas.items():
        y = x.copy()
        original_var_names = x.var_names.copy()
        keys = [f"iter{iteration}|{sample}|{i}" for i in y.obs_names.astype(str)]
        missing = [k for k in keys if k not in co_table.index]
        if missing:
            raise ValueError(f"{sample}: {len(missing)} cells missing from BBKNN co-cluster table; example {missing[:3]}")
        y.obs["iter_round"] = iteration
        for key in co_keys:
            y.obs[key] = pd.Categorical(co_table.loc[keys, key].astype(str).values)
        if y.n_vars != x.n_vars or not y.var_names.equals(original_var_names):
            raise RuntimeError(f"{sample}: gene matrix changed while transferring BBKNN co_leiden labels")
        if umap_table is not None:
            y.obsm["X_umap"] = umap_table.loc[keys].values
        if cfg.save_plots:
            plot_dir = os.path.join(out_dir, "plots")
            os.makedirs(plot_dir, exist_ok=True)
            for key in co_keys:
                _save_spatial_plot(y, key, os.path.join(plot_dir, f"iter{iteration:02d}.{sample}.spatial_{_plot_slug(key)}.pdf"), title=f"iter{iteration:02d} {sample} spatial {key}")
                _save_umap_plot(y, key, os.path.join(plot_dir, f"iter{iteration:02d}.{sample}.umap_{_plot_slug(key)}.pdf"), title=f"iter{iteration:02d} {sample} UMAP {key}")
        result[sample] = y
    # Always save the per-sample AnnData objects immediately after co-clustering.
    # These files are used as the clean reload source for each downstream SLAT pair.
    save_clustered_adatas(result, out_dir, iteration)
    del merged, co_table, umap_table
    clear_slat_memory()
    return result

def _matched_similarity(best, order, similarity):
    best = np.asarray(best).astype(int)
    order = np.asarray(order).astype(int)
    similarity = np.asarray(similarity, dtype=float)
    if order.ndim == 1:
        order = order[:, None]
    if similarity.ndim == 1:
        similarity = similarity[:, None]
    matched = np.empty(best.shape[0], dtype=float)
    for i, ref_idx in enumerate(best):
        hits = np.flatnonzero(order[i] == ref_idx)
        matched[i] = similarity[i, hits[0]] if hits.size else similarity[i, 0]
    return matched

def _best_euclid_distance(euclid_distance):
    euclid_distance = np.asarray(euclid_distance, dtype=float)
    if euclid_distance.ndim == 1:
        return euclid_distance
    return euclid_distance.min(axis=1)

def run_slat_projection(ref_adata, query_adata, ref_name, query_name, out_dir, cfg: IterativeSLATConfig, iteration: int) -> pd.DataFrame:
    if Cal_Spatial_Net is None:
        raise ImportError("scSLAT is unavailable in this environment")
    pair_name = f"{ref_name}_to_{query_name}"
    pair_dir = os.path.join(out_dir, pair_name)
    os.makedirs(pair_dir, exist_ok=True)
    ref, query = ref_adata.copy(), query_adata.copy()
    ensure_spatial_numeric(ref, cfg.spatial_key)
    ensure_spatial_numeric(query, cfg.spatial_key)
    ref.obs[cfg.co_key] = ref.obs[cfg.co_key].astype("category")
    query.obs[cfg.co_key] = query.obs[cfg.co_key].astype("category")
    Cal_Spatial_Net(ref, k_cutoff=cfg.slat_k_cutoff, model="KNN")
    Cal_Spatial_Net(query, k_cutoff=cfg.slat_k_cutoff, model="KNN")
    edges, features = load_anndatas([ref, query], feature=cfg.feature_key, check_order=False)
    result = run_SLAT(features, edges)
    if not (isinstance(result, tuple) and len(result) == 3):
        raise RuntimeError(f"run_SLAT returned unexpected object: {type(result)}")
    embd_ref, embd_query, runtime = result
    best, index, similarity, euclid_distance = spatial_match(
        [embd_ref, embd_query],
        adatas=[ref, query],
        reorder=False,
        return_euclid=True,
    )
    best = np.asarray(best).astype(int)
    best_distance = _best_euclid_distance(euclid_distance)
    quality = _matched_similarity(best, index, similarity)
    projected = ref.obs[cfg.co_key].iloc[best].astype(str).values
    matched_ref_cell = ref.obs_names[best].astype(str)
    df = pd.DataFrame({"query_cell": query.obs_names.astype(str), "query_sample": query_name, "query_co_leiden": query.obs[cfg.co_key].astype(str).values, "matched_ref_cell": matched_ref_cell, "ref_sample": ref_name, "projected_co_leiden": projected, "slat_match_distance": best_distance, "slat_match_similarity": quality, "mapping_quality": quality})
    df.to_csv(os.path.join(pair_dir, f"{pair_name}_projection_result.csv"), index=False)
    if cfg.save_plots:
        try:
            hist(best_distance, cut=0.8)
            plt.title(f"iter{iteration:02d} {pair_name}: SLAT Euclidean match distance")
            plt.savefig(os.path.join(pair_dir, f"{pair_name}_distance_hist.pdf"), bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[WARN] hist failed for {pair_name}: {e}")
    q = query.copy()
    q.obs[f"{cfg.co_key}_projection_from_{ref_name}"] = pd.Categorical(projected)
    q.obs[f"slat_distance_from_{ref_name}"] = best_distance
    q.obs[f"mapping_quality_from_{ref_name}"] = quality
    q.obs[f"matched_cell_from_{ref_name}"] = matched_ref_cell
    if cfg.save_plots:
        projection_col = f"{cfg.co_key}_projection_from_{ref_name}"
        quality_col = f"mapping_quality_from_{ref_name}"
        distance_col = f"slat_distance_from_{ref_name}"
        _save_spatial_plot(q, projection_col, os.path.join(pair_dir, f"{pair_name}_{cfg.co_key}_projection_spatial.pdf"), title=f"iter{iteration:02d} {pair_name}: projection")
        _save_umap_plot(q, projection_col, os.path.join(pair_dir, f"{pair_name}_{cfg.co_key}_projection_umap.pdf"), title=f"iter{iteration:02d} {pair_name}: projection")
        _save_spatial_plot(q, quality_col, os.path.join(pair_dir, f"{pair_name}_mapping_quality_spatial.pdf"), title=f"iter{iteration:02d} {pair_name}: mapping quality")
        _save_umap_plot(q, quality_col, os.path.join(pair_dir, f"{pair_name}_mapping_quality_umap.pdf"), title=f"iter{iteration:02d} {pair_name}: mapping quality")
        _save_spatial_plot(q, distance_col, os.path.join(pair_dir, f"{pair_name}_distance_spatial.pdf"), title=f"iter{iteration:02d} {pair_name}: Euclidean distance")
        _save_umap_plot(q, distance_col, os.path.join(pair_dir, f"{pair_name}_distance_umap.pdf"), title=f"iter{iteration:02d} {pair_name}: Euclidean distance")
    if cfg.save_intermediate:
        q.write_h5ad(os.path.join(pair_dir, f"{pair_name}_query_with_projection.h5ad"))
    return df

def run_all_pairwise_slat(adatas: Dict[str, ad.AnnData], out_dir: str, cfg: IterativeSLATConfig, iteration: int) -> Dict[str, ad.AnnData]:
    """Run ordered SLAT pairs from immutable clustered caches and accumulate projections on disk."""
    _validate_sample_cache_names(adatas)
    os.makedirs(out_dir, exist_ok=True)
    input_paths = _clustered_cache_paths(adatas, out_dir, iteration)

    updated_dir = os.path.join(out_dir, "updated_adatas")
    os.makedirs(updated_dir, exist_ok=True)
    updated_paths = {}
    for sample, input_path in input_paths.items():
        updated_path = os.path.join(updated_dir, _sample_cache_filename(sample, iteration, "with_pairwise_SLAT_projection"))
        # Start from the clean co-clustered object for this iteration.
        x = sc.read_h5ad(input_path)
        x.write_h5ad(updated_path)
        updated_paths[sample] = updated_path
        del x
    clear_slat_memory()

    results = []
    sample_order = list(input_paths.keys())
    for ref_name, query_name in permutations(sample_order, 2):
        print(f"[iter {iteration}] SLAT {ref_name} -> {query_name}")
        ref = query = target = idx = df = None
        ref = sc.read_h5ad(input_paths[ref_name])
        query = sc.read_h5ad(input_paths[query_name])
        try:
            df = run_slat_projection(ref, query, ref_name, query_name, out_dir, cfg, iteration)
            results.append(df)

            idx = df.set_index("query_cell")
            target = sc.read_h5ad(updated_paths[query_name])
            target.obs[f"{cfg.co_key}_projection_from_{ref_name}"] = pd.Categorical(
                idx.loc[target.obs_names.astype(str), "projected_co_leiden"].astype(str).values
            )
            target.obs[f"slat_distance_from_{ref_name}"] = idx.loc[
                target.obs_names.astype(str), "slat_match_distance"
            ].astype(float).values
            target.obs[f"mapping_quality_from_{ref_name}"] = idx.loc[
                target.obs_names.astype(str), "mapping_quality"
            ].astype(float).values
            target.obs[f"matched_cell_from_{ref_name}"] = idx.loc[
                target.obs_names.astype(str), "matched_ref_cell"
            ].astype(str).values
            target.write_h5ad(updated_paths[query_name])
        finally:
            # One SLAT pair is complete: remove large local objects and clear CUDA/CuPy caches
            # before re-reading fresh AnnData objects for the next pair.
            del ref, query, target, idx, df
            clear_slat_memory()

    all_df = pd.concat(results, axis=0, ignore_index=True) if results else pd.DataFrame()
    all_df.to_csv(os.path.join(out_dir, f"iter{iteration:02d}.all_pairwise_SLAT_projection_results.csv"), index=False)
    del results, all_df
    clear_slat_memory()

    updated = {sample: sc.read_h5ad(path) for sample, path in updated_paths.items()}
    if cfg.save_intermediate:
        for sample, x in updated.items():
            # Explicitly persist the final accumulated projections.
            x.write_h5ad(updated_paths[sample])
    return updated

def _aggregate(df, cols: List[str], mode: str):
    x = df[cols].astype(float)
    if mode == "min":
        return x.min(axis=1)
    if mode == "max":
        return x.max(axis=1)
    if mode == "mean":
        return x.mean(axis=1)
    if mode == "median":
        return x.median(axis=1)
    raise ValueError("mode must be min, max, mean, or median")

def filter_three_or_more_samples(adatas: Dict[str, ad.AnnData], out_dir: str, cfg: IterativeSLATConfig, iteration: int) -> Tuple[Dict[str, ad.AnnData], Dict[str, ad.AnnData], pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)
    stable, remaining, rows = {}, {}, []
    samples = list(adatas.keys())
    for sample, x0 in adatas.items():
        x = x0.copy()
        refs = [s for s in samples if s != sample]
        proj_cols = [f"{cfg.co_key}_projection_from_{r}" for r in refs]
        q_cols = [f"mapping_quality_from_{r}" for r in refs]
        d_cols = [f"slat_distance_from_{r}" for r in refs]
        for col in proj_cols + q_cols + d_cols:
            if col not in x.obs.columns:
                raise KeyError(f"{sample} missing {col}")
        if cfg.co_key not in x.obs.columns:
            raise KeyError(f"{sample} missing own {cfg.co_key}")
        proj_df = x.obs[proj_cols].astype(str)
        own_cocluster = x.obs[cfg.co_key].astype(str)
        x.obs["filter_step1_projection_consistent_across_refs"] = proj_df.nunique(axis=1).eq(1)
        x.obs["filter_step1_projection_matches_query_cocluster"] = proj_df.eq(own_cocluster, axis=0).all(axis=1)
        x.obs["filter_step1_cocluster_consistent"] = x.obs["filter_step1_projection_matches_query_cocluster"]
        x.obs["consensus_projected_cocluster"] = np.where(x.obs["filter_step1_cocluster_consistent"], own_cocluster.values, "inconsistent")
        x.obs["aggregated_mapping_quality"] = _aggregate(x.obs, q_cols, "min")
        x.obs["min_mapping_quality"] = _aggregate(x.obs, q_cols, "min")
        x.obs["mean_mapping_quality"] = _aggregate(x.obs, q_cols, "mean")
        quality_values = x.obs["aggregated_mapping_quality"].astype(float)
        if cfg.quality_quantile is None:
            quality_cutoff = cfg.quality_cutoff
        else:
            quality_cutoff = np.nanquantile(quality_values, cfg.quality_quantile)
        x.uns["final_quality_cutoff"] = quality_cutoff
        if np.isnan(quality_cutoff):
            q_pass = pd.Series(False, index=x.obs.index)
        else:
            q_pass = quality_values > quality_cutoff if cfg.strict_quality else quality_values >= quality_cutoff
        x.obs["filter_step2_quality_pass"] = x.obs["filter_step1_cocluster_consistent"] & q_pass
        x.obs["aggregated_slat_match_distance"] = _aggregate(x.obs, d_cols, "max")
        x.obs["max_slat_match_distance"] = _aggregate(x.obs, d_cols, "max")
        x.obs["mean_slat_match_distance"] = _aggregate(x.obs, d_cols, "mean")
        distance_values = x.obs["aggregated_slat_match_distance"].astype(float)
        if cfg.distance_quantile_on_all_cells:
            distance_source = distance_values
        else:
            mask2 = x.obs["filter_step2_quality_pass"]
            distance_source = x.obs.loc[mask2, "aggregated_slat_match_distance"].astype(float)
        cutoff = np.nan if distance_source.shape[0] == 0 else np.nanquantile(distance_source, cfg.distance_quantile)
        x.uns["final_distance_cutoff"] = cutoff
        if np.isnan(cutoff):
            d_pass = pd.Series(False, index=x.obs.index)
        else:
            d_pass = x.obs["aggregated_slat_match_distance"].astype(float) < cutoff if cfg.strict_distance else x.obs["aggregated_slat_match_distance"].astype(float) <= cutoff
        x.obs["filter_step3_distance_pass"] = x.obs["filter_step2_quality_pass"] & d_pass
        x.obs["three_sample_filter_status"] = "remaining"
        x.obs.loc[x.obs["filter_step3_distance_pass"], "three_sample_filter_status"] = "stable"
        x.obs["final_label"] = np.where(
            x.obs["three_sample_filter_status"].eq("stable"),
            f"iter{iteration:02d}_c" + x.obs["consensus_projected_cocluster"].astype(str),
            "other",
        )
        x.obs["filter_fail_reason"] = "pass"
        x.obs.loc[~x.obs["filter_step1_cocluster_consistent"], "filter_fail_reason"] = "step1_cocluster_inconsistent"
        x.obs.loc[x.obs["filter_step1_cocluster_consistent"] & ~x.obs["filter_step2_quality_pass"], "filter_fail_reason"] = "step2_low_mapping_quality"
        x.obs.loc[x.obs["filter_step2_quality_pass"] & ~x.obs["filter_step3_distance_pass"], "filter_fail_reason"] = "step3_large_slat_distance"
        st = x[x.obs["three_sample_filter_status"].eq("stable")].copy()
        rm = x[x.obs["three_sample_filter_status"].eq("remaining")].copy()
        stable[sample], remaining[sample] = st, rm
        if cfg.save_plots:
            plot_dir = os.path.join(out_dir, "plots")
            os.makedirs(plot_dir, exist_ok=True)
            for color in ["three_sample_filter_status", "filter_fail_reason", "consensus_projected_cocluster", "aggregated_mapping_quality", "aggregated_slat_match_distance"]:
                _save_spatial_plot(x, color, os.path.join(plot_dir, f"iter{iteration:02d}.{sample}.{_plot_slug(color)}.spatial.pdf"), title=f"iter{iteration:02d} {sample} {color}")
                _save_umap_plot(x, color, os.path.join(plot_dir, f"iter{iteration:02d}.{sample}.{_plot_slug(color)}.umap.pdf"), title=f"iter{iteration:02d} {sample} {color}")
        if cfg.save_intermediate:
            x.write_h5ad(os.path.join(out_dir, f"iter{iteration:02d}.{sample}.after_filtering.h5ad"))
            st.write_h5ad(os.path.join(out_dir, f"iter{iteration:02d}.{sample}.stable_cells.h5ad"))
            rm.write_h5ad(os.path.join(out_dir, f"iter{iteration:02d}.{sample}.remaining_cells.h5ad"))
        n = x.n_obs
        rows.append({"iteration": iteration, "sample": sample, "n_total_this_round": n, "n_step1_projection_consistent_across_refs": int(x.obs["filter_step1_projection_consistent_across_refs"].sum()), "n_step1_projection_matches_query_cocluster": int(x.obs["filter_step1_projection_matches_query_cocluster"].sum()), "n_step1_cocluster_consistent": int(x.obs["filter_step1_cocluster_consistent"].sum()), "n_step2_quality_pass": int(x.obs["filter_step2_quality_pass"].sum()), "n_step3_distance_pass": int(x.obs["filter_step3_distance_pass"].sum()), "n_stable": st.n_obs, "n_remaining": rm.n_obs, "ratio_stable_this_round": st.n_obs / n if n else 0, "ratio_remaining_this_round": rm.n_obs / n if n else 0, "distance_cutoff": cutoff, "quality_cutoff": quality_cutoff, "quality_quantile": cfg.quality_quantile, "distance_quantile": cfg.distance_quantile, "distance_quantile_on_all_cells": cfg.distance_quantile_on_all_cells})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, f"iter{iteration:02d}.filtering_summary.csv"), index=False)
    return stable, remaining, summary

def write_final_annotation(
    stable_by_iter: List[Tuple[int, Dict[str, ad.AnnData]]],
    other: Dict[str, ad.AnnData],
    out_dir: str,
) -> pd.DataFrame:
    rows = []
    for it, stable_dict in stable_by_iter:
        for sample, x in stable_dict.items():
            for cell, label in zip(x.obs_names.astype(str), x.obs["final_label"].astype(str)):
                rows.append({"cell_id": cell, "sample": sample, "iteration": it, "status": "stable", "final_label": label})
    for sample, x in other.items():
        labels = x.obs["final_label"].astype(str) if "final_label" in x.obs.columns else pd.Series("other", index=x.obs_names)
        for cell, label in zip(x.obs_names.astype(str), labels):
            rows.append({"cell_id": cell, "sample": sample, "iteration": "other", "status": "other", "final_label": label})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "final_cell_annotation.csv"), index=False)
    return df

def summarize_step1_match_ratio(summary: pd.DataFrame) -> Dict[str, float]:
    """Summarize Step1 support as summed matching cells divided by summed input cells."""
    required = {"n_step1_projection_matches_query_cocluster", "n_total_this_round"}
    missing = required.difference(summary.columns)
    if missing:
        raise KeyError(f"Filtering summary is missing required columns: {sorted(missing)}")
    n_match = int(summary["n_step1_projection_matches_query_cocluster"].sum())
    n_total = int(summary["n_total_this_round"].sum())
    ratio = n_match / n_total if n_total else 0.0
    return {
        "n_step1_projection_matches_query_cocluster_total": n_match,
        "n_total_this_round_total": n_total,
        "step1_projection_match_ratio": ratio,
    }


def run_iterative_pipeline(sample_files: Dict[str, str], out_root: str, cfg: Optional[IterativeSLATConfig] = None) -> Dict[str, object]:
    """Run iterative BBKNN and SLAT until aggregated Step1 support falls below the cutoff."""
    cfg = cfg or IterativeSLATConfig()
    if len(sample_files) not in (2, 3):
        raise ValueError(f"This pipeline is configured for 2 or 3 samples, got {len(sample_files)}")
    _validate_sample_cache_names(sample_files)
    os.makedirs(out_root, exist_ok=True)

    remaining = read_input_adatas(sample_files, spatial_key=cfg.spatial_key)
    remaining, qc_filtered_obs, pre_iteration_qc_summary = apply_pre_iteration_qc(
        remaining, out_root, cfg
    )
    total_initial = sum(x.n_obs for x in remaining.values())
    stable_by_iter = []
    all_summaries = []
    stop_reason = "completed"
    iteration_metrics = []

    it = 0
    while True:
        if cfg.max_iter is not None and it >= cfg.max_iter:
            stop_reason = f"max_iter_reached:{cfg.max_iter}"
            print(f"Reached max_iter={cfg.max_iter}. Stop and assign remaining cells as other.")
            break
        n_remaining_before_round = sum(x.n_obs for x in remaining.values())
        if cfg.min_remaining_cells_stop is not None and n_remaining_before_round < cfg.min_remaining_cells_stop:
            stop_reason = f"remaining_cells_below_threshold:{n_remaining_before_round}<{cfg.min_remaining_cells_stop}"
            print(f"Remaining {n_remaining_before_round} cells < {cfg.min_remaining_cells_stop}; stop before PCA/BBKNN and assign them as other.")
            break
        if cfg.min_remaining_cells_per_sample_stop is not None:
            if cfg.min_remaining_cells_per_sample_stop < 1:
                raise ValueError("min_remaining_cells_per_sample_stop must be positive or None")
            smallest_sample, smallest_count = min(
                ((sample, adata.n_obs) for sample, adata in remaining.items()),
                key=lambda item: item[1],
            )
            if smallest_count < cfg.min_remaining_cells_per_sample_stop:
                stop_reason = (
                    f"remaining_sample_cells_below_threshold:{smallest_sample}:"
                    f"{smallest_count}<{cfg.min_remaining_cells_per_sample_stop}"
                )
                print(f"{smallest_sample} has {smallest_count} remaining cells < "
                      f"{cfg.min_remaining_cells_per_sample_stop}; stop before PCA/BBKNN "
                      "and assign remaining cells as other.")
                break

        print("\n" + "=" * 100)
        print(f"ITERATION {it}")
        print("=" * 100)
        round_dir = os.path.join(out_root, f"iter{it:02d}")
        bbknn_dir = os.path.join(round_dir, "01_bbknn")
        slat_dir = os.path.join(round_dir, "02_slat")
        filter_dir = os.path.join(round_dir, "03_filter")

        remaining = {s: x for s, x in remaining.items() if x.n_obs > 0}
        if len(remaining) < 2:
            stop_reason = "fewer_than_two_samples_with_remaining_cells"
            print("Fewer than two samples have remaining cells. Stop.")
            break

        clustered = run_bbknn_coclustering(remaining, bbknn_dir, cfg, it)
        projected = run_all_pairwise_slat(clustered, slat_dir, cfg, it)
        stable, remaining_next, summary = filter_three_or_more_samples(projected, filter_dir, cfg, it)

        step1 = summarize_step1_match_ratio(summary)
        n_stable = sum(x.n_obs for x in stable.values())
        n_remaining = sum(x.n_obs for x in remaining_next.values())
        remaining_ratio = n_remaining / total_initial if total_initial else 0.0

        summary = summary.copy()
        for k, v in step1.items():
            summary[k] = v
        summary["step1_match_stop_ratio"] = cfg.step1_match_stop_ratio
        summary["step1_match_below_cutoff"] = step1["step1_projection_match_ratio"] < cfg.step1_match_stop_ratio
        all_summaries.append(summary)

        metrics = {
            "iteration": it,
            "n_stable": n_stable,
            "n_remaining": n_remaining,
            "remaining_ratio_vs_initial": remaining_ratio,
            **step1,
            "step1_match_stop_ratio": cfg.step1_match_stop_ratio,
            "step1_match_below_cutoff": step1["step1_projection_match_ratio"] < cfg.step1_match_stop_ratio,
        }
        iteration_metrics.append(metrics)
        print(
            f"ITER {it}: stable={n_stable}, remaining={n_remaining}, "
            f"remaining_ratio={remaining_ratio:.6f}, "
            f"step1_match={step1['n_step1_projection_matches_query_cocluster_total']}/"
            f"{step1['n_total_this_round_total']} "
            f"({step1['step1_projection_match_ratio']:.6f})"
        )

        if (
            cfg.stop_when_step1_match_below_cutoff
            and step1["step1_projection_match_ratio"] < cfg.step1_match_stop_ratio
        ):
            stop_reason = "step1_projection_match_ratio_below_cutoff"
            print(
                "Step1 projection-match ratio below cutoff "
                f"({step1['step1_projection_match_ratio']:.6f} < {cfg.step1_match_stop_ratio:.6f}). "
                "Stop iteration."
            )
            if cfg.accept_low_step1_round_stable_cells:
                # Opt in to retaining stable cells from this low-support round.
                stable_by_iter.append((it, stable))
                remaining = remaining_next
            else:
                # Treat this low-support round as unreliable: do not accept its stable calls.
                # Keep the BBKNN reclustering annotations from this final round for other cells.
                remaining = {}
                for sample_name, clustered_adata in clustered.items():
                    y = clustered_adata.copy()
                    y.obs["low_support_round_assigned_other"] = "True"
                    y.obs["low_support_round_iteration"] = str(it)
                    y.obs["low_support_round_stop_reason"] = stop_reason
                    y.write_h5ad(os.path.join(bbknn_dir, f"iter{it:02d}.{sample_name}.low_support_other_with_bbknn_co_leiden.h5ad"))
                    remaining[sample_name] = y
            break

        stable_by_iter.append((it, stable))
        if n_stable == 0 and cfg.stop_if_no_new_stable:
            stop_reason = "no_new_stable_cells"
            print("No newly stable cells. Stop and assign remaining cells as other.")
            remaining = remaining_next
            break

        remaining = remaining_next
        it += 1

    final_dir = os.path.join(out_root, "final")
    os.makedirs(final_dir, exist_ok=True)
    other = {}
    for sample, x in remaining.items():
        y = x.copy()
        y.obs["three_sample_filter_status"] = "other"
        y.obs["final_label"] = "other"
        if cfg.save_intermediate:
            y.write_h5ad(os.path.join(final_dir, f"{sample}.other_cells.h5ad"))
        other[sample] = y

    if all_summaries:
        pd.concat(all_summaries, axis=0, ignore_index=True).to_csv(
            os.path.join(final_dir, "all_iteration_filtering_summary.csv"), index=False
        )
    metrics_df = pd.DataFrame(iteration_metrics)
    metrics_df.to_csv(os.path.join(final_dir, "iteration_step1_stop_metrics.csv"), index=False)
    final_annotation = write_final_annotation(stable_by_iter, other, final_dir)
    return {
        "stable_by_iter": stable_by_iter,
        "other": other,
        "final_annotation": final_annotation,
        "out_root": out_root,
        "stop_reason": stop_reason,
        "iteration_metrics": metrics_df,
        "pre_iteration_qc_summary": pre_iteration_qc_summary,
        "qc_filtered_obs": qc_filtered_obs,
        "config": cfg,
    }


ITERATIVE_LEIDEN_KEYS = ["co_leiden_r0_8"]


def _iterative_leiden_keys_from_result(result: Dict[str, object]) -> List[str]:
    cfg = result.get("config")
    if cfg is not None and getattr(cfg, "co_key", None):
        return [str(cfg.co_key)]
    return list(ITERATIVE_LEIDEN_KEYS)


def _sample_stage_sort_key(sample: str):
    # In human identifiers E1/E2 denotes embryo, not embryonic age.
    cs = re.search(r"CS(\d+(?:\.\d+)?)(?:[-_](\d+(?:\.\d+)?))?", str(sample), re.IGNORECASE)
    if cs:
        low = float(cs.group(1))
        high = float(cs.group(2)) if cs.group(2) else low
        return (0, (low + high) / 2, str(sample))
    match = re.search(r"E(\d+(?:\.\d+)?)", str(sample))
    if match:
        return (0, float(match.group(1)), str(sample))
    return (1, str(sample))


def _run_final_other_slat_projection(
    sample_files: Dict[str, str],
    final_obs: Dict[str, pd.DataFrame],
    early_sample: str,
    late_sample: str,
    early_other_cells: set,
    out_root: Path,
    cfg: IterativeSLATConfig,
) -> Optional[Path]:
    """Project latest-sample labels onto earliest-sample other cells using final-only SLAT settings."""
    if Cal_Spatial_Net is None:
        raise ImportError("scSLAT is unavailable in this environment")
    if early_sample not in sample_files or late_sample not in sample_files:
        print(f"[final-projection] missing sample file for {early_sample} or {late_sample}")
        return None

    early = sc.read_h5ad(sample_files[early_sample])
    late = sc.read_h5ad(sample_files[late_sample])
    early.obs_names_make_unique(); late.obs_names_make_unique()
    early.obs_names = early.obs_names.astype(str)
    late.obs_names = late.obs_names.astype(str)

    early_keep = [c for c in early.obs_names if c in early_other_cells]
    late_cells = set(final_obs[late_sample].index.astype(str))
    late_keep = [c for c in late.obs_names if c in late_cells]
    out_dir = out_root / "final" / "final_other_projection"
    out_dir.mkdir(parents=True, exist_ok=True)
    minimum = max(3, cfg.final_projection_k_cutoff + 1, cfg.min_final_projection_cells)
    def skip_projection(reason, error=None):
        record = dict(status="skipped", reason=reason, early_sample=early_sample,
                      late_sample=late_sample, n_early_other=len(early_keep),
                      n_late=len(late_keep), minimum_per_side=minimum,
                      fallback="retain existing labels; no inferred cross-stage match")
        if error is not None:
            record["error"] = str(error)
        (out_dir / "STATUS.json").write_text(json.dumps(record, indent=2))
        print(f"[final-projection] skipped: {reason}; early={len(early_keep)}, late={len(late_keep)}; retain other labels")
        return None
    if min(len(early_keep), len(late_keep)) < minimum:
        return skip_projection("insufficient_cells")
    query = early[early_keep].copy()
    ref = late[late_keep].copy()

    early_add = final_obs[early_sample].reindex(query.obs_names.astype(str))
    late_add = final_obs[late_sample].reindex(ref.obs_names.astype(str))
    query.obs[cfg.co_key] = pd.Categorical(early_add["final_label"].fillna("other").astype(str).values)
    ref.obs[cfg.co_key] = pd.Categorical(late_add["final_label"].fillna("unknown").astype(str).values)
    ensure_spatial_numeric(ref, cfg.spatial_key)
    ensure_spatial_numeric(query, cfg.spatial_key)

    out_dir = out_root / "final" / "final_other_projection"
    pair_name = f"{late_sample}_to_{early_sample}_final_other_k{cfg.final_projection_k_cutoff}_lgcn{cfg.final_projection_lgcn_layer}"
    pair_dir = out_dir / pair_name
    pair_dir.mkdir(parents=True, exist_ok=True)

    # Only this final projection uses the separate k cutoff and LGCN depth.
    Cal_Spatial_Net(ref, k_cutoff=cfg.final_projection_k_cutoff, model="KNN")
    Cal_Spatial_Net(query, k_cutoff=cfg.final_projection_k_cutoff, model="KNN")
    try:
        edges, features = load_anndatas([ref, query], feature=cfg.feature_key, check_order=False)
    except ValueError as error:
        # Only known LOESS numerical failures are nonfatal in this optional step.
        message = str(error).lower()
        if any(text in message for text in ("reciprocal condition number", "near singularities", "singularities in the fit")):
            return skip_projection("hvg_loess_numerical_failure", error)
        raise
    try:
        result = run_SLAT(features, edges, LGCN_layer=cfg.final_projection_lgcn_layer)
    except TypeError:
        print(
            f"[final-projection] run_SLAT does not accept LGCN_layer; fallback to default. "
            f"requested={cfg.final_projection_lgcn_layer}"
        )
        result = run_SLAT(features, edges)
    if not (isinstance(result, tuple) and len(result) == 3):
        raise RuntimeError(f"run_SLAT returned unexpected object: {type(result)}")
    embd_ref, embd_query, _runtime = result
    best, index, similarity, euclid_distance = spatial_match(
        [embd_ref, embd_query], adatas=[ref, query], reorder=False, return_euclid=True
    )
    best = np.asarray(best).astype(int)
    best_distance = _best_euclid_distance(euclid_distance)
    quality = _matched_similarity(best, index, similarity)
    projection_csv = pair_dir / f"{pair_name}_projection_result.csv"
    df = pd.DataFrame({
        "query_cell": query.obs_names.astype(str),
        "query_sample": early_sample,
        "query_co_leiden": query.obs[cfg.co_key].astype(str).values,
        "matched_ref_cell": ref.obs_names[best].astype(str),
        "ref_sample": late_sample,
        "projected_co_leiden": ref.obs[cfg.co_key].iloc[best].astype(str).values,
        "slat_match_distance": best_distance,
        "slat_match_similarity": quality,
        "mapping_quality": quality,
        "final_projection_k_cutoff": cfg.final_projection_k_cutoff,
        "final_projection_lgcn_layer": cfg.final_projection_lgcn_layer,
    })
    df.to_csv(projection_csv, index=False)
    (out_dir / "STATUS.json").write_text(json.dumps(dict(status="complete", n_early_other=len(early_keep), n_late=len(late_keep), projection_csv=str(projection_csv)), indent=2))
    print(f"[final-projection] wrote final-only other projection: {projection_csv}")
    return projection_csv

def _dominant_other_projection_map(
    result: Dict[str, object],
    out_root: Path,
    final_obs: Dict[str, pd.DataFrame],
    samples: Sequence[str],
    sample_files: Dict[str, str],
    cfg: IterativeSLATConfig,
) -> Tuple[Optional[str], Optional[str], Dict[str, str]]:
    """Map earliest-sample other cells to the final labels of their latest-sample matches."""
    # T2_to_T1 names reference -> query: T1 cells inherit matched T2 labels.
    if len(samples) < 2:
        return None, None, {}

    ordered = sorted(samples, key=_sample_stage_sort_key)
    early_sample, late_sample = ordered[0], ordered[-1]
    early_obs = final_obs.get(early_sample)
    if early_obs is None or "final_label" not in early_obs.columns:
        print(f"[final-cluster] {early_sample} final_label not found; earliest final_cluster will stay final_label")
        return early_sample, late_sample, {}
    early_other_cells = set(early_obs.index[early_obs["final_label"].astype(str).eq("other")].astype(str))
    if not early_other_cells:
        print(f"[final-cluster] no {early_sample} final other cells; earliest final_cluster will stay final_label")
        return early_sample, late_sample, {}

    late_obs = final_obs.get(late_sample)
    if late_obs is None or "final_label" not in late_obs.columns:
        print(f"[final-cluster] {late_sample} final_label not found; earliest final_cluster will stay final_label")
        return early_sample, late_sample, {}

    projection_csv = _run_final_other_slat_projection(
        sample_files=sample_files,
        final_obs=final_obs,
        early_sample=early_sample,
        late_sample=late_sample,
        early_other_cells=early_other_cells,
        out_root=out_root,
        cfg=cfg,
    )
    if projection_csv is None or not projection_csv.exists():
        print("[final-cluster] final-only projection CSV unavailable; earliest final_cluster will stay final_label")
        return early_sample, late_sample, {}

    late_labels = late_obs["final_label"].astype(str).copy()
    iterative_keys = _iterative_leiden_keys_from_result(result)
    late_cluster_key = f"iter_final_{iterative_keys[0]}" if iterative_keys else None
    if late_cluster_key and late_cluster_key in late_obs.columns:
        late_other_cluster = late_obs[late_cluster_key].astype(str)
        valid_other_cluster = (
            late_labels.eq("other")
            & late_other_cluster.notna()
            & late_other_cluster.ne("")
            & late_other_cluster.ne("nan")
        )
        late_labels.loc[valid_other_cluster] = "other_c" + late_other_cluster.loc[valid_other_cluster]

    proj = pd.read_csv(projection_csv)
    required = {"query_cell", "matched_ref_cell", "mapping_quality", "slat_match_distance"}
    missing = required.difference(proj.columns)
    if missing:
        raise KeyError(f"{projection_csv} missing columns: {sorted(missing)}")

    proj = proj.copy()
    proj["query_cell"] = proj["query_cell"].astype(str)
    proj["matched_ref_cell"] = proj["matched_ref_cell"].astype(str)
    proj = proj[proj["query_cell"].isin(early_other_cells)].copy()
    if proj.empty:
        print(f"[final-cluster] no {early_sample} final other query cells in {projection_csv}")
        return early_sample, late_sample, {}

    proj["matched_late_final_cluster"] = proj["matched_ref_cell"].map(late_labels)
    proj = proj[proj["matched_late_final_cluster"].notna()].copy()
    if proj.empty:
        print(f"[final-cluster] no matched {late_sample} labels found in {projection_csv}")
        return early_sample, late_sample, {}

    proj = proj.sort_values(
        ["query_cell", "mapping_quality", "slat_match_distance"],
        ascending=[True, False, True],
    )
    best = proj.drop_duplicates("query_cell", keep="first")

    # Keep the original SLAT_qc behavior: every T1 other cell inherits the
    # final_cluster label of its best matched T2 cell. The tables below are only
    # summaries of that cell-level projection; they do not change final_cluster.
    iterative_keys = _iterative_leiden_keys_from_result(result)
    early_cluster_key = f"iter_final_{iterative_keys[0]}" if iterative_keys else None
    if early_cluster_key and early_cluster_key in early_obs.columns:
        early_cluster = early_obs[early_cluster_key].astype(str)
        valid_early_cluster = early_cluster.notna() & early_cluster.ne("") & early_cluster.ne("nan")
        early_cluster = "other_c" + early_cluster.where(valid_early_cluster, "unknown").astype(str)
        best_for_weights = best.copy()
        best_for_weights["early_other_cluster"] = best_for_weights["query_cell"].map(early_cluster)
        best_for_weights = best_for_weights[best_for_weights["early_other_cluster"].notna()].copy()
        if not best_for_weights.empty:
            final_dir = out_root / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            edge_table = (
                best_for_weights.groupby(["early_other_cluster", "matched_late_final_cluster"], observed=True)
                .size()
                .reset_index(name="n_cells")
            )
            source_totals = (
                edge_table.groupby("early_other_cluster", observed=True)["n_cells"]
                .sum()
                .reset_index(name="early_other_cluster_total_cells")
            )
            target_totals = (
                edge_table.groupby("matched_late_final_cluster", observed=True)["n_cells"]
                .sum()
                .reset_index(name="matched_late_final_cluster_total_cells")
            )
            edge_table = edge_table.merge(source_totals, on="early_other_cluster", how="left")
            edge_table = edge_table.merge(target_totals, on="matched_late_final_cluster", how="left")
            edge_table["fraction_in_early_other_cluster"] = edge_table["n_cells"] / edge_table["early_other_cluster_total_cells"]
            edge_table["fraction_in_matched_late_final_cluster"] = edge_table["n_cells"] / edge_table["matched_late_final_cluster_total_cells"]
            edge_table = edge_table.sort_values(
                ["early_other_cluster", "fraction_in_early_other_cluster", "n_cells", "matched_late_final_cluster"],
                ascending=[True, False, False, True],
            )
            prefix = f"{early_sample}_other_to_{late_sample}_cluster_weight"
            edge_path = final_dir / f"{prefix}_edge_table.csv"
            t1_to_t2_matrix_path = final_dir / f"{prefix}_T1_to_T2_row_normalized_matrix.csv"
            t2_to_t1_matrix_path = final_dir / f"{prefix}_T2_to_T1_row_normalized_matrix.csv"
            legacy_matrix_path = final_dir / f"{prefix}_matrix.csv"
            edge_table.to_csv(edge_path, index=False)
            t1_to_t2_matrix = (
                edge_table.pivot(index="early_other_cluster", columns="matched_late_final_cluster", values="fraction_in_early_other_cluster")
                .fillna(0.0)
                .sort_index()
            )
            t1_to_t2_matrix.to_csv(t1_to_t2_matrix_path)
            t1_to_t2_matrix.to_csv(legacy_matrix_path)
            t2_to_t1_matrix = (
                edge_table.pivot(index="matched_late_final_cluster", columns="early_other_cluster", values="fraction_in_matched_late_final_cluster")
                .fillna(0.0)
                .sort_index()
            )
            t2_to_t1_matrix.to_csv(t2_to_t1_matrix_path)

            stable_early = early_obs[early_obs["final_label"].astype(str).ne("other")]["final_label"].astype(str)
            stable_late_labels = set(late_obs[late_obs["final_label"].astype(str).ne("other")]["final_label"].astype(str))
            stable_labels = sorted(set(stable_early).intersection(stable_late_labels), key=str)
            stable_counts = stable_early[stable_early.isin(stable_labels)].value_counts().rename_axis("early_cluster").reset_index(name="n_cells")
            if not stable_counts.empty:
                stable_edges = stable_counts.copy()
                stable_edges["matched_late_final_cluster"] = stable_edges["early_cluster"].astype(str)
                stable_edges["edge_type"] = "stable_identity"
            else:
                stable_edges = pd.DataFrame(columns=["early_cluster", "matched_late_final_cluster", "n_cells", "edge_type"])
            other_edges = edge_table[["early_other_cluster", "matched_late_final_cluster", "n_cells"]].rename(columns={"early_other_cluster": "early_cluster"}).copy()
            other_edges["edge_type"] = "other_slat_projection"
            all_edges = pd.concat([stable_edges, other_edges], axis=0, ignore_index=True)
            if not all_edges.empty:
                all_source_totals = all_edges.groupby("early_cluster", observed=True)["n_cells"].sum().reset_index(name="early_cluster_total_cells")
                all_target_totals = all_edges.groupby("matched_late_final_cluster", observed=True)["n_cells"].sum().reset_index(name="matched_late_cluster_total_cells")
                all_edges = all_edges.merge(all_source_totals, on="early_cluster", how="left")
                all_edges = all_edges.merge(all_target_totals, on="matched_late_final_cluster", how="left")
                all_edges["fraction_in_early_cluster"] = all_edges["n_cells"] / all_edges["early_cluster_total_cells"]
                all_edges["fraction_in_matched_late_cluster"] = all_edges["n_cells"] / all_edges["matched_late_cluster_total_cells"]
                all_edges = all_edges.sort_values(
                    ["edge_type", "early_cluster", "fraction_in_early_cluster", "n_cells", "matched_late_final_cluster"],
                    ascending=[True, True, False, False, True],
                )
                all_prefix = f"{early_sample}_to_{late_sample}_all_cluster_weight"
                all_edge_path = final_dir / f"{all_prefix}_edge_table.csv"
                all_t1_to_t2_matrix_path = final_dir / f"{all_prefix}_T1_to_T2_row_normalized_matrix.csv"
                all_t2_to_t1_matrix_path = final_dir / f"{all_prefix}_T2_to_T1_row_normalized_matrix.csv"
                all_edges.to_csv(all_edge_path, index=False)
                all_t1_to_t2_matrix = (
                    all_edges.pivot(index="early_cluster", columns="matched_late_final_cluster", values="fraction_in_early_cluster")
                    .fillna(0.0)
                    .sort_index()
                )
                all_t1_to_t2_matrix.to_csv(all_t1_to_t2_matrix_path)
                all_t2_to_t1_matrix = (
                    all_edges.pivot(index="matched_late_final_cluster", columns="early_cluster", values="fraction_in_matched_late_cluster")
                    .fillna(0.0)
                    .sort_index()
                )
                all_t2_to_t1_matrix.to_csv(all_t2_to_t1_matrix_path)
            print(
                f"[cluster-weight] wrote projection-derived weights: "
                f"edges={edge_path}; T1_to_T2={t1_to_t2_matrix_path}; T2_to_T1={t2_to_t1_matrix_path}"
            )
        else:
            print(f"[cluster-weight] no valid early other cluster labels found for {early_sample}")
    else:
        print(f"[cluster-weight] {early_sample} early other cluster key not found; skip weight tables")

    mapping = dict(zip(best["query_cell"].astype(str), best["matched_late_final_cluster"].astype(str)))

    print(
        f"[final-cluster] {early_sample} other cells labeled from matched "
        f"{late_sample} final_cluster: n={len(mapping)}/{len(early_other_cells)}; csv={projection_csv}"
    )
    return early_sample, late_sample, mapping

FILTER_COLS = [
    "filter_step1_cocluster_consistent",
    "filter_step1_projection_consistent_across_refs",
    "filter_step1_projection_matches_query_cocluster",
    "consensus_projected_cocluster",
    "aggregated_mapping_quality",
    "min_mapping_quality",
    "mean_mapping_quality",
    "filter_step2_quality_pass",
    "aggregated_slat_match_distance",
    "max_slat_match_distance",
    "mean_slat_match_distance",
    "filter_step3_distance_pass",
    "three_sample_filter_status",
    "final_label",
    "filter_fail_reason",
    "low_support_round_assigned_other",
    "low_support_round_iteration",
    "low_support_round_stop_reason",
    "pre_iteration_n_genes_by_counts",
    "pre_iteration_min_genes_qc",
    "pre_iteration_qc_status",
    "pre_iteration_qc_fail_reason",
]


def collect_final_obs_from_result(result: Dict[str, object], samples: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """Collect final per-cell annotations from run_iterative_pipeline() output."""
    by_sample = {sample: [] for sample in samples}

    for iteration, stable_dict in result["stable_by_iter"]:
        for sample, x in stable_dict.items():
            obs = x.obs.copy()
            obs["slat_final_iteration"] = str(iteration)
            obs["slat_final_status"] = "stable"
            obs["slat_final_label"] = obs["final_label"].astype(str)
            by_sample[sample].append(obs)

    for sample, x in result["other"].items():
        obs = x.obs.copy()
        obs["slat_final_iteration"] = "other"
        obs["slat_final_status"] = "other"
        obs["slat_final_label"] = obs["final_label"].astype(str) if "final_label" in obs.columns else "other"
        by_sample[sample].append(obs)

    final = {}
    for sample, chunks in by_sample.items():
        if not chunks:
            final[sample] = pd.DataFrame()
            continue
        obs = pd.concat(chunks, axis=0)
        obs = obs.loc[~obs.index.duplicated(keep="last")].copy()
        for col in ["low_support_round_assigned_other", "low_support_round_iteration", "low_support_round_stop_reason"]:
            if col in obs.columns:
                obs[col] = obs[col].astype(object).where(pd.notna(obs[col]), "").astype(str)
        keep = ["slat_final_iteration", "slat_final_status", "slat_final_label"]
        for key in _iterative_leiden_keys_from_result(result):
            if key in obs.columns:
                obs[f"iter_final_{key}"] = obs[key].astype(str)
                keep.append(f"iter_final_{key}")
        keep.extend([c for c in FILTER_COLS if c in obs.columns])
        final[sample] = obs[keep].copy()
    return final




def cleanup_nonfinal_h5ads(out_root: Path, keep_paths: Sequence[Path]) -> None:
    """Delete intermediate h5ad files after final outputs are written."""
    keep = {p.resolve() for p in keep_paths}
    removed = 0
    for path in sorted(out_root.rglob("*.h5ad")):
        resolved = path.resolve()
        if resolved in keep:
            continue
        try:
            path.unlink()
            removed += 1
            print(f"[cleanup-h5ad] removed {path}")
        except FileNotFoundError:
            continue
    print(f"[cleanup-h5ad] kept {len(keep)} final h5ad files; removed {removed} intermediate h5ad files")

def write_final_sample_h5ads(result: Dict[str, object], out_root: str, sample_files: Dict[str, str]) -> pd.DataFrame:
    """Write final per-sample h5ad files with SLAT iterative annotations joined to original data."""
    out_root = Path(out_root)
    final_dir = out_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    samples = list(sample_files)
    final_obs = collect_final_obs_from_result(result, samples)
    iterative_leiden_keys = _iterative_leiden_keys_from_result(result)
    cfg = result.get("config", IterativeSLATConfig())
    early_final_cluster_sample, late_final_cluster_sample, early_projection_final_cluster = _dominant_other_projection_map(
        result=result,
        out_root=out_root,
        final_obs=final_obs,
        samples=samples,
        sample_files=sample_files,
        cfg=cfg,
    )
    summary_rows = []

    final_h5ad_paths = []

    for sample, path in sample_files.items():
        print(f"[final-h5ad] loading original {sample}: {path}")
        x = sc.read_h5ad(path)
        x.obs_names_make_unique()
        x.var_names_make_unique()
        x.obs["sample"] = sample
        x.obs["original_obs_name"] = x.obs_names.astype(str)

        qc_obs = result.get("qc_filtered_obs", {}).get(sample)
        if qc_obs is not None and not qc_obs.empty:
            qc_filtered_cells = x.obs_names.intersection(qc_obs.index.astype(str))
            if len(qc_filtered_cells):
                x = x[~x.obs_names.isin(qc_filtered_cells)].copy()
                print(f"[final-h5ad] removed {len(qc_filtered_cells)} pre-iteration QC-filtered cells from {sample}")

        add = final_obs[sample]
        missing = x.obs_names.difference(add.index)
        if len(missing):
            raise RuntimeError(f"{sample}: {len(missing)} original cells missing final annotation")
        x.obs = x.obs.join(add, how="left")

        # final_label2 expands other cells with a last-round cluster to other_cX.
        if "final_label" not in x.obs.columns:
            raise KeyError(f"{sample}: final_label not found after joining final annotation")
        x.obs["final_label2"] = x.obs["final_label"].astype(str)
        final_other_mask = x.obs["final_label2"].eq("other")
        final_cluster_key = f"iter_final_{iterative_leiden_keys[0]}" if iterative_leiden_keys else None
        if final_cluster_key and final_cluster_key in x.obs.columns:
            final_other_cluster = x.obs[final_cluster_key].astype(str)
            valid_other_cluster = final_other_mask & final_other_cluster.notna() & final_other_cluster.ne("") & final_other_cluster.ne("nan")
            x.obs.loc[valid_other_cluster, "final_label2"] = "other_c" + final_other_cluster.loc[valid_other_cluster]
        x.obs["final_label2"] = x.obs["final_label2"].astype("category")

        # final_cluster keeps stable labels and projects earliest-sample other cells
        # to matched latest-sample stable or other_cX labels; others use final_label2.
        if sample == early_final_cluster_sample and early_projection_final_cluster:
            final_cluster = x.obs["final_label"].astype(str).copy()
            obs_name_series = pd.Series(x.obs_names.astype(str), index=x.obs.index)
            projected_cluster = obs_name_series.map(early_projection_final_cluster)
            replace_mask = final_cluster.eq("other") & projected_cluster.notna()
            final_cluster.loc[replace_mask] = projected_cluster.loc[replace_mask].astype(str)
            x.obs["final_cluster"] = pd.Categorical(final_cluster)
        else:
            x.obs["final_cluster"] = x.obs["final_label2"].astype("category")

        x.uns["step1_stop_iterative_slat_pipeline"] = {
            "out_root": str(out_root),
            "description": (
                "Final per-sample h5ad. Iteration stops when aggregated "
                "n_step1_projection_matches_query_cocluster / n_total_this_round "
                "falls below step1_match_stop_ratio. Original expression matrix is preserved."
            ),
            "stop_reason": str(result.get("stop_reason", "")),
            "step1_match_stop_ratio": float(result["config"].step1_match_stop_ratio) if "config" in result else None,
            "min_genes_qc": result["config"].min_genes_qc if "config" in result else None,
            "min_cells_qc": result["config"].min_cells_qc if "config" in result else None,
            "iterative_leiden_keys": iterative_leiden_keys,
        }

        out_path = final_dir / f"{sample}.final_with_iterative_annotation.h5ad"
        print(f"[final-h5ad] writing {out_path}; shape={x.shape}")
        x.write_h5ad(out_path)
        final_h5ad_paths.append(out_path)

        counts = x.obs["slat_final_status"].astype(str).value_counts(dropna=False)
        for status, n in counts.items():
            summary_rows.append({"sample": sample, "status": status, "n": int(n), "n_vars": int(x.n_vars)})

    summary = pd.DataFrame(summary_rows)
    summary_path = final_dir / "final_per_sample_status_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[final-h5ad] wrote {summary_path}")
    cleanup_nonfinal_h5ads(out_root, final_h5ad_paths)
    return summary


def run_pipeline_with_step1_stop(
    sample_files: Dict[str, str],
    out_root: str,
    *,
    step1_match_stop_ratio: float = 0.10,
    co_key: str = "co_leiden_r0_8",
    feature_key: str = "DPCA",
    resolutions: Sequence[float] = (0.8,),
    quality_cutoff: float = 0.01,
    quality_quantile: Optional[float] = None,
    distance_quantile: float = 0.99,
    distance_quantile_on_all_cells: bool = False,
    min_genes_qc: Optional[int] = None,
    min_cells_qc: Optional[int] = None,
    max_iter: Optional[int] = None,
    min_remaining_cells_stop: Optional[int] = None,
    save_plots: bool = True,
    save_intermediate: bool = False,
    write_final_h5ad: bool = True,
    accept_low_step1_round_stable_cells: bool = False,
    **config_overrides,
) -> Dict[str, object]:
    """Run iterative SLAT with configurable Step1 stopping and optional final annotated H5AD outputs."""
    cfg_kwargs = dict(
        co_key=co_key,
        feature_key=feature_key,
        resolution=float(resolutions[0]) if len(resolutions) else 0.8,
        resolutions=list(resolutions),
        quality_cutoff=quality_cutoff,
        quality_quantile=quality_quantile,
        distance_quantile=distance_quantile,
        distance_quantile_on_all_cells=distance_quantile_on_all_cells,
        min_genes_qc=min_genes_qc,
        min_cells_qc=min_cells_qc,
        step1_match_stop_ratio=step1_match_stop_ratio,
        max_iter=max_iter,
        min_remaining_cells_stop=min_remaining_cells_stop,
        save_plots=save_plots,
        save_intermediate=save_intermediate,
        accept_low_step1_round_stable_cells=accept_low_step1_round_stable_cells,
    )
    cfg_kwargs.update(config_overrides)
    cfg = IterativeSLATConfig(**cfg_kwargs)
    result = run_iterative_pipeline(sample_files=sample_files, out_root=str(out_root), cfg=cfg)
    if write_final_h5ad:
        result["final_h5ad_summary"] = write_final_sample_h5ads(result, out_root, sample_files)
    return result
