"""Run iterative co-clustering and SLAT on two or three oriented samples."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random


def _load_backend():
    """Load ICPC dependencies only when the pipeline is invoked."""
    try:
        from ._icpc import core
    except ImportError as error:
        raise ImportError(
            "ICPC requires the Scanpy/BBKNN/scSLAT environment; install "
            "fields[preprocessing] and scSLAT or use the existing scSLAT environment."
        ) from error
    if core.run_SLAT is None:
        raise ImportError("ICPC could not import scSLAT; use the working scSLAT environment.")
    return core


def _integer(value, name, *, minimum=1, optional=False):
    """Validate integer settings before creating run outputs."""
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}" + (" or None." if optional else "."))


def run_icpc(
    sample_files,
    output_dir,
    *,
    resolution=0.2,
    seed=42,
    min_genes_qc=60,
    min_cells_qc=60,
    quality_cutoff=0.01,
    distance_quantile=0.99,
    step1_match_stop_ratio=0.10,
    min_remaining_cells_stop=200,
    max_iter=None,
    save_plots=True,
    save_intermediate=False,
    write_final_h5ad=True,
    **config_overrides,
):
    """Run ICPC on two or three named H5ADs and return results with run provenance."""
    import numpy as np

    if not isinstance(sample_files, Mapping):
        raise TypeError("sample_files must map sample names to H5AD paths.")
    if len(sample_files) not in (2, 3):
        raise ValueError("Provide exactly two or three samples.")
    names = [str(name) for name in sample_files]
    if len(set(names)) != len(names):
        raise ValueError("Sample names must remain unique when converted to strings.")
    files = {
        str(name): Path(path).expanduser().resolve()
        for name, path in sample_files.items()
    }
    if any(not name.strip() for name in files):
        raise ValueError("Provide nonempty sample names.")
    if len(set(files.values())) != len(files):
        raise ValueError("Each sample must reference a different input file.")
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if isinstance(resolution, (bool, np.bool_)) or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be finite and positive.")
    _integer(seed, "seed", minimum=0)
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32.")
    options = {
        "co_key": "co_leiden_r" + str(resolution).replace(".", "_"),
        "resolutions": (resolution,),
        "min_genes_qc": min_genes_qc,
        "min_cells_qc": min_cells_qc,
        "quality_cutoff": quality_cutoff,
        "distance_quantile": distance_quantile,
        "step1_match_stop_ratio": step1_match_stop_ratio,
        "min_remaining_cells_stop": min_remaining_cells_stop,
        "max_iter": max_iter,
        "save_plots": save_plots,
        "save_intermediate": save_intermediate,
        "write_final_h5ad": write_final_h5ad,
    }
    options.update(config_overrides)
    for key in ("min_genes_qc", "min_cells_qc", "min_remaining_cells_stop",
                "min_remaining_cells_per_sample_stop"):
        _integer(options.get(key), key, optional=True)
    _integer(options.get("max_iter"), "max_iter", minimum=0, optional=True)
    _integer(options.get("min_final_projection_cells", 200), "min_final_projection_cells")
    for key in ("save_plots", "save_intermediate", "write_final_h5ad", "use_bbknn",
                "distance_quantile_on_all_cells", "stop_when_step1_match_below_cutoff",
                "accept_low_step1_round_stable_cells", "stop_if_no_new_stable",
                "strict_quality", "strict_distance", "overwrite"):
        if key in options:
            if not isinstance(options[key], (bool, np.bool_)):
                raise TypeError(f"{key} must be a boolean.")
            options[key] = bool(options[key])
    for key in ("distance_quantile", "step1_match_stop_ratio", "quality_quantile"):
        value = options.get(key)
        if value is None and key == "quality_quantile":
            continue
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite and between 0 and 1.")
    if not np.isfinite(options["quality_cutoff"]):
        raise ValueError("quality_cutoff must be finite.")
    resolutions = options["resolutions"]
    if not len(resolutions) or any(not np.isfinite(r) or r <= 0 for r in resolutions):
        raise ValueError("resolutions must contain finite positive values.")
    generated = {"co_leiden_r" + str(r).replace(".", "_") for r in resolutions}
    if options["co_key"] not in generated:
        raise ValueError("co_key must match one of the requested resolutions.")
    json.dumps(options)

    backend = _load_backend()
    backend._validate_sample_cache_names(files)
    backend.IterativeSLATConfig(**{
        key: value for key, value in options.items() if key != "write_final_h5ad"
    })
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        import cupy
        cupy.random.seed(seed)
    except ImportError:
        pass

    output.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "parameters": options,
        "backend_sha256": hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest(),
        "inputs": {
            name: {"path": str(path), "bytes": path.stat().st_size,
                   "mtime_ns": path.stat().st_mtime_ns}
            for name, path in files.items()
        },
        "coordinates_transformed": False,
        "source_files_replaced": False,
    }
    log = output / "ICPC_RUN.json"

    def save_record():
        """Write the current run status and configuration."""
        log.write_text(json.dumps(record, indent=2) + "\n")

    save_record()
    try:
        result = backend.run_pipeline_with_step1_stop(
            {name: str(path) for name, path in files.items()}, str(output), **options
        )
        final_paths = {}
        if options["write_final_h5ad"]:
            for name in files:
                path = output / "final" / f"{name}.final_with_iterative_annotation.h5ad"
                if not path.is_file():
                    raise RuntimeError(f"ICPC did not produce the final H5AD for {name}.")
                final_paths[name] = str(path)
        result["final_h5ad_paths"] = final_paths
    except Exception as error:
        record.update(
            status="failed", error=f"{type(error).__name__}: {error}",
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        save_record()
        raise
    record.update(
        status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
        stop_reason=str(result.get("stop_reason", "")), final_h5ad_paths=final_paths,
    )
    save_record()
    return result
