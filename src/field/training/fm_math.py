"""Original complete-unit FM arithmetic with validated updates and pair summaries."""
from __future__ import annotations
import argparse, hashlib, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .dataset import CachedFlowDataset
from ._unit_levels import is_cluster_level
def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cluster_geometry_per_unit(
    predicted_velocity: torch.Tensor,
    zt: torch.Tensor,
    flow_time: torch.Tensor,
    target_displacement: torch.Tensor,
    delta_time: torch.Tensor,
    n_units: int,
    pairs_per_unit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = zt[:, :2] - flow_time * target_displacement
    predicted = (source + delta_time * predicted_velocity).reshape(
        n_units, pairs_per_unit, 2
    )
    target = (source + target_displacement).reshape(n_units, pairs_per_unit, 2)
    predicted_mean = predicted.mean(dim=1)
    target_mean = target.mean(dim=1)
    predicted_centered = predicted - predicted_mean[:, None, :]
    target_centered = target - target_mean[:, None, :]
    predicted_cov = torch.bmm(
        predicted_centered.transpose(1, 2), predicted_centered
    ) / pairs_per_unit
    target_cov = torch.bmm(target_centered.transpose(1, 2), target_centered) / pairs_per_unit
    target_variance = target_centered.square().mean(dim=(1, 2)).clamp_min(1e-4)
    target_cov_power = target_cov.square().mean(dim=(1, 2)).clamp_min(1e-4)
    center = (predicted_mean - target_mean).square().mean(dim=1) / target_variance
    covariance = (predicted_cov - target_cov).square().mean(dim=(1, 2)) / target_cov_power
    return center, covariance


def loss_values(
    model: torch.nn.Module,
    batch: dict,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    n_units = int(batch["n_units"])
    pairs_per_unit = int(batch["pairs_per_unit"])
    delta = batch["delta_time"].to(device, non_blocking=True).clamp_min(1e-6)
    zt = batch["zt"].to(device, non_blocking=True)
    flow_time = batch["t"].to(device, non_blocking=True)
    target_ds = batch["target_ds"].to(device, non_blocking=True)
    target_velocity = target_ds / delta
    amp_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }.get(args.amp_dtype)
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=device.type == "cuda" and amp_dtype is not None,
    ):
        source_cluster_mean = batch["source_cluster_mean"].to(device, non_blocking=True)
        source_context_index = batch.get("source_context_index")
        source_context_unit_index = batch.get("source_context_unit_index")
        if source_context_index is not None:
            source_context_index = source_context_index.to(device, non_blocking=True)
        if source_context_unit_index is not None:
            source_context_unit_index = source_context_unit_index.to(
                device, non_blocking=True
            )
        output = model(
            zt,
            flow_time,
            batch["time_features"].to(device, non_blocking=True),
            source_cluster_mean=source_cluster_mean,
            source_context_index=source_context_index,
            source_context_unit_index=source_context_unit_index,
            source_context_num_units=n_units,
            t1_stage_id=batch["t1_stage_id"].to(device, non_blocking=True),
            t2_stage_id=batch["t2_stage_id"].to(device, non_blocking=True),
        )
    output = {name: value.float() for name, value in output.items()}
    spatial_velocity = (output["ds_dt"] - target_velocity).square().mean(dim=1)
    spatial_displacement = (output["ds_dt"] * delta - target_ds).square().mean(dim=1)
    if args.spatial_loss == "velocity_mse":
        spatial_objective = spatial_velocity
    else:
        spatial_objective = F.smooth_l1_loss(
            output["ds_dt"] * delta,
            target_ds,
            reduction="none",
            beta=args.smooth_l1_beta,
        ).mean(dim=1)
    target_dq = batch["target_dq"].to(device, non_blocking=True)
    gene_velocity = (output["dq_dt"] - target_dq / delta).square().mean(dim=1)
    gene_displacement = (output["dq_dt"] * delta - target_dq).square().mean(dim=1)
    gene_objective = (
        gene_velocity if args.gene_loss == "velocity_mse" else gene_displacement
    )
    predicted_dq = output["dq_dt"] * delta
    source_gene = zt[:, 2:] - flow_time * target_dq
    target_gene = source_gene + target_dq
    predicted_gene = source_gene + predicted_dq

    def row_pcc(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = left - left.mean(dim=1, keepdim=True)
        right = right - right.mean(dim=1, keepdim=True)
        numerator = (left * right).sum(dim=1)
        denominator = torch.sqrt(
            left.square().sum(dim=1) * right.square().sum(dim=1)
        ).clamp_min(1e-8)
        return numerator / denominator

    gene_delta_pcc = row_pcc(predicted_dq, target_dq)
    gene_endpoint_pcc = row_pcc(predicted_gene, target_gene)
    gene_delta_r2 = 1.0 - (
        (predicted_dq - target_dq).square().sum(dim=1)
        / target_dq.square().sum(dim=1).clamp_min(1e-8)
    )
    per_pair = {
        "spatial": spatial_velocity,
        "spatial_displacement": spatial_displacement,
        "spatial_objective": spatial_objective,
        "gene": gene_velocity,
        "gene_displacement": gene_displacement,
        "gene_objective": gene_objective,
        "gene_delta_pcc": gene_delta_pcc,
        "gene_endpoint_pcc": gene_endpoint_pcc,
        "gene_delta_r2": gene_delta_r2,
        "growth": (
            output["dlogw_dt"]
            - batch["target_growth"].to(device, non_blocking=True) / delta
        ).square().mean(dim=1),
    }
    target_growth_velocity = (
        batch["target_growth"].to(device, non_blocking=True) / delta
    )
    zero_spatial_velocity = target_velocity.square().mean(dim=1)
    zero_spatial_displacement = target_ds.square().mean(dim=1)
    zero_gene_velocity = (target_dq / delta).square().mean(dim=1)
    zero_gene_displacement = target_dq.square().mean(dim=1)
    per_pair.update(
        {
            "zero_spatial": zero_spatial_velocity,
            "zero_spatial_displacement": zero_spatial_displacement,
            "zero_spatial_objective": (
                zero_spatial_velocity
                if args.spatial_loss == "velocity_mse"
                else F.smooth_l1_loss(
                    torch.zeros_like(target_ds),
                    target_ds,
                    reduction="none",
                    beta=args.smooth_l1_beta,
                ).mean(dim=1)
            ),
            "zero_gene": zero_gene_velocity,
            "zero_gene_displacement": zero_gene_displacement,
            "zero_gene_objective": (
                zero_gene_velocity
                if args.gene_loss == "velocity_mse"
                else zero_gene_displacement
            ),
            "zero_growth": target_growth_velocity.square().mean(dim=1),
        }
    )
    per_unit = {
        name: values.reshape(n_units, pairs_per_unit).mean(dim=1)
        for name, values in per_pair.items()
    }
    delta_error_power = (predicted_dq - target_dq).square().sum(dim=1)
    delta_target_power = target_dq.square().sum(dim=1)
    per_unit["gene_delta_r2"] = 1.0 - (
        delta_error_power.reshape(n_units, pairs_per_unit).mean(dim=1)
        / delta_target_power.reshape(n_units, pairs_per_unit).mean(dim=1).clamp_min(1e-8)
    )
    predicted_gene_displacement = predicted_dq.reshape(
        n_units, pairs_per_unit, -1
    )
    target_gene_displacement = target_dq.reshape(n_units, pairs_per_unit, -1)
    per_unit["gene_cluster_mean"] = (
        predicted_gene_displacement.mean(dim=1)
        - target_gene_displacement.mean(dim=1)
    ).square().mean(dim=1)
    center, covariance = cluster_geometry_per_unit(
        output["ds_dt"], zt, flow_time, target_ds, delta, n_units, pairs_per_unit
    )
    per_unit["cluster_center"] = center
    per_unit["cluster_cov"] = covariance
    atomic = (
        batch["unit_level_id"]
        .to(device, non_blocking=True)
        .reshape(n_units, pairs_per_unit)[:, 0]
        == 0
    )
    zero = output["ds_dt"].sum() * 0.0
    center_loss = center[atomic].mean() if atomic.any() else zero
    covariance_loss = covariance[atomic].mean() if atomic.any() else zero
    gene_cluster_mean_loss = (
        per_unit["gene_cluster_mean"][atomic].mean() if atomic.any() else zero
    )
    weighted = (
        args.lambda_spatial * per_unit["spatial_objective"].mean()
        + args.lambda_gene * per_unit["gene_objective"].mean()
        + args.lambda_gene_cluster_mean * gene_cluster_mean_loss
        + args.lambda_growth * per_unit["growth"].mean()
        + args.lambda_cluster_center * center_loss
        + args.lambda_cluster_cov * covariance_loss
    )
    return weighted, per_unit


def _skill_statistics(
    model_values: pd.Series,
    baseline_values: pd.Series,
    prefix: str,
) -> tuple[dict[str, float], pd.Series]:
    denominator = baseline_values.where(baseline_values.abs() > 1e-12)
    skill = (1.0 - model_values / denominator).replace([np.inf, -np.inf], np.nan)
    finite = skill.dropna()
    if finite.empty:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_median": float("nan"),
            f"{prefix}_positive_fraction": float("nan"),
        }, skill
    return {
        f"{prefix}_mean": float(finite.mean()),
        f"{prefix}_median": float(finite.median()),
        f"{prefix}_positive_fraction": float((finite > 0.0).mean()),
    }, skill


def summarize_units(frame: pd.DataFrame, args: argparse.Namespace) -> dict[str, float]:
    """Summarize parent pairs over the original non-whole cluster-level group."""
    if frame.empty:
        raise ValueError('Cannot summarize an empty FM split')
    unit = {name: float(frame[name].mean()) for name in REPORT_METRICS}
    atomic = frame.loc[frame["unit_level"].map(is_cluster_level)]
    balanced = atomic if not atomic.empty else frame
    group_columns = ["pair_id", "T1_stage", "T2_stage"]
    pair = balanced.groupby(group_columns, as_index=False)[list(REPORT_METRICS)].mean()
    pair_values = {name: float(pair[name].mean()) for name in REPORT_METRICS}

    definitions = {
        "spatial_velocity_skill": ("spatial", "zero_spatial"),
        "spatial_displacement_skill": (
            "spatial_displacement",
            "zero_spatial_displacement",
        ),
        "spatial_objective_skill": (
            "spatial_objective",
            "zero_spatial_objective",
        ),
        "gene_velocity_skill": ("gene", "zero_gene"),
        "gene_displacement_skill": (
            "gene_displacement",
            "zero_gene_displacement",
        ),
        "gene_objective_skill": ("gene_objective", "zero_gene_objective"),
        "growth_skill": ("growth", "zero_growth"),
    }
    skill_summary: dict[str, float] = {}
    pair_skills: dict[str, pd.Series] = {}
    for name, (model_metric, baseline_metric) in definitions.items():
        values, skills = _skill_statistics(
            pair[model_metric], pair[baseline_metric], f"pair_{name}"
        )
        skill_summary.update(values)
        pair_skills[name] = skills

    pair_model_score = (
        args.lambda_spatial * pair["spatial_objective"]
        + args.lambda_gene * pair["gene_objective"]
        + args.lambda_gene_cluster_mean * pair["gene_cluster_mean"]
        + args.lambda_growth * pair["growth"]
        + args.lambda_cluster_center * pair["cluster_center"]
        + args.lambda_cluster_cov * pair["cluster_cov"]
    )
    pair_zero_score = (
        args.lambda_spatial * pair["zero_spatial_objective"]
        + args.lambda_gene * pair["zero_gene_objective"]
        + args.lambda_growth * pair["zero_growth"]
    )
    composite, _ = _skill_statistics(
        pair_model_score, pair_zero_score, "pair_composite_skill"
    )
    skill_summary.update(composite)

    stage = pair.assign(
        gene_displacement_skill=pair_skills["gene_displacement_skill"]
    ).groupby(["T1_stage", "T2_stage"], as_index=False)[
        "gene_displacement_skill"
    ].mean()
    finite_stage = stage["gene_displacement_skill"].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    skill_summary["pair_gene_displacement_skill_stage_mean"] = (
        float(finite_stage.mean()) if not finite_stage.empty else float("nan")
    )
    skill_summary["pair_gene_displacement_skill_stage_worst"] = (
        float(finite_stage.min()) if not finite_stage.empty else float("nan")
    )

    return {
        **unit,
        **{f"pair_{name}": value for name, value in pair_values.items()},
        **skill_summary,
        "pair_score": float(pair_model_score.mean()),
        "pair_zero_score": float(pair_zero_score.mean()),
        "n_pairs": int(len(pair)),
        "balanced_unit_level": (
            "cluster" if not atomic.empty else str(frame["unit_level"].iloc[0])
        ),
    }


def _optimizer_step(weighted, model, optimizer, scaler, grad_clip):
    """Apply a finite-gradient optimizer step without changing the original update order."""
    if not bool(torch.isfinite(weighted)):
        raise FloatingPointError('Nonfinite FM loss; optimizer step was not applied')
    if scaler is not None and scaler.is_enabled():
        scaler.scale(weighted).backward()
        scaler.unscale_(optimizer)
    else:
        weighted.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()


def run_split(
    model: torch.nn.Module,
    dataset: CachedFlowDataset,
    plan: np.ndarray,
    batch_size: int,
    device: torch.device,
    args: argparse.Namespace,
    seed: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Run complete-unit batches with the original optimizer and RNG ordering."""
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if len(plan) == 0:
        raise ValueError('FM split plan cannot be empty')
    training = optimizer is not None
    model.train(training)
    records: list[dict] = []
    weighted_sum = 0.0
    data_seconds = compute_seconds = 0.0
    started = time.perf_counter()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, begin in enumerate(range(0, len(plan), batch_size), 1):
            indices = plan[begin : begin + batch_size]
            random = np.random.default_rng(seed + begin * 1_000_003)
            if args.gpu_resident_cache:
                data_event_start = torch.cuda.Event(enable_timing=True)
                data_event_end = torch.cuda.Event(enable_timing=True)
                compute_event_end = torch.cuda.Event(enable_timing=True)
                data_event_start.record()
                batch = dataset.complete_unit_batch_device(indices, device, rng=random)
                data_event_end.record()
                if training:
                    optimizer.zero_grad(set_to_none=True)
                weighted, per_unit = loss_values(model, batch, device, args)
                if not bool(torch.isfinite(weighted)):
                    raise FloatingPointError('Nonfinite FM loss')
                if training:
                    _optimizer_step(weighted, model, optimizer, scaler, args.grad_clip)
                compute_event_end.record()
                compute_event_end.synchronize()
                data_seconds += data_event_start.elapsed_time(data_event_end) / 1000.0
                compute_seconds += data_event_end.elapsed_time(compute_event_end) / 1000.0
            else:
                data_started = time.perf_counter()
                batch = dataset.complete_unit_batch(indices, rng=random)
                data_seconds += time.perf_counter() - data_started
                sync(device)
                compute_started = time.perf_counter()
                if training:
                    optimizer.zero_grad(set_to_none=True)
                weighted, per_unit = loss_values(model, batch, device, args)
                if not bool(torch.isfinite(weighted)):
                    raise FloatingPointError('Nonfinite FM loss')
                if training:
                    _optimizer_step(weighted, model, optimizer, scaler, args.grad_clip)
                sync(device)
                compute_seconds += time.perf_counter() - compute_started
            weighted_sum += float(weighted.item()) * len(indices)
            arrays = {name: value.detach().cpu().numpy() for name, value in per_unit.items()}
            for local, unit_index in enumerate(indices):
                manifest = dataset.manifest.iloc[int(unit_index)]
                records.append(
                    {
                        "unit_index": int(unit_index),
                        "pair_id": str(manifest["pair_id"]),
                        "unit_level": str(manifest["unit_level"]),
                        "T1_stage": str(manifest["T1_stage"]),
                        "T2_stage": str(manifest["T2_stage"]),
                        **{name: float(values[local]) for name, values in arrays.items()},
                    }
                )
            if step == 1 or step % 10 == 0 or begin + len(indices) == len(plan):
                print(
                    f"[{'train' if training else 'val'}] step={step} "
                    f"units={len(records)}/{len(plan)} weighted={weighted.item():.6f}",
                    flush=True,
                )
            del batch, weighted, per_unit
    frame = pd.DataFrame(records)
    summary = summarize_units(frame, args)
    return {
        **summary,
        "weighted_loss": weighted_sum / max(len(frame), 1),
        "units": int(len(frame)),
        "seconds": time.perf_counter() - started,
        "data_seconds": data_seconds,
        "compute_seconds": compute_seconds,
    }


def state_dict_sha256(model: torch.nn.Module) -> str:
    """Hash initialized parameters and buffers without changing RNG state."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()

REPORT_METRICS = (
    "spatial",
    "spatial_displacement",
    "spatial_objective",
    "gene",
    "gene_displacement",
    "gene_objective",
    "gene_cluster_mean",
    "gene_delta_pcc",
    "gene_endpoint_pcc",
    "gene_delta_r2",
    "growth",
    "cluster_center",
    "cluster_cov",
    "zero_spatial",
    "zero_spatial_displacement",
    "zero_spatial_objective",
    "zero_gene",
    "zero_gene_displacement",
    "zero_gene_objective",
    "zero_growth",
)
