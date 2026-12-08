"""Decoder loss and batch iteration, preserving the current mouse runtime."""
from __future__ import annotations
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
import torch.nn.functional as F
from .batching import original_cpu_batch
@dataclass
class ResidentSplit:
    embedding: np.ndarray
    expression: np.ndarray
    ranges: list[dict]
    measured_masks: list[torch.Tensor]


def chunk_groups(ranges, cells_per_slice, slices_per_batch, shuffle, seed):
    """Yield deterministic complete-coverage chunk groups with original slice boundaries."""
    for name, value in [('cells_per_slice', cells_per_slice), ('slices_per_batch', slices_per_batch)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    stop = 0
    for row in ranges:
        start, end = row['start'], row['stop']
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in [start, end]):
            raise ValueError('Slice boundaries must be integers')
        if start != stop or end <= start:
            raise ValueError('Slice ranges must be nonempty, contiguous and nonoverlapping')
        stop = end
    rng = np.random.default_rng(seed)
    chunks = []
    for slice_index, row in enumerate(ranges):
        starts = np.arange(row["start"], row["stop"], cells_per_slice)
        if shuffle:
            rng.shuffle(starts)
        chunks.extend((int(s), min(int(s + cells_per_slice), int(row["stop"])), slice_index) for s in starts)
    if shuffle:
        rng.shuffle(chunks)
    for offset in range(0, len(chunks), slices_per_batch):
        yield chunks[offset:offset + slices_per_batch]


def masked_loss_parts(prediction, target, lengths, slice_indices, masks, weights):
    values = [[], [], [], []]
    offset = 0
    for length, slice_index in zip(lengths, slice_indices):
        mask = masks[slice_index]
        pred, true = prediction[offset:offset + length, mask], target[offset:offset + length, mask]
        values[0].append(F.smooth_l1_loss(pred, true))
        values[1].append((1.0 - F.cosine_similarity(pred, true, dim=1)).mean())
        values[2].append(F.smooth_l1_loss(pred.mean(0), true.mean(0)))
        values[3].append(F.smooth_l1_loss(pred.std(0, unbiased=False), true.std(0, unbiased=False)))
        offset += length
    cell, cosine, mean, std = [torch.stack(value).mean() for value in values]
    total = weights[0] * cell + weights[1] * cosine + weights[2] * mean + weights[3] * std
    return total, cell, cosine, mean, std

def run_epoch(model, split, mean_gpu, std_gpu, cells_per_slice, slices_per_batch,
              weights, epoch, seed, amp_dtype, optimizer=None, scaler=None, max_steps=0, prepare_batch=None):
    """Run complete decoder batches and reject invalid losses before parameter updates."""
    if len(split.embedding) != len(split.expression) or not split.ranges or split.ranges[-1]['stop'] != len(split.expression):
        raise ValueError('Slice ranges must cover every embedding and expression row')
    if isinstance(max_steps, (bool, np.bool_)) or not isinstance(max_steps, (int, np.integer)) or max_steps < 0:
        raise ValueError('max_steps must be a nonnegative integer')
    prepare_batch = prepare_batch or original_cpu_batch
    device = next(model.parameters()).device
    training = optimizer is not None
    model.train(training)
    masks = [mask.to(device) for mask in split.measured_masks]
    groups = iter(chunk_groups(split.ranges, cells_per_slice, slices_per_batch, training, seed + epoch))
    totals, n_cells, n_steps = np.zeros(5), 0, 0
    started = time.perf_counter()
    context = torch.enable_grad() if training else torch.inference_mode()
    with context, ThreadPoolExecutor(max_workers=2) as executor:
        try:
            group = next(groups)
        except StopIteration as exc:
            raise RuntimeError("No batches were generated") from exc
        future = executor.submit(prepare_batch, split, group)
        while True:
            q_cpu, x_cpu, lengths, slice_indices = future.result()
            try:
                future = executor.submit(prepare_batch, split, next(groups))
            except StopIteration:
                future = None
            q, x = q_cpu.to(device, non_blocking=True), x_cpu.to(device, non_blocking=True)
            target = (x - mean_gpu) / std_gpu
            # CUDA autocast promotes cosine/Huber reductions; mirror that on CPU
            # after retaining the original float16 normalization arithmetic.
            if device.type != "cuda":
                target = target.float()
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None):
                parts = masked_loss_parts(model(q if device.type == "cuda" else q.float())[0], target, lengths, slice_indices, masks, weights)
            if not all(bool(torch.isfinite(part).all()) for part in parts):
                raise FloatingPointError('Decoder loss is not finite')
            if training:
                if scaler is None:
                    parts[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    optimizer.step()
                else:
                    scaler.scale(parts[0]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
            batch_cells = q.shape[0]
            totals += np.array([float(value.detach()) for value in parts]) * batch_cells
            n_cells += batch_cells
            n_steps += 1
            if future is None or (max_steps and n_steps >= max_steps):
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return totals / max(n_cells, 1), seconds, n_steps, n_cells
