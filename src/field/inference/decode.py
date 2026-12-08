"""Decode complete expression panels in the selected parent-cell order."""
from contextlib import nullcontext
from numbers import Integral

import numpy as np
import torch


def _vector(value, length, name, *, positive=False, dtype=None):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must contain real numeric values')
    array = np.asarray(array, dtype=dtype)
    if (array.shape != (length,) or array.dtype.kind not in 'fiu'
            or not np.isfinite(array).all() or (positive and np.any(array <= 0))):
        raise ValueError(f'{name} must be a finite matching vector' + (' with positive values' if positive else ''))
    return array


@torch.inference_mode()
def decode_batches(decoder, standardized_q, parent, q_mean, q_std, gene_mean, gene_std, *, batch_size=128, device='cpu'):
    """Yield full-panel float32 batches without altering rounding or parent order."""
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    device = torch.device(device)
    standardized_q, parent = np.asarray(standardized_q), np.asarray(parent)
    if standardized_q.ndim != 2 or standardized_q.dtype.kind not in 'fiu':
        raise ValueError('Standardized molecular states must be a numeric matrix')
    if parent.ndim != 1 or parent.dtype.kind not in 'iu':
        raise ValueError('Parent indices must be a one-dimensional integer array')
    if len(parent) and (parent.min() < 0 or parent.max() >= len(standardized_q)):
        raise IndexError('Parent index is outside the molecular-state matrix')
    dimension = standardized_q.shape[1]
    qm = torch.as_tensor(_vector(q_mean, dimension, 'q_mean'), device=device)
    qs = torch.as_tensor(_vector(q_std, dimension, 'q_std', positive=True), device=device)
    mean = np.asarray(gene_mean)
    if mean.ndim != 1 or not len(mean):
        raise ValueError('Gene means must be a nonempty vector')
    mean = _vector(mean, len(mean), 'gene_mean', dtype=np.float32)
    std = _vector(gene_std, len(mean), 'gene_std', positive=True, dtype=np.float32)
    for start in range(0, len(parent), batch_size):
        stop = min(start + batch_size, len(parent))
        selected = standardized_q[parent[start:stop]]
        if not np.isfinite(selected).all():
            raise ValueError('Non-finite selected molecular state')
        latent = torch.as_tensor(selected, dtype=torch.float32, device=device)
        raw_q = latent * qs + qm
        precision = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with precision:
            output = decoder(raw_q)[0]
        if output.ndim != 2 or output.shape != (stop-start, len(mean)):
            raise ValueError('Full decoder output does not match batch rows and expression statistics')
        raw = output.float().cpu().numpy()
        if not np.isfinite(raw).all():
            raise ValueError('Non-finite raw decoder output')
        values = np.maximum(raw * std + mean, 0).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite decoded expression')
        yield start, stop, values
