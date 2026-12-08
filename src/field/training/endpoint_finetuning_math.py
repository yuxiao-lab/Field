"""Endpoint-expression losses and gradients shared by fine-tuning and validation."""
from __future__ import annotations
import hashlib
import math
from numbers import Integral, Real
import numpy as np
import torch
import torch.nn.functional as F
LOSS_NAMES = ("mean", "de", "mmd", "css", "nfs")


def validate_loss_names(enabled):
    """Reject unknown or repeated losses while preserving the supplied order."""
    if (not isinstance(enabled, (tuple, list)) or any(not isinstance(name, str) or name not in LOSS_NAMES for name in enabled)
            or len(set(enabled)) != len(enabled)):
        raise ValueError('enabled must contain unique endpoint fine-tuning loss names')
    return tuple(enabled)


def _finite_tensor(value, name, shape=None):
    """Validate floating tensors without changing their values or gradient graph."""
    if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
            or (shape is not None and tuple(value.shape) != tuple(shape))
            or not torch.isfinite(value).all().item()):
        raise ValueError(f'{name} must be a finite floating tensor with the required shape')


def _finite_gradients(values):
    """Reject nonfinite gradients before they reach an optimizer or accumulated state."""
    if any(value is not None and not torch.isfinite(value).all().item() for value in values):
        raise FloatingPointError('Nonfinite endpoint fine-tuning gradient')


def gene_velocity(model, z, t, tf, ctx, s1, s2):
    gc = model._context(t, tf, s1, s2, model.gene_stage_embedding)
    gc = torch.cat([gc, model.cluster_context_encoder(ctx)], 1)
    return model.gene_head(model.gene_trunk(torch.cat([z, gc], 1))).float()


def multiscale_mmd(a, b):
    """Compute the original unbiased five-bandwidth MMD for nonempty sample pairs."""
    _finite_tensor(a, 'MMD source')
    _finite_tensor(b, 'MMD target')
    if (a.ndim != 2 or b.ndim != 2 or min(len(a), len(b)) < 2
            or a.shape[1] != b.shape[1] or a.shape[1] < 1
            or a.device != b.device or a.dtype != b.dtype):
        raise ValueError('MMD requires at least two samples with matching features, dtype and device')
    aa = torch.cdist(a, a).square()
    bb = torch.cdist(b, b).square()
    ab = torch.cdist(a, b).square()
    positive = bb.detach()[bb.detach() > 0]
    bandwidth = positive.median().clamp_min(1e-6) if positive.numel() else bb.new_tensor(1.)
    mmd = []
    for ratio in (.25, .5, 1., 2., 4.):
        kaa, kbb, kab = (torch.exp(-ratio * v / bandwidth) for v in (aa, bb, ab))
        mmd.append((kaa.sum() - kaa.diag().sum()) / (len(a) * (len(a) - 1))
                   + (kbb.sum() - kbb.diag().sum()) / (len(b) * (len(b) - 1)) - 2 * kab.mean())
    return torch.stack(mmd).mean()


def neighborhood_features(features, coordinates, k=15):
    """Average the original k nearest spatial neighbors after excluding each cell itself."""
    _finite_tensor(features, 'neighborhood features')
    if features.ndim != 2 or features.shape[1] < 1:
        raise ValueError('Neighborhood features must be a nonempty feature matrix')
    _finite_tensor(coordinates, 'neighborhood coordinates', (len(features), 2))
    if features.device != coordinates.device:
        raise ValueError('Neighborhood features and coordinates must share a device')
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k < 1:
        raise ValueError('Neighborhood k must be a positive integer')
    if len(features) <= k:
        raise ValueError(f'Need more than {k} cells for neighborhood loss')
    distance = torch.cdist(coordinates.float(), coordinates.float())
    distance.fill_diagonal_(float('inf'))
    neighbors = distance.topk(k, largest=False).indices
    return features[neighbors].mean(1)


def expression_losses(pred, target, source_mean, target_mean, scale, projection,
                      pred_xy, target_xy, enabled, rng):
    """Evaluate the unchanged endpoint objectives on valid measured-gene populations."""
    enabled = validate_loss_names(enabled)
    _finite_tensor(pred, 'prediction')
    if pred.ndim != 2 or not len(pred) or not pred.shape[1]:
        raise ValueError('Prediction must be a nonempty matrix')
    genes = pred.shape[1]
    if enabled:
        _finite_tensor(scale, 'scale', (genes,))
        if (scale <= 0).any().item() or scale.device != pred.device:
            raise ValueError('Expression scales must be positive and share the prediction device')
    if {'mean', 'de'} & set(enabled):
        _finite_tensor(target_mean, 'target mean', (genes,))
        if target_mean.device != pred.device:
            raise ValueError('Expression means must share the prediction device')
    if 'de' in enabled:
        _finite_tensor(source_mean, 'source mean', (genes,))
        if genes < 32 or source_mean.device != pred.device:
            raise ValueError('Original DE loss requires at least 32 common genes on the prediction device')
    if {'mmd', 'css', 'nfs'} & set(enabled):
        _finite_tensor(target, 'target')
        if (target.ndim != 2 or target.shape[1] != genes or not len(target)
                or target.device != pred.device or target.dtype != pred.dtype):
            raise ValueError('Expression targets must match prediction genes, dtype and device')
    if {'mmd', 'nfs'} & set(enabled):
        _finite_tensor(projection, 'projection')
        if (projection.ndim != 2 or projection.shape[0] != genes or projection.shape[1] < 1
                or projection.device != pred.device or projection.dtype != pred.dtype):
            raise ValueError('Expression projection must match prediction genes, dtype and device')
        if min(len(pred), len(target)) < 2:
            raise ValueError('MMD requires at least two cells per population')
    if 'css' in enabled and (genes < 2 or not isinstance(rng, np.random.Generator)):
        raise ValueError('CSS requires at least two common genes and a NumPy Generator')
    if 'nfs' in enabled:
        _finite_tensor(pred_xy, 'predicted coordinates', (len(pred), 2))
        _finite_tensor(target_xy, 'target coordinates', (len(target), 2))
        if (min(len(pred), len(target)) <= 15 or pred_xy.device != pred.device
                or target_xy.device != pred.device):
            raise ValueError('Original NFS loss requires more than 15 cells on each side')
    zero = pred.new_zeros(())
    result = {name: zero for name in LOSS_NAMES}
    pred_projected = target_projected = None
    if {'mmd', 'nfs'} & set(enabled):
        pred_projected = (pred / scale) @ projection
        target_projected = (target / scale) @ projection
    if 'mean' in enabled:
        result['mean'] = F.smooth_l1_loss(pred.mean(0) / scale, target_mean / scale, beta=1.)
    if 'de' in enabled:
        pred_delta = (pred.mean(0) - source_mean) / scale
        true_delta = (target_mean - source_mean) / scale
        direction = 1. - F.cosine_similarity(pred_delta[None], true_delta[None]).mean()
        k = min(512, max(32, len(true_delta) // 50))
        up = torch.topk(true_delta, k).indices
        down = torch.topk(-true_delta, k).indices
        temperature = true_delta.detach().abs().median().clamp_min(.1)
        ordering = F.softplus(-(pred_delta[up, None] - pred_delta[down][None, :]) / temperature).mean()
        result['de'] = .5 * direction + .5 * ordering
    if 'mmd' in enabled:
        result['mmd'] = multiscale_mmd(pred_projected, target_projected)
    if 'css' in enabled:
        pairs = min(20_000, len(scale) * max(len(scale) - 1, 1))
        left_np = rng.integers(0, len(scale), size=pairs)
        right_np = rng.integers(0, len(scale) - 1, size=pairs)
        right_np += right_np >= left_np
        left = torch.tensor(left_np, device=pred.device)
        right = torch.tensor(right_np, device=pred.device)
        pred_vario = (pred[:, left] - pred[:, right]).abs().clamp_min(1e-8).sqrt().mean(0)
        true_vario = (target[:, left] - target[:, right]).abs().clamp_min(1e-8).sqrt().mean(0)
        norm = true_vario.detach().median().clamp_min(.1)
        result['css'] = F.smooth_l1_loss(pred_vario / norm, true_vario / norm, beta=.5)
    if 'nfs' in enabled:
        pred_nb = neighborhood_features(pred_projected, pred_xy)
        target_nb = neighborhood_features(target_projected, target_xy)
        result['nfs'] = multiscale_mmd(pred_nb, target_nb)
    _finite_tensor(torch.stack(list(result.values())), 'endpoint losses')
    return result


def freeze_gene_only(model):
    """Train only gene and context parameters while freezing shared stages and both other fields."""
    if getattr(model, 'gene_stage_embedding', None) is not getattr(model, 'stage_embedding', None):
        raise RuntimeError('Stage sharing differs from baseline')
    if not getattr(model, 'separate_growth_trunk', False) or not hasattr(model, 'stage_embedding'):
        raise RuntimeError('Endpoint fine-tuning requires shared stages and a separate growth trunk')
    names = []
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        if name.startswith(('gene_trunk.', 'gene_head.', 'cluster_context_encoder.')):
            p.requires_grad_(True)
            names.append(name)
    return names


def param_hash(model, frozen_only=True):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not frozen_only or not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gradient_norm(loss, params, retain=True):
    """Measure the original full parameter-gradient norm and reject nonfinite calibration."""
    _finite_tensor(loss, 'calibration loss', ())
    values = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    _finite_gradients(values)
    result = math.sqrt(sum(float(g.detach().float().square().sum()) for g in values if g is not None))
    if not math.isfinite(result):
        raise FloatingPointError('Nonfinite endpoint fine-tuning calibration gradient norm')
    return result


def _gradient_dot(left, right):
    value = None
    for a, b in zip(left, right):
        if a is None or b is None:
            continue
        term = (a.float() * b.float()).sum()
        value = term if value is None else value + term
    if value is None:
        raise RuntimeError('Gradient vectors have no shared parameter support')
    return value


def _gradient_norm_sq(values):
    value = None
    for grad in values:
        if grad is None:
            continue
        term = grad.float().square().sum()
        value = term if value is None else value + term
    if value is None:
        raise RuntimeError('Gradient vector is empty')
    return value


def _gradient_add(left, right):
    return [
        b if a is None else a if b is None else a + b
        for a, b in zip(left, right)
    ]


def _gradient_scale(values, scale):
    return [None if grad is None else grad * scale for grad in values]


def _current_gradients(params):
    return [None if p.grad is None else p.grad.detach().clone() for p in params]


def _assign_gradients(params, values):
    for param, grad in zip(params, values):
        param.grad = None if grad is None else grad.detach()


def expression_backward(components, enabled, params, lambdas, warmup, mode):
    """Combine unchanged endpoint gradients with the original optional CSS projection."""
    enabled = validate_loss_names(enabled)
    if not enabled or mode not in ('sum', 'css_aux_project', 'css_total_project'):
        raise ValueError('Endpoint backward requires enabled losses and a known combination mode')
    if isinstance(warmup, (bool, np.bool_)) or not isinstance(warmup, Real) or not np.isfinite(warmup) or warmup < 0:
        raise ValueError('Endpoint warmup must be finite and nonnegative')
    params = tuple(params)
    if not params or any(not p.requires_grad for p in params):
        raise ValueError('Endpoint backward requires trainable parameters')
    for name in enabled:
        if name not in components or name not in lambdas:
            raise ValueError(f'Missing endpoint component or weight: {name}')
        _finite_tensor(components[name], name, ())
        weight = lambdas[name]
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, Real) or not np.isfinite(weight) or weight < 0:
            raise ValueError('Endpoint weights must be finite and nonnegative')
    _finite_gradients([p.grad for p in params])
    weighted = {name: lambdas[name] * warmup * components[name] for name in enabled}
    extra = sum(weighted.values())
    _finite_tensor(extra, 'weighted endpoint loss', ())
    diagnostics = dict(css_cosine_before=0., css_cosine_after=0.,
                       css_projection_fraction=0., css_conflict=0.)
    if mode == 'sum' or 'css' not in enabled:
        original_grad = _current_gradients(params)
        try:
            extra.backward()
            _finite_gradients([p.grad for p in params])
        except Exception:
            _assign_gradients(params, original_grad)
            raise
        return extra, diagnostics

    css_grad = list(torch.autograd.grad(weighted['css'], params, retain_graph=True,
                                        allow_unused=True))
    other_names = [name for name in enabled if name != 'css']
    if other_names:
        other_loss = sum(weighted[name] for name in other_names)
        other_grad = list(torch.autograd.grad(other_loss, params, retain_graph=False,
                                              allow_unused=True))
    else:
        other_grad = [None for _ in params]
    _finite_gradients(css_grad)
    _finite_gradients(other_grad)
    base_grad = _current_gradients(params)
    candidate = other_grad if mode == 'css_aux_project' else _gradient_add(base_grad, other_grad)
    dot_before = _gradient_dot(candidate, css_grad)
    candidate_sq = _gradient_norm_sq(candidate).clamp_min(1e-30)
    css_sq = _gradient_norm_sq(css_grad).clamp_min(1e-30)
    cosine_before = dot_before / (candidate_sq.sqrt() * css_sq.sqrt())
    if float(dot_before.detach()) < 0.:
        coefficient = dot_before / css_sq
        projected = _gradient_add(candidate, _gradient_scale(css_grad, -coefficient))
        removed_sq = _gradient_norm_sq(_gradient_scale(css_grad, coefficient))
        diagnostics['css_conflict'] = 1.
        diagnostics['css_projection_fraction'] = float(
            (removed_sq / candidate_sq).clamp_min(0.).sqrt().detach())
    else:
        projected = candidate
    dot_after = _gradient_dot(projected, css_grad)
    projected_sq = _gradient_norm_sq(projected).clamp_min(1e-30)
    diagnostics['css_cosine_before'] = float(cosine_before.detach())
    diagnostics['css_cosine_after'] = float(
        (dot_after / (projected_sq.sqrt() * css_sq.sqrt())).detach())
    combined = _gradient_add(projected, css_grad)
    if mode == 'css_aux_project':
        combined = _gradient_add(base_grad, combined)
    _finite_gradients(combined)
    if not all(math.isfinite(value) for value in diagnostics.values()):
        raise FloatingPointError('Nonfinite endpoint fine-tuning gradient projection diagnostics')
    _assign_gradients(params, combined)
    return extra, diagnostics
