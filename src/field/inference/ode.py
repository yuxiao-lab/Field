"""Integrate spatial, molecular and growth fields using the evolving full state."""
from numbers import Real
import numpy as np
import torch
from ..common.sampling import _require_integer, _real_array

def _rollout_input(value, name):
    """Check finite float32 inputs once before allocating rollout batches."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex() or not torch.isfinite(value.float()).all().item():
            raise ValueError(f'{name} must contain finite real float32-compatible values')
        return value
    array = _real_array(value, name)
    if array.dtype.kind == 'f' and array.dtype.itemsize > 4:
        for start in range(0, array.size, 1_000_000):
            with np.errstate(over='ignore', invalid='ignore'):
                valid = np.isfinite(array.flat[start:start+1_000_000].astype(np.float32)).all()
            if not valid:
                raise ValueError(f'{name} must remain finite in float32')
    return array


@torch.inference_mode()
def rollout(flow_model, states, context, features, dt, source_stage,
            target_stage, batch_size, device, *, steps=200, reverse=False):
    """Integrate the original full and gene states with signed forward or reverse Euler time."""
    for name, value, minimum in (('steps', steps, 1), ('batch_size', batch_size, 1),
                                 ('source_stage', source_stage, 0), ('target_stage', target_stage, 0)):
        _require_integer(value, name, minimum)
    if not isinstance(reverse, (bool, np.bool_)):
        raise ValueError('reverse must be boolean')
    if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, Real) or not np.isfinite(dt):
        raise ValueError('Rollout interval must be a finite real number')
    states = _rollout_input(states, 'states')
    context = _rollout_input(context, 'source context')
    features = _rollout_input(features, 'time features')
    if (states.ndim != 2 or not len(states) or states.shape[1] < 3
            or tuple(context.shape) != (len(states), states.shape[1]-2)
            or features.ndim != 1 or not len(features)):
        raise ValueError('Rollout state, source context and time feature dimensions disagree')
    if getattr(flow_model, 'spatial_dim', 2) != 2 or getattr(flow_model, 'state_dim', states.shape[1]) != states.shape[1]:
        raise ValueError('Rollout state dimensions differ from the flow model')
    if getattr(flow_model, 'time_feature_dim', len(features)) != len(features):
        raise ValueError('Rollout time features differ from the flow model')
    num_stages = getattr(flow_model, 'num_stages', 0)
    if num_stages > 0 and max(source_stage, target_stage) >= num_stages:
        raise ValueError('Rollout stage ID is outside the trained model')
    if getattr(flow_model, 'training', False):
        raise ValueError('Rollout requires a model in eval mode')
    if reverse != (dt < 0) or dt == 0:
        raise ValueError("Reverse rollout requires negative dt; forward requires positive dt")
    all_state, all_q, all_logw = [], [], []
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        base = torch.as_tensor(states[start:stop], dtype=torch.float32,
                               device=device).clone()
        q = base[:, 2:].clone()
        ctx = torch.as_tensor(context[start:stop], dtype=torch.float32,
                              device=device)
        tf = torch.as_tensor(features, dtype=torch.float32, device=device)[None].expand(len(base), -1)
        s1 = torch.full((len(base),), source_stage, dtype=torch.long, device=device)
        s2 = torch.full_like(s1, target_stage)
        logw = torch.zeros(len(base), dtype=torch.float32, device=device)
        for step in range(steps):
            t = torch.full((len(base), 1), (1.0 - step / steps) if reverse else step / steps, dtype=torch.float32, device=device)
            base_velocity = flow_model(base, t, tf, source_cluster_mean=ctx,
                                   t1_stage_id=s1, t2_stage_id=s2)
            gene_velocity = flow_model(
                torch.cat([base[:, :2], q], dim=1), t, tf,
                source_cluster_mean=ctx, t1_stage_id=s1, t2_stage_id=s2,
            )["dq_dt"].float()
            q.add_(gene_velocity, alpha=dt / steps)
            base.add_(torch.cat([base_velocity["ds_dt"], base_velocity["dq_dt"]], 1),
                      alpha=dt / steps)
            logw.add_(base_velocity["dlogw_dt"].squeeze(1), alpha=dt / steps)
        all_state.append(base.cpu().numpy())
        all_q.append(q.cpu().numpy())
        all_logw.append(logw.cpu().numpy())
        print(f"[rollout] pair cells={stop:,}/{len(states):,}", flush=True)
    result = tuple(np.concatenate(x).astype(np.float32)
                   for x in (all_state, all_q, all_logw))
    if not all(np.isfinite(value).all() for value in result):
        raise ValueError('Rollout produced nonfinite states or growth weights')
    return result
