"""Solve joint KL-regularized U-FGW with explicit log-domain Sinkhorn updates."""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.special import logsumexp, xlogy

DEFAULT_RETRY_ITERATION_LIMITS = ((100, 300), (300, 1000), (1000, 3000))
BACKEND = "field_log_sinkhorn_kl_float64_v1"


class NumericalConvergenceError(ValueError):
    """Report bounded numerical failure without returning an invalid coupling."""

    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts
        self.reason = (attempts[-1].get('reason', 'numerical_failure')
                       if attempts else 'numerical_failure')


def _finite(value, name, *, positive=False):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all() or (positive and np.any(value <= 0)):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return value


def _relative_exp_change(current, previous):
    scale = max(float(current.max()), float(previous.max()), 0.0)
    return float(np.max(np.abs(np.exp(current - scale) - np.exp(previous - scale))))


def _log_sinkhorn(cost, a, b, epsilon, rho, duals, max_iter, tol):
    """Apply the ordinary Sinkhorn stopping rule without exponentiating its kernel."""
    loga, logb = np.log(a), np.log(b)
    kernel = loga[:, None] + logb[None, :] - cost / epsilon
    if not np.isfinite(kernel).all():
        raise FloatingPointError("Nonfinite log-kernel")
    u, v = (np.array(d, dtype=np.float64, copy=True) for d in duals)
    phi_x, phi_y = (r / (r + epsilon) for r in rho)
    error = float("inf")
    for iteration in range(1, max_iter + 1):
        old_u, old_v = u, v
        u = phi_x * (loga - logsumexp(kernel + v[None, :], axis=1))
        v = phi_y * (logb - logsumexp(kernel + u[:, None], axis=0))
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise FloatingPointError("Nonfinite log-dual")
        error = 0.5 * (_relative_exp_change(u, old_u) + _relative_exp_change(v, old_v))
        if error < tol:
            break
    log_plan = kernel + u[:, None] + v[None, :]
    if not np.isfinite(log_plan).all():
        raise FloatingPointError("Nonfinite log-coupling")
    return log_plan, (u, v), {
        "iterations": iteration, "error": error, "converged": bool(error < tol),
        "tolerance": float(tol), "max_iterations": int(max_iter),
    }


def _kl_without_mass(p, q):
    return float(np.sum(xlogy(p, p) - p * np.log(q)))


def _local_cost(x, y, x2, y2, plan, a, b, linear, rho, epsilon):
    r, c = plan.sum(axis=1), plan.sum(axis=0)
    cost = (x2 @ r)[:, None] + (y2 @ c)[None, :] - 2 * ((x @ plan) @ y.T)
    cost += linear
    cost += rho[0] * _kl_without_mass(r, a) + rho[1] * _kl_without_mass(c, b)
    cost += epsilon * (np.sum(xlogy(plan, plan)) - r @ np.log(a) - c @ np.log(b))
    return cost


def _rescale_log_plan(log_plan, previous_mass):
    log_mass = float(logsumexp(log_plan))
    log_plan = log_plan + 0.5 * (np.log(previous_mass) - log_mass)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        plan = np.exp(log_plan)
    mass = float(plan.sum())
    if not np.isfinite(plan).all() or not np.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Rescaled coupling has nonfinite or zero mass")
    return plan


def _product_kl(p, q, reference):
    mp, mq, mr = float(p.sum()), float(q.sum()), float(reference.sum())
    return mq * _kl_without_mass(p, reference) + mp * _kl_without_mass(q, reference) - mp * mq + mr * mr


def _objective(x, y, p, q, a, b, linear, rho, epsilon):
    pr, pc, qr, qc = p.sum(1), p.sum(0), q.sum(1), q.sum(0)
    structure = float(pr @ (x * x) @ qr + pc @ (y * y) @ qc - 2 * np.sum(((x @ q) @ y.T) * p))
    value = structure + float(np.sum((p + q) * linear))
    value += rho[0] * _product_kl(pr, qr, a) + rho[1] * _product_kl(pc, qc, b)
    value += epsilon * _product_kl(p, q, a[:, None] * b[None, :])
    return structure, float(value)


def fused_unbalanced_gromov_wasserstein(
    Cx, Cy, wx=None, wy=None, reg_marginals=10, epsilon=0,
    divergence="kl", unbalanced_solver="sinkhorn_log", alpha=0, M=None,
    init_duals=None, init_pi=None, max_iter=100, tol=1e-7,
    max_iter_ot=500, tol_ot=1e-7, log=False, verbose=False,
    retry_iteration_limits=None,
):
    """Return two converged FUGW plans, retrying only the declared iteration budgets."""
    if divergence != "kl" or unbalanced_solver != "sinkhorn_log":
        raise ValueError("The explicit log backend supports only KL with sinkhorn_log")
    x, y = _finite(Cx, "Cx"), _finite(Cy, "Cy")
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != x.shape[1] or y.shape[0] != y.shape[1]:
        raise ValueError("Structure matrices must be square")
    n, m = len(x), len(y)
    if not n or not m:
        raise ValueError("Empty transport problem")
    a = np.ones(n) / n if wx is None else _finite(wx, "wx", positive=True)
    b = np.ones(m) / m if wy is None else _finite(wy, "wy", positive=True)
    if not np.isfinite([a.sum(), b.sum()]).all():
        raise ValueError("Reference total masses must be finite")
    if a.shape != (n,) or b.shape != (m,):
        raise ValueError("Reference mass dimensions differ from structures")
    rho = np.asarray(reg_marginals, dtype=np.float64).reshape(-1)
    if len(rho) == 1:
        rho = np.repeat(rho, 2)
    if len(rho) != 2 or not np.isfinite(rho).all() or np.any(rho < 0):
        raise ValueError("Marginal penalties must be finite and nonnegative")
    if not np.isfinite([epsilon, alpha, tol, tol_ot]).all() or epsilon <= 0 or alpha < 0 or tol <= 0 or tol_ot <= 0:
        raise ValueError("Invalid positive regularization or stopping tolerance")
    linear = np.zeros((n, m)) if M is None else alpha * 0.5 * _finite(M, "M")
    if linear.shape != (n, m):
        raise ValueError("Linear cost dimensions differ from structures")
    initial = a[:, None] * b[None, :] if init_pi is None else _finite(init_pi, "init_pi")
    if initial.shape != (n, m) or np.any(initial < 0) or not np.isfinite(initial.sum()) or initial.sum() <= 0:
        raise ValueError("Invalid initial coupling")
    duals = (np.zeros(n), np.zeros(m)) if init_duals is None else tuple(_finite(v, "init_duals") for v in init_duals)
    if len(duals) != 2 or duals[0].shape != (n,) or duals[1].shape != (m,):
        raise ValueError("Invalid initial dual dimensions")
    if any(isinstance(k, bool) or not isinstance(k, Integral) or k <= 0 for k in (max_iter, max_iter_ot)):
        raise ValueError("Iteration limits must be positive integers")
    budgets = [(int(max_iter), int(max_iter_ot))] if retry_iteration_limits is None else [tuple(v) for v in retry_iteration_limits]
    if not budgets or budgets[0] != (max_iter, max_iter_ot) or any(len(v) != 2 or any(isinstance(k, bool) or not isinstance(k, Integral) or k <= 0 for k in v) for v in budgets):
        raise ValueError("Retry budgets must start with the requested positive iteration limits")
    if any(budgets[i][0] < budgets[i-1][0] or budgets[i][1] < budgets[i-1][1] for i in range(1, len(budgets))):
        raise ValueError("Retry budgets must be nondecreasing")
    attempts = []
    x2, y2 = x * x, y * y
    for outer_limit, inner_limit in budgets:
        outer_limit, inner_limit = int(outer_limit), int(inner_limit)
        p, q = initial.copy(), initial.copy()
        dp, dq = tuple(v.copy() for v in duals), tuple(v.copy() for v in duals)
        errors, inner_errors, inner_steps, unconverged_inner = [], [], 0, 0
        attempt = {"max_iter": outer_limit, "max_iter_ot": inner_limit, "tolerance": float(tol), "tolerance_ot": float(tol_ot), "backend": BACKEND}
        try:
            for iteration in range(1, outer_limit + 1):
                previous = p.copy()
                mass = float(p.sum())
                cost = _local_cost(x.T, y.T, x2.T, y2.T, p, a, b, linear, rho, epsilon)
                log_q, dq, iq = _log_sinkhorn(cost, a, b, epsilon * mass, rho * mass, dq, inner_limit, tol_ot)
                q = _rescale_log_plan(log_q, mass)
                mass = float(q.sum())
                cost = _local_cost(x, y, x2, y2, q, a, b, linear, rho, epsilon)
                log_p, dp, ip = _log_sinkhorn(cost, a, b, epsilon * mass, rho * mass, dp, inner_limit, tol_ot)
                p = _rescale_log_plan(log_p, mass)
                error = float(np.abs(p - previous).sum())
                errors.append(error)
                inner_steps += iq["iterations"] + ip["iterations"]
                inner_errors.extend([iq["error"], ip["error"]])
                unconverged_inner += int(not iq["converged"]) + int(not ip["converged"])
                if verbose:
                    print(f"{iteration:5d}|{error:8e}|", flush=True)
                if error < tol and iq["converged"] and ip["converged"]:
                    break
            converged = bool(errors[-1] < tol and iq["converged"] and ip["converged"])
            attempt.update(iterations=iteration, final_error=errors[-1], converged=converged,
                           final_inner_sample=ip, final_inner_feature=iq,
                           inner_iterations=inner_steps, unconverged_inner_updates=unconverged_inner,
                           maximum_inner_error=max(inner_errors), reason="tolerance_reached" if converged else "iteration_budget_exhausted")
            attempts.append(attempt)
            if not converged:
                continue
            structure, objective = _objective(x, y, p, q, a, b, linear, rho, epsilon)
            if not np.isfinite([structure, objective]).all():
                raise FloatingPointError("Nonfinite two-plan objective")
            result_log = {"error": errors, "duals": dp, "duals_feature": dq,
                          "linear_cost": structure, "fugw_cost": objective,
                          "backend": BACKEND, "solver_actual_backend": BACKEND,
                          "converged": True, "attempts": attempts,
                          "inner_converged": True, "inner_sample": ip, "inner_feature": iq,
                          "max_iter": outer_limit, "max_iter_ot": inner_limit,
                          "retry_count": len(attempts) - 1,
                          "source_reference_mass": float(a.sum()), "target_reference_mass": float(b.sum()),
                          "first_plan_mass": float(p.sum()), "second_plan_mass": float(q.sum())}
            return (p, q, result_log) if log else (p, q)
        except (FloatingPointError, OverflowError) as exc:
            attempt.update(converged=False, iterations=len(errors), reason="numerical_failure", error=str(exc))
            if not attempts or attempts[-1] is not attempt:
                attempts.append(attempt)
    raise NumericalConvergenceError("U-FGW failed its unchanged convergence thresholds after bounded retries", attempts)
