"""Check log-domain transport equivalence, underflow handling and bounded failure."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from field.transport.log_ufgw import (
    BACKEND,
    NumericalConvergenceError,
    _log_sinkhorn,
    _relative_exp_change,
    fused_unbalanced_gromov_wasserstein,
)


def _problem():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(7, 2)), rng.normal(size=(5, 2))
    return cdist(x, x), cdist(y, y), dict(
        wx=np.ones(7) / 7, wy=np.ones(5) / 7,
        reg_marginals=1, epsilon=.03, alpha=1, M=cdist(x, y),
        divergence="kl", unbalanced_solver="sinkhorn_log", max_iter=100,
        tol=1e-5, max_iter_ot=300, tol_ot=1e-6, log=True,
    )


def test_normal_two_plan_objective_and_unequal_masses_match_pot():
    import ot
    x, y, kwargs = _problem()
    p, q, baseline = ot.gromov.fused_unbalanced_gromov_wasserstein(x, y, **kwargs)
    actual_p, actual_q, result = fused_unbalanced_gromov_wasserstein(x, y, **kwargs)
    np.testing.assert_allclose(actual_p, p, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_q, q, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result["fugw_cost"], baseline["fugw_cost"], rtol=1e-10)
    assert len(result["error"]) == len(baseline["error"])
    assert result["target_reference_mass"] == pytest.approx(5 / 7)
    assert result["source_reference_mass"] == pytest.approx(1)
    assert result["solver_actual_backend"] == BACKEND
    assert result["inner_converged"] and result["converged"]


def test_relative_change_is_original_stopping_criterion_without_overflow():
    current, previous = np.array([2., -4.]), np.array([1.5, -3.])
    expected = np.max(abs(np.exp(current) - np.exp(previous))) / max(np.exp(current).max(), np.exp(previous).max(), 1)
    assert _relative_exp_change(current, previous) == pytest.approx(expected)
    assert np.isfinite(_relative_exp_change(current + 1000, previous + 1000))


def test_log_sinkhorn_recovers_a_kernel_that_underflows():
    a, b = np.array([.5, .5]), np.array([.1, .1])
    cost = np.array([[100., 101.], [101., 100.]])
    assert not np.exp(-cost / .03).any()
    log_plan, (u, v), info = _log_sinkhorn(cost, a, b, .03, np.array([1., 1.]), (np.zeros(2), np.zeros(2)), 3000, 1e-6)
    assert info["converged"]
    assert np.isfinite(log_plan).all() and np.exp(logsumexp(log_plan)) > 0
    log_row, log_column = logsumexp(log_plan, axis=1), logsumexp(log_plan, axis=0)
    residual = cost + .03 * (log_plan - np.log(a[:, None] * b[None, :])) + (log_row - np.log(a))[:, None] + (log_column - np.log(b))[None, :]
    assert np.max(abs(residual)) < 1e-5


def test_exhausted_budget_raises_and_records_attempts():
    x, y, kwargs = _problem()
    kwargs.update(max_iter=1, max_iter_ot=1)
    with pytest.raises(NumericalConvergenceError) as caught:
        fused_unbalanced_gromov_wasserstein(x, y, **kwargs)
    assert len(caught.value.attempts) == 1
    assert not caught.value.attempts[0]["converged"]
    assert caught.value.attempts[0]["max_iter"] == 1


def test_retry_only_expands_declared_budgets():
    x, y, kwargs = _problem()
    kwargs.update(max_iter=1, max_iter_ot=1)
    _, _, result = fused_unbalanced_gromov_wasserstein(x, y, **kwargs, retry_iteration_limits=((1, 1), (100, 300)))
    assert result["retry_count"] == 1
    assert [v["max_iter"] for v in result["attempts"]] == [1, 100]
    assert all(v["tolerance"] == 1e-5 and v["tolerance_ot"] == 1e-6 for v in result["attempts"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0., -1.])
def test_invalid_reference_mass_is_not_repaired(bad):
    x, y, kwargs = _problem()
    kwargs["wx"][0] = bad
    with pytest.raises(ValueError, match="wx"):
        fused_unbalanced_gromov_wasserstein(x, y, **kwargs)
