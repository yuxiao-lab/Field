"""Transport convergence diagnostics and input validation contracts."""
import json

import numpy as np
import pytest

from field.transport import ScalableUFGWPairBuilder
from field.transport.dispatch import UFGW_PARAMETERS
from field.transport.pair_builders import _solver_convergence_diagnostics


def _toy_inputs():
    """Return deterministic nondegenerate latent and spatial populations."""
    rng = np.random.default_rng(13)
    return (rng.normal(size=(20, 8)), rng.normal(size=(24, 8)),
            rng.normal(size=(20, 2)), rng.normal(size=(24, 2)),
            np.full(20, 1 / 20), np.full(24, 1 / 20))


def test_legacy_solver_reports_nonconvergence_without_claiming_success():
    result = ScalableUFGWPairBuilder(**dict(UFGW_PARAMETERS, max_iter=1,
        tolerance=1e-12, unbalanced_solver='sinkhorn', retry_iteration_limits=None)).build(*_toy_inputs())
    diagnostic = result.diagnostics
    assert diagnostic["solver_iterations"] == 1
    assert diagnostic["solver_final_error"] > diagnostic["solver_tolerance"]
    assert diagnostic["solver_converged"] is False
    assert diagnostic["solver_termination_reason"] == "max_iterations_reached"
    assert diagnostic["solver_inner_convergence"] == "not_reported_by_pot"
    assert result.transport_mass > 0 and np.isfinite(result.coupling).all()
    assert diagnostic["total_objective_diagnostic"] == diagnostic["single_plan_objective_proxy"]
    assert diagnostic["objective_diagnostic_kind"] == "single_plan_proxy_not_pot_fugw_objective"
    assert diagnostic["solver_objective_kind"] == "pot_two_plan_fugw_tensor_kl"


@pytest.mark.parametrize("errors,converged,reason", [
    ([0.001], True, "tolerance_reached"),
    ([0.01], False, "max_iterations_reached"),
    ([0.1], False, "max_iterations_reached"),
    ([], False, "convergence_not_reported"),
    ([float("nan")], False, "invalid_convergence_diagnostic"),
])
def test_outer_stopping_rule_is_strict_and_missing_logs_are_not_success(errors, converged, reason):
    diagnostic = _solver_convergence_diagnostics({"error": errors}, 0.01, 1)
    assert diagnostic["solver_converged"] is converged
    assert diagnostic["solver_termination_reason"] == reason
    json.dumps(diagnostic, allow_nan=False)


def test_degenerate_cosine_and_affine_inputs_fail_before_pot(monkeypatch):
    from field.transport import pair_builders
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid inputs must fail before calling POT")
    monkeypatch.setattr(pair_builders.ot.gromov, "fused_unbalanced_gromov_wasserstein", forbidden)
    q0, q1, s0, s1, a, b = _toy_inputs()
    zero = q0.copy(); zero[0] = 0
    with pytest.raises(ValueError, match="zero-norm"):
        ScalableUFGWPairBuilder(**UFGW_PARAMETERS).build(zero, q1, s0, s1, a, b)
    with pytest.raises(ValueError, match="at least two"):
        ScalableUFGWPairBuilder(**UFGW_PARAMETERS).build(q0[:1], q1, s0[:1], s1)


def test_sparse_diagnostics_identify_the_actual_checked_iteration(monkeypatch):
    from field.transport import sparse_uot
    def full_edges(features0, features1, *args):
        i, j = np.indices((len(features0), len(features1)))
        return i.ravel(), j.ravel()
    monkeypatch.setattr(sparse_uot, "_bidirectional_candidate_edges", full_edges)
    q0, q1, s0, s1, _, _ = _toy_inputs()
    result = sparse_uot.solve_sparse_whole_slice_uot(np.c_[s0, q0], np.c_[s1, q1],
        n_pairs=32, seed=7, max_iter=15, tolerance=1e-12, scale_samples=1024)
    assert result.stats["sinkhorn_converged"] is False
    assert result.stats["sinkhorn_termination_reason"] == "max_iterations_reached"
    assert result.stats["sinkhorn_iterations"] == 15
    assert result.stats["sinkhorn_residual_iteration"] == 10
    assert result.stats["sinkhorn_log_residual"] >= result.stats["sinkhorn_tolerance"]
    assert result.transport_mass > 0


def test_sparse_invalid_cost_weights_fail_before_neighbor_search(monkeypatch):
    from field.transport import sparse_uot
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid weights must fail before neighbor search")
    monkeypatch.setattr(sparse_uot, "_bidirectional_candidate_edges", forbidden)
    q0, q1, s0, s1, _, _ = _toy_inputs()
    with pytest.raises(ValueError, match="cost weights"):
        sparse_uot.solve_sparse_whole_slice_uot(np.c_[s0, q0], np.c_[s1, q1],
            n_pairs=32, seed=7, spatial_weight=0, gene_weight=0)


def test_zero_entropy_cannot_silently_switch_sinkhorn_to_mm():
    with pytest.raises(ValueError, match="explicit mm or lbfgsb"):
        ScalableUFGWPairBuilder(**dict(UFGW_PARAMETERS, entropy_reg=0))
    builder = ScalableUFGWPairBuilder(**dict(UFGW_PARAMETERS, entropy_reg=0, unbalanced_solver="mm"))
    assert builder.unbalanced_solver == "mm"
