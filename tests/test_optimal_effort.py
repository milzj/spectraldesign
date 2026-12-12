"""Examples with independently known optima for Step 4 of Algorithm 1."""

from functools import partial

import numpy as np
import pytest

from scripts.optimal_effort import k_optimal_effort, penalized_a_effort
from spectraldesign import compute_spectral_design_auto


def test_one_point_can_give_three_different_optimal_designs():
    # Figure 1. Adding s along the first axis changes 3/4 to 3/4 + s.
    # K equalizes the eigenvalues at 3/2. The penalty targets 1 instead.
    prior = np.diag([0.75, 1.5])
    common = compute_spectral_design_auto(A=prior, k=1)
    condition = compute_spectral_design_auto(A=prior, k=1, compute_optimal_effort=k_optimal_effort)
    penalized = compute_spectral_design_auto(
        A=prior, k=1, compute_optimal_effort=penalized_a_effort
    )

    for result, effort, spectrum in [
        (common, 1.0, [1.5, 1.75]),
        (condition, 0.75, [1.5, 1.5]),
        (penalized, 0.25, [1.0, 1.5]),
    ]:
        assert np.sum(result.X**2) == pytest.approx(effort)
        np.testing.assert_allclose(np.linalg.eigvalsh(prior + result.X @ result.X.T), spectrum)


def test_water_level_differs_from_total_effort():
    # Raising two eigenvalues from 1 to 1.5 costs 2 * 0.5 = 1.
    effort = partial(penalized_a_effort, rho=4 / 9)
    result = compute_spectral_design_auto(A=np.eye(2), k=4, compute_optimal_effort=effort)

    assert result.c_star == pytest.approx(1.5)
    np.testing.assert_allclose(np.sum(result.X**2, axis=0), [0.25] * 4)
    np.testing.assert_allclose(result.X @ result.X.T, 0.5 * np.eye(2), atol=1e-12)


def test_rank_limit_restricts_water_filling_to_two_directions():
    # The third eigenvalue stays at 0.75 although both rules target level 1.
    t = np.array([0.25, 0.5, 0.75, 1.0])
    assert k_optimal_effort(t, 2) == 0.75 + 0.5
    assert penalized_a_effort(t, 2) == 0.75 + 0.5


def test_both_rules_respect_the_budget_when_the_target_level_is_unreachable():
    t = np.array([0.0, 5.0])
    assert k_optimal_effort(t, 1) == 1
    assert penalized_a_effort(t, 1, rho=0.25) == 1


def test_isotropic_prior_can_make_zero_effort_optimal():
    t = np.array([2.0, 2.0])
    assert k_optimal_effort(t, 1) == 0
    assert penalized_a_effort(t, 1) == 0
    # With k >= d, the paper chooses full effort among K-optimal designs.
    assert k_optimal_effort(t, 2) == 2


def test_closed_forms_when_every_feasible_update_is_singular():
    # Every effort is optimal in the extended-value sense. Check the paper's choices.
    t = np.zeros(2)
    assert k_optimal_effort(t, 1) == 0
    assert penalized_a_effort(t, 1) == 1


@pytest.mark.parametrize("rho", [0.0, -1.0, np.inf, np.nan])
def test_quadratic_penalty_requires_a_finite_positive_coefficient(rho):
    with pytest.raises(ValueError, match="rho"):
        penalized_a_effort(np.ones(2), 1, rho=rho)
