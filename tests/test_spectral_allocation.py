"""Tests for computing c*, beta*, and beta' via spectral allocation."""

import numpy as np
import pytest

import spectraldesign
from spectraldesign.spectral_allocation import _build_caps


@pytest.mark.parametrize(
    "s,level,relaxed,sparse",
    [
        (0, 1, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
        (0.5, 1.3, [0.1, 0.2, 0.2, 0, 0], [0.3, 0.2, 0, 0, 0]),
        (2, 2.05, [0.1, 0.2, 0.95, 0.75, 0], [1.05, 0.95, 0, 0, 0]),
    ],
)
def test_worked_example_at_fixed_rank_and_different_efforts(s, level, relaxed, sparse):
    t = np.array([1, 1.1, 1.1, 1.3, 3])
    result = spectraldesign.compute_optimal_betas(t, k=2, effort=s)

    assert result.c_star == pytest.approx(level)
    np.testing.assert_allclose(result.caps, [1.1, 1.3, 3, np.inf, np.inf])
    np.testing.assert_allclose(result.beta_star, relaxed, atol=1e-14)
    np.testing.assert_allclose(result.beta_prime, sparse, atol=1e-14)
    np.testing.assert_allclose(np.sort(t + result.beta_prime), t + result.beta_star)
    assert result.beta_star.sum() == pytest.approx(s)
    assert result.beta_prime.sum() == pytest.approx(s)


@pytest.mark.parametrize(
    "t,k,effort",
    [
        (np.array([0.0, 0.0, 0.0, 0.0]), 100, 100),
        (np.array([0.4, 1.2, 1.5, 2.0]), 3, 3),
        (np.array([0.5, 1.0, 2.0, 4.0]), 2, 2),
        (np.array([0.4, 0.8, 1.6, 3.2, 6.4]), 3, 3),
        (np.array([1.0, 1.1, 1.1, 1.3, 3.0]), 2, 0.5),
    ],
)
def test_rel_gen_matches_cvxpy_solution(t, k, effort):
    """Check that beta* minimizes the CVXPY relaxation for a convex symmetric f."""

    cp = pytest.importorskip("cvxpy")

    res = spectraldesign.compute_optimal_betas(t, k, effort=effort)

    beta = cp.Variable(len(t), nonneg=True)
    hat_d = min(len(t), k)

    constraints = [cp.sum(beta) <= effort]
    for j in range(len(t) - hat_d):
        constraints.append(t[j] + beta[j] <= t[j + hat_d])

    # Symmetric, convex, component-wise nonincreasing function: sum 1/(t + beta)
    objective = cp.Minimize(cp.sum(cp.inv_pos(t + beta)))
    problem = cp.Problem(objective, constraints)
    problem.solve()

    assert problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}

    candidate_obj = np.sum(1.0 / (t + np.array(res.beta_star)))
    assert candidate_obj == pytest.approx(problem.value, rel=1e-5, abs=1e-6)


def test_build_caps_basic():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    hat_d = 2

    caps = _build_caps(t, hat_d)

    assert caps.shape == t.shape
    assert caps[0] == pytest.approx(t[2])
    assert caps[1] == pytest.approx(t[3])
    assert np.isinf(caps[2])
    assert np.isinf(caps[3])


def test_zero_budget_has_no_capacity_and_leaves_the_prior_unchanged():
    t = np.array([1.0, 2.0, 5.0])
    result = spectraldesign.compute_optimal_betas(t, 0)
    assert result.c_star == t[0]
    np.testing.assert_array_equal(result.caps, t)
    np.testing.assert_array_equal(result.beta_star, np.zeros(3))
    np.testing.assert_array_equal(result.beta_prime, np.zeros(3))


@pytest.mark.parametrize(
    "t,k",
    [
        (np.array([1.0, 1.5, 2.0, 3.0]), 1),
        (np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), 2),
        (np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), 3),
        (np.linspace(0.1, 5.0, 2), 10),
        (np.linspace(0.5, 10.0, 20), 50),
        (np.linspace(1.0, 20.0, 50), 100),
    ],
)
def test_old_positional_call_spends_full_budget_and_respects_caps(t, k):
    result = spectraldesign.compute_optimal_betas(t, k, 1e-12)
    np.testing.assert_allclose(t + result.beta_star, np.clip(result.c_star, t, result.caps))
    assert result.beta_star.sum() == pytest.approx(k)
    assert result.beta_prime.sum() == pytest.approx(k)
    np.testing.assert_allclose(np.sort(t + result.beta_prime), t + result.beta_star)


def test_repeated_eigenvalues_require_the_sparse_update_in_a_different_order():
    # The capped relaxation raises the last two zero eigenvalues. The design
    # uses the first two eigenvectors, with the same final spectrum.
    t = np.array([0, 0, 0, 1])
    result = spectraldesign.compute_optimal_betas(t, 2)
    np.testing.assert_array_equal(result.beta_star, [0, 1, 1, 0])
    np.testing.assert_array_equal(result.beta_prime, [1, 1, 0, 0])
    assert result.relaxation_optimal_value == np.inf


@pytest.mark.parametrize("shift", [1e4, 1e12])
def test_increments_survive_a_large_common_prior_shift(shift):
    result = spectraldesign.compute_optimal_betas(np.full(3, shift), 4)
    np.testing.assert_allclose(result.beta_star, [4 / 3] * 3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.beta_prime, [4 / 3] * 3, rtol=0, atol=1e-12)


def test_roundoff_negative_eigenvalue_is_treated_as_zero():
    result = spectraldesign.compute_optimal_betas(np.array([-1e-16, 0.0, 1.0]), 1)
    np.testing.assert_array_equal(result.beta_prime, [1, 0, 0])
    assert result.relaxation_optimal_value == np.inf

    with pytest.raises(ValueError, match="positive semidefinite"):
        spectraldesign.compute_optimal_betas(np.array([-1e-3, 0.0, 1.0]), 1)


@pytest.mark.parametrize("effort", [-1, 2.1, np.inf, np.nan])
def test_rejects_infeasible_effort(effort):
    with pytest.raises(ValueError, match="effort"):
        spectraldesign.compute_optimal_betas(np.array([0.0, 1.0]), 2, effort=effort)


def test_compute_optimal_betas_rejects_empty_t():
    with pytest.raises(ValueError, match="non-empty"):
        spectraldesign.compute_optimal_betas(np.array([]), 1)


def test_compute_optimal_betas_rejects_unsorted_t():
    with pytest.raises(ValueError, match="nondecreasing"):
        spectraldesign.compute_optimal_betas(np.array([2.0, 1.0]), 1)


def test_compute_optimal_betas_rejects_negative_budget():
    with pytest.raises(ValueError, match="non-negative"):
        spectraldesign.compute_optimal_betas(np.array([1.0, 2.0]), -1)


def test_compute_optimal_betas_respects_constraints():
    t = np.array([0.5, 1.0, 2.0, 4.0])
    k = 3
    alloc = spectraldesign.compute_optimal_betas(t, k)

    beta = alloc.beta_star
    hat_d = min(len(t), k)

    assert np.all(beta >= 0)
    assert np.sum(beta) <= k + 1e-8

    for j in range(len(t) - hat_d):
        assert t[j] + beta[j] <= t[j + hat_d] + 1e-8
