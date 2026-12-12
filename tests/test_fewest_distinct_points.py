"""Small, independently checkable examples for Algorithm 2."""

from unittest.mock import patch

import numpy as np
import pytest

from spectraldesign import compute_spectral_design_auto, spectral_design


def check_design(X, update, counts):
    """Count repeated vectors, keeping opposite points distinct."""
    assert X.shape == (len(update), sum(counts))
    np.testing.assert_allclose(np.sum(X**2, axis=0), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(X @ X.T, update, rtol=0, atol=1e-12)
    _, multiplicities = np.unique(X.T.round(12), axis=0, return_counts=True)
    assert sorted(multiplicities, reverse=True) == counts


@pytest.mark.parametrize("prior", [{"d": 2}, {"A": np.zeros((2, 2))}, {"X0": np.empty((2, 0))}])
def test_five_observations_without_a_prior_need_three_points(prior):
    # Two sites would force three copies of one unit vector, hence a largest
    # eigenvalue of at least 3. The required update has both eigenvalues 2.5.
    result = compute_spectral_design_auto(**prior, k=5, fewest_distinct_points=True)
    check_design(result.X, 2.5 * np.eye(2), [2, 2, 1])
    assert result.relaxation_optimal_value == pytest.approx(4 / 5)


def test_one_prior_point_allows_multiplicities_three_and_two():
    # The prior has eigenvalues 0 and 1, so the optimal update has eigenvalues
    # 3 and 2. Its rank rules out a single distinct point.
    X0 = np.array([[0.6], [0.8]])
    result = compute_spectral_design_auto(X0=X0, k=5, fewest_distinct_points=True)
    check_design(result.X, 3 * np.eye(2) - X0 @ X0.T, [3, 2])


def test_second_partial_sum_rules_out_three_points():
    # The decreasing increments are (2, 1.5, 1.5). For three sites (2, 2, 1)
    # passes the first inequality but fails the second because 4 > 3.5.
    A = np.diag([0.5, 0.0, 0.5])
    update = np.diag([1.5, 2.0, 1.5])
    common = compute_spectral_design_auto(A=A, k=5)
    np.testing.assert_allclose(common.X @ common.X.T, update, atol=1e-12)

    rotate = spectral_design._match_column_norms_bendel_mickey
    with patch.object(spectral_design, "_match_column_norms_bendel_mickey", wraps=rotate) as spy:
        result = compute_spectral_design_auto(A=A, k=5, fewest_distinct_points=True)
    check_design(result.X, update, [2, 1, 1, 1])

    # Dhillon et al. use increasing order for both lists of squared norms.
    spy.assert_called_once()
    columns, targets = spy.call_args.args[:2]
    np.testing.assert_allclose(np.sum(columns**2, axis=0), [0, 1.5, 1.5, 2], atol=1e-12)
    np.testing.assert_array_equal(targets, [1, 1, 1, 2])


def test_roundoff_at_the_water_level_does_not_create_extra_points():
    # The prior spectrum is (0, 4, 4, 4). Four copies of (1, 1, 1, 1)/2
    # give the rank-one update that brings the information matrix to 4 I.
    update = np.ones((4, 4))
    A = 4 * np.eye(4) - update
    result = compute_spectral_design_auto(A=A, k=4, fewest_distinct_points=True)
    check_design(result.X, update, [4])


def test_loose_validation_tolerance_preserves_a_small_positive_increment():
    # The second increment is 1e-7, so a single point cannot realize the update.
    A = np.diag([0.0, 4 - 2e-7])
    result = compute_spectral_design_auto(A=A, k=4, fewest_distinct_points=True, tol=1e-5)
    check_design(result.X, np.diag([4 - 1e-7, 1e-7]), [2, 2])


def test_algorithm_two_requires_the_default_criterion():
    with pytest.raises(ValueError):
        compute_spectral_design_auto(
            d=2, k=5, fewest_distinct_points=True, compute_optimal_effort=lambda t, k: k
        )
