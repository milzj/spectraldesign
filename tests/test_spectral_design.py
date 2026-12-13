"""Integration tests for the public design solvers and Algorithm 1."""

import numpy as np
import pytest

import spectraldesign as sd
from spectraldesign import compute_spectral_design_auto


def make_spd(d):
    """Generate a reproducible positive definite prior."""
    M = np.random.default_rng(0).standard_normal((d, d))
    return M @ M.T / d + np.eye(d)


def test_all_public_exports_are_importable():
    assert {"AllocationSolution", "flip_columns_matching_factor"} <= set(sd.__all__)
    for name in sd.__all__:
        assert hasattr(sd, name)


@pytest.mark.parametrize(
    ("A", "k"),
    [(np.diag([1.0, 1.1, 1.1, 1.3, 3.0]), 5), (make_spd(50), 100), (make_spd(10), 3)],
)
def test_design_reconstructs_target_spectrum(A, k):
    result = sd.compute_spectral_design(A, k)
    X = result.X
    update = X @ X.T
    Q = result.eigenvectors
    np.testing.assert_allclose(update, (Q * result.beta_prime) @ Q.T, atol=1e-10)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(A + update), np.sort(result.eigenvalues + result.beta_star), atol=1e-10
    )
    assert result.relaxation_optimal_value == pytest.approx(np.trace(np.linalg.inv(A + update)))
    np.testing.assert_allclose(np.sum(X**2, axis=0), 1, rtol=0, atol=1e-9)
    support = np.count_nonzero(result.beta_prime > 1e-10)
    assert np.linalg.matrix_rank(X, tol=1e-10) == support <= min(len(A), k)


def test_validation_checks_the_full_allocated_update():
    # With this prior, rotating the last two rows by 90 degrees preserves
    # the updated eigenvalues and column lengths but changes X @ X.T.
    A = np.diag([0.0, 1.0, 1.0])
    result = compute_spectral_design_auto(A=A, k=2)
    X = result.X
    wrong = result._replace(X=np.stack([X[0], -X[2], X[1]]))
    with pytest.raises(RuntimeError):
        sd.spectral_design._validate_design(wrong, tol=1e-12)


def test_design_from_factor_matches_direct():
    X0 = np.random.default_rng(0).standard_normal((4, 7))
    A = X0 @ X0.T
    direct = sd.compute_spectral_design(A, 5)
    factor = sd.compute_spectral_design_from_factor(X0, 5)

    # The eigenvector signs can differ between the eigendecomposition and SVD.
    np.testing.assert_allclose(direct.X @ direct.X.T, factor.X @ factor.X.T, atol=1e-10)
    for result in (direct, factor):
        np.testing.assert_allclose(np.linalg.norm(result.X, axis=0), 1, atol=1e-9)
        expected = np.trace(np.linalg.inv(A + result.X @ result.X.T))
        assert result.relaxation_optimal_value == pytest.approx(expected)

    np.testing.assert_allclose(direct.beta_star, factor.beta_star, atol=1e-10)
    np.testing.assert_allclose(direct.beta_prime, factor.beta_prime, atol=1e-10)
    np.testing.assert_allclose(direct.caps, factor.caps, atol=1e-10)
    assert direct.c_star == pytest.approx(factor.c_star)


@pytest.mark.parametrize("prior", [{"A": np.eye(2)}, {"X0": np.eye(2)}])
def test_two_prior_vectors_give_an_isotropic_update(prior):
    result = compute_spectral_design_auto(**prior, k=3)
    np.testing.assert_allclose(result.X @ result.X.T, 1.5 * np.eye(2), atol=1e-12)
    assert result.relaxation_optimal_value == pytest.approx(2 / 2.5)


@pytest.mark.parametrize("prior", [{"d": 3}, {"A": make_spd(3)}, {"X0": np.array([[1], [2], [3]])}])
def test_auto_defaults_preserve_the_existing_calls_and_result_fields(prior):
    if "d" in prior:
        direct = sd.compute_spectral_design_no_prior(prior["d"], 5)
    elif "A" in prior:
        direct = sd.compute_spectral_design(prior["A"], 5, 1e-12)
    else:
        direct = sd.compute_spectral_design_from_factor(prior["X0"], 5, 1e-12)

    default = compute_spectral_design_auto(**prior, k=5)
    explicit = compute_spectral_design_auto(
        **prior, k=5, test=False, tol=1e-12, fewest_distinct_points=False
    )
    assert isinstance(default, sd.SpectralDesignResult)
    assert default._fields == (
        "X",
        "beta_star",
        "beta_prime",
        "c_star",
        "caps",
        "eigenvalues",
        "eigenvectors",
        "relaxation_optimal_value",
        "optimal_value",
    )
    np.testing.assert_allclose(default.X, direct.X, atol=1e-12)
    np.testing.assert_array_equal(explicit.X, default.X)


@pytest.mark.parametrize("prior", [{"A": np.eye(2), "X0": np.eye(2)}, {}, {"d": 0}])
def test_auto_rejects_ambiguous_or_missing_prior(prior):
    with pytest.raises(ValueError):
        compute_spectral_design_auto(**prior, k=5)


@pytest.mark.parametrize("d,k", [(9, 10), (5, 5), (5, 3), (100, 120), (50, 55)])
def test_zero_prior_design_has_the_expected_spectrum(d, k):
    closed_form = sd.compute_spectral_design_no_prior(d, k)
    algorithm_one = compute_spectral_design_auto(A=np.zeros((d, d)), k=k)
    expected = np.full(d, k / d) if k >= d else np.r_[np.zeros(d - k), np.ones(k)]
    for result in (closed_form, algorithm_one):
        X = result.X
        assert X.shape == (d, k)
        np.testing.assert_allclose(np.linalg.norm(X, axis=0), 1, atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(X @ X.T), expected, atol=1e-12)


def test_dimension_only_still_uses_the_fourier_design():
    angles = np.arange(5) * (2 * np.pi / 5)
    result = compute_spectral_design_auto(d=2, k=5)
    np.testing.assert_allclose(result.X, [np.sin(angles), np.cos(angles)], atol=1e-12)


@pytest.mark.parametrize("k,expected", [(5, 0.8), (2, 2.0), (1, np.inf)])
def test_no_prior_reports_the_trace_of_the_inverse(k, expected):
    # For d=2 and k>=2 the inverse has two diagonal entries of 2/k.
    results = [
        sd.compute_spectral_design_no_prior(2, k),
        compute_spectral_design_auto(d=2, k=k),
        compute_spectral_design_auto(A=np.zeros((2, 2)), k=k),
    ]
    for result in results:
        update = result.X @ result.X.T
        if k == 1:
            assert np.linalg.matrix_rank(update) == 1
            assert result.relaxation_optimal_value == np.inf
        else:
            assert result.relaxation_optimal_value == pytest.approx(expected)
            assert result.relaxation_optimal_value == pytest.approx(np.trace(np.linalg.inv(update)))


def test_callback_receives_sorted_spectrum_and_spends_fractional_effort():
    # Only the smallest two eigenvalues may receive increments. A total of
    # 1.5 fills these to 2.25, leaving the third eigenvalue unchanged.
    A = np.diag([4.0, 1.0, 2.0])

    def effort(t, k):
        np.testing.assert_allclose(t, [1, 2, 4])
        assert k == 2
        return 1.5

    result = compute_spectral_design_auto(A=A, k=2, compute_optimal_effort=effort)
    assert result.X.shape == (3, 2)
    assert result.c_star == pytest.approx(2.25)
    np.testing.assert_allclose(np.sum(result.X**2, axis=0), 0.75, atol=1e-12)
    np.testing.assert_allclose(result.X @ result.X.T, np.diag([0, 1.25, 0.25]), atol=1e-12)
    assert result.relaxation_optimal_value == pytest.approx(2 / 2.25 + 1 / 4)


def test_zero_effort_retains_k_zero_columns():
    result = compute_spectral_design_auto(X0=np.eye(2), k=3, compute_optimal_effort=lambda t, k: 0)
    np.testing.assert_array_equal(result.X, np.zeros((2, 3)))
    assert result.relaxation_optimal_value == pytest.approx(2)


def test_dimension_only_respects_a_supplied_effort():
    result = compute_spectral_design_auto(d=2, k=4, compute_optimal_effort=lambda t, k: 0.5)
    np.testing.assert_allclose(result.X @ result.X.T, 0.25 * np.eye(2), atol=1e-12)
    np.testing.assert_allclose(np.sum(result.X**2, axis=0), 0.125, atol=1e-12)


@pytest.mark.parametrize("value", [-0.1, 2.1, np.inf, -np.inf, np.nan, None, True, "1", 1j, [1.0]])
def test_effort_must_be_a_finite_real_scalar_between_zero_and_k(value):
    with pytest.raises(ValueError):
        compute_spectral_design_auto(
            A=np.eye(2), k=2, compute_optimal_effort=lambda t, k: value, test=False
        )


def test_effort_argument_must_be_callable():
    with pytest.raises(TypeError):
        compute_spectral_design_auto(d=2, k=5, compute_optimal_effort=2.0)


@pytest.mark.parametrize("scale", [1e4, 1e8])
def test_large_isotropic_prior_preserves_the_full_budget(scale):
    for prior in ({"A": scale * np.eye(3)}, {"X0": np.sqrt(scale) * np.eye(3)}):
        result = compute_spectral_design_auto(**prior, k=4)
        np.testing.assert_allclose(result.X @ result.X.T, (4 / 3) * np.eye(3), rtol=0, atol=1e-12)
        assert result.relaxation_optimal_value == pytest.approx(3 / (scale + 4 / 3), rel=1e-12)


@pytest.mark.parametrize("u", [[3.0, 4.0, 0.0, 0.0, 0.0], np.array([-2.0, -2.0, 1.0]) / 3])
def test_rank_one_prior_and_one_observation_leave_the_matrix_singular(u):
    # The dense prior can have a tiny positive eigenvalue from roundoff.
    X0 = np.asarray(u)[:, None]
    A = X0 @ X0.T
    for prior in ({"A": A}, {"X0": X0}):
        result = compute_spectral_design_auto(**prior, k=1)
        assert np.linalg.matrix_rank(A + result.X @ result.X.T) == 2
        assert result.relaxation_optimal_value == np.inf


def test_large_eigenvalue_preserves_the_smaller_positive_eigenvalues():
    result = compute_spectral_design_auto(A=np.diag([1.0, 2.0, 1e20]), k=2)
    np.testing.assert_allclose(result.X @ result.X.T, np.diag([1.5, 0.5, 0]), atol=1e-12)
    assert result.relaxation_optimal_value == pytest.approx(0.8)


def test_callback_cannot_overwrite_the_prior_eigenvalues():
    def effort(t, k):
        t[:] = 0
        return k

    result = compute_spectral_design_auto(A=np.diag([2.0, 4.0]), k=1, compute_optimal_effort=effort)
    np.testing.assert_array_equal(result.eigenvalues, [2, 4])
    np.testing.assert_allclose(result.X @ result.X.T, np.diag([1, 0]))


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_number_of_observations_must_be_a_positive_integer(k):
    with pytest.raises(ValueError, match="positive integer"):
        compute_spectral_design_auto(d=2, k=k)


@pytest.mark.parametrize(
    "prior",
    [
        {"A": np.diag([1.0, -1.0, 1e20])},
        {"A": np.array([[1.0, 0.2], [0.0, 1.0]])},
        {"A": np.ones((2, 3))},
        {"X0": np.array([[np.nan]])},
    ],
)
def test_rejects_invalid_priors(prior):
    with pytest.raises(ValueError):
        compute_spectral_design_auto(**prior, k=2)
