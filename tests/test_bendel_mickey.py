"""Unit tests for the one-sided generalized Bendel--Mickey column-norm matcher.

Reference: I. S. Dhillon, R. W. Heath Jr., M. A. Sustik, and J. A. Tropp,
"Generalized finite algorithms for constructing Hermitian matrices with
prescribed diagonal and spectrum," SIAM J. Matrix Anal. Appl., 27(1):61--71,
2005. Algorithm 3.
"""

import numpy as np
import pytest

from spectraldesign import spectral_design
from spectraldesign.spectral_design import _match_column_norms_bendel_mickey


def _col_sq_norms(X: np.ndarray) -> np.ndarray:
    return np.einsum("dn,dn->n", X, X)


def _check(Y, X_sorted, z, atol=1e-9):
    """Common assertions: norms match target and XX^T preserved."""
    np.testing.assert_allclose(_col_sq_norms(Y), z, rtol=0, atol=atol)
    np.testing.assert_allclose(Y @ Y.T, X_sorted @ X_sorted.T, rtol=0, atol=atol)


def test_uniform_target_random():
    rng = np.random.default_rng(42)
    d, N = 5, 10
    X = rng.standard_normal((d, N))
    a = _col_sq_norms(X)
    perm = np.argsort(a)
    X_sorted = X[:, perm]

    z = np.full(N, float(a.sum()) / N)
    # constant z is majorized by any a with the same sum

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    _check(Y, X_sorted, z)


def test_noop_when_already_matched():
    rng = np.random.default_rng(0)
    d, N = 4, 6
    X = rng.standard_normal((d, N))
    a = _col_sq_norms(X)
    perm = np.argsort(a)
    X_sorted = X[:, perm]
    z = a[perm].copy()

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    # No deficit/surplus, so the function should return its input unchanged.
    np.testing.assert_allclose(Y, X_sorted, atol=1e-14)


def test_singleton_column():
    X = np.array([[1.0], [2.0], [3.0]])
    z = np.array([float(np.sum(X**2))])
    Y = _match_column_norms_bendel_mickey(X, z, tol=1e-12)
    np.testing.assert_allclose(Y, X, atol=1e-14)


def test_concentrated_to_uniform():
    """All mass starts in one column; algorithm must spread it uniformly."""
    X = np.zeros((3, 4))
    X[0, 0] = 2.0  # column 0 has squared norm 4; others are zero
    # Sort ascending: zeros first, the heavy column last.
    X_sorted = X[:, [1, 2, 3, 0]]
    z = np.full(4, 1.0)

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    _check(Y, X_sorted, z)


def test_two_columns_exact():
    """Closed-form check for N=2: one rotation suffices, exact arithmetic OK."""
    X = np.array([[1.0, 0.0], [0.0, 3.0]])  # a = (1, 9)
    X_sorted = X
    z = np.array([5.0, 5.0])  # mean of (1, 9) = 5; z is constant => majorized

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    _check(Y, X_sorted, z, atol=1e-12)


def test_zero_matrix_zero_target():
    X = np.zeros((4, 5))
    z = np.zeros(5)
    Y = _match_column_norms_bendel_mickey(X, z, tol=1e-12)
    _check(Y, X, z, atol=1e-14)


@pytest.mark.parametrize(
    "d,N,seed", [(3, 5, 0), (10, 8, 1), (5, 5, 2), (1, 4, 3), (8, 12, 4), (20, 4, 5)]
)
def test_random_uniform_target(d, N, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((d, N))
    a = _col_sq_norms(X)
    perm = np.argsort(a)
    X_sorted = X[:, perm]
    z = np.full(N, float(a.sum()) / N)

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    _check(Y, X_sorted, z, atol=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_nonuniform_target(seed):
    """Nonuniform target: build z from a doubly stochastic mixture of a so z is majorized by a."""
    rng = np.random.default_rng(seed)
    d, N = 6, 7
    X = rng.standard_normal((d, N))
    a = _col_sq_norms(X)
    perm = np.argsort(a)
    X_sorted = X[:, perm]
    a_sorted = a[perm]

    # Construct z by averaging neighbors: clearly majorized by a_sorted (T-transform).
    z = a_sorted.copy()
    for i in range(0, N - 1, 2):
        m = 0.5 * (z[i] + z[i + 1])
        z[i] = m
        z[i + 1] = m
    z = np.sort(z)  # ensure ascending

    Y = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    _check(Y, X_sorted, z, atol=1e-9)


def test_input_validation():
    with pytest.raises(ValueError):
        _match_column_norms_bendel_mickey(np.zeros(5), np.zeros(5))  # not 2D
    with pytest.raises(ValueError):
        _match_column_norms_bendel_mickey(np.zeros((3, 4)), np.zeros(5))  # length mismatch


def test_does_not_mutate_input():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((4, 6))
    a = _col_sq_norms(X)
    perm = np.argsort(a)
    X_sorted = X[:, perm]
    X_before = X_sorted.copy()
    z = np.full(6, float(a.sum()) / 6)

    _ = _match_column_norms_bendel_mickey(X_sorted, z, tol=1e-12)
    np.testing.assert_array_equal(X_sorted, X_before)


def test_rotate_the_last_unmatched_deficit_before_the_surplus(monkeypatch):
    # Initial squared norms (0, 1/2, 5/2). Pairing columns 1 and 3
    # immediately would skip the unmatched middle column.
    X = np.diag(np.sqrt([0.0, 0.5, 2.5]))
    pairs = []
    rotate = spectral_design._rotate_columns

    def record_pair(matrix, i, j, increase, remaining):
        pairs.append((i + 1, j + 1))
        rotate(matrix, i, j, increase, remaining)

    monkeypatch.setattr(spectral_design, "_rotate_columns", record_pair)
    Y = _match_column_norms_bendel_mickey(X, np.ones(3))
    assert pairs == [(2, 3), (1, 3)]
    _check(Y, X, np.ones(3), atol=1e-14)


def test_pin_the_surplus_first_when_it_has_the_smaller_discrepancy():
    # Squared norms (0, 4, 9) move first to (1, 3, 9), then (3, 3, 7).
    X = np.diag([0.0, 2.0, 3.0])
    targets = np.array([3, 3, 7])
    Y = _match_column_norms_bendel_mickey(X, targets)
    _check(Y, X, targets, atol=1e-14)
    np.testing.assert_allclose(Y[:, 1], [0, np.sqrt(3), 0], atol=1e-14)


@pytest.mark.parametrize("sign", [-1, 1])
def test_stable_rotation_root_for_nonorthogonal_columns(sign):
    # Equation (3.2) gives tan(theta) = (sign +/- 2) / 3.
    # The root avoiding cancellation is sign, so c = |s| = 1/sqrt(2).
    X = np.array([[1, sign], [0, 2]])
    targets = np.array([2, 4])
    Y = _match_column_norms_bendel_mickey(X, targets)
    expected = np.sqrt(2) * np.array([[0, sign], [-sign, 1]])
    np.testing.assert_allclose(Y, expected, atol=1e-14)
    _check(Y, X, targets, atol=1e-14)


def test_small_deficits_must_be_transferred_when_their_sum_matters():
    # Each deficit is less than tol but their sum exceeds it by a factor of 10.
    tol = 1e-9
    X = np.diag(np.sqrt([1 - tol / 2] * 20 + [1 + 10 * tol]))
    targets = np.ones(21)
    Y = _match_column_norms_bendel_mickey(X, targets, tol)
    _check(Y, X, targets, atol=tol)


def test_invalid_majorization_cannot_silently_return_unmatched_columns():
    with pytest.raises(RuntimeError, match="failed to match squared column norms"):
        _match_column_norms_bendel_mickey(np.eye(2), np.array([0.5, 1.5]))


@pytest.mark.parametrize("k,effort", [(3000, 1000), (16404, 16404)])
def test_one_surplus_supplies_many_columns(k, effort):
    # Transferring 1/3 at a time accumulates subtraction error. Even at unit
    # effort per column, squaring sqrt(16404) introduces a 3.6e-12 error.
    X = np.zeros((1, k))
    X[0, -1] = np.sqrt(effort)
    target = np.full(k, effort / k)
    Y = _match_column_norms_bendel_mickey(X, target, tol=1e-12)
    np.testing.assert_allclose(_col_sq_norms(Y), target, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Y @ Y.T, [[effort]], rtol=1e-12)
