"""Spectral design construction utilities.

Builds a design matrix whose spectrum matches the relaxation increments while
keeping columns in the unit Euclidean ball.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import Callable, NamedTuple

import numpy as np

from .spectral_allocation import _psd_eigenvalues, compute_optimal_betas


class SpectralDesignResult(NamedTuple):
    """Full spectral design output."""

    X: np.ndarray  # design matrix with columns in the unit ball
    beta_star: np.ndarray | None = None
    beta_prime: np.ndarray | None = None
    c_star: float | None = None
    caps: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None
    eigenvectors: np.ndarray | None = None
    relaxation_optimal_value: float | None = None
    optimal_value: float | None = None


def _rotate_columns(X: np.ndarray, i: int, j: int, increase: float, remaining: float) -> None:
    """Transfer squared norm from j to i by right multiplication with Q.

    In (3.2) of Dhillon et al., increase = z1 - a1 and remaining = a2 - z1,
    where z1 is the desired first diagonal entry for this individual rotation.
    Form the numerator and denominator of the stable root separately and
    normalize them as in (3.3), avoiding an unbounded tangent.
    """
    left = X[:, i].copy()
    right = X[:, j]
    cross = float(left @ right)
    root = math.hypot(cross, math.sqrt(increase) * math.sqrt(remaining))
    numerator = cross + math.copysign(root, cross)
    scale = math.hypot(remaining, numerator)
    c, s = remaining / scale, numerator / scale
    X[:, i] = c * left - s * right
    X[:, j] = s * left + c * right


def _match_column_norms_bendel_mickey(
    X: np.ndarray, z_target: np.ndarray, tol: float = 1e-10
) -> np.ndarray:
    """Apply Algorithm 3 of Dhillon, Heath, Sustik and Tropp (2005), p. 68.

    Both the starting and target squared norms are in ascending order. Each
    starting prefix sum must be at most its target prefix sum, with equal
    totals. Right rotations preserve X @ X.T and fix at least one column
    per step. A stack of unmatched indices keeps the scan linear in the
    number of columns, with O(d) work per rotation.
    """
    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix")
    if z_target.ndim != 1 or len(z_target) != X.shape[1]:
        raise ValueError("z_target must be a 1D vector of length X.shape[1]")
    Y = X.astype(float, copy=True)
    norms = np.einsum("ij,ij->j", Y, Y)
    if np.any(z_target < 0) or np.any(np.diff(z_target) < 0):
        raise ValueError("Target squared norms must be nonnegative and nondecreasing")
    if np.any(np.diff(norms) < -tol * np.maximum(1.0, norms[1:])):
        raise ValueError("Starting squared norms must be nondecreasing")

    # A squared norm computed from sqrt(k) may differ from k by an ulp.
    # Balance the bookkeeping before distributing the surplus. This changes
    # no vector, and we still check the actual squared norms after rotating.
    total = math.fsum(z_target)
    if not math.isclose(math.fsum(norms), total, rel_tol=tol, abs_tol=tol):
        raise RuntimeError("Bendel-Mickey rotations failed to match squared column norms")
    if len(norms) and norms[-1] > z_target[-1]:
        norms[-1] = total - math.fsum(norms[:-1])

    # Do not discard an entire tolerance at every column. Small deficits
    # can add up to a significant surplus at the last column.
    slack = np.minimum(tol / max(1, len(norms)), 16 * np.finfo(float).eps * z_target)
    deficits = []
    for j, target in enumerate(z_target):
        if norms[j] < target - slack[j]:
            deficits.append(j)
            continue
        correction = 0.0
        while deficits and norms[j] > target + slack[j]:
            # All indices between the latest deficit and j already match.
            i = deficits[-1]
            deficit = float(z_target[i] - norms[i])
            surplus = float(norms[j] - target)
            if deficit <= surplus:
                # Pin i, including the tie case.
                _rotate_columns(Y, i, j, deficit, float(norms[j] - z_target[i]))
                deficits.pop()
                # One surplus can feed thousands of columns. Compensate
                # repeated subtractions so the last column is accurate too.
                transfer = deficit - correction
                new_norm = norms[j] - transfer
                correction = (norms[j] - new_norm) - transfer
                norms[j] = new_norm
            else:
                # Pin j by raising i to a_i + a_j - z_j.
                _rotate_columns(Y, i, j, surplus, float(target - norms[i]))
                norms[i] += surplus
                if norms[i] >= z_target[i] - slack[i]:
                    deficits.pop()
                break

    actual = np.einsum("ij,ij->j", Y, Y)
    if not np.allclose(actual, z_target, rtol=tol, atol=tol):
        raise RuntimeError("Bendel-Mickey rotations failed to match squared column norms")
    return Y


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def compute_spectral_design_no_prior(d: int, k: int) -> SpectralDesignResult:
    """Globally optimal design for A = 0. Use coordinate vectors when k <= d.

    For k > d, return the trigonometric design with columns given by

        t_i = 2π(i-1)/k

        if d is even:
            x^i = sqrt(2/d) * (sin(t_i), cos(t_i), ..., sin(d t_i/2), cos(d t_i/2))^T

        if d is odd:
            x^i = sqrt(2/d) * (sqrt(2)/2, sin(t_i), cos(t_i), ..., sin(⌊d/2⌋ t_i), cos(⌊d/2⌋ t_i))^T

    so that ||x^i||_2 = 1 and ∑_i x^i (x^i)^T = (k/d) I_d.
    """

    d = _positive_integer(d, "d")
    k = _positive_integer(k, "k")
    if k < d + 1:
        X = np.eye(d, k)

    else:
        t = 2.0 * math.pi * np.arange(k, dtype=float) / float(k)  # shape (k,)
        X = np.zeros((d, k), dtype=float)

        if d % 2 == 0:
            # d even: pairs (sin(j t_i), cos(j t_i)) for j = 1,...,d/2
            m = d // 2
            freqs = np.arange(1, m + 1, dtype=float)[:, None]  # (m,1)
            angles = freqs * t[None, :]  # (m,k)

            X[0::2, :] = np.sin(angles)  # rows 0,2,4,... → sin(j t_i)
            X[1::2, :] = np.cos(angles)  # rows 1,3,5,... → cos(j t_i)
        else:
            # d odd: first coordinate sqrt(2)/2, then pairs as above up to floor(d/2)
            m = d // 2  # floor(d/2)

            # Unscaled first row value is sqrt(2)/2; scaling by sqrt(2/d) is applied later.
            X[0, :] = math.sqrt(2.0) / 2.0

            if m > 0:
                freqs = np.arange(1, m + 1, dtype=float)[:, None]  # (m,1)
                angles = freqs * t[None, :]  # (m,k)

                X[1::2, :] = np.sin(angles)  # rows 1,3,5,...
                X[2::2, :] = np.cos(angles)  # rows 2,4,6,...

        # Global scaling √(2/d)
        X *= math.sqrt(2.0 / float(d))

    return SpectralDesignResult(X=X, relaxation_optimal_value=d**2 / k if k >= d else math.inf)


def _balanced_counts(beta_prime: np.ndarray, k: int) -> np.ndarray:
    """Algorithm 2, Step 2. Test descending partial sums for each candidate."""
    nu = np.count_nonzero(beta_prime)
    prefix = np.cumsum(beta_prime[:nu])
    indices = np.arange(1, nu + 1)
    # This is an integer feasibility test. A loose user tolerance for the
    # final checks must not turn an infeasible number of sites into a feasible one.
    rounding = 8 * np.finfo(float).eps * nu * k
    for ell in range(nu, min(k, 2 * nu - 1) + 1):
        q, r = divmod(k, ell)
        # r counts are q + 1 and the rest are q.
        if np.all(q * indices + np.minimum(indices, r) <= prefix + rounding):
            counts = np.full(ell, q, dtype=int)
            counts[:r] += 1
            return counts
    raise RuntimeError("No feasible multiplicities for the full-budget allocation")


def _construct_design(
    Q: np.ndarray,
    beta_prime: np.ndarray,
    k: int,
    effort: float,
    fewest_distinct_points: bool,
    tol: float,
) -> np.ndarray:
    """Realize the chosen update directly in the prior eigenbasis."""
    if fewest_distinct_points:
        counts = _balanced_counts(beta_prime, k)
        targets = counts[::-1]
    else:
        targets = np.full(k, effort / k)

    # The paper orders beta' and the multiplicities from largest to smallest.
    # Dhillon et al. use the opposite order. Reverse the *weighted columns*
    # together, keeping each increment attached to its original eigenvector.
    nu = np.count_nonzero(beta_prime)
    Y = np.zeros((len(beta_prime), len(targets)))
    Y[:, :nu] = Q[:, :nu] * np.sqrt(beta_prime[:nu])
    Z = _match_column_norms_bendel_mickey(Y[:, ::-1], targets, tol=tol)
    if not fewest_distinct_points:
        return Z

    # Algorithm 2 constructs its own sites, then expands their multiplicities.
    sites = Z[:, ::-1] / np.sqrt(counts)
    return np.repeat(sites, counts, axis=1)


def _prior_eigendecomposition(A: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted eigenpairs of a symmetric positive semidefinite prior."""
    if np.iscomplexobj(A):
        raise ValueError("A must be real")
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not A.shape[0]:
        raise ValueError("A must be a nonempty square matrix")
    if not np.all(np.isfinite(A)) or not np.allclose(A, A.T, rtol=tol, atol=tol):
        raise ValueError("A must be finite and symmetric")
    if np.any(np.diag(A) < 0):
        raise ValueError("The prior matrix must be positive semidefinite")
    t, Q = np.linalg.eigh(0.5 * A + 0.5 * A.T)
    t = _psd_eigenvalues(t)
    # A computed null eigenvalue can also round slightly *above* zero.
    # Check numerical rank after diagonal scaling. Congruence preserves rank,
    # so diag(1, 2, 1e20) retains all three directions despite their scales.
    if np.any((t > 0) & (t <= len(t) * np.finfo(float).eps * t[-1])):
        scale = np.sqrt(np.diag(A))
        scale[scale == 0] = 1
        rank = np.linalg.matrix_rank(A / scale[:, None] / scale[None, :], hermitian=True)
        t[: len(t) - rank] = 0
    return t, Q


def _factor_eigendecomposition(X0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the factor directly, retaining a complete basis for its nullspace."""
    if np.iscomplexobj(X0):
        raise ValueError("X0 must be real")
    X0 = np.asarray(X0, dtype=float)
    if X0.ndim != 2 or not X0.shape[0] or not np.all(np.isfinite(X0)):
        raise ValueError("X0 must be a finite 2D matrix with positive row dimension")
    d, n = X0.shape
    # Avoid the n-by-n right singular basis for a wide factor.
    U, singular, _ = np.linalg.svd(X0, full_matrices=n < d)
    if singular.size and singular[-1] <= max(d, n) * np.finfo(float).eps * singular[0]:
        scale = np.max(np.abs(X0), axis=1, keepdims=True)
        scale[scale == 0] = 1
        rank = np.linalg.matrix_rank(X0 / scale)
        singular[rank:] = 0
    t = np.zeros(d)
    t[: len(singular)] = singular**2
    order = np.argsort(t, kind="stable")
    return t[order], U[:, order]


def _design_from_eigendecomposition(
    t: np.ndarray,
    Q: np.ndarray,
    k: int,
    tol: float,
    compute_optimal_effort: Callable[[np.ndarray, int], float] | None = None,
    fewest_distinct_points: bool = False,
) -> SpectralDesignResult:
    """Apply the selected effort rule and construct the corresponding design."""
    k = _positive_integer(k, "k")
    if compute_optimal_effort is None:
        effort = k
    else:
        # A callback may modify its input. Keep the solver's eigenpairs intact.
        effort = compute_optimal_effort(t.copy(), k)
        if effort is None:
            raise ValueError("The optimal effort must be a finite real number in [0, k]")
    alloc = compute_optimal_betas(t, k, tol, effort=effort)
    X = _construct_design(Q, alloc.beta_prime, k, float(effort), fewest_distinct_points, tol)
    return SpectralDesignResult(
        X=X,
        beta_star=alloc.beta_star,
        beta_prime=alloc.beta_prime,
        c_star=alloc.c_star,
        caps=alloc.caps,
        eigenvalues=t,
        eigenvectors=Q,
        relaxation_optimal_value=alloc.relaxation_optimal_value,
    )


def compute_spectral_design(A: np.ndarray, k: int, tol: float = 1e-9) -> SpectralDesignResult:
    """Construct a common optimal design for a positive semidefinite prior A."""
    return _design_from_eigendecomposition(*_prior_eigendecomposition(A, tol), k, tol)


def compute_spectral_design_from_factor(
    X0: np.ndarray, k: int, tol: float = 1e-12
) -> SpectralDesignResult:
    """Construct a common optimal design from a factor X0 with A = X0 @ X0.T."""
    return _design_from_eigendecomposition(*_factor_eigendecomposition(X0), k, tol)


def _validate_design(res: SpectralDesignResult, tol: float) -> None:
    """Check the realized update, including its orientation in the original basis."""
    X = res.X
    d, k = X.shape
    if res.beta_prime is None:  # Closed-form design without a prior
        if k <= d:
            # The coordinate construction needs O(d k) space even for k = 1.
            if not np.array_equal(X, np.eye(d, k)):
                raise RuntimeError("Incorrect coordinate design")
            return
        target = 1.0
        expected = (k / d) * np.eye(d)
    else:
        target = float(res.beta_prime.sum()) / k
        expected = (res.eigenvectors * res.beta_prime) @ res.eigenvectors.T
        if not np.allclose(
            np.sort(res.eigenvalues + res.beta_prime),
            res.eigenvalues + res.beta_star,
            atol=tol,
            rtol=tol,
        ):
            raise RuntimeError("The sparse update does not realize the relaxed spectrum")
    norms = np.einsum("ij,ij->j", X, X)
    if not np.allclose(norms, target, rtol=tol, atol=tol):
        raise RuntimeError("Computed design has incorrect squared column norms")
    # Compare relative to the scale of the update. Individual off-diagonal
    # entries can vanish by cancellation when summing many outer products.
    scale = max(1.0, float(np.max(np.abs(expected))))
    if not np.allclose(X @ X.T, expected, rtol=0, atol=tol * scale):
        raise RuntimeError("Computed design does not realize the allocated covariance")


def compute_spectral_design_auto(
    *,
    A: np.ndarray | None = None,
    X0: np.ndarray | None = None,
    k: int,
    d: int | None = None,
    tol: float = 1e-12,
    test: bool = True,
    compute_optimal_effort: Callable[[np.ndarray, int], float] | None = None,
    fewest_distinct_points: bool = False,
) -> SpectralDesignResult:
    """Construct k design vectors, returned as the columns of result.X.

    Supply the prior A, its factor X0, or just the dimension d. The default
    is simultaneously optimal for symmetric, non-increasing Schur-convex
    criteria. With d alone the default uses the closed-form construction.

    For Algorithm 1, compute_optimal_effort(t, k) may supply the total squared
    length in [0, k] given the nondecreasing prior eigenvalues t. The caller
    is responsible for optimality. The reported relaxation_optimal_value
    remains the trace of the inverse at the selected effort.

    With the default criterion, fewest_distinct_points=True selects Algorithm 2.
    It minimizes the number of distinct locations among simultaneously optimal
    designs. Set test=False to skip the full matrix and spectrum checks.
    """
    k = _positive_integer(k, "k")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if A is not None and X0 is not None:
        raise ValueError("Provide at most one of A or X0")
    if not isinstance(fewest_distinct_points, (bool, np.bool_)):
        raise TypeError("fewest_distinct_points must be a boolean")
    if compute_optimal_effort is not None:
        if fewest_distinct_points:
            raise ValueError("fewest_distinct_points requires the default criterion")
        if not callable(compute_optimal_effort):
            raise TypeError("compute_optimal_effort must be callable")

    if A is None and X0 is None:
        d = _positive_integer(d, "d")
        if compute_optimal_effort is None and not fewest_distinct_points:
            res = compute_spectral_design_no_prior(d, k)
            if test:
                _validate_design(res, tol)
            return res
        t, Q = np.zeros(d), np.eye(d)
    elif X0 is not None:
        t, Q = _factor_eigendecomposition(X0)
    else:
        t, Q = _prior_eigendecomposition(A, tol)

    res = _design_from_eigendecomposition(
        t, Q, k, tol, compute_optimal_effort, fewest_distinct_points
    )
    if test:
        _validate_design(res, tol)
    return res


def flip_columns_matching_factor(X: np.ndarray, X0: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """
    Given A = X0 X0^T and a design matrix X, flip the sign of any column of X
    that coincides with a column of X0 (within a tolerance).

    Parameters
    ----------
    X : np.ndarray, shape (d, k)
        Design matrix to be adjusted.
    X0 : np.ndarray, shape (d, m)
        Factor matrix such that A = X0 X0^T.
    tol : float, optional
        Absolute tolerance used to decide column equality.

    Returns
    -------
    np.ndarray
        Copy of X with matching columns replaced by their negatives.
    """
    if X.ndim != 2 or X0.ndim != 2:
        raise ValueError("X and X0 must be 2D matrices")
    if X.shape[0] != X0.shape[0]:
        raise ValueError("X and X0 must have the same number of rows")

    X_flipped = X.copy()
    d, k = X.shape
    _, m0 = X0.shape

    for j in range(k):
        col = X_flipped[:, j : j + 1]  # (d, 1)
        # Compare against all columns of X0 via broadcasting.
        diff = np.abs(X0 - col)  # (d, m0)
        max_diff = diff.max(axis=0)  # (m0,)
        if np.any(max_diff <= tol):
            X_flipped[:, j] *= -1.0

    return X_flipped
