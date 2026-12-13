"""Water filling at fixed effort for the spectral design problem."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class AllocationSolution:
    """The relaxed and rank-feasible allocations, and the A-value at this effort."""

    c_star: float
    beta_star: np.ndarray
    beta_prime: np.ndarray
    caps: np.ndarray
    relaxation_optimal_value: float


def _psd_eigenvalues(t: np.ndarray) -> np.ndarray:
    """Clip roundoff-negative eigenvalues while preserving positive eigenvalues."""
    cutoff = len(t) * np.finfo(float).eps * np.max(np.abs(t))
    if t[0] < -cutoff:
        raise ValueError("The prior matrix must be positive semidefinite")
    return np.maximum(t, 0.0)


def _build_caps(t: np.ndarray, hat_d: int) -> np.ndarray:
    """The upper bound on updated eigenvalue j is t[j + hat_d] when present."""
    return np.concatenate((t[hat_d:], np.full(hat_d, np.inf)))


def _water_level(t: np.ndarray, effort: float) -> float:
    """Raise the lowest eigenvalues, stopping when the effort is exhausted.

    The capped sum telescopes to sum(max(c - t[j], 0)) over the first
    min(d, k) entries. Only those entries are passed here.
    """
    for j in range(1, len(t)):
        gap = float(t[j] - t[j - 1])
        if effort / j <= gap:
            return float(t[j - 1]) + effort / j
        effort -= j * gap
    return float(t[-1]) + effort / len(t)


def _compute_relaxation_optimal_value(t: np.ndarray, beta: np.ndarray) -> float:
    """Evaluate the trace of the inverse, with infinite cost at singularity."""
    spectrum = t + beta
    if np.any(spectrum <= 0):
        return math.inf
    return float(np.sum(1.0 / spectrum))


def compute_optimal_betas(
    t: np.ndarray, k: int, tol: float = 1e-12, *, effort: float | None = None
) -> AllocationSolution:
    """Allocate effort s among sorted prior eigenvalues t for k design vectors.

    By default s = k. The rank bound and caps depend on k even for fractional
    s. The updated spectra t + beta_star and t + beta_prime agree up to order.
    Only beta_prime is used to construct the design vectors.
    """
    if np.iscomplexobj(t):
        raise ValueError("Eigenvalues must be real")
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        raise ValueError("Input eigenvalue vector 't' must be non-empty")
    if t.ndim != 1 or not np.all(np.isfinite(t)):
        raise ValueError("Eigenvalues must be a finite 1D vector")
    if np.any(t[:-1] > t[1:]):
        raise ValueError("Eigenvalues must be provided in nondecreasing order")
    t = _psd_eigenvalues(t)
    if not isinstance(k, Integral) or isinstance(k, bool) or k < 0:
        raise ValueError("Budget k must be a non-negative integer")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if effort is None:
        effort = k
    if isinstance(effort, bool) or not isinstance(effort, Real) or not 0 <= effort <= k:
        raise ValueError("The optimal effort must be a finite real number in [0, k]")
    s = float(effort)
    hat_d = min(len(t), int(k))

    # Subtract the baseline before filling so a large common prior does not
    # erase small increments when subtracting t from the final level.
    shifted = t - t[0]
    level = _water_level(shifted[:hat_d], s) if s else 0.0
    beta_star = np.clip(level, shifted, _build_caps(shifted, hat_d)) - shifted
    beta_prime = np.zeros_like(t)
    beta_prime[:hat_d] = np.maximum(0.0, level - shifted[:hat_d])

    # A prior eigenvalue at exactly the water level can round just below it.
    # An extra positive increment would change the rank test in Algorithm 2.
    beta_prime[beta_prime <= 8 * np.finfo(float).eps * s] = 0.0

    for beta in (beta_star, beta_prime):
        if not math.isclose(float(beta.sum()), s, abs_tol=tol, rel_tol=tol):
            raise RuntimeError("Water filling failed to match the requested effort")

    return AllocationSolution(
        c_star=float(t[0] + level),
        beta_star=beta_star,
        beta_prime=beta_prime,
        caps=_build_caps(t, hat_d),
        relaxation_optimal_value=_compute_relaxation_optimal_value(t, beta_star),
    )
