"""Closed-form choices of effort for Step 4 of Algorithm 1.

The solver supplies the prior eigenvalues t in nondecreasing order and the
number k of design vectors. Each callback returns the total squared length
of the vectors, between zero and k.
"""

from __future__ import annotations

import math

import numpy as np


def _effort_to_level(t: np.ndarray, k: int, level: float) -> float:
    """Return min(k, Phi_k(level)) using the sparse water-filling formula."""
    # Only the smallest min(d, k) eigenvalues can receive increments.
    # Capping each increment at k also avoids overflow for large spectral gaps.
    increments = np.clip(level - np.asarray(t[:k], dtype=float), 0.0, k)
    return min(float(k), float(increments.sum()))


def k_optimal_effort(t: np.ndarray, k: int) -> float:
    """Minimize the condition number of the updated information matrix."""
    if k >= len(t):
        return float(k)
    # Stop at the largest prior eigenvalue when some directions must stay fixed.
    return _effort_to_level(t, k, t[-1])


def penalized_a_effort(t: np.ndarray, k: int, *, rho: float = 1.0) -> float:
    """Minimize tr(M^{-1}) + rho * tr(M) for M = A + X @ X.T."""
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    # The scalar term 1 / x + rho * x is minimized at x = 1 / sqrt(rho).
    return _effort_to_level(t, k, 1.0 / math.sqrt(rho))
