"""Reproduce the two spectral design illustrations using the public solver."""

from __future__ import annotations

import argparse
import shutil
import warnings
from functools import lru_cache, partial
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from spectraldesign import compute_spectral_design_auto

if __package__:
    from .optimal_effort import k_optimal_effort, penalized_a_effort
else:
    from optimal_effort import k_optimal_effort, penalized_a_effort

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "design_illustrations"
ROW_HEIGHT = 3.8  # inches, including the legend
ROW_GAP = 0.16

BLUE = {"marker": "o", "color": "tab:blue", "markersize": np.sqrt(80)}
PRIOR = {"marker": "s", "color": "tab:orange", "markersize": np.sqrt(80)}
RING = {
    "marker": "o",
    "markerfacecolor": "none",
    "color": "#30343B",
    "mew": 1.45,
    "markersize": np.sqrt(178),
}
DIAMOND = {"marker": "D", "color": "tab:purple", "markersize": 8}


@lru_cache(maxsize=1)
def _latex_available() -> bool:
    """Check that Matplotlib can typeset the labels for both output formats."""
    if shutil.which("latex") is None:
        return False
    probe = Figure(figsize=(1, 0.4))
    probe.text(0.1, 0.3, r"$\rho = 1$", usetex=True)
    try:
        for ext in ("pdf", "png"):
            probe.savefig(BytesIO(), format=ext, dpi=300)
    except (OSError, RuntimeError):
        warnings.warn("LaTeX rendering failed. Using Matplotlib's Mathtext.", stacklevel=2)
        return False
    return True


def _figure(rows: int = 1) -> tuple[Figure, np.ndarray]:
    """Use the same three square panels in each row, with space for a legend above."""
    height = rows * ROW_HEIGHT + (rows - 1) * ROW_GAP
    fig = Figure(figsize=(10.46, height))
    axes = fig.subplots(rows, 3, squeeze=False)
    fig.subplots_adjust(
        left=0.003,
        right=0.997,
        bottom=0.03 / height,
        top=1 - 0.45 / height,
        wspace=0.075,
        hspace=0.2,
    )
    return fig, axes


def _save(fig: Figure, name: str, bbox: Bbox | None = None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    use_tex = _latex_available()
    for label in fig.findobj(Text):
        label.set_usetex(use_tex)
        label.set_math_fontfamily("cm")
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches=bbox)


def _panel(ax, prior: np.ndarray, k: int, limit: float) -> Line2D:
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), "k--", linewidth=0.7, alpha=0.7)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set(aspect="equal", xlim=(-limit, limit), ylim=(-limit, limit), xticks=[], yticks=[])
    ax.text(0.98, 0.98, f"$(k = {k})$", transform=ax.transAxes, ha="right", va="top")
    (handle,) = ax.plot(*prior, ls="none", zorder=1, label="Prior design points", **PRIOR)
    return handle


def _design(ax, X: np.ndarray, label: str, style: dict, *, counts: bool = True) -> Line2D:
    """Show each location once, with its multiplicity just inside the marker."""
    points, repetitions = np.unique(np.round(X, 8), axis=1, return_counts=True)
    (handle,) = ax.plot(*points, ls="none", zorder=1, label=label, **style)
    if counts:
        for point, n in zip(points.T, repetitions):
            # At k = 1 the three designs lie on one axis. Align their labels below it.
            direction = np.array([0, 1]) if X.shape[1] == 1 else point / np.linalg.norm(point)
            ax.annotate(
                f"${n}$",
                point,
                xytext=tuple(-17.5 * direction),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=11,
                bbox={"facecolor": "white", "edgecolor": "none", "boxstyle": "round,pad=0.08"},
            )
    return handle


def plot_criteria() -> None:
    """Figure 1. Compare Algorithm 1 under three choices of effort."""
    a, b = np.sqrt(3 / 8), np.sqrt(3 / 4)
    U = np.array([[-a, a], [b, b]])  # U U^T = diag(3/4, 3/2)
    A = U @ U.T
    rho = 1.0
    trace_effort = partial(penalized_a_effort, rho=rho)
    fig, axes = _figure()
    for k, ax in enumerate(axes[0], start=1):
        common = compute_spectral_design_auto(X0=U, k=k).X
        condition = compute_spectral_design_auto(
            X0=U, k=k, compute_optimal_effort=k_optimal_effort
        ).X
        penalized = compute_spectral_design_auto(X0=U, k=k, compute_optimal_effort=trace_effort).X

        # Full effort gives eigenvalues (3/2, 7/4) at k = 1 and equal eigenvalues
        # at k >= 2. K always reaches condition number one for this prior.
        a_value = np.trace(np.linalg.inv(A + common @ common.T))
        np.testing.assert_allclose(a_value, 26 / 21 if k == 1 else 4 / (k + np.trace(A)))
        np.testing.assert_allclose(np.linalg.cond(A + condition @ condition.T), 1)
        # Penalization with rho = 1 gives eigenvalues 1 and 3/2.
        M = A + penalized @ penalized.T
        np.testing.assert_allclose(np.trace(np.linalg.inv(M)) + rho * np.trace(M), 25 / 6)
        if k >= 2:
            # Both rules use full effort and the same rotations. Label shared points once.
            np.testing.assert_allclose(condition, common, atol=1e-10)

        prior = _panel(ax, U, k, limit=1.08)
        blue = _design(ax, common, r"non-increasing, Schur-convex $f$", BLUE)
        ring = _design(ax, condition, "$K$-optimal", RING, counts=k == 1)
        diamond = _design(ax, penalized, rf"$A$ + trace $(\rho = {rho:g})$", DIAMOND)

    heading = Line2D([], [], ls="none", label="Design points (Algorithm 1)")
    fig.legend(
        handles=[prior, heading, blue, ring, diamond],
        loc="center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=5,
        frameon=False,
        fontsize=12,
        handlelength=1.12,
        handletextpad=0.35,
        columnspacing=0.85 if _latex_available() else 0.55,
    )
    _save(fig, "figure-1")


def _unit_vector(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([[np.cos(angle)], [np.sin(angle)]])


def plot_algorithms() -> None:
    """Figure 2. Compare Algorithms 1 and 2 with zero, one and two prior points."""
    k = 5
    priors = (
        np.empty((2, 0)),  # An explicit empty factor selects Algorithm 1 instead of Fourier.
        1.30 * _unit_vector(17),
        np.hstack([1.15 * _unit_vector(17), 1.35 * _unit_vector(63)]),
    )
    fig, axes = _figure(rows=2)
    for j, U in enumerate(priors):
        first = compute_spectral_design_auto(X0=U, k=k).X
        second = compute_spectral_design_auto(X0=U, k=k, fewest_distinct_points=True).X

        # Both constructions equalize the updated spectrum for these three priors.
        A = U @ U.T
        target = (k + np.trace(A)) / 2 * np.eye(2)
        for i, X in enumerate((first, second)):
            np.testing.assert_allclose(A + X @ X.T, target, atol=1e-10)
            ax = axes[i, j]
            prior = _panel(ax, U, k, limit=1.35)
            blue = _design(ax, X, f"Design points (Algorithm {i + 1})", BLUE)
            if j == 0:
                fig.legend(
                    handles=[prior, blue],
                    loc="center",
                    bbox_to_anchor=(0.5, ax.get_position().y1 + 0.225 / fig.get_figheight()),
                    ncol=2,
                    frameon=False,
                    fontsize=12,
                    handlelength=1.35,
                    handletextpad=0.4,
                    columnspacing=1.45,
                )

    _save(fig, "figure-2")
    for algorithm, bottom in [(1, ROW_HEIGHT + ROW_GAP), (2, 0)]:
        row = Bbox.from_bounds(0, bottom, fig.get_figwidth(), ROW_HEIGHT)
        _save(fig, f"figure-2-algorithm-{algorithm}", row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=(1, 2), type=int, help="Generate only this figure.")
    args = parser.parse_args()
    if args.figure in (None, 1):
        plot_criteria()
    if args.figure in (None, 2):
        plot_algorithms()


if __name__ == "__main__":
    main()
