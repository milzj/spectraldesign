# spectraldesign

[![DOI](https://zenodo.org/badge/1119008077.svg)](https://doi.org/10.5281/zenodo.20172844)
[![arXiv](https://img.shields.io/badge/arXiv-2605.27837-b31b1b.svg)](https://arxiv.org/abs/2605.27837)

`spectraldesign` implements the algorithms in
[Optimal Spectral Design with Prior Information](https://arxiv.org/abs/2605.27837)
by Anton J. Kleywegt, Johannes Milz, Mohit Singh, and Weijun Xie (2026).
It chooses `k` vectors in the Euclidean unit ball to optimize the spectrum of
the updated information matrix `M = A + X @ X.T`, where `A` is the prior.

[Software archive on Zenodo](https://doi.org/10.5281/zenodo.20172844) ·
[Archived version 3](https://doi.org/10.5281/zenodo.20347229)

## Install and compute a design

From the root of a [source checkout](https://github.com/milzj/spectraldesign),
create a virtual environment and install the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

```python
import numpy as np
from spectraldesign import compute_spectral_design_auto

A = np.diag([0.75, 1.5])
result = compute_spectral_design_auto(A=A, k=5)
print(result.X.shape)  # (2, 5)
print(result.X[:, 0])  # first design point
```

Choose one way to specify the prior.

| Argument | Meaning |
| --- | --- |
| `A=A` | A symmetric positive semidefinite matrix of shape `(d, d)`. |
| `X0=U` | Prior design points in the columns of `U`, giving `A = U @ U.T`. |
| `d=d` | No prior information. The default uses the closed-form design. |

By default, the solver uses the full effort `k`. The same design minimizes
every symmetric, non-increasing Schur-convex criterion, including A-, D- and
E-optimality. Different rotation choices can give different design points
with the same information matrix, so individual columns can differ from
those in earlier versions.

## Algorithm 1 with a user-supplied optimal effort

For Step 4 of Algorithm 1, pass a function `compute_optimal_effort(t, k)`.
It receives the prior eigenvalues `t` in nondecreasing order and the number
of design points `k`. Return a finite scalar in `[0, k]` equal to the total
squared length of the design vectors, `np.sum(result.X**2)`. The solver
constructs all `k` columns even for fractional or zero effort.

The two [example functions](scripts/optimal_effort.py) solve the scalar
problem in closed form. `k_optimal_effort` minimizes the condition number
of `M`. For `rho > 0`, `penalized_a_effort` minimizes
`trace(inv(M)) + rho * trace(M)`. For a fixed prior, the trace penalty
charges `rho` per unit of effort.

Run this example from the repository root to reproduce the efforts in
the first panel of Figure 1.

```python
from functools import partial

import numpy as np
from scripts.optimal_effort import k_optimal_effort, penalized_a_effort
from spectraldesign import compute_spectral_design_auto

A = np.diag([0.75, 1.5])
common = compute_spectral_design_auto(A=A, k=1)
condition = compute_spectral_design_auto(A=A, k=1, compute_optimal_effort=k_optimal_effort)
penalized = compute_spectral_design_auto(
    A=A, k=1, compute_optimal_effort=partial(penalized_a_effort, rho=1.0)
)
for design in (common, condition, penalized):
    print(round(np.sum(design.X**2), 2))  # 1.0, 0.75, 0.25
```

The default `test=True` checks the construction. You are responsible for
choosing an optimal effort for your criterion. The field
`result.relaxation_optimal_value` reports the A-criterion `trace(inv(M))`
at the selected effort, with value `inf` for a singular information matrix.
For a default design without a prior, this gives `d**2 / k` when `k >= d`
and `inf` otherwise.

## Algorithm 2 with the fewest distinct points

For the default criterion, set `fewest_distinct_points=True` to minimize
the number of distinct points among all simultaneously optimal designs.
Algorithm 2 constructs its own points, which can differ from those of
Algorithm 1. Repetitions appear as separate columns of `X`. This option
cannot be combined with `compute_optimal_effort`.

```python
import numpy as np
from spectraldesign import compute_spectral_design_auto

# An explicit empty factor selects Algorithm 1 with zero prior information.
U = np.empty((2, 0))
alg1 = compute_spectral_design_auto(X0=U, k=5)
alg2 = compute_spectral_design_auto(X0=U, k=5, fewest_distinct_points=True)
print(np.unique(alg2.X, axis=1, return_counts=True)[1])  # 2, 2, 1 in some order
np.testing.assert_allclose(alg1.X @ alg1.X.T, alg2.X @ alg2.X.T, atol=1e-12)
```

## Reproduce the illustrations

Run the [illustration script](scripts/design_illustrations.py) from the
repository root. Omit `--figure` to generate both figures at once.

```bash
python scripts/design_illustrations.py --figure 1
python scripts/design_illustrations.py --figure 2
```

The script uses LaTeX when it can render both PDF and PNG files. Otherwise,
Matplotlib uses its built-in Computer Modern fonts for the math labels.

The [output folder](output/design_illustrations/) contains the PDF and PNG files.

- [Figure 1](output/design_illustrations/figure-1.pdf) compares the three choices of effort for `k = 1, 2, 3`.
- [Figure 2](output/design_illustrations/figure-2.pdf) compares Algorithms 1 and 2
  for `k = 5` with zero, one and two prior points. The rows are also available
  separately for [Algorithm 1](output/design_illustrations/figure-2-algorithm-1.pdf)
  and [Algorithm 2](output/design_illustrations/figure-2-algorithm-2.pdf).

## Run the tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```
