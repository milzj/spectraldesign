"""spectraldesign - A Python package for spectral design."""

from .spectral_allocation import (
    AllocationSolution,
    compute_optimal_betas,
)
from .spectral_design import (
    SpectralDesignResult,
    compute_spectral_design,
    compute_spectral_design_auto,
    compute_spectral_design_from_factor,
    compute_spectral_design_no_prior,
    flip_columns_matching_factor,
)

__all__ = [
    "compute_optimal_betas",
    "compute_spectral_design",
    "compute_spectral_design_from_factor",
    "compute_spectral_design_auto",
    "compute_spectral_design_no_prior",
    "flip_columns_matching_factor",
    "AllocationSolution",
    "SpectralDesignResult",
    "__version__",
]

__version__ = "0.1.0"
