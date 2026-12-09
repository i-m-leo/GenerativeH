"""Periodic Bloch k-space Hamiltonian assembly and generalized eigenvalue band solvers."""

from generative_h.physics.band import (
    BandPathResult,
    assemble_bloch_matrices,
    compute_band_structure,
    make_kpath,
    plot_band_comparison,
    solve_bloch_bands_jax,
)

__all__ = [
    "BandPathResult",
    "assemble_bloch_matrices",
    "compute_band_structure",
    "make_kpath",
    "plot_band_comparison",
    "solve_bloch_bands_jax",
]
