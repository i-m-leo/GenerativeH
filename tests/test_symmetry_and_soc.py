"""Unit tests for physical spherical harmonics, ABACUS NAO transforms, and SOC/Time-Reversal."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from generative_h.symmetry import (
    SpinorSOCConverter,
    TimeReversalIrrep,
    TimeReversalIrreps,
    abacus_to_standard_block,
    physical_spherical_harmonics,
    physical_wigner_d,
    standard_to_abacus_block,
)

jax.config.update("jax_enable_x64", True)


def test_physical_spherical_harmonics_o3_equivariance() -> None:
    """Verify Y_{lm}(O r) == D_phys(O) Y_{lm}(r) for both proper and improper O in O(3)."""
    r_vec = jnp.array([0.41, -0.73, 0.54], dtype=jnp.float64)
    rot = Rotation.from_euler("zyx", [0.82, -0.53, 1.37]).as_matrix()
    irreps_str = "0e + 1o + 2e + 3o + 4e"

    y_orig = physical_spherical_harmonics(4, r_vec, normalize=True)
    for sign in (1.0, -1.0):
        o3_mat = jnp.asarray(sign * rot, dtype=jnp.float64)
        y_rot = physical_spherical_harmonics(4, o3_mat @ r_vec, normalize=True)
        d_mat = physical_wigner_d(irreps_str, o3_mat)
        np.testing.assert_allclose(np.asarray(y_rot), np.asarray(d_mat @ y_orig), atol=1e-13)


def test_abacus_basis_roundtrip_spinless_and_spinful() -> None:
    """Verify ABACUS <-> standard real SH transformation is orthogonal & invertible."""
    rng = np.random.default_rng(7)
    ls = (0, 0, 1, 1, 2)  # 13 spatial orbitals

    blk_real = rng.normal(size=(13, 13))
    std_real = abacus_to_standard_block(blk_real, ls, ls, spinful=False)
    rec_real = standard_to_abacus_block(std_real, ls, ls, spinful=False)
    np.testing.assert_allclose(rec_real, blk_real, atol=1e-15)
    # Orthogonal transformation preserves Frobenius norm
    np.testing.assert_allclose(np.linalg.norm(std_real), np.linalg.norm(blk_real), atol=1e-14)

    blk_soc = rng.normal(size=(26, 26)) + 1.0j * rng.normal(size=(26, 26))
    std_soc = abacus_to_standard_block(blk_soc, ls, ls, spinful=True)
    rec_soc = standard_to_abacus_block(std_soc, ls, ls, spinful=True)
    np.testing.assert_allclose(rec_soc, blk_soc, atol=1e-15)


def test_time_reversal_irreps_and_spinor_soc_converter() -> None:
    """Verify TimeReversalIrreps metadata and SU(2) x O(3) x {I, T} spinor decomposition."""
    tr_irreps = TimeReversalIrreps("2x0eE + 1x1oE + 1x1eO + 1x2oE")
    assert tr_irreps.dim == 2 * 1 + 3 + 3 + 5
    assert tr_irreps.lmax == 2
    signs = tr_irreps.time_reversal_signs()
    assert np.all(signs[:5] == 1.0)
    assert np.all(signs[5:8] == -1.0)
    assert TimeReversalIrrep.from_str("1eO").mirror_parity == -1
    assert TimeReversalIrrep.from_str("1oE").mirror_parity == +1

    # Random complex spinful block round-trip decomposition & time-reversal grading
    rng = np.random.default_rng(19)
    h_full = jnp.asarray(rng.normal(size=(6, 6)) + 1.0j * rng.normal(size=(6, 6)))
    parts = SpinorSOCConverter.decompose_spin_block(h_full)
    h_rec = SpinorSOCConverter.compose_spin_block(
        parts["ls0_t_even"],
        parts["ls1_t_even"],
        parts["ls0_t_odd"],
        parts["ls1_t_odd"],
    )
    np.testing.assert_allclose(np.asarray(h_rec), np.asarray(h_full), atol=1e-14)

    # Time-reversal even part must satisfy T H_even T^{-1} == +H_even,
    # and time-reversal odd part must satisfy T H_odd T^{-1} == -H_odd!
    h_even = SpinorSOCConverter.compose_spin_block(parts["ls0_t_even"], parts["ls1_t_even"])
    h_odd = SpinorSOCConverter.compose_spin_block(
        jnp.zeros_like(parts["ls0_t_even"]),
        jnp.zeros_like(parts["ls1_t_even"]),
        parts["ls0_t_odd"],
        parts["ls1_t_odd"],
    )
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(h_even)),
        np.asarray(h_even),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(h_odd)),
        -np.asarray(h_odd),
        atol=1e-14,
    )
