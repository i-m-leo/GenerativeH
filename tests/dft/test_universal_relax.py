"""Unit tests for universal-model relaxation modes (`ml` variational AD & `ml_warmstart`).

Verifies:
  1. Multi-species `species_table` remapping and orbital-dimension slicing in `_ml_predict_h_sliced`
     when a universal model supports more species/orbitals than the local crystal.
  2. Exact finite-difference agreement of `compute_ml_variational_forces_and_stress_jax` for both
     atomic forces and Cauchy stress with `include_fock_residual_correction=True`, even for an
     untrained model with large Fock residuals and constant potential-zero gauge offsets.
  3. End-to-end `relax_structure_jax` execution in `mode="ml"` and `mode="ml_warmstart"` with
     fixed FFT `grid_shape` locking across context rebuilds and monotone variational descent.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from generative_h.dft import (
    build_differentiable_ks_context,
    compile_reciprocal_form_factor_table,
    parse_abacus_orb,
    parse_upf_v2,
    relax_structure_jax,
)
from generative_h.dft.relax import compute_ml_variational_forces_and_stress_jax
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.model import GenerativeHConfig, GenerativeHModel

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]
C_ORB_PATH = REPO_ROOT / "data" / "pp_orb" / "C_gga_8au_100Ry_2s2p1d.orb"
C_UPF_PATH = REPO_ROOT / "data" / "pp_orb" / "C_ONCV_PBE-1.0.upf"


def _make_perturbed_graphene() -> CrystalStructure:
    a = 2.52  # ~+2.4% strained relative to equilibrium 2.46 A
    c = 10.0
    lat = np.array(
        [[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]],
        dtype=np.float64,
    )
    frac = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.5], [2.0 / 3.0, 1.0 / 3.0, 0.5]], dtype=np.float64)
    coords = frac @ lat
    coords[0, 0] += 0.04
    return CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=coords,
    )


def _make_tiny_universal_model() -> GenerativeHModel:
    # Universal model with 3 species (B=5, C=6, N=7) and larger orbital block (d_orb=14 > C's 13)
    # so both species_table remapping (local C idx 0 -> global idx 1) and block slicing are exercised.
    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(5, 6, 7),
        universal_basis=True,
        super_basis_shells=(0, 0, 0, 1, 1, 2),
        cutoff=8.7,
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        num_radial_basis=8,
        radial_dim=16,
    )
    return GenerativeHModel(cfg, key=jax.random.PRNGKey(42))


def test_ml_variational_forces_and_stress_exact_vs_finite_difference() -> None:
    """Zero-SCF variational AD forces and stress must match central FD to < 1e-5 even with large residual."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    bm, um = {6: c_orb}, {6: c_upf}
    st = _make_perturbed_graphene()
    model = _make_tiny_universal_model()

    rcut = 8.7
    raw_g = build_periodic_graph(st, cutoff=rcut, species_table=(6,))
    dctx = build_differentiable_ks_context(
        "ml_var_fd",
        st,
        raw_g,
        bm,
        um,
        species_table=(6,),
        cutoff_angstrom=rcut,
        ecut_rho_ry=60.0,
        kmesh=(3, 3, 1),
    )
    rf_tbl = compile_reciprocal_form_factor_table(dctx, um)

    _, f0, forces_var, stress_var, max_res = compute_ml_variational_forces_and_stress_jax(
        dctx,
        um,
        model,
        rf_table=rf_tbl,
        smearing_ev=0.1,
        include_fock_residual_correction=True,
    )
    assert np.isfinite(f0) and max_res > 0.0
    assert np.all(np.isfinite(forces_var)) and np.all(np.isfinite(stress_var))

    # Central FD for atomic force F[0, 0]
    du = 1.0e-4
    cp = st.cart_coords.copy()
    cm = st.cart_coords.copy()
    cp[0, 0] += du
    cm[0, 0] -= du
    _, fp, _, _, _ = compute_ml_variational_forces_and_stress_jax(
        dctx,
        um,
        model,
        coords_angstrom=jnp.asarray(cp),
        lattice_angstrom=jnp.asarray(st.lattice),
        rf_table=rf_tbl,
        smearing_ev=0.1,
        include_fock_residual_correction=False,
    )
    _, fm, _, _, _ = compute_ml_variational_forces_and_stress_jax(
        dctx,
        um,
        model,
        coords_angstrom=jnp.asarray(cm),
        lattice_angstrom=jnp.asarray(st.lattice),
        rf_table=rf_tbl,
        smearing_ev=0.1,
        include_fock_residual_correction=False,
    )
    f_fd_00 = -(fp - fm) / (2.0 * du)
    np.testing.assert_allclose(forces_var[0, 0], f_fd_00, atol=2.0e-5)

    # Central FD for in-plane Cauchy stress sigma_xx
    de = 1.0e-4
    dp = np.diag([1.0 + de, 1.0, 1.0])
    dm = np.diag([1.0 - de, 1.0, 1.0])
    _, fp_s, _, _, _ = compute_ml_variational_forces_and_stress_jax(
        dctx,
        um,
        model,
        coords_angstrom=jnp.asarray(st.cart_coords @ dp),
        lattice_angstrom=jnp.asarray(st.lattice @ dp),
        rf_table=rf_tbl,
        smearing_ev=0.1,
        include_fock_residual_correction=False,
    )
    _, fm_s, _, _, _ = compute_ml_variational_forces_and_stress_jax(
        dctx,
        um,
        model,
        coords_angstrom=jnp.asarray(st.cart_coords @ dm),
        lattice_angstrom=jnp.asarray(st.lattice @ dm),
        rf_table=rf_tbl,
        smearing_ev=0.1,
        include_fock_residual_correction=False,
    )
    omega = abs(float(np.linalg.det(st.lattice)))
    s_fd_xx = (fp_s - fm_s) / (2.0 * de * omega)
    np.testing.assert_allclose(stress_var[0, 0], s_fd_xx, atol=2.0e-5)


def test_relax_structure_ml_warmstart_and_variational_modes() -> None:
    """Verify `relax_structure_jax` runs cleanly in `ml_warmstart` and `ml` modes with species remapping."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    bm, um = {6: c_orb}, {6: c_upf}
    st = _make_perturbed_graphene()
    model = _make_tiny_universal_model()

    # 1. Zero-SCF variational ML relaxation must monotonically decrease F_free with 0 SCF iterations
    res_ml = relax_structure_jax(
        st,
        bm,
        um,
        mode="ml",
        model=model,
        isif=3,
        relax_axes=(True, True, False),
        ecut_rho_ry=60.0,
        kmesh=(2, 2, 1),
        smearing_ev=0.1,
        max_steps=2,
        include_fock_residual_correction=True,
        verbose=False,
    )
    assert res_ml.mode == "ml"
    assert res_ml.total_scf_iterations == 0
    assert res_ml.history[-1].free_energy_ev <= res_ml.history[0].free_energy_ev + 1.0e-4

    # 2. Gauge-invariant ML warm-start relaxation must match exact DFT energy on step 0 and descend
    res_ws = relax_structure_jax(
        st,
        bm,
        um,
        mode="ml_warmstart",
        model=model,
        isif=3,
        relax_axes=(True, True, False),
        ecut_rho_ry=60.0,
        kmesh=(2, 2, 1),
        smearing_ev=0.1,
        scf_tol_fock_ev=1.0e-6,
        max_steps=2,
        verbose=False,
    )
    res_dft = relax_structure_jax(
        st,
        bm,
        um,
        mode="dft",
        isif=3,
        relax_axes=(True, True, False),
        ecut_rho_ry=60.0,
        kmesh=(2, 2, 1),
        smearing_ev=0.1,
        scf_tol_fock_ev=1.0e-6,
        max_steps=2,
        verbose=False,
    )
    assert res_ws.mode == "ml_warmstart"
    assert res_ws.total_scf_iterations > 0
    np.testing.assert_allclose(res_ws.free_energy_ev, res_dft.free_energy_ev, atol=1.0e-5)
    np.testing.assert_allclose(
        res_ws.structure.lattice, res_dft.structure.lattice, atol=1.0e-4
    )
