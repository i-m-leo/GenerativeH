"""Unit and physics tests for collinear spin-polarized pure-JAX NAO Kohn-Sham DFT."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generative_h.dft import (
    KohnShamDFT,
    build_periodic_ks_contexts,
    discover_pp_orb_maps,
    lda_pw92_exc_density,
    lda_pw92_spin_exc_density,
    load_geometry_info_json,
    pbe_exc_density,
    pbe_spin_exc_density,
    run_nao_scf,
    run_nao_scf_spin_jax,
)
from generative_h.graph import CrystalStructure, build_periodic_graph

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_spin_polarized_lda_and_pbe_exact_limits_symmetry_and_ad() -> None:
    """Spin-polarized PW92 LSDA & Spin-PBE reduce to unpolarized limits, obey spin symmetry, and have exact AD."""
    n = jnp.array([1e-5, 0.02, 0.15, 0.85], dtype=jnp.float64)
    sig = jnp.array([1e-11, 1e-3, 0.04, 0.6], dtype=jnp.float64)

    # 1. Exact reduction to unpolarized functionals at n_up = n_dn = n/2
    e_lda_u = lda_pw92_exc_density(n)
    e_lda_s = lda_pw92_spin_exc_density(0.5 * n, 0.5 * n)
    np.testing.assert_allclose(np.asarray(e_lda_s), np.asarray(e_lda_u), rtol=1e-14, atol=1e-15)

    e_pbe_u = pbe_exc_density(n, sig)
    e_pbe_s = pbe_spin_exc_density(0.5 * n, 0.5 * n, 0.25 * sig, 0.25 * sig, sig)
    np.testing.assert_allclose(np.asarray(e_pbe_s), np.asarray(e_pbe_u), rtol=1e-14, atol=1e-15)

    # 2. Spin-exchange symmetry and Stoner/Hund stabilization (polarized < unpolarized)
    n_up = jnp.array([0.08, 0.30], dtype=jnp.float64)
    n_dn = jnp.array([0.02, 0.05], dtype=jnp.float64)
    s_uu = jnp.array([0.01, 0.09], dtype=jnp.float64)
    s_dd = jnp.array([0.002, 0.01], dtype=jnp.float64)
    s_tot = jnp.array([0.018, 0.14], dtype=jnp.float64)

    np.testing.assert_allclose(
        np.asarray(lda_pw92_spin_exc_density(n_up, n_dn)),
        np.asarray(lda_pw92_spin_exc_density(n_dn, n_up)),
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        np.asarray(pbe_spin_exc_density(n_up, n_dn, s_uu, s_dd, s_tot)),
        np.asarray(pbe_spin_exc_density(n_dn, n_up, s_dd, s_uu, s_tot)),
        rtol=1e-15,
        atol=1e-15,
    )
    n_avg = 0.5 * (n_up + n_dn)
    assert bool(jnp.all(lda_pw92_spin_exc_density(n_up, n_dn) < lda_pw92_spin_exc_density(n_avg, n_avg)))

    # 3. Finite AD gradients at vacuum (n=0) and full spin polarization (n_dn=0)
    n_edge_u = jnp.array([0.0, 0.15, 0.0], dtype=jnp.float64)
    n_edge_d = jnp.array([0.0, 0.0, 0.15], dtype=jnp.float64)
    s_edge_u = jnp.array([0.0, 0.02, 0.0], dtype=jnp.float64)
    s_edge_d = jnp.array([0.0, 0.0, 0.02], dtype=jnp.float64)
    s_edge_t = jnp.array([0.0, 0.02, 0.02], dtype=jnp.float64)
    g_lda_u, g_lda_d = jax.grad(
        lambda u, d: jnp.sum(lda_pw92_spin_exc_density(u, d)), argnums=(0, 1)
    )(n_edge_u, n_edge_d)
    assert bool(jnp.all(jnp.isfinite(g_lda_u))) and bool(jnp.all(jnp.isfinite(g_lda_d)))

    g_pbe = jax.grad(
        lambda u, d, su, sd, st: jnp.sum(pbe_spin_exc_density(u, d, su, sd, st)),
        argnums=(0, 1, 2, 3, 4),
    )(n_edge_u, n_edge_d, s_edge_u, s_edge_d, s_edge_t)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in g_pbe)

    # 4. Finite-difference gradient check for spin-PBE at interior polarized point
    eps = 1e-6
    g_u_ad, g_d_ad = jax.grad(
        lambda u, d: jnp.sum(pbe_spin_exc_density(u, d, s_uu, s_dd, s_tot)), argnums=(0, 1)
    )(n_up, n_dn)
    g_u_fd = (
        pbe_spin_exc_density(n_up + eps, n_dn, s_uu, s_dd, s_tot)
        - pbe_spin_exc_density(n_up - eps, n_dn, s_uu, s_dd, s_tot)
    ) / (2.0 * eps)
    g_d_fd = (
        pbe_spin_exc_density(n_up, n_dn + eps, s_uu, s_dd, s_tot)
        - pbe_spin_exc_density(n_up, n_dn - eps, s_uu, s_dd, s_tot)
    ) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(g_u_ad), np.asarray(g_u_fd), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(g_d_ad), np.asarray(g_d_fd), rtol=1e-7, atol=1e-9)


def test_spin_polarized_scf_matches_unpolarized_on_nonmagnetic_graphene() -> None:
    """Zero-moment spin-polarized SCF matches unpolarized SCF to `< 1e-10` eV on dense & OTF."""
    basis_map, upf_map = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(REPO_ROOT / "tests" / "fixtures" / "tiny" / "test_00_equilibrium")
    st = rec.structure
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))

    for backend in ("dense", "otf"):
        ctx = build_periodic_ks_contexts(
            [("eq_c2", st, raw_g)],
            basis_map,
            upf_map,
            cutoff_angstrom=8.7,
            ecut_rho_ry=40.0,
            base_kmesh=(3, 3, 1),
            backend=backend,
        )[0]
        scf_u = run_nao_scf(
            ctx,
            basis_map,
            upf_map,
            xc_functional="PBE",
            smearing_ev=0.05,
            max_iter=35,
            mix_beta=0.35,
            diis_history=6,
            tol_fock_ev=1e-6,
        )
        scf_s = run_nao_scf_spin_jax(
            ctx,
            basis_map,
            upf_map,
            xc_functional="PBE",
            smearing_ev=0.05,
            max_iter=35,
            mix_beta=0.35,
            diis_history=6,
            tol_fock_ev=1e-6,
            initial_magnetic_moments=np.zeros((2,), dtype=np.float64),
        )
        assert scf_u.converged and scf_s.converged
        assert abs(scf_s.total_energy_ev - scf_u.total_energy_ev) < 1e-10
        assert abs(scf_s.fermi_energy_ev - scf_u.fermi_energy_ev) < 1e-7
        assert scf_s.total_magnetization is not None and abs(scf_s.total_magnetization) < 1e-7
        np.testing.assert_allclose(scf_s.h_onsite_ev[0], scf_u.h_onsite_ev, atol=1e-6)
        np.testing.assert_allclose(scf_s.h_onsite_ev[1], scf_u.h_onsite_ev, atol=1e-6)
        np.testing.assert_allclose(scf_s.h_offsite_ev[0], scf_u.h_offsite_ev, atol=1e-6)
        np.testing.assert_allclose(scf_s.h_offsite_ev[1], scf_u.h_offsite_ev, atol=1e-6)


def test_isolated_carbon_hund_triplet_spin_symmetry_and_kohn_sham_api() -> None:
    """Isolated C atom (`2s^2 2p^2`) stabilizes Hund triplet (`M = ±2 mu_B`) with `E_spin < E_unpol`."""
    basis_map, upf_map = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    lat = np.diag([8.0, 8.0, 8.0]).astype(np.float64)
    coords = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
    st_up = CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([6], dtype=np.int32),
        cart_coords=coords,
        magnetic_moments=np.array([[0.0, 0.0, 2.0]], dtype=np.float64),
    )
    st_dn = CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([6], dtype=np.int32),
        cart_coords=coords,
        magnetic_moments=np.array([[0.0, 0.0, -2.0]], dtype=np.float64),
    )

    res_unpol = KohnShamDFT(
        st_up,
        backend="jax",
        basis_map=basis_map,
        upf_map=upf_map,
        xc="PBE",
        ecut=36.0,
        kmesh=(1, 1, 1),
        smearing=0.02,
        conv_tol=1e-5,
        max_cycle=50,
        spin_polarized=False,
    ).run()
    res_up = KohnShamDFT(
        st_up,
        backend="jax",
        basis_map=basis_map,
        upf_map=upf_map,
        xc="PBE",
        ecut=36.0,
        kmesh=(1, 1, 1),
        smearing=0.02,
        conv_tol=1e-5,
        max_cycle=50,
        spin_polarized=True,
    ).run()
    res_dn = KohnShamDFT(
        st_dn,
        backend="jax",
        basis_map=basis_map,
        upf_map=upf_map,
        xc="PBE",
        ecut=36.0,
        kmesh=(1, 1, 1),
        smearing=0.02,
        conv_tol=1e-5,
        max_cycle=50,
        spin_polarized=True,
    ).run()

    assert res_unpol.converged and res_up.converged and res_dn.converged
    assert res_up.spinful is True and res_up.h_onsite.shape == (1, 26, 26)
    # Hund's rule triplet ground state: M = +2 mu_B and strictly lower energy than spin-unpolarized
    assert res_up.total_magnetization == pytest.approx(2.0, abs=1e-2)
    assert res_dn.total_magnetization == pytest.approx(-2.0, abs=1e-2)
    assert res_up.total_energy_ev < res_unpol.total_energy_ev - 0.5
    # Exact spin-flip symmetry (+m vs -m)
    assert abs(res_up.total_energy_ev - res_dn.total_energy_ev) < 1e-9
    np.testing.assert_allclose(res_up.h_onsite[0, :13, :13], res_dn.h_onsite[0, 13:, 13:], atol=1e-7)
    np.testing.assert_allclose(res_up.h_onsite[0, 13:, 13:], res_dn.h_onsite[0, :13, :13], atol=1e-7)

    # Spinful band structure works out-of-the-box with spin-split eigenvalues
    bands = res_up.compute_bands([("G", (0.0, 0.0, 0.0)), ("X", (0.5, 0.0, 0.0))], points_per_segment=3)
    assert bands.eigenvalues_ev.shape == (3, 26)
    assert np.all(np.isfinite(bands.eigenvalues_ev))
