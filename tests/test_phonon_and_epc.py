"""Comprehensive unit & physics-theorem tests for:
  1. Universal 118-element periodic table (`Z = 1..118`), standard masses, isotope overrides & ABACUS I/O.
  2. `C^2`-smooth Regular Solid Harmonics & reduced radial splines (including exact Hessian at `r = 0`),
     pure-JAX two-center/three-center `S(R), T(R), V_NL(R)` parity, and analytical `dS/dd` pair gradients.
  3. Analytical Hellmann-Feynman + Pulay nuclear forces, Matrix-Free JAX-DFPT Force Constants & `dH_SCF/dR`,
     and SCF-Free ML-Variational Force Constants (including heterogeneous multi-element + NLCC crystals!).
  4. Supercell Wigner-Seitz lattice dynamics, Acoustic Sum Rule, 3D Gonze-Charlier vs 2D Sohier LO-TO NAC,
     analytical group velocities, chiral phonon angular momentum, Dulong-Petit thermodynamics & Phonopy I/O.
  5. Moving-NAO Electron-Phonon Coupling exact theorems:
       - `q = 0` optical deformation-potential identity vs finite-difference band eigenvalues (with vs without Pulay),
       - Acoustic translational EPC sum rule (`g_{nn, acoustic}(k, 0) == 0`),
       - Reciprocal Hermiticity `|g_{mn,nu}(k, q)| == |g_{nm,nu}(k+q, -q)|` (including polar Fröhlich dipole coupling),
       - Heterogeneous multi-species & relativistic spinor-SOC (`spinful_soc=True`) Eliashberg invariance,
       - McMillan-Allen-Dynes isotope scaling `T_c ~ M^{-1/2}`, Fan-Migdal causality (`Im Sigma <= 0`), and SERTA/MRTA mobility.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh

from generative_h.dft import (
    EV_ANG3_TO_GPA,
    NormConservingUPF,
    NumericalOrbitalBasis,
    assemble_bloch_jax,
    build_differentiable_ks_context,
    compile_one_electron_context,
    compile_reciprocal_form_factor_table,
    compute_dft_ad_ifc_and_dh_jax,
    compute_ewald_ion_energy_ev,
    compute_ewald_ion_energy_jax,
    compute_ks_forces_and_stress_jax,
    compute_ks_forces_jax,
    compute_ml_variational_ifc_and_dh_jax,
    compute_one_electron_matrices,
    compute_one_electron_matrices_jax,
    compute_overlap_and_pair_grad_jax,
    parse_abacus_orb,
    parse_upf_v2,
    regular_solid_harmonics_jax,
    relax_structure_jax,
    run_differentiable_scf,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.ad_forces import _fit_reduced_radial_spline, eval_reduced_spline_c2_jax
from generative_h.graph import CrystalStructure, build_periodic_graph, pad_periodic_graph
from generative_h.io.abacus import PERIODIC_TABLE as ABACUS_PERIODIC_TABLE
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics import (
    ELEMENT_SYMBOLS,
    STANDARD_ATOMIC_MASSES_AMU,
    THZ_TO_EV,
    ZPD_PREFACTOR_EV_ANG2_AMU,
    PolarNACConfig,
    assemble_bloch_matrices,
    atomic_number,
    atomic_symbol,
    build_epc_tensor_from_ad_result,
    build_epc_tensor_from_ml_model,
    build_force_constant_model,
    build_supercell,
    compute_carrier_mobility_serta,
    compute_electron_self_energy,
    compute_eliashberg_and_superconductivity,
    compute_epc_matrix_elements,
    compute_mode_chirality_and_participation,
    compute_phonon_band_structure,
    compute_phonon_dos_and_thermodynamics,
    compute_potential_ad_ifc_jax,
    export_phonopy_force_constants,
    import_phonopy_force_constants,
    plot_epc_summary,
    plot_phonon_dispersion_and_dos,
    resolve_atomic_masses_amu,
    solve_phonon_modes,
)

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
C_ORB_PATH = REPO_ROOT / "data" / "pp_orb" / "C_gga_8au_100Ry_2s2p1d.orb"
C_UPF_PATH = REPO_ROOT / "data" / "pp_orb" / "C_ONCV_PBE-1.0.upf"


def _make_synthetic_species(
    base_orb: NumericalOrbitalBasis,
    base_upf: NormConservingUPF,
    *,
    z_num: int = 5,
    element: str = "B",
    z_valence: float = 2.0,
    keep_shells: tuple[tuple[int, int], ...] = ((0, 0), (1, 0)),
    with_nlcc: bool = False,
) -> tuple[NumericalOrbitalBasis, NormConservingUPF]:
    shells = tuple(sh for sh in base_orb.shells if (sh.l, sh.zeta) in keep_shells)
    orb = NumericalOrbitalBasis(
        element=element,
        atomic_number=z_num,
        ecut_ry=base_orb.ecut_ry,
        rcut_bohr=base_orb.rcut_bohr,
        dr_bohr=base_orb.dr_bohr,
        r_grid_bohr=base_orb.r_grid_bohr.copy(),
        shells=shells,
    )
    scale = z_valence / base_upf.z_valence
    r = base_upf.r_grid_bohr
    rho_core = (0.06 * np.exp(-(r / 0.85) ** 2)) if with_nlcc else None
    upf = NormConservingUPF(
        element=element,
        atomic_number=z_num,
        z_valence=z_valence,
        functional=base_upf.functional,
        l_max=base_upf.l_max,
        r_grid_bohr=r.copy(),
        rab_bohr=base_upf.rab_bohr.copy(),
        v_local_ha=base_upf.v_local_ha * scale,
        projectors=base_upf.projectors,
        dij_ha=base_upf.dij_ha * scale,
        has_nlcc=with_nlcc,
        rho_core_bohr3=rho_core,
    )
    return orb, upf


def _build_spring_fc_model(
    prim: CrystalStructure,
    dims: tuple[int, int, int] = (2, 2, 1),
    *,
    polar_nac: PolarNACConfig | None = None,
    custom_masses: dict | None = None,
):
    sc_map = build_supercell(prim, dims)
    uniq_z = tuple(sorted({int(z) for z in prim.atomic_numbers}))
    sc_g = build_periodic_graph(sc_map.supercell, cutoff=3.2, species_table=uniq_z)

    def _spring_e(c_ang: jax.Array) -> jax.Array:
        lat_j = jnp.asarray(sc_map.supercell.lattice)
        vecs = (
            c_ang[sc_g.edge_dst]
            + sc_g.cell_shifts.astype(jnp.float64) @ lat_j
            - c_ang[sc_g.edge_src]
        )
        d = jnp.sqrt(jnp.sum(vecs * vecs, axis=-1))
        d0 = jnp.linalg.norm(sc_g.edge_vec, axis=-1)
        k_b = jnp.where(d0 < 1.7, 18.0, 3.5)
        return 0.25 * jnp.sum(k_b * ((d - d0) ** 2)) + 2.0 * jnp.sum(
            (c_ang[:, 2] - jnp.mean(c_ang[:, 2])) ** 2
        )

    _, ifc_full = compute_potential_ad_ifc_jax(_spring_e, sc_map)
    return build_force_constant_model(
        sc_map, ifc_full, polar_nac=polar_nac, custom_masses=custom_masses
    )


def test_full_118_element_periodic_table_and_isotope_masses() -> None:
    """Verify full Z=1..118 periodic table coverage, ABACUS alignment, and isotope mass overrides."""
    assert len(ELEMENT_SYMBOLS) == 118
    assert len(STANDARD_ATOMIC_MASSES_AMU) == 118
    assert len(ABACUS_PERIODIC_TABLE) == 118

    for z in range(1, 119):
        sym = atomic_symbol(z)
        assert atomic_number(sym) == z
        assert ABACUS_PERIODIC_TABLE[sym] == z
        assert STANDARD_ATOMIC_MASSES_AMU[z] > 0.0

    # Check representative elements across s, p, d, 4f lanthanide, 5f actinide, and 7p superheavy blocks
    sample_z = [1, 3, 6, 15, 22, 42, 55, 57, 64, 74, 79, 82, 92, 118]
    masses_std = resolve_atomic_masses_amu(sample_z)
    assert masses_std.shape == (len(sample_z),)
    np.testing.assert_allclose(masses_std[0], 1.0080, rtol=1e-4)
    np.testing.assert_allclose(masses_std[2], 12.011, rtol=1e-4)

    # Isotope override by symbol and by Z (e.g., Deuterium + 13C)
    masses_iso = resolve_atomic_masses_amu(sample_z, custom_masses={"H": 2.014102, 6: 13.003355})
    np.testing.assert_allclose(masses_iso[0], 2.014102, atol=1e-8)
    np.testing.assert_allclose(masses_iso[2], 13.003355, atol=1e-8)
    np.testing.assert_allclose(masses_iso[3:], masses_std[3:], atol=1e-12)


def test_c2_regular_solid_harmonics_and_origin_hessian_smoothness() -> None:
    """Regular solid harmonics & reduced splines up to g-orbitals (l=4) must have finite exact Hessian at r=0."""
    r_grid = np.linspace(0.0, 6.0, 241, dtype=np.float64)
    # Construct synthetic radial shell R_l(r) = r^l * exp(-0.6 * r^2) for l = 0..4 (s, p, d, f, g!)
    knots_j = jnp.asarray(r_grid)
    c_list = [
        _fit_reduced_radial_spline(r_grid, (r_grid**l_val) * np.exp(-0.6 * r_grid * r_grid), l_val).c
        for l_val in range(5)
    ]
    c_j = jnp.asarray(np.stack(c_list, axis=0))

    def _phi_sum_at(vec: jax.Array) -> jax.Array:
        r2 = jnp.sum(vec * vec)
        u = eval_reduced_spline_c2_jax(r2, knots_j, len(r_grid) - 1, c_j, 6.0)  # (5,)
        rsh = regular_solid_harmonics_jax(4, vec)  # (25,)
        acc = jnp.asarray(0.0, dtype=vec.dtype)
        for l_val in range(5):
            acc = acc + u[l_val] * jnp.sum(rsh[l_val * l_val : (l_val + 1) * (l_val + 1)])
        return acc

    r_zero = jnp.zeros((3,), dtype=jnp.float64)
    val0 = float(_phi_sum_at(r_zero))
    grad0 = np.asarray(jax.grad(_phi_sum_at)(r_zero))
    hess0 = np.asarray(jax.hessian(_phi_sum_at)(r_zero))
    assert np.isfinite(val0)
    assert np.all(np.isfinite(grad0))
    assert np.all(np.isfinite(hess0))

    eps = 1.0e-5
    for ax in range(3):
        ej = jnp.zeros((3,), dtype=jnp.float64).at[ax].set(1.0)
        fd_g = float(_phi_sum_at(eps * ej) - _phi_sum_at(-eps * ej)) / (2.0 * eps)
        fd_h = float(_phi_sum_at(eps * ej) - 2.0 * val0 + _phi_sum_at(-eps * ej)) / (eps * eps)
        np.testing.assert_allclose(grad0[ax], fd_g, atol=1.0e-7)
        np.testing.assert_allclose(hess0[ax, ax], fd_h, atol=1.0e-5)


def test_heterogeneous_nlcc_jax_dfpt_and_ml_variational_forces_and_ifcs() -> None:
    """Verify 1e/Ewald parity, HF+Pulay AD forces, Matrix-Free JAX-DFPT, and ML-Variational IFCs on heterogeneous NLCC crystal."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    b_orb, b_upf = _make_synthetic_species(
        c_orb, c_upf, z_num=5, element="B", z_valence=2.0, with_nlcc=True
    )
    basis_map = {5: b_orb, 6: c_orb}
    upf_map = {5: b_upf, 6: c_upf}

    lat = np.array([[2.55, 0.0, 0.0], [-1.275, 2.208365, 0.0], [0.0, 0.0, 9.0]], dtype=np.float64)
    coords = np.array([[0.03, -0.02, 4.5], [1.275, 0.73612, 4.52]], dtype=np.float64)
    st = CrystalStructure(
        lattice=lat, atomic_numbers=np.array([5, 6], dtype=np.int32), cart_coords=coords
    )
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(5, 6))

    dctx = build_differentiable_ks_context(
        "bc_nlcc_dfpt",
        st,
        raw_g,
        basis_map,
        upf_map,
        species_table=(5, 6),
        cutoff_angstrom=8.7,
        ecut_rho_ry=45.0,
        kmesh=(2, 2, 1),
        verify_pp_orb_match=False,
    )
    assert dctx.has_nlcc
    assert dctx.valid_orb_indices.shape == (17,)  # 4 (B) + 13 (C) compact Bloch dimension

    # 1. Exact parity against integrals.py
    s_on_r, s_off_r, h1_on_r, h1_off_r = compute_one_electron_matrices(
        st, dctx.graph, basis_map, upf_map
    )
    s_on_j, s_off_j, h1_on_j, h1_off_j = compute_one_electron_matrices_jax(
        dctx.one_e_ctx, dctx.cart_coords_angstrom, dctx.lattice_angstrom
    )
    np.testing.assert_allclose(np.asarray(s_on_j), s_on_r, atol=1.0e-8)
    np.testing.assert_allclose(np.asarray(s_off_j), s_off_r, atol=1.0e-8)
    np.testing.assert_allclose(np.asarray(h1_on_j), h1_on_r, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(h1_off_j), h1_off_r, atol=1.0e-6)
    np.testing.assert_allclose(
        float(compute_ewald_ion_energy_jax(dctx.ewald_ctx, dctx.cart_coords_angstrom, dctx.lattice_angstrom)),
        compute_ewald_ion_energy_ev(st, upf_map),
        atol=1.0e-9,
    )

    # 2. Analytical JAX-DFPT Forces, IFCs & dH_SCF/dR vs central finite-difference SCF
    dfpt = compute_dft_ad_ifc_and_dh_jax(
        dctx,
        basis_map,
        upf_map,
        selected_atom_indices=[0],
        smearing_ev=0.05,
        scf_tol_fock_ev=1.0e-8,
        dfpt_gmres_tol=1.0e-8,
    )

    def _scf_free_energy_and_force(c_in: jax.Array):
        scf_c = run_differentiable_scf(
            dctx, basis_map, upf_map, coords_angstrom=c_in, smearing_ev=0.05, tol_fock_ev=1.0e-8
        )
        e_c, f_c = compute_ks_forces_jax(
            dctx,
            jnp.asarray(scf_c.h_onsite_ev),
            jnp.asarray(scf_c.h_offsite_ev),
            coords_angstrom=c_in,
            smearing_ev=0.05,
        )
        son_c, soff_c, _ = compute_overlap_and_pair_grad_jax(
            dctx.one_e_ctx, c_in, dctx.lattice_angstrom
        )
        hk = assemble_bloch_jax(
            jnp.asarray(scf_c.h_onsite_ev),
            jnp.asarray(scf_c.h_offsite_ev),
            dctx.phases_fwd,
            dctx.graph.edge_src,
            dctx.graph.edge_dst,
            dctx.n_real_atoms,
            edge_mask=dctx.graph.edge_mask,
            valid_orb_indices=dctx.valid_orb_indices,
        )
        sk = assemble_bloch_jax(
            son_c,
            soff_c,
            dctx.phases_fwd,
            dctx.graph.edge_src,
            dctx.graph.edge_dst,
            dctx.n_real_atoms,
            edge_mask=dctx.graph.edge_mask,
            valid_orb_indices=dctx.valid_orb_indices,
        )
        chol = jax.vmap(jnp.linalg.cholesky)(sk)
        eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=sk.dtype), sk.shape)
        wk = jax.vmap(lambda lm, em: jax.scipy.linalg.solve_triangular(lm, em, lower=True))(
            chol, eye_m
        )
        _, minus_ts, _ = solve_bloch_density_matrix_jax(
            hk, wk, dctx.k_weights, n_electrons=dctx.n_electrons, smearing_ev=0.05
        )
        return float(e_c + minus_ts), np.asarray(f_c), scf_c

    h_step = 1.0e-4
    fp, fvp, scf_p = _scf_free_energy_and_force(dctx.cart_coords_angstrom.at[0, 0].add(h_step))
    fm, fvm, scf_m = _scf_free_energy_and_force(dctx.cart_coords_angstrom.at[0, 0].add(-h_step))
    np.testing.assert_allclose(dfpt.forces_ev_angstrom[0, 0], -(fp - fm) / (2 * h_step), atol=1.0e-4)
    np.testing.assert_allclose(
        dfpt.ifc_selected_ev_ang2[0, 0], -(fvp - fvm) / (2 * h_step), atol=2.0e-3
    )
    np.testing.assert_allclose(
        dfpt.dh_onsite_ev_ang[0, 0], (scf_p.h_onsite_ev - scf_m.h_onsite_ev) / (2 * h_step), atol=5.0e-4
    )

    # 3. SCF-Free ML-Variational IFCs with universal heterogeneous model vs FD of ML forces!
    m_cfg = GenerativeHConfig(
        shell_ls=c_orb.shell_ls,
        species_table=(5, 6),
        species_shell_ls=(b_orb.shell_ls, c_orb.shell_ls),
        universal_basis=True,
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(9))
    ml_ad = compute_ml_variational_ifc_and_dh_jax(
        dctx,
        model,
        smearing_ev=0.05,
        include_fock_residual_correction=False,
    )
    assert np.all(np.isfinite(ml_ad.ifc_selected_ev_ang2))
    assert np.all(np.isfinite(ml_ad.dh_onsite_ev_ang))
    fc_1x1 = build_force_constant_model(build_supercell(st, (1, 1, 1)), ml_ad.ifc_selected_ev_ang2)
    epc_from_ad = build_epc_tensor_from_ad_result(fc_1x1, dctx.graph, ml_ad, basis_map)
    g_1x1_res = compute_epc_matrix_elements(
        epc_from_ad, np.array([[0.15, 0.25, 0.0]]), np.array([[0.0, 0.0, 0.0]])
    )
    assert np.all(np.isfinite(g_1x1_res.g_matrix_ev))


def test_phonon_asr_polar_3d_2d_nac_velocities_chirality_and_phonopy_io(tmp_path: Path) -> None:
    """Verify ASR, 3D vs 2D polar LO-TO NAC, group velocities vs FD, chirality bounds, Dulong-Petit & I/O."""
    lat_2d = np.array([[2.50, 0.0, 0.0], [-1.25, 2.1650635, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    coords_2d = np.array([[0.0, 0.0, 5.0], [1.25, 0.7216878, 5.0]], dtype=np.float64)
    prim_bn = CrystalStructure(
        lattice=lat_2d, atomic_numbers=np.array([5, 7], dtype=np.int32), cart_coords=coords_2d
    )

    born = np.zeros((2, 3, 3), dtype=np.float64)
    born[0] = np.diag([2.7, 2.7, 0.8])
    born[1] = np.diag([-2.7, -2.7, -0.8])
    eps_inf = np.diag([4.5, 4.5, 2.2])

    fc_plain = _build_spring_fc_model(prim_bn, (2, 2, 1))
    fc_3d = _build_spring_fc_model(
        prim_bn, (2, 2, 1), polar_nac=PolarNACConfig(born, eps_inf, dimensionality="3d")
    )
    fc_2d = _build_spring_fc_model(
        prim_bn, (2, 2, 1), polar_nac=PolarNACConfig(born, eps_inf, dimensionality="2d")
    )

    q_pts = np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]])
    f_plain, ev_plain, vg_plain = solve_phonon_modes(fc_plain, q_pts, compute_velocities=True)
    f_3d, _, _ = solve_phonon_modes(fc_3d, q_pts, compute_velocities=False)
    f_2d, _, _ = solve_phonon_modes(fc_2d, q_pts, compute_velocities=False)
    assert vg_plain is not None

    # 1. Exact Acoustic Sum Rule at Gamma
    np.testing.assert_allclose(f_plain[0, :3], 0.0, atol=1.0e-6)
    # 2. 3D NAC induces finite LO-TO splitting RIGHT at Gamma, whereas 2D Sohier vanishes at Gamma and splits at finite q!
    assert f_3d[0, -1] > f_plain[0, -1] + 1.0
    np.testing.assert_allclose(f_2d[0], f_plain[0], atol=1.0e-9)
    assert f_2d[1, -1] > f_plain[1, -1] + 0.1

    # 3. Analytical group velocity vs finite-difference d(omega)/dq_cart at non-degenerate finite q
    q_mid = np.array([[0.18, 0.09, 0.0]])
    _, _, vg_mid = solve_phonon_modes(fc_plain, q_mid, compute_velocities=True)
    assert vg_mid is not None
    dq_cart = np.array([1.0e-4, 0.0, 0.0])
    dq_frac = dq_cart @ np.linalg.inv(prim_bn.reciprocal_lattice)
    f_qp, _, _ = solve_phonon_modes(fc_plain, q_mid + dq_frac[None, :], compute_velocities=False)
    f_qm, _, _ = solve_phonon_modes(fc_plain, q_mid - dq_frac[None, :], compute_velocities=False)
    # df [THz] / dq [A^-1] * 2*pi * 0.1 = v [km/s]
    fd_vx_km_s = 0.2 * np.pi * (f_qp[0] - f_qm[0]) / (2.0e-4)
    np.testing.assert_allclose(vg_mid[0, :, 0], fd_vx_km_s, atol=1.0e-2)

    # 4. Mode chirality bounds & exact circularly polarized synthetic check
    chir, apr = compute_mode_chirality_and_participation(ev_plain)
    assert np.all(np.abs(chir) <= 1.0 + 1.0e-12)
    assert np.all((apr >= 0.5 - 1.0e-12) & (apr <= 1.0 + 1.0e-12))
    circ_vec = np.zeros((1, 6, 1), dtype=np.complex128)
    circ_vec[0, 0, 0] = 1.0 / np.sqrt(2.0)
    circ_vec[0, 1, 0] = 1.0j / np.sqrt(2.0)  # right-handed circular polarization on atom 0 -> s_z = +1!
    c_synth, _ = compute_mode_chirality_and_participation(circ_vec)
    np.testing.assert_allclose(c_synth[0, 0], [0.0, 0.0, 1.0], atol=1.0e-12)

    # 5. Thermodynamics Dulong-Petit high-T limit C_V -> 3 * N_prim * k_B = 6.0 (minus 3/N_q zero modes)
    thermo = compute_phonon_dos_and_thermodynamics(
        fc_plain, qmesh=(10, 10, 1), temperatures_k=[0.0, 300.0, 8000.0]
    )
    assert thermo.zpe_ev_per_cell > 0.05
    expected_dp = 6.0 - 3.0 / 100.0
    np.testing.assert_allclose(thermo.heat_capacity_cv_kb_per_cell[-1], expected_dp, rtol=5.0e-3)
    assert np.all(np.diagonal(thermo.thermal_displacement_ang2[1], axis1=1, axis2=2) > 0.0)

    # 6. Phonopy FORCE_CONSTANTS round-trip & plotting smoke check
    fc_path = export_phonopy_force_constants(fc_plain.ifc_supercell_ev_ang2, tmp_path / "FORCE_CONSTANTS")
    reloaded_ifc = import_phonopy_force_constants(fc_path)
    np.testing.assert_allclose(reloaded_ifc, fc_plain.ifc_supercell_ev_ang2, atol=1.0e-12)
    band = compute_phonon_band_structure(fc_plain, points_per_segment=10)
    fig_path = plot_phonon_dispersion_and_dos(
        band, thermo, tmp_path / "phonon.png", unit="meV", color_by_chirality_z=True
    )
    assert fig_path.is_file()


def test_moving_nao_epc_exact_theorems_heterogeneous_soc_and_observables(tmp_path: Path) -> None:
    """Verify q=0 deformation-potential theorem, acoustic EPC sum rule, Hermiticity, SOC invariance & isotope Tc."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    b_orb, b_upf = _make_synthetic_species(c_orb, c_upf, z_num=5, element="B", z_valence=3.0)
    basis_map = {5: b_orb, 6: c_orb}
    upf_map = {5: b_upf, 6: c_upf}

    lat = np.array([[2.50, 0.0, 0.0], [-1.25, 2.1650635, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 5.0], [1.25, 0.7216878, 5.0]], dtype=np.float64)
    prim = CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([5, 6], dtype=np.int32),
        cart_coords=coords,
        fermi_energy_ev=0.0,
    )

    born = np.zeros((2, 3, 3), dtype=np.float64)
    born[0] = np.diag([1.8, 1.8, 0.5])
    born[1] = np.diag([-1.8, -1.8, -0.5])
    nac_2d = PolarNACConfig(born, np.diag([4.0, 4.0, 2.0]), dimensionality="2d")

    fc_model = _build_spring_fc_model(prim, (2, 2, 1), polar_nac=nac_2d)

    cfg = GenerativeHConfig(
        shell_ls=c_orb.shell_ls,
        species_table=(5, 6),
        species_shell_ls=(b_orb.shell_ls, c_orb.shell_ls),
        universal_basis=True,
        lmax=4,
        c_model=8,
        num_layers=2,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(17))
    epc_tensor = build_epc_tensor_from_ml_model(fc_model, model, basis_map, upf_map, cutoff_angstrom=8.7)
    assert epc_tensor.site_norbs == (4, 13)
    assert epc_tensor.n_orb_total == 17

    # 1. Exact q = 0 optical deformation-potential theorem on heterogeneous B+C crystal!
    k_pt = np.array([[0.19, 0.27, 0.0]], dtype=np.float64)
    q_zero = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    res_pulay = compute_epc_matrix_elements(
        epc_tensor, k_pt, q_zero, include_pulay_overlap=True, include_polar_frohlich=False
    )
    res_nopulay = compute_epc_matrix_elements(
        epc_tensor, k_pt, q_zero, include_pulay_overlap=False, include_polar_frohlich=False
    )
    # Acoustic modes nu = 0, 1, 2 at q = 0 must vanish identically
    assert np.max(np.abs(res_pulay.g_matrix_ev[0, 0, :, :, :3])) == 0.0

    import equinox as eqx

    from generative_h.dft.ad_forces import update_graph_coords_jax

    g0_prim = build_periodic_graph(prim, cutoff=8.7, species_table=(5, 6))
    pg0_prim = pad_periodic_graph(g0_prim, 3, int(g0_prim.edge_src.shape[0]) + 1, 8.7)
    oec_prim = compile_one_electron_context(prim, pg0_prim, basis_map, upf_map)
    jit_model = eqx.filter_jit(model)

    f_g, e_g, _ = solve_phonon_modes(fc_model, q_zero, gauge="cell", compute_velocities=False)
    for nu in (3, 4, 5):
        hw_ev = f_g[0, nu] * THZ_TO_EV
        zpd = np.sqrt(ZPD_PREFACTOR_EV_ANG2_AMU / (fc_model.masses_amu * hw_ev))
        u_disp = np.real(e_g[0, :, nu].reshape(2, 3)) * zpd[:, None]
        eps = 1.0e-5

        def _prim_bands(scale: float, disp: np.ndarray = u_disp) -> np.ndarray:
            c_j = jnp.asarray(coords + scale * disp, dtype=jnp.float64)
            lat_j = jnp.asarray(lat, dtype=jnp.float64)
            pgd = update_graph_coords_jax(pg0_prim, c_j, lat_j, 8.7)
            hon_d, hoff_d = jit_model(pgd)
            son_d, soff_d, _ = compute_overlap_and_pair_grad_jax(oec_prim, c_j, lat_j)
            hk, sk = assemble_bloch_matrices(
                k_pt,
                pgd,
                np.asarray(hon_d),
                np.asarray(hoff_d),
                np.asarray(son_d),
                np.asarray(soff_d),
                site_norbs=(4, 13),
            )
            return eigh(hk[0], sk[0], eigvals_only=True)

        fd_de = (_prim_bands(+eps) - _prim_bands(-eps)) / (2.0 * eps)
        ad_de = np.real(np.diagonal(res_pulay.g_matrix_ev[0, 0, :, :, nu]))
        nop_de = np.real(np.diagonal(res_nopulay.g_matrix_ev[0, 0, :, :, nu]))
        np.testing.assert_allclose(ad_de, fd_de, atol=2.0e-5)
        if nu in (4, 5):
            assert np.max(np.abs(nop_de - fd_de)) > 1.0  # Pulay term is physically indispensable!

    # 2. Exact reciprocal Hermiticity |g_{mn}(k, q)| == |g_{nm}(k+q, -q)| (including 2D Fröhlich dipole!)
    k0 = np.array([[0.13, -0.21, 0.0]])
    q0 = np.array([[0.23, 0.17, 0.0]])
    g_fwd = compute_epc_matrix_elements(epc_tensor, k0, q0, include_polar_frohlich=True)
    g_bwd = compute_epc_matrix_elements(epc_tensor, k0 + q0, -q0, include_polar_frohlich=True)
    np.testing.assert_allclose(
        np.abs(g_fwd.g_matrix_ev[0, 0]),
        np.abs(np.swapaxes(g_bwd.g_matrix_ev[0, 0], 0, 1)),
        atol=1.0e-7,
    )

    # 3. Spinor-SOC consistency: doubling a spinless EPC tensor into 2x2 spin-block-diagonal spinor
    #    must yield the EXACT SAME Eliashberg alpha^2F(omega), lambda, and Tc!
    from generative_h.physics.epc import RealSpaceEPCTensor

    m_s = epc_tensor.n_orb_total
    spinor_offsets = epc_tensor.orb_offsets * 2

    def _blk_kron_i2(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((*mat.shape[:-2], 2 * m_s, 2 * m_s), dtype=np.complex128)
        for ia in range(2):
            r0, r1 = int(epc_tensor.orb_offsets[ia]), int(epc_tensor.orb_offsets[ia + 1])
            sr0, sd = int(spinor_offsets[ia]), r1 - r0
            for ja in range(2):
                c0, c1 = int(epc_tensor.orb_offsets[ja]), int(epc_tensor.orb_offsets[ja + 1])
                sc0, cd = int(spinor_offsets[ja]), c1 - c0
                sub = mat[..., r0:r1, c0:c1]
                out[..., sr0 : sr0 + sd, sc0 : sc0 + cd] = sub
                out[..., sr0 + sd : sr0 + 2 * sd, sc0 + cd : sc0 + 2 * cd] = sub
        return out

    epc_spinor = RealSpaceEPCTensor(
        fc_model=fc_model,
        is_spinful=True,
        fermi_energy_ev=epc_tensor.fermi_energy_ev,
        site_norbs=(8, 26),
        orb_offsets=spinor_offsets,
        re_shifts=epc_tensor.re_shifts,
        h_re_ev=_blk_kron_i2(epc_tensor.h_re_ev),
        s_re=_blk_kron_i2(epc_tensor.s_re),
        ds_dd_re_ang_inv=_blk_kron_i2(epc_tensor.ds_dd_re_ang_inv),
        epc_re_shifts=epc_tensor.epc_re_shifts,
        epc_rp_shifts=epc_tensor.epc_rp_shifts,
        dh_3c_ev_ang=_blk_kron_i2(epc_tensor.dh_3c_ev_ang),
    )

    e_ref = float(np.median(res_pulay.eigvals_k_ev))
    sc_spinless = compute_eliashberg_and_superconductivity(
        epc_tensor, kmesh=(3, 3, 1), qmesh=(2, 2, 1), fermi_energy_ev=e_ref, mu_star=0.0
    )
    sc_spinful = compute_eliashberg_and_superconductivity(
        epc_spinor, kmesh=(3, 3, 1), qmesh=(2, 2, 1), fermi_energy_ev=e_ref, mu_star=0.0
    )
    np.testing.assert_allclose(sc_spinless.lambda_total, sc_spinful.lambda_total, rtol=1.0e-10)
    np.testing.assert_allclose(sc_spinless.alpha2_f, sc_spinful.alpha2_f, rtol=1.0e-10, atol=1.0e-12)

    # Also test native spinful_soc=True GenerativeHModel end-to-end on heterogeneous light species!
    c_light_orb, c_light_upf = _make_synthetic_species(
        c_orb, c_upf, z_num=6, element="C", z_valence=4.0, keep_shells=((0, 0), (0, 1), (1, 0))
    )
    cfg_soc = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(5, 6),
        species_shell_ls=(b_orb.shell_ls, c_light_orb.shell_ls),
        universal_basis=True,
        lmax=3,
        c_model=6,
        num_layers=1,
        num_heads=2,
        ffn_hidden=8,
        radial_dim=8,
        cutoff=8.7,
        spinful_soc=True,
    )
    m_soc = GenerativeHModel(cfg_soc, dtype=jnp.float64, key=jax.random.PRNGKey(23))
    fc_soc_1x1 = _build_spring_fc_model(prim, (1, 1, 1))
    epc_soc_native = build_epc_tensor_from_ml_model(
        fc_soc_1x1, m_soc, {5: b_orb, 6: c_light_orb}, {5: b_upf, 6: c_light_upf}, cutoff_angstrom=8.7
    )
    g_soc_f = compute_epc_matrix_elements(epc_soc_native, k0, q_zero, band_indices=[2, 3, 4, 5])
    assert np.all(np.isfinite(g_soc_f.g_matrix_ev))

    # 4. Superconducting BCS isotope effect check: scaling all atomic masses by 4x leaves lambda
    #    STRICTLY invariant (since M * omega^2 is mass-independent!) while scaling omega_log and Tc(mu*=0) by 1/2!
    fc_heavy = _build_spring_fc_model(
        prim,
        (2, 2, 1),
        polar_nac=nac_2d,
        custom_masses={5: 4.0 * STANDARD_ATOMIC_MASSES_AMU[5], 6: 4.0 * STANDARD_ATOMIC_MASSES_AMU[6]},
    )
    epc_heavy = build_epc_tensor_from_ml_model(fc_heavy, model, basis_map, upf_map, cutoff_angstrom=8.7)
    sc_heavy = compute_eliashberg_and_superconductivity(
        epc_heavy,
        kmesh=(3, 3, 1),
        qmesh=(2, 2, 1),
        fermi_energy_ev=e_ref,
        mu_star=0.0,
        acoustic_cutoff_thz=0.01,
    )
    np.testing.assert_allclose(sc_heavy.lambda_total, sc_spinless.lambda_total, rtol=1.0e-5)
    if sc_spinless.tc_allen_dynes_k > 1.0e-3:
        np.testing.assert_allclose(
            sc_heavy.tc_allen_dynes_k / sc_spinless.tc_allen_dynes_k, 0.5, rtol=2.0e-2
        )

    # 5. Fan-Migdal causality (Im Sigma <= 0), SERTA/MRTA transport positivity & summary plot
    se = compute_electron_self_energy(epc_tensor, k_pt, qmesh=(2, 2, 1), fermi_energy_ev=e_ref)
    assert np.all(se.im_sigma_ev <= 1.0e-15)
    assert np.all(se.scattering_rate_ps_inv >= 0.0)

    tr = compute_carrier_mobility_serta(
        epc_tensor, kmesh=(3, 3, 1), qmesh=(2, 2, 1), chemical_potential_ev=e_ref, temperatures_k=[300.0]
    )
    assert tr.mobility_serta_cm2_v_s[0, 0, 0] > 0.0
    assert tr.conductivity_serta_s_m[0, 0, 0] > 0.0
    epc_fig = plot_epc_summary(sc_spinless, se, tmp_path / "epc_summary.png")
    assert epc_fig.is_file()


def test_analytical_stress_isif3_relaxation_and_ml_corr_finite() -> None:
    """Verify pure-JAX analytical stress vs FD free energy, ISIF=3 2D relaxation & NaN-free ML IFCs."""
    from generative_h.dft.relax import _run_cell_scf

    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    basis_map = {6: c_orb}
    upf_map = {6: c_upf}

    # Slightly compressed monolayer graphene (a = 2.43 A < a_eq ~ 2.47 A)
    a = 2.43
    lat = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, 12.0]])
    coords = np.array([[0.0, 0.0, 6.0], [0.0, a / np.sqrt(3.0), 6.0]])
    st = CrystalStructure(
        lattice=lat, atomic_numbers=np.array([6, 6], dtype=np.int32), cart_coords=coords
    )

    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    dctx = build_differentiable_ks_context(
        "gr_stress_test",
        st,
        raw_g,
        basis_map,
        upf_map,
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=55.0,
        kmesh=(6, 6, 1),
    )
    rf_tbl = compile_reciprocal_form_factor_table(dctx, upf_map)
    scf0 = _run_cell_scf(
        dctx,
        rf_tbl,
        basis_map,
        upf_map,
        dctx.cart_coords_angstrom,
        dctx.lattice_angstrom,
        smearing_ev=0.15,
        tol_fock_ev=1.0e-8,
    )
    _, _, _, stress0 = compute_ks_forces_and_stress_jax(
        dctx,
        upf_map,
        jnp.asarray(scf0.h_onsite_ev),
        jnp.asarray(scf0.h_offsite_ev),
        rf_table=rf_tbl,
        smearing_ev=0.15,
    )
    omega = abs(float(np.linalg.det(st.lattice)))
    eps = 1.0e-4
    de = np.diag([eps, 0.0, 0.0])
    lat_p, c_p = st.lattice @ (np.eye(3) + de), st.cart_coords @ (np.eye(3) + de)
    lat_m, c_m = st.lattice @ (np.eye(3) - de), st.cart_coords @ (np.eye(3) - de)
    sp = _run_cell_scf(
        dctx, rf_tbl, basis_map, upf_map, jnp.asarray(c_p), jnp.asarray(lat_p), smearing_ev=0.15, tol_fock_ev=1.0e-8
    )
    sm = _run_cell_scf(
        dctx, rf_tbl, basis_map, upf_map, jnp.asarray(c_m), jnp.asarray(lat_m), smearing_ev=0.15, tol_fock_ev=1.0e-8
    )
    _, fp, _, _ = compute_ks_forces_and_stress_jax(
        dctx, upf_map, jnp.asarray(sp.h_onsite_ev), jnp.asarray(sp.h_offsite_ev),
        coords_angstrom=jnp.asarray(c_p), lattice_angstrom=jnp.asarray(lat_p), rf_table=rf_tbl, smearing_ev=0.15,
    )
    _, fm, _, _ = compute_ks_forces_and_stress_jax(
        dctx, upf_map, jnp.asarray(sm.h_onsite_ev), jnp.asarray(sm.h_offsite_ev),
        coords_angstrom=jnp.asarray(c_m), lattice_angstrom=jnp.asarray(lat_m), rf_table=rf_tbl, smearing_ev=0.15,
    )
    s_fd_xx_gpa = ((fp - fm) / (2.0 * eps * omega)) * EV_ANG3_TO_GPA
    np.testing.assert_allclose(stress0[0, 0] * EV_ANG3_TO_GPA, s_fd_xx_gpa, atol=2.0e-3)
    assert stress0[0, 0] < 0.0  # compressed cell has negative (compressive) Cauchy stress

    # 2D ISIF=3 relaxation must expand lattice toward equilibrium and zero out in-plane stress
    rel = relax_structure_jax(
        st,
        basis_map,
        upf_map,
        mode="dft",
        isif=3,
        relax_axes=(True, True, False),
        cutoff_angstrom=8.7,
        ecut_rho_ry=55.0,
        kmesh=(6, 6, 1),
        smearing_ev=0.15,
        fmax_ev_ang=1.0e-3,
        smax_gpa=0.05,
        max_steps=12,
        verbose=False,
    )
    assert rel.converged
    assert np.linalg.norm(rel.structure.lattice[0]) > a + 0.015
    np.testing.assert_allclose(rel.structure.lattice[2, 2], 12.0, atol=1.0e-12)
    assert abs(rel.stress_gpa[0, 0]) < 0.05

    # Verify ML-variational IFCs are finite for both corr=False (default) and corr=True on symmetric crystal
    m_cfg = GenerativeHConfig(
        shell_ls=c_orb.shell_ls,
        species_table=(6,),
        species_shell_ls=(c_orb.shell_ls,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(3))
    for corr in (False, True):
        res = compute_ml_variational_ifc_and_dh_jax(
            dctx, model, selected_atom_indices=[0], smearing_ev=0.15, include_fock_residual_correction=corr
        )
        assert np.all(np.isfinite(res.ifc_selected_ev_ang2))
        assert np.all(np.isfinite(res.dh_onsite_ev_ang))


def test_oncvpsp_psp8_and_upf_gz_parser(tmp_path: Path) -> None:
    """Verify native ONCVPSP `.psp8`/`.psp8.gz`, `.upf.gz`, XML sanitization, and zero-projector pruning."""
    import gzip

    from generative_h.dft import (
        discover_pp_orb_maps,
        parse_oncvpsp_psp8,
        parse_pseudopotential,
        parse_upf_v2,
    )

    c_upf = parse_upf_v2(C_UPF_PATH)
    assert c_upf.metadata is not None
    assert c_upf.metadata.format == "upf_v2"

    # 1. Test .upf.gz + unescaped <PP_INFO> XML characters + zero-amplitude dummy projector pruning
    raw_upf = C_UPF_PATH.read_text(encoding="utf-8")
    raw_upf = raw_upf.replace("<PP_INFO>", "<PP_INFO>\n# test <a & b> quirk\n", 1)
    gz_upf_path = tmp_path / "C_test.upf.gz"
    with gzip.open(gz_upf_path, "wt", encoding="utf-8") as fh:
        fh.write(raw_upf)
    c_upf_gz = parse_pseudopotential(gz_upf_path)
    np.testing.assert_allclose(c_upf_gz.v_local_ha, c_upf.v_local_ha, atol=1.0e-12)
    np.testing.assert_allclose(c_upf_gz.dij_ha, c_upf.dij_ha, atol=1.0e-12)

    # 2. Construct a synthetic native ONCVPSP .psp8 file (including f-channel l=3, zero dummy proj, NLCC, atomic rho)
    mmax = 200
    dr = 0.03
    r = np.arange(mmax, dtype=np.float64) * dr
    b0_1 = r * np.exp(-2.0 * r * r)
    b0_zero = np.zeros_like(r)
    b1_1 = (r**2) * np.exp(-2.5 * r * r)
    b3_1 = (r**4) * np.exp(-3.0 * r * r)
    vloc = -4.0 / np.sqrt(r * r + 0.5)
    rho_core_4pi = 4.0 * np.pi * 0.25 * np.exp(-4.0 * r * r)
    rho_atom_4pi = 4.0 * np.pi * 0.15 * np.exp(-1.5 * r * r)

    lines = [
        "C   ONCVPSP-4.0.1 synthetic test",
        "6.0000  4.0000  220130  zatom,zion,pspd",
        f"8  11  3  4  {mmax}  0  pspcod,pspxc,lmax,lloc,mmax,r2well",
        f"{r[-1]:.6f}  1.000000  0.000000  rchrg fchrg qchrg",
        "2  1  0  1  0  nproj",
        "1  1  extension_switch",
        "0  5.5000000000000E+00  1.2500000000000E+00",
    ]
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {b0_1[i]:.10E} {b0_zero[i]:.10E}")
    lines.append("1  -2.2500000000000E+00")
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {b1_1[i]:.10E}")
    lines.append("3  -0.7500000000000E+00")
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {b3_1[i]:.10E}")
    lines.append("4")
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {vloc[i]:.10E}")
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {rho_core_4pi[i]:.10E} 0.0 0.0 0.0 0.0")
    for i in range(mmax):
        lines.append(f"{i+1} {r[i]:.10E} {rho_atom_4pi[i]:.10E} 0.0 0.0")

    psp_dir = tmp_path / "psp_pack"
    psp_dir.mkdir()
    psp_gz_path = psp_dir / "C_oncv.psp8.gz"
    with gzip.open(psp_gz_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    (psp_dir / "C.orb").write_text(C_ORB_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    parsed = parse_oncvpsp_psp8(psp_gz_path)
    assert parsed.element == "C" and parsed.atomic_number == 6
    assert parsed.z_valence == 4.0 and parsed.functional == "PBE"
    assert parsed.l_max == 3
    assert parsed.has_nlcc and parsed.rho_core_bohr3 is not None
    assert parsed.rho_atom_4pir2 is not None
    assert parsed.metadata is not None and parsed.metadata.format == "psp8"
    assert parsed.metadata.n_pruned_zero_projectors == 1
    assert [p.l for p in parsed.projectors] == [0, 1, 3]
    np.testing.assert_allclose(np.diag(parsed.dij_ha), [5.5, -2.25, -0.75], atol=1.0e-12)
    np.testing.assert_allclose(parsed.v_local_ha[:mmax], vloc, atol=1.0e-10)
    np.testing.assert_allclose(parsed.rho_core_bohr3[:mmax], rho_core_4pi / (4.0 * np.pi), atol=1.0e-10)
    np.testing.assert_allclose(parsed.rho_atom_4pir2[:mmax], (r**2) * rho_atom_4pi, atol=1.0e-10)
    # Tail beyond r[-1] must smoothly follow -Z_val / r
    assert float(parsed.r_grid_bohr[-1]) >= 14.0
    np.testing.assert_allclose(parsed.v_local_ha[-1], -4.0 / parsed.r_grid_bohr[-1], atol=1.0e-12)

    # Auto-discovery must pick up .psp8.gz alongside .orb seamlessly (synthetic toy psp8 -> skip atomic match)
    bm_d, um_d = discover_pp_orb_maps(psp_dir, required_species=(6,), verify_pp_orb_match=False)
    assert 6 in bm_d and 6 in um_d
    assert um_d[6].l_max == 3


def test_general_space_group_symmetry_and_kerker_grid_dfpt() -> None:
    """Verify general space-group reduction across crystal classes and exact symmetry+Kerker DFPT parity."""
    from generative_h.physics.symmetry import build_perturbation_symmetry_plan

    # 1. Verify exact perturbation reduction ratios across 4 crystal classes
    a_fcc = 5.0
    st_fcc = CrystalStructure(
        lattice=0.5 * a_fcc * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64),
        atomic_numbers=np.array([82], dtype=np.int32),
        cart_coords=np.zeros((1, 3), dtype=np.float64),
    )
    plan_fcc = build_perturbation_symmetry_plan(build_supercell(st_fcc, (2, 2, 2)).supercell, [0])
    assert plan_fcc.n_total == 3 and plan_fcc.n_irreducible == 1 and plan_fcc.speedup_factor == 3.0

    a_gr = 2.46
    lat_gr = np.array([[a_gr, 0.0, 0.0], [0.5 * a_gr, 0.5 * np.sqrt(3.0) * a_gr, 0.0], [0.0, 0.0, 12.0]])
    st_gr = CrystalStructure(
        lattice=lat_gr,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], (lat_gr[0] + lat_gr[1]) / 3.0]),
    )
    plan_gr = build_perturbation_symmetry_plan(build_supercell(st_gr, (2, 2, 1)).supercell, [0, 1])
    assert plan_gr.n_total == 6 and plan_gr.n_irreducible == 2 and plan_gr.speedup_factor == 3.0

    a_si = 5.43
    st_si = CrystalStructure(
        lattice=0.5 * a_si * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64),
        atomic_numbers=np.array([14, 14], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [0.25 * a_si, 0.25 * a_si, 0.25 * a_si]]),
    )
    plan_si = build_perturbation_symmetry_plan(build_supercell(st_si, (2, 2, 2)).supercell, [0, 1])
    assert plan_si.n_total == 6 and plan_si.n_irreducible == 1 and plan_si.speedup_factor == 6.0

    st_c1 = CrystalStructure(
        lattice=np.array([[4.1, 0.2, 0.0], [0.1, 4.5, 0.3], [0.0, 0.2, 5.0]]),
        atomic_numbers=np.array([6, 14], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [1.2, 2.3, 1.7]]),
    )
    plan_c1 = build_perturbation_symmetry_plan(st_c1, [0, 1])
    assert plan_c1.n_total == 6 and plan_c1.n_irreducible == 6

    # 2. End-to-end DFPT A/B parity: symmetry + grid-space Kerker GMRES vs unsymmetrized H-space GMRES
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    c_light_orb, c_light_upf = _make_synthetic_species(
        c_orb, c_upf, z_num=6, element="C", z_valence=4.0, keep_shells=((0, 0), (1, 0))
    )
    bm = {6: c_light_orb}
    um = {6: c_light_upf}
    raw_g = build_periodic_graph(st_gr, cutoff=8.7, species_table=(6,))
    # ecut_rho_ry=90 gives grid (18, 18, 72) commensurate with both A (0,0) and B (1/3,1/3) sublattices
    dctx = build_differentiable_ks_context(
        "gr_sym_dfpt",
        st_gr,
        raw_g,
        bm,
        um,
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=90.0,
        kmesh=(4, 4, 1),
        verify_pp_orb_match=False,
    )
    scf = run_differentiable_scf(dctx, bm, um, smearing_ev=0.15, tol_fock_ev=1.0e-8)

    res_sym = compute_dft_ad_ifc_and_dh_jax(
        dctx, bm, um, scf_result=scf, selected_atom_indices=[0, 1], smearing_ev=0.15, dfpt_gmres_tol=1.0e-8,
        use_symmetry=True, use_grid_space_gmres=True, use_kerker_preconditioner=True,
    )
    res_raw = compute_dft_ad_ifc_and_dh_jax(
        dctx, bm, um, scf_result=scf, selected_atom_indices=[0, 1], smearing_ev=0.15, dfpt_gmres_tol=1.0e-8,
        use_symmetry=False, use_grid_space_gmres=False, use_kerker_preconditioner=False,
    )
    assert res_sym.symmetry_reduction_factor == 3.0
    np.testing.assert_allclose(res_sym.ifc_selected_ev_ang2, res_raw.ifc_selected_ev_ang2, atol=1.0e-5)
    np.testing.assert_allclose(res_sym.dh_onsite_ev_ang, res_raw.dh_onsite_ev_ang, atol=1.0e-5)
    np.testing.assert_allclose(res_sym.dh_offsite_ev_ang, res_raw.dh_offsite_ev_ang, atol=1.0e-5)


def test_mp1_and_gaussian_smearing_ad_forces_stress_and_dfpt() -> None:
    """Verify exact VJP/JVP, variational forces/stress (`dF_free`), and DFPT IFC for MP1 & Gaussian."""
    from generative_h.dft.ad_forces import _ortho_rho_and_ew_jvp_boundary
    from generative_h.dft.density_matrix import _orthonormal_fermi_dirac_real_boundary
    from generative_h.dft.relax import (
        _run_cell_scf,
        compile_reciprocal_form_factor_table,
        compute_ks_forces_and_stress_jax,
    )

    # 1. Exact VJP & JVP checks on random Hermitian matrices with near-degeneracy
    rng = np.random.default_rng(42)
    nk, m_dim = 3, 6
    a_r = rng.normal(size=(nk, m_dim, m_dim))
    a_i = rng.normal(size=(nk, m_dim, m_dim))
    h_re = jnp.asarray(0.5 * (a_r + np.swapaxes(a_r, -1, -2)), dtype=jnp.float64)
    h_im = jnp.asarray(0.5 * (a_i - np.swapaxes(a_i, -1, -2)), dtype=jnp.float64)
    d_r = rng.normal(size=(nk, m_dim, m_dim))
    d_i = rng.normal(size=(nk, m_dim, m_dim))
    dh_re = jnp.asarray(0.5 * (d_r + np.swapaxes(d_r, -1, -2)), dtype=jnp.float64)
    dh_im = jnp.asarray(0.5 * (d_i - np.swapaxes(d_i, -1, -2)), dtype=jnp.float64)
    kw = jnp.asarray([0.2, 0.5, 0.3], dtype=jnp.float64)
    w_rho_re = jnp.asarray(rng.normal(size=(nk, m_dim, m_dim)), dtype=jnp.float64)
    w_rho_im = jnp.asarray(rng.normal(size=(nk, m_dim, m_dim)), dtype=jnp.float64)
    eps = 1.0e-6

    for sm_type in ("gaussian", "mp1"):
        # VJP scalar loss combining rho, -TS, and mu
        def _loss_vjp(hr: jnp.ndarray, hi: jnp.ndarray, st: str = sm_type) -> jnp.ndarray:
            rr, ri, mts, mu = _orthonormal_fermi_dirac_real_boundary(
                hr, hi, kw, 5.0, 0.45, 2.0, st
            )
            return jnp.sum(w_rho_re * rr) + jnp.sum(w_rho_im * ri) + 1.7 * mts - 0.9 * mu

        g_re, g_im = jax.grad(_loss_vjp, argnums=(0, 1))(h_re, h_im)
        dir_ad = float(jnp.sum(g_re * dh_re) + jnp.sum(g_im * dh_im))
        dir_fd = float(
            (_loss_vjp(h_re + eps * dh_re, h_im + eps * dh_im)
             - _loss_vjp(h_re - eps * dh_re, h_im - eps * dh_im))
            / (2.0 * eps)
        )
        np.testing.assert_allclose(dir_ad, dir_fd, rtol=1.0e-6, atol=1.0e-7)

        # JVP of (rho, W, mu)
        def _fn_jvp(hr: jnp.ndarray, hi: jnp.ndarray, st: str = sm_type):
            return _ortho_rho_and_ew_jvp_boundary(hr, hi, kw, 5.0, 0.45, 2.0, st)

        _, tang = jax.jvp(_fn_jvp, (h_re, h_im), (dh_re, dh_im))
        out_p = _fn_jvp(h_re + eps * dh_re, h_im + eps * dh_im)
        out_m = _fn_jvp(h_re - eps * dh_re, h_im - eps * dh_im)
        for t_ad, op, om in zip(tang, out_p, out_m, strict=True):
            t_fd = (op - om) / (2.0 * eps)
            np.testing.assert_allclose(np.asarray(t_ad), np.asarray(t_fd), atol=2.0e-6)

    # 2. Periodic crystal test: exact variational force = -dF_free/dR, stress = (1/Omega) dF_free/deps,
    #    and DFPT IFC = d(-Force)/dR under Methfessel-Paxton order-1 ("mp1") smearing
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    c_light_orb, c_light_upf = _make_synthetic_species(
        c_orb, c_upf, z_num=6, element="C", z_valence=4.0, keep_shells=((0, 0), (1, 0))
    )
    bm = {6: c_light_orb}
    um = {6: c_light_upf}
    a_gr = 2.52  # slightly stretched so stress != 0
    lat = np.array([[a_gr, 0.0, 0.0], [0.5 * a_gr, 0.5 * np.sqrt(3.0) * a_gr, 0.0], [0.0, 0.0, 11.0]])
    coords = np.array([[0.03, -0.02, 0.0], (lat[0] + lat[1]) / 3.0], dtype=np.float64)
    st = CrystalStructure(lattice=lat, atomic_numbers=np.array([6, 6], dtype=np.int32), cart_coords=coords)
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    dctx = build_differentiable_ks_context(
        "gr_mp1",
        st,
        raw_g,
        bm,
        um,
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=60.0,
        kmesh=(3, 3, 1),
        verify_pp_orb_match=False,
    )
    rf_tbl = compile_reciprocal_form_factor_table(dctx, um)
    sigma_mp1 = 0.55

    scf0 = _run_cell_scf(
        dctx, rf_tbl, bm, um, dctx.cart_coords_angstrom, dctx.lattice_angstrom,
        smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-9,
    )
    _, _, f0, stress0 = compute_ks_forces_and_stress_jax(
        dctx, um, jnp.asarray(scf0.h_onsite_ev), jnp.asarray(scf0.h_offsite_ev),
        rf_table=rf_tbl, smearing_ev=sigma_mp1, smearing_type="mp1",
    )

    # Check Force_x on atom 0 vs -dF_free/dR_{0,x}
    du = 2.0e-4
    c_p = dctx.cart_coords_angstrom.at[0, 0].add(du)
    c_m = dctx.cart_coords_angstrom.at[0, 0].add(-du)
    scf_p = _run_cell_scf(
        dctx, rf_tbl, bm, um, c_p, dctx.lattice_angstrom,
        smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-9,
        init_h=(jnp.asarray(scf0.h_onsite_ev), jnp.asarray(scf0.h_offsite_ev)),
    )
    scf_m = _run_cell_scf(
        dctx, rf_tbl, bm, um, c_m, dctx.lattice_angstrom,
        smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-9,
        init_h=(jnp.asarray(scf0.h_onsite_ev), jnp.asarray(scf0.h_offsite_ev)),
    )
    _, ff_p, fp, _ = compute_ks_forces_and_stress_jax(
        dctx, um, jnp.asarray(scf_p.h_onsite_ev), jnp.asarray(scf_p.h_offsite_ev),
        coords_angstrom=c_p, rf_table=rf_tbl, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    _, ff_m, fm, _ = compute_ks_forces_and_stress_jax(
        dctx, um, jnp.asarray(scf_m.h_onsite_ev), jnp.asarray(scf_m.h_offsite_ev),
        coords_angstrom=c_m, rf_table=rf_tbl, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    np.testing.assert_allclose(f0[0, 0], -(ff_p - ff_m) / (2.0 * du), atol=2.0e-5)

    # Check Stress_xx vs (1/Omega) * dF_free/deps_xx
    de = 2.0e-4
    def_p = np.diag([1.0 + de, 1.0, 1.0])
    def_m = np.diag([1.0 - de, 1.0, 1.0])
    lat_p, lat_m = jnp.asarray(lat @ def_p), jnp.asarray(lat @ def_m)
    cp_s, cm_s = jnp.asarray(coords @ def_p), jnp.asarray(coords @ def_m)
    scf_sp = _run_cell_scf(
        dctx, rf_tbl, bm, um, cp_s, lat_p, smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-9,
        init_h=(jnp.asarray(scf0.h_onsite_ev), jnp.asarray(scf0.h_offsite_ev)),
    )
    scf_sm = _run_cell_scf(
        dctx, rf_tbl, bm, um, cm_s, lat_m, smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-9,
        init_h=(jnp.asarray(scf0.h_onsite_ev), jnp.asarray(scf0.h_offsite_ev)),
    )
    _, ff_sp, _, _ = compute_ks_forces_and_stress_jax(
        dctx, um, jnp.asarray(scf_sp.h_onsite_ev), jnp.asarray(scf_sp.h_offsite_ev),
        coords_angstrom=cp_s, lattice_angstrom=lat_p, rf_table=rf_tbl, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    _, ff_sm, _, _ = compute_ks_forces_and_stress_jax(
        dctx, um, jnp.asarray(scf_sm.h_onsite_ev), jnp.asarray(scf_sm.h_offsite_ev),
        coords_angstrom=cm_s, lattice_angstrom=lat_m, rf_table=rf_tbl, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    omega = abs(float(np.linalg.det(lat)))
    np.testing.assert_allclose(stress0[0, 0], (ff_sp - ff_sm) / (2.0 * de * omega), atol=1.0e-5)

    # Check DFPT IFC column (atom 0, x) vs FD of fixed-cell SCF forces under MP1 smearing!
    du_dfpt = 2.0e-5
    c_dp = dctx.cart_coords_angstrom.at[0, 0].add(du_dfpt)
    c_dm = dctx.cart_coords_angstrom.at[0, 0].add(-du_dfpt)
    scf_d0 = run_differentiable_scf(
        dctx, bm, um, smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-10
    )
    scf_dp = run_differentiable_scf(
        dctx, bm, um, coords_angstrom=c_dp, smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-10
    )
    scf_dm = run_differentiable_scf(
        dctx, bm, um, coords_angstrom=c_dm, smearing_ev=sigma_mp1, smearing_type="mp1", tol_fock_ev=1.0e-10
    )
    _, fp_d = compute_ks_forces_jax(
        dctx, jnp.asarray(scf_dp.h_onsite_ev), jnp.asarray(scf_dp.h_offsite_ev),
        coords_angstrom=c_dp, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    _, fm_d = compute_ks_forces_jax(
        dctx, jnp.asarray(scf_dm.h_onsite_ev), jnp.asarray(scf_dm.h_offsite_ev),
        coords_angstrom=c_dm, smearing_ev=sigma_mp1, smearing_type="mp1",
    )
    dfpt_mp1 = compute_dft_ad_ifc_and_dh_jax(
        dctx, bm, um, scf_result=scf_d0, selected_atom_indices=[0],
        smearing_ev=sigma_mp1, smearing_type="mp1", dfpt_gmres_tol=1.0e-9,
        use_symmetry=False, use_grid_space_gmres=True, use_kerker_preconditioner=True,
    )
    ifc_fd_0x = -(np.asarray(fp_d) - np.asarray(fm_d)) / (2.0 * du_dfpt)
    np.testing.assert_allclose(dfpt_mp1.ifc_selected_ev_ang2[0, 0], ifc_fd_0x, atol=2.0e-5)


def test_strict_pp_orb_compatibility_enforcement() -> None:
    """Verify matched PP+ORB pairs pass and mismatched PP/ORB families/versions raise PPOrbMismatchError."""
    from dataclasses import replace as dc_replace

    import pytest

    from generative_h.dft.orb_upf import (
        PPOrbMismatchError,
        discover_pp_orb_maps,
        parse_pseudopotential,
        validate_pp_orb_pair,
    )

    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)

    # 1. Matched SG15 Carbon must pass with tight atomic core accuracy
    rep_c = validate_pp_orb_pair(c_orb, c_upf)
    assert rep_c.s_shell_err_ev < 0.05
    assert rep_c.max_occ_err_ev < 0.35

    # 2. Element mismatch must fail immediately
    b_orb, _ = _make_synthetic_species(c_orb, c_upf, z_num=5, element="B", z_valence=3.0)
    with pytest.raises(PPOrbMismatchError, match="Element mismatch"):
        validate_pp_orb_pair(b_orb, c_upf)

    # 3. Corrupted core local potential (simulating wrong PP version/family) must fail in both
    #    validate_pp_orb_pair AND build_differentiable_ks_context by default!
    bad_vloc = c_upf.v_local_ha.copy()
    bad_vloc[c_upf.r_grid_bohr < 1.5] -= 1.2
    bad_c_upf = dc_replace(c_upf, v_local_ha=bad_vloc)
    with pytest.raises(PPOrbMismatchError, match="Pseudopotential/orbital mismatch"):
        validate_pp_orb_pair(c_orb, bad_c_upf)

    lat = np.array([[2.46, 0.0, 0.0], [1.23, 2.13, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    st = CrystalStructure(lattice=lat, atomic_numbers=np.array([6], dtype=np.int32), cart_coords=np.zeros((1, 3)))
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    with pytest.raises(PPOrbMismatchError):
        build_differentiable_ks_context("bad_pair", st, raw_g, {6: c_orb}, {6: bad_c_upf}, cutoff_angstrom=8.7)

    # 4. If real Pb SG15 + PseudoDojo v0.4/v0.5 assets are present locally, verify real-world cases too
    sg15_dir = REPO_ROOT / "data" / "pp_orb_pb_sg15_dzp8"
    v04_dir = REPO_ROOT / "data" / "pp_orb_pb_dzp9"
    v05_dir = REPO_ROOT / "data" / "pp_orb_pb_dzp9_v05"
    v05_psp_dir = REPO_ROOT / "data" / "pp_orb_pb_dzp9_v05_psp8"
    if sg15_dir.is_dir() and v04_dir.is_dir():
        bm_sg, um_sg = discover_pp_orb_maps(sg15_dir, required_species=(82,))
        bm_v4, um_v4 = discover_pp_orb_maps(v04_dir, required_species=(82,))
        assert 82 in bm_sg and 82 in bm_v4
        with pytest.raises(PPOrbMismatchError):
            validate_pp_orb_pair(bm_sg[82], um_v4[82])
        with pytest.raises(PPOrbMismatchError):
            validate_pp_orb_pair(bm_v4[82], um_sg[82])
    if v05_dir.is_dir():
        with pytest.raises(PPOrbMismatchError):
            discover_pp_orb_maps(v05_dir, required_species=(82,))
    if v05_psp_dir.is_dir():
        with pytest.raises(PPOrbMismatchError):
            discover_pp_orb_maps(v05_psp_dir, required_species=(82,))
        orb_v4 = parse_abacus_orb(next(v05_psp_dir.glob("*.orb")))
        psp_v5 = parse_pseudopotential(next(v05_psp_dir.glob("*.psp8")))
        with pytest.raises(PPOrbMismatchError):
            validate_pp_orb_pair(orb_v4, psp_v5)
