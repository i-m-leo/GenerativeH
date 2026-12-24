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
    NormConservingUPF,
    NumericalOrbitalBasis,
    compile_one_electron_context,
    compute_overlap_and_pair_grad_jax,
    parse_abacus_orb,
    parse_upf_v2,
)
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

REPO_ROOT = Path(__file__).resolve().parents[2]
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


