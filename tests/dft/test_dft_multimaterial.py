"""Tests for universal multi-material support:
  1. UniversalOrbitalProjection & O(S) edge conditioning (O(3), Hermiticity, SOC, magnetic, trace init, O(S) scaling).
  2. Compact valid-orbital Bloch assembly/inverse/Cholesky & dense/OTF equivalence on heterogeneous bases.
  3. UPF v2.0.1 NLCC parsing, cache invalidation, and exact autodiff Fock derivatives.
  4. Aufbau-aware semicore atomic density electron conservation across periodic table.
  5. End-to-end mixed-material streaming unsupervised training (d_struct < d_model + heterogeneous + disk shards).
  6. Backward compatibility with existing legacy checkpoints (universal_basis=False).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from generative_h.dft import (
    OTFBlockConfig,
    StaticCacheConfig,
    UnsupervisedDFTConfig,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    build_label_free_atomic_density,
    build_periodic_ks_contexts,
    build_single_otf_ks_context,
    build_valid_orbital_indices,
    discover_pp_orb_maps,
    evaluate_ks_energy_and_fock_jit,
    evaluate_ks_energy_breakdown,
    hash_basis_and_upf_maps,
    parse_abacus_orb,
    parse_upf_v2,
    recommended_cutoff_angstrom,
    run_nao_scf,
    solve_bloch_density_matrix_jax,
    train_unsupervised_dft_streaming,
)
from generative_h.dft.geometry_io import GeometryRecord
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis, OrbitalShellRadial
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import physical_wigner_d

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]
C_ORB_PATH = REPO_ROOT / "data" / "pp_orb" / "C_gga_8au_100Ry_2s2p1d.orb"
C_UPF_PATH = REPO_ROOT / "data" / "pp_orb" / "C_ONCV_PBE-1.0.upf"


def _make_light_species_basis_upf(
    base_orb: NumericalOrbitalBasis,
    base_upf: NormConservingUPF,
    *,
    z_num: int = 5,
    element: str = "B",
    z_valence: float = 2.0,
    keep_shells: tuple[tuple[int, int], ...] = ((0, 0), (1, 0)),
) -> tuple[NumericalOrbitalBasis, NormConservingUPF]:
    """Derive a valid synthetic smaller-basis element (e.g. 1s1p = 4 orbitals) from Carbon's orb/upf."""
    shells = tuple(sh for sh in base_orb.shells if (sh.l, sh.zeta) in keep_shells)
    light_orb = NumericalOrbitalBasis(
        element=element,
        atomic_number=z_num,
        ecut_ry=base_orb.ecut_ry,
        rcut_bohr=base_orb.rcut_bohr,
        dr_bohr=base_orb.dr_bohr,
        r_grid_bohr=base_orb.r_grid_bohr.copy(),
        shells=shells,
    )
    scale = z_valence / base_upf.z_valence
    light_upf = NormConservingUPF(
        element=element,
        atomic_number=z_num,
        z_valence=z_valence,
        functional=base_upf.functional,
        l_max=base_upf.l_max,
        r_grid_bohr=base_upf.r_grid_bohr.copy(),
        rab_bohr=base_upf.rab_bohr.copy(),
        v_local_ha=base_upf.v_local_ha * scale,
        projectors=base_upf.projectors,
        dij_ha=base_upf.dij_ha * scale,
    )
    return light_orb, light_upf


def _build_block_diag_wigner(shell_ls: tuple[int, ...], r_mat: np.ndarray, d_pad: int) -> np.ndarray:
    r_j = jnp.asarray(r_mat, dtype=jnp.float64)
    d_blocks = [
        np.asarray(physical_wigner_d(f"1x{l}{'e' if l % 2 == 0 else 'o'}", r_j), dtype=np.float64)
        for l in shell_ls
    ]
    u = np.zeros((d_pad, d_pad), dtype=np.float64)
    cur = 0
    for l_val, blk in zip(shell_ls, d_blocks, strict=True):
        deg = 2 * l_val + 1
        u[cur : cur + deg, cur : cur + deg] = blk
        cur += deg
    return u


def _random_o3_matrix(rng: np.random.Generator, det: float = 1.0) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) * det < 0:
        q[:, 0] *= -1.0
    return q




def test_heterogeneous_dft_dense_otf_scf_and_bloch_autodiff() -> None:
    """Verify compact valid-orbital Bloch + Cholesky + dense/OTF equivalence + SCF on (4-orb + 13-orb) crystal."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    b_orb, b_upf = _make_light_species_basis_upf(c_orb, c_upf, z_num=5, element="B", z_valence=2.0)

    basis_map = {5: b_orb, 6: c_orb}
    upf_map = {5: b_upf, 6: c_upf}
    assert basis_map[5].num_orbitals == 4
    assert basis_map[6].num_orbitals == 13
    assert recommended_cutoff_angstrom(basis_map) > 8.4

    lat = np.array([[2.6, 0.0, 0.0], [-1.3, 2.251666, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 5.0], [1.3, 0.750555, 5.0]], dtype=np.float64)
    st = CrystalStructure(lattice=lat, atomic_numbers=np.array([5, 6], dtype=np.int32), cart_coords=coords)
    raw_g = build_periodic_graph(st, cutoff=6.5, species_table=(5, 6))

    dense_ctx = build_periodic_ks_contexts(
        [("bc_het", st, raw_g)],
        basis_map,
        upf_map,
        species_table=(5, 6),
        cutoff_angstrom=6.5,
        ecut_rho_ry=45.0,
        base_kmesh=(2, 2, 1),
        backend="dense",
        verify_pp_orb_match=False,
    )[0]
    otf_ctx = build_single_otf_ks_context(
        "bc_het",
        st,
        basis_map,
        upf_map,
        raw_graph=raw_g,
        species_table=(5, 6),
        cutoff_angstrom=6.5,
        ecut_rho_ry=45.0,
        kmesh=(2, 2, 1),
        block_cfg=OTFBlockConfig(target_block_points=512),
        verify_pp_orb_match=False,
    )

    # Compact valid orbital space must be 4 + 13 = 17 (NOT 2 * 13 = 26)
    expected_valid = build_valid_orbital_indices([5, 6], basis_map, 13)
    assert expected_valid.shape == (17,)
    assert dense_ctx.chol_inv_sk.shape[-2:] == (17, 17)
    assert otf_ctx.chol_inv_sk.shape[-2:] == (17, 17)

    r0_on, r0_off = build_label_free_atomic_density(otf_ctx, basis_map, upf_map)
    e_dense, hon_d, hoff_d = evaluate_ks_energy_and_fock_jit(dense_ctx, r0_on, r0_off, xc_functional="PBE")
    e_otf, hon_o, hoff_o = evaluate_ks_energy_and_fock_jit(otf_ctx, r0_on, r0_off, xc_functional="PBE")
    np.testing.assert_allclose(float(e_dense), float(e_otf), atol=1e-9)
    np.testing.assert_allclose(np.asarray(hon_d), np.asarray(hon_o), atol=1e-9)
    np.testing.assert_allclose(np.asarray(hoff_d), np.asarray(hoff_o), atol=1e-9)

    # Differentiability check through packed valid-orbital Bloch assembly -> density -> inverse Bloch
    def _bloch_scalar(h_on_in, h_off_in):
        hk = assemble_bloch_jax(
            h_on_in,
            h_off_in,
            otf_ctx.phases_fwd,
            otf_ctx.graph.edge_src,
            otf_ctx.graph.edge_dst,
            otf_ctx.n_real_atoms,
            edge_mask=otf_ctx.graph.edge_mask,
            valid_orb_indices=otf_ctx.valid_orb_indices,
        )
        rk, minus_ts, _ = solve_bloch_density_matrix_jax(
            hk,
            otf_ctx.chol_inv_sk,
            otf_ctx.k_weights,
            n_electrons=otf_ctx.n_electrons,
            smearing_ev=0.05,
        )
        ron, roff = bloch_to_real_space_density_jax(
            rk,
            otf_ctx.k_weights,
            otf_ctx.phases_fwd,
            otf_ctx.graph.edge_src,
            otf_ctx.graph.edge_dst,
            otf_ctx.n_real_atoms,
            int(otf_ctx.s_onsite.shape[0]),
            edge_mask=otf_ctx.graph.edge_mask,
            d_orb=otf_ctx.d_orb,
            valid_orb_indices=otf_ctx.valid_orb_indices,
        )
        return jnp.sum(ron * hon_o) + jnp.sum(roff * hoff_o) + minus_ts

    g_on, g_off = jax.grad(_bloch_scalar, argnums=(0, 1))(hon_o, hoff_o)
    assert np.all(np.isfinite(np.asarray(g_on)))
    assert np.all(np.isfinite(np.asarray(g_off)))
    # Padded orbitals on atom 0 (4:13) must receive zero gradient
    assert np.max(np.abs(np.asarray(g_on)[0, 4:, :])) == 0.0

    # Standalone Pulay-DIIS SCF must converge cleanly on heterogeneous crystal
    scf_res = run_nao_scf(otf_ctx, basis_map, upf_map, max_iter=30, tol_fock_ev=1e-4)
    assert scf_res.converged
    assert np.isfinite(scf_res.total_energy_ev)


def test_upf_nlcc_parsing_cache_hash_and_exact_fock_grad(tmp_path: Path) -> None:
    """Verify UPF v2.0.1 <PP_NLCC> parsing, cache hashing, dense/OTF agreement, and finite-diff Fock."""
    raw_xml = C_UPF_PATH.read_text(encoding="utf-8")
    c_upf_plain = parse_upf_v2(C_UPF_PATH)
    assert not c_upf_plain.has_nlcc
    assert c_upf_plain.rho_core_bohr3 is None
    assert c_upf_plain.rho_atom_4pir2 is not None

    # Create a valid UPF with core_correction="T" and smooth Gaussian <PP_NLCC>
    r = c_upf_plain.r_grid_bohr
    rho_core_vals = 0.08 * np.exp(-(r / 0.85) ** 2)
    nlcc_txt = " ".join(f"{v:.10e}" for v in rho_core_vals)
    nlcc_xml = raw_xml.replace('core_correction="F"', 'core_correction="T"').replace(
        "<PP_RHOATOM",
        f"<PP_NLCC type=\"real\" size=\"{len(r)}\">\n{nlcc_txt}\n</PP_NLCC>\n  <PP_RHOATOM",
    )
    nlcc_upf_path = tmp_path / "C_nlcc.upf"
    nlcc_upf_path.write_text(nlcc_xml, encoding="utf-8")

    c_upf_nlcc = parse_upf_v2(nlcc_upf_path)
    assert c_upf_nlcc.has_nlcc
    assert c_upf_nlcc.rho_core_bohr3 is not None
    np.testing.assert_allclose(c_upf_nlcc.rho_core_bohr3, rho_core_vals, rtol=1e-8)

    c_orb = parse_abacus_orb(C_ORB_PATH)
    assert hash_basis_and_upf_maps({6: c_orb}, {6: c_upf_plain}) != hash_basis_and_upf_maps(
        {6: c_orb}, {6: c_upf_nlcc}
    )

    # Also test discover_pp_orb_maps helper
    (tmp_path / "C.orb").write_text(C_ORB_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    b_disc, u_disc = discover_pp_orb_maps(tmp_path, required_species=(6,))
    assert 6 in b_disc and 6 in u_disc and u_disc[6].has_nlcc

    lat = np.array([[2.46, 0.0, 0.0], [-1.23, 2.1304, 0.0], [0.0, 0.0, 9.0]], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 4.5], [1.23, 0.7101, 4.5]], dtype=np.float64)
    st = CrystalStructure(lattice=lat, atomic_numbers=np.array([6, 6], dtype=np.int32), cart_coords=coords)
    raw_g = build_periodic_graph(st, cutoff=6.0, species_table=(6,))

    ctx_plain = build_single_otf_ks_context(
        "c_plain", st, {6: c_orb}, {6: c_upf_plain}, raw_graph=raw_g, cutoff_angstrom=6.0, ecut_rho_ry=45.0, kmesh=(2, 2, 1)
    )
    ctx_nlcc_otf = build_single_otf_ks_context(
        "c_nlcc", st, {6: c_orb}, {6: c_upf_nlcc}, raw_graph=raw_g, cutoff_angstrom=6.0, ecut_rho_ry=45.0, kmesh=(2, 2, 1)
    )
    ctx_nlcc_dense = build_periodic_ks_contexts(
        [("c_nlcc", st, raw_g)],
        {6: c_orb},
        {6: c_upf_nlcc},
        cutoff_angstrom=6.0,
        ecut_rho_ry=45.0,
        base_kmesh=(2, 2, 1),
        backend="dense",
    )[0]

    r0_on, r0_off = build_label_free_atomic_density(ctx_nlcc_otf, {6: c_orb}, {6: c_upf_nlcc})
    bd_plain = evaluate_ks_energy_breakdown(ctx_plain, r0_on, r0_off, xc_functional="PBE")
    bd_nlcc_o = evaluate_ks_energy_breakdown(ctx_nlcc_otf, r0_on, r0_off, xc_functional="PBE")
    bd_nlcc_d = evaluate_ks_energy_breakdown(ctx_nlcc_dense, r0_on, r0_off, xc_functional="PBE")

    # NLCC must leave Hartree and V_loc strictly unchanged while shifting E_xc
    np.testing.assert_allclose(bd_plain.e_hartree_ev, bd_nlcc_o.e_hartree_ev, atol=1e-11)
    np.testing.assert_allclose(bd_plain.e_loc_ev, bd_nlcc_o.e_loc_ev, atol=1e-11)
    assert abs(bd_plain.e_xc_ev - bd_nlcc_o.e_xc_ev) > 0.1
    # Dense vs OTF NLCC agreement
    np.testing.assert_allclose(bd_nlcc_o.e_total_ev, bd_nlcc_d.e_total_ev, atol=1e-9)

    e_o, hon_o, hoff_o = evaluate_ks_energy_and_fock_jit(ctx_nlcc_otf, r0_on, r0_off, xc_functional="PBE")
    e_d, hon_d, hoff_d = evaluate_ks_energy_and_fock_jit(ctx_nlcc_dense, r0_on, r0_off, xc_functional="PBE")
    np.testing.assert_allclose(float(e_o), float(e_d), atol=1e-9)
    np.testing.assert_allclose(np.asarray(hon_o), np.asarray(hon_d), atol=1e-9)

    # Finite-difference verification of dE_KS[rho + rho_core] / d(rho_on[0, 0, 0])
    eps = 1e-6
    ep, _, _ = evaluate_ks_energy_and_fock_jit(
        ctx_nlcc_otf, r0_on.at[0, 0, 0].add(eps), r0_off, xc_functional="PBE"
    )
    em, _, _ = evaluate_ks_energy_and_fock_jit(
        ctx_nlcc_otf, r0_on.at[0, 0, 0].add(-eps), r0_off, xc_functional="PBE"
    )
    fd_grad = float(ep - em) / (2.0 * eps)
    np.testing.assert_allclose(float(hon_o[0, 0, 0]), fd_grad, rtol=1e-5, atol=1e-5)


def test_aufbau_atomic_density_conserves_semicore_electrons() -> None:
    """Verify Aufbau-aware rho^(0) fills semicore shells properly and strictly conserves z_valence."""
    r = np.linspace(0.0, 8.0, 41)
    rab = np.full_like(r, r[1] - r[0])

    def _dummy_basis(elem: str, z: int, shell_ls: tuple[int, ...]) -> NumericalOrbitalBasis:
        zeta_cnt: dict[int, int] = {}
        shells = []
        for l_val in shell_ls:
            zt = zeta_cnt.get(l_val, 0)
            zeta_cnt[l_val] = zt + 1
            shells.append(OrbitalShellRadial(l=l_val, zeta=zt, values=np.exp(-r)))
        return NumericalOrbitalBasis(elem, z, 100.0, 8.0, float(r[1] - r[0]), r, tuple(shells))

    def _dummy_upf(elem: str, z: int, zv: float) -> NormConservingUPF:
        return NormConservingUPF(elem, z, zv, "PBE", 2, r, rab, -zv / np.maximum(r, 0.1), (), np.zeros((0, 0)))

    cases = [
        ("C", 6, 4.0, (0, 0, 1, 1, 2)),
        ("Li", 3, 3.0, (0, 0, 0, 0, 1)),  # 1s2 2s1 semicore
        ("Mo", 42, 14.0, (0, 0, 0, 0, 1, 1, 2, 2, 3)),  # 4s2 4p6 4d5 5s1 semicore
        ("Zn", 30, 20.0, (0, 0, 0, 0, 1, 1, 2, 2)),  # 3s2 3p6 3d10 4s2 (20 electrons without f!)
    ]
    basis_map = {z: _dummy_basis(el, z, sh) for el, z, _, sh in cases}
    upf_map = {z: _dummy_upf(el, z, zv) for el, z, zv, _ in cases}
    d_max = max(b.num_orbitals for b in basis_map.values())

    @dataclasses.dataclass
    class _StubCtx:
        s_onsite: np.ndarray
        s_offsite: np.ndarray
        d_orb: int
        n_real_atoms: int
        atomic_numbers_tuple: tuple[int, ...]

    ctx = _StubCtx(
        s_onsite=np.zeros((len(cases) + 1, d_max, d_max)),
        s_offsite=np.zeros((1, d_max, d_max)),
        d_orb=d_max,
        n_real_atoms=len(cases),
        atomic_numbers_tuple=tuple(z for _, z, _, _ in cases),
    )
    rho_on, _ = build_label_free_atomic_density(ctx, basis_map, upf_map)  # type: ignore[arg-type]
    rho_on_np = np.asarray(rho_on)

    for ia, (el, _z, zv, _) in enumerate(cases):
        tot_e = float(np.trace(rho_on_np[ia]))
        np.testing.assert_allclose(tot_e, zv, atol=1e-12, err_msg=f"Electron count mismatch for {el}")

    # Verify Mo (ia=2) placed 4s2 (idx 0), 5s1 (idx 1), 4p6 (idx 4:7 -> 2/orb), 4d5 (idx 10:15 -> 1/orb)
    np.testing.assert_allclose(rho_on_np[2, 0, 0], 2.0, atol=1e-12)
    np.testing.assert_allclose(rho_on_np[2, 1, 1], 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(rho_on_np[2])[4:7], 2.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(rho_on_np[2])[10:15], 1.0, atol=1e-12)


def test_end_to_end_mixed_material_universal_streaming_training(tmp_path: Path) -> None:
    """Train ONE universal model across a light-only structure (d_ctx=4) and a heterogeneous structure (d_ctx=13)."""
    c_orb = parse_abacus_orb(C_ORB_PATH)
    c_upf = parse_upf_v2(C_UPF_PATH)
    b_orb, b_upf = _make_light_species_basis_upf(c_orb, c_upf, z_num=5, element="B", z_valence=2.0)
    basis_map = {5: b_orb, 6: c_orb}
    upf_map = {5: b_upf, 6: c_upf}

    lat = np.array([[2.6, 0.0, 0.0], [-1.3, 2.251666, 0.0], [0.0, 0.0, 9.0]], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 4.5], [1.3, 0.750555, 4.5]], dtype=np.float64)
    rec_light = GeometryRecord(
        structure_id="pure_B_d4",
        info_path=tmp_path / "pure_B_d4.json",
        structure=CrystalStructure(lattice=lat, atomic_numbers=np.array([5, 5], dtype=np.int32), cart_coords=coords),
    )
    rec_het = GeometryRecord(
        structure_id="mixed_BC_d13",
        info_path=tmp_path / "mixed_BC_d13.json",
        structure=CrystalStructure(lattice=lat, atomic_numbers=np.array([5, 6], dtype=np.int32), cart_coords=coords),
    )

    m_cfg = GenerativeHConfig(
        shell_ls=c_orb.shell_ls,
        species_table=(5, 6),
        species_shell_ls=(b_orb.shell_ls, c_orb.shell_ls),
        universal_basis=True,
        lmax=4,
        channels_by_l=(16, 12, 8, 4, 4),
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        radial_dim=16,
        num_radial_basis=8,
        cutoff=6.0,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(21))
    u_cfg = UnsupervisedDFTConfig(
        loss_mode="generalized_variational",
        xc_functional="PBE",
        epochs=2,
        inner_steps=1,
        bootstrap_from_atomic_fock=True,
        bootstrap_epochs=1,
        target_mixing_mode="prediction_anchored",
        target_mix_beta=0.25,
        variational_weight=0.0,
        ortho_kspace_weight=0.25,
        spectral_band_weight=0.15,
        spectral_extra_bands=2,
        select_best_by="scf_residual",
        checkpoint_path=tmp_path / "best_universal.eqx",
        log_every=1,
    )
    disk_dir = tmp_path / "static_cache"
    cache_cfg = StaticCacheConfig(
        max_ram_entries=1,  # Force disk shard read/write round-trip!
        max_ram_bytes=64 * 1024 * 1024,
        disk_cache_dir=disk_dir,
        max_disk_entries=16,
        max_disk_bytes=128 * 1024 * 1024,
        grid_multiple=2,
    )
    best_m, hist, cache = train_unsupervised_dft_streaming(
        model,
        [rec_light, rec_het],
        basis_map,
        upf_map,
        u_cfg,
        backend="otf",
        cutoff_angstrom=6.0,
        ecut_rho_ry=40.0,
        kmesh=(2, 2, 1),
        otf_block_config=OTFBlockConfig(target_block_points=512),
        static_cache_config=cache_cfg,
        verbose=False,
    )
    assert len(hist) == 2
    assert all(np.isfinite(h.loss) and np.isfinite(h.mean_total_energy_ev_per_atom) for h in hist)
    assert hist[-1].scf_overall_mae_mev is not None and np.isfinite(hist[-1].scf_overall_mae_mev)
    assert (tmp_path / "best_universal.eqx").is_file()
    # Verify per-structure d_orb optimization worked (d_orb=4 on pure B, d_orb=13 on mixed BC)
    ib_light = cache.get_inner_bundle(rec_light)
    ib_het = cache.get_inner_bundle(rec_het)
    assert ib_light.d_orb == 4 and ib_light.chol_inv_sk_np.shape[-1] == 8
    assert ib_het.d_orb == 13 and ib_het.chol_inv_sk_np.shape[-1] == 17
    # Reload weights cleanly
    reloaded = eqx.tree_deserialise_leaves(tmp_path / "best_universal.eqx", model)
    p_on_1, _ = best_m(ib_het.graph_jax())
    p_on_2, _ = reloaded(ib_het.graph_jax())
    np.testing.assert_allclose(np.asarray(p_on_1), np.asarray(p_on_2), atol=1e-12)


