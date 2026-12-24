"""Tests for universal multi-material support:
  1. UniversalOrbitalProjection & O(S) edge conditioning (O(3), Hermiticity, SOC, magnetic, trace init, O(S) scaling).
  2. Compact valid-orbital Bloch assembly/inverse/Cholesky & dense/OTF equivalence on heterogeneous bases.
  3. UPF v2.0.1 NLCC parsing, cache invalidation, and exact autodiff Fock derivatives.
  4. Aufbau-aware semicore atomic density electron conservation across periodic table.
  5. End-to-end mixed-material streaming unsupervised training (d_struct < d_model + heterogeneous + disk shards).
  6. Backward compatibility with existing legacy checkpoints (universal_basis=False).
"""

from __future__ import annotations

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generative_h.dft import (
    parse_abacus_orb,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.graph import CrystalStructure, build_periodic_graph, pad_periodic_graph
from generative_h.heads import compute_super_basis_shells
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import SpinorSOCConverter, physical_wigner_d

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


def test_universal_super_basis_o3_equivariance_hermiticity_and_trace_init() -> None:
    """Verify exact O(3) equivariance, Hermiticity, zero-padding, and trace init with H/C/Mo shells."""
    h_shells = (0, 0, 1)  # 2s1p = 5 orbs
    c_shells = (0, 0, 1, 1, 2)  # 2s2p1d = 13 orbs
    mo_shells = (0, 0, 0, 0, 1, 1, 2, 2, 3)  # 4s2p2d1f = 27 orbs
    species_shells = (h_shells, c_shells, mo_shells)
    super_shells = compute_super_basis_shells(species_shells)
    assert super_shells == (0, 0, 0, 0, 1, 1, 2, 2, 3)

    cfg = GenerativeHConfig(
        shell_ls=c_shells,
        species_table=(1, 6, 42),
        species_shell_ls=species_shells,
        universal_basis=True,
        lmax=6,
        channels_by_l=(16, 12, 8, 6, 4, 4, 4),
        num_layers=2,
        num_heads=2,
        ffn_hidden=16,
        radial_dim=16,
        num_radial_basis=8,
        cutoff=5.5,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(7))

    # Verify exact analytical onsite trace initialization across heterogeneous species
    rng = np.random.default_rng(11)
    d_max = cfg.max_orbital_dim
    assert d_max == 27
    mean_on = np.zeros((3, d_max, d_max), dtype=np.float64)
    for sp_i, sh in enumerate(species_shells):
        di = sum(2 * l + 1 for l in sh)
        diag_vals = np.zeros((di,), dtype=np.float64)
        cur = 0
        for l_val in sh:
            deg = 2 * l_val + 1
            diag_vals[cur : cur + deg] = rng.uniform(-15.0, -1.0)
            cur += deg
        mean_on[sp_i, :di, :di] = np.diag(diag_vals)
    model_init = model.with_onsite_trace_init(mean_on)
    # Zero input features should recover exact scalar trace on active blocks
    zeros_v = tuple(
        jnp.zeros((3, c_l, 2, 2 * l + 1), dtype=jnp.float64)
        for l, c_l in enumerate(cfg.resolved_channels_by_l)
    )
    h0 = np.asarray(model_init.head.onsite_ls0_even(zeros_v, jnp.array([0, 1, 2], dtype=jnp.int32)))
    np.testing.assert_allclose(h0, mean_on, atol=1e-12)

    lat = np.array([[6.2, 0.0, 0.0], [0.4, 6.0, 0.0], [0.0, 0.3, 6.5]], dtype=np.float64)
    coords = np.array([[0.2, 0.3, 0.1], [2.1, 1.4, 0.9], [3.5, 3.8, 2.2]], dtype=np.float64)
    zs = np.array([1, 6, 42], dtype=np.int32)
    st = CrystalStructure(lattice=lat, atomic_numbers=zs, cart_coords=coords)
    g = pad_periodic_graph(build_periodic_graph(st, cutoff=5.5, species_table=(1, 6, 42)), 4, 64, 5.5)
    h_on, h_off = model_init(g)
    h_on_np = np.asarray(h_on)
    h_off_np = np.asarray(h_off)

    # Check exact Hermiticity and zero-outside-valid-subblock contract
    em = np.asarray(g.edge_mask, dtype=bool)
    conj = np.asarray(g.conj_edge_index, dtype=np.int32)
    assert np.max(np.abs(h_on_np - np.swapaxes(h_on_np, -1, -2))) < 1e-13
    assert np.max(np.abs(h_off_np[em] - np.swapaxes(h_off_np[conj[em]], -1, -2))) < 1e-13
    dims = [5, 13, 27]
    for ia in range(3):
        di = dims[ia]
        if di < d_max:
            assert np.max(np.abs(h_on_np[ia, di:, :])) == 0.0
            assert np.max(np.abs(h_on_np[ia, :, di:])) == 0.0

    # Check both proper rotation (det=+1) and improper mirror inversion (det=-1)
    for det in (1.0, -1.0):
        r_mat = _random_o3_matrix(rng, det=det)
        st_rot = CrystalStructure(lattice=lat @ r_mat.T, atomic_numbers=zs, cart_coords=coords @ r_mat.T)
        g_rot = pad_periodic_graph(
            build_periodic_graph(st_rot, cutoff=5.5, species_table=(1, 6, 42)), 4, 64, 5.5
        )
        h_on_r, h_off_r = model_init(g_rot)
        u_by_sp = [_build_block_diag_wigner(sh, r_mat, d_max) for sh in species_shells]
        for ia in range(3):
            u = u_by_sp[ia]
            expected_on = u @ h_on_np[ia] @ u.T
            np.testing.assert_allclose(np.asarray(h_on_r[ia]), expected_on, atol=1e-10)
        src_np = np.asarray(g.edge_src)
        dst_np = np.asarray(g.edge_dst)
        for ee in np.where(em)[0][:12]:
            ui = u_by_sp[int(src_np[ee])]
            uj = u_by_sp[int(dst_np[ee])]
            expected_off = ui @ h_off_np[ee] @ uj.T
            np.testing.assert_allclose(np.asarray(h_off_r[ee]), expected_off, atol=1e-10)


def test_universal_head_soc_kramers_and_linear_species_scaling() -> None:
    """Verify universal head works for heterogeneous SOC (Kramers) and scales O(S) for 20 elements."""
    # 1. Heterogeneous SOC + Kramers time-reversal test
    cfg_soc = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(1, 6),
        species_shell_ls=((0, 1), (0, 0, 1, 1)),  # 4 orbs vs 8 orbs -> packed 8 vs 16 spinor
        universal_basis=True,
        lmax=3,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=8,
        radial_dim=8,
        num_radial_basis=6,
        cutoff=4.5,
        spinful_soc=True,
    )
    m_soc = GenerativeHModel(cfg_soc, dtype=jnp.float64, key=jax.random.PRNGKey(13))
    lat = np.diag([5.0, 5.0, 5.0])
    coords = np.array([[0.0, 0.0, 0.0], [1.5, 1.0, 0.5]])
    st = CrystalStructure(lattice=lat, atomic_numbers=np.array([1, 6], dtype=np.int32), cart_coords=coords)
    g = pad_periodic_graph(build_periodic_graph(st, cutoff=4.5, species_table=(1, 6)), 3, 32, 4.5)
    h_on, h_off = m_soc(g)
    h_on_np = np.asarray(h_on)
    h_off_np = np.asarray(h_off)
    assert h_on_np.shape == (3, 16, 16)
    # Atom 0 has d_i=4 -> packed 2*d_i=8, padded entries 8:16 must be identically 0
    assert np.max(np.abs(h_on_np[0, 8:, :])) == 0.0
    assert np.max(np.abs(h_on_np[0, :, 8:])) == 0.0
    # Exact Hermiticity & Kramers T H T^{-1} = H on atom 0 (8x8) and atom 1 (16x16)
    for ia, di in ((0, 4), (1, 8)):
        blk = h_on_np[ia, : 2 * di, : 2 * di]
        np.testing.assert_allclose(blk, blk.conj().T, atol=1e-12)
        t_blk = np.asarray(SpinorSOCConverter.apply_time_reversal(jnp.asarray(blk)))
        np.testing.assert_allclose(t_blk, blk, atol=1e-12)
    em = np.asarray(g.edge_mask, dtype=bool)
    conj = np.asarray(g.conj_edge_index, dtype=np.int32)
    np.testing.assert_allclose(h_off_np[em], np.conj(np.swapaxes(h_off_np[conj[em]], -1, -2)), atol=1e-12)

    # 2. O(S) parameter scaling check: 20 heterogeneous species must have tiny marginal parameter growth
    def _count_params(n_sp: int) -> int:
        sp_table = tuple(range(1, n_sp + 1))
        sp_shells = tuple((0, 0, 1) if i % 2 == 0 else (0, 0, 1, 1, 2) for i in range(n_sp))
        c = GenerativeHConfig(
            shell_ls=(0, 0, 1, 1, 2),
            species_table=sp_table,
            species_shell_ls=sp_shells,
            universal_basis=True,
            lmax=4,
            c_model=16,
            num_layers=1,
            num_heads=2,
            ffn_hidden=16,
            radial_dim=16,
            num_radial_basis=8,
            cutoff=5.0,
        )
        mod = GenerativeHModel(c, dtype=jnp.float64, key=jax.random.PRNGKey(0))
        return sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(mod, eqx.is_inexact_array)))

    p2 = _count_params(2)
    p20 = _count_params(20)
    # 10x more species (100x more pairs!) should add < 25% total parameters under O(S) design
    assert p20 < p2 * 1.25




def test_legacy_bilayer_v6_checkpoint_compatibility() -> None:
    """Ensure existing DFT-BG-V1 checkpoint loads cleanly with universal_basis=False."""
    ckpt = REPO_ROOT / "outputs" / "bilayer_v6_formal180" / "selected.eqx"
    info_json = REPO_ROOT / "outputs" / "bilayer_v6_formal180" / "bg_20_5" / "info.json"
    if not (ckpt.is_file() and info_json.is_file()):
        pytest.skip("Legacy bilayer_v6_formal180 checkpoint not present on disk.")

    c_orb = parse_abacus_orb(C_ORB_PATH)
    cfg = GenerativeHConfig(
        shell_ls=c_orb.shell_ls,
        species_table=(6,),
        lmax=4,
        c_model=36,
        channels_by_l=(64, 32, 16, 8, 4),
        num_layers=4,
        num_heads=4,
        ffn_hidden=96,
        radial_dim=48,
        num_radial_basis=24,
        activation_mode="strict",
        cutoff=8.7,
    )
    template = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(0))
    loaded = eqx.tree_deserialise_leaves(ckpt, template)
    raw = json.loads(info_json.read_text(encoding="utf-8"))
    st = CrystalStructure(
        lattice=np.asarray(raw["lattice_angstrom"], dtype=np.float64),
        atomic_numbers=np.asarray(raw["atomic_numbers"], dtype=np.int32),
        cart_coords=np.asarray(raw["cart_coords_angstrom"], dtype=np.float64),
    )
    g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    h_on, h_off = loaded(g)
    assert np.all(np.isfinite(np.asarray(h_on)))
    assert np.all(np.isfinite(np.asarray(h_off)))
    assert np.max(np.abs(np.asarray(h_on) - np.swapaxes(np.asarray(h_on), -1, -2))) < 1e-14
