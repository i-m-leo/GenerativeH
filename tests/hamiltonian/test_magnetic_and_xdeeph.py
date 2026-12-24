"""Rigorous machine-precision symmetry & end-to-end tests for magnetic and SOC Hamiltonians.

Covers:
  1. Locked Magnetic + SOC (`spinful_soc=True, magnetic=True`, `G_SOC = O(3)_{space+spin} x Z_2^T`):
     - Exact proper & improper joint `O(3) x SU(2)` equivariance (`< 1e-11` in `'strict'` mode;
       exact spatial inversion `-I_3` `< 1e-12` and quadrature accuracy in `'s2'` mode)
     - Exact generalized magnetic time-reversal `H(r, -m) == T H(r, +m) T^{-1}` (`< 1e-12`)
     - Smooth `m = 0` Kramers limit (`T H(r, 0) T^{-1} == H(r, 0)`) and finite `grad_m` at `m = 0`
     - Heterogeneous multi-species orbital packing (`Cr: s+p+d`, `I: s+p`) in both `'strict'` & `'s2'`
  2. Decoupled Magnetic without SOC (`spinful_soc=False, magnetic=True`,
     `G_non-SOC = O(3)_space x SO(3)_spin x Z_2^T`):
     - Independent spatial `O_r in O(3)_space` equivariance at fixed magnetic moments (`< 1e-12`)
     - Independent spin `R_s in SO(3)_spin` equivariance at fixed crystal coordinates (`< 1e-12`)
     - Exact collinear `z`-moment reduction (`H_{up,dn} == 0`, real `diag(H_up, H_dn)`) + ligand
       proximity Weiss-field splitting
  3. DeepH HDF5 magnetic moment I/O round-trip and bucketed `vmap` training with `init_onsite_bias`.
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.io.abacus import AbacusSample, export_deeph_hdf5, load_deeph_hdf5
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import SpinorSOCConverter, physical_wigner_d
from generative_h.train import TrainConfig, train_generative_h

jax.config.update("jax_enable_x64", True)


def _shell_irreps_str(shells: tuple[int, ...]) -> str:
    return " + ".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in shells)


def _make_magnetic_hetero_crystal(
    moments: np.ndarray,
) -> CrystalStructure:
    lattice = np.array(
        [
            [3.65, 0.15, 0.05],
            [-1.40, 3.35, -0.10],
            [0.08, -0.12, 12.0],
        ],
        dtype=np.float64,
    )
    atomic_numbers = np.array([24, 53, 53], dtype=np.int32)
    cart_coords = np.array(
        [
            [0.35, 0.42, 5.95],
            [1.82, 1.31, 7.15],
            [-0.48, 2.04, 4.78],
        ],
        dtype=np.float64,
    )
    return CrystalStructure(
        lattice=lattice,
        atomic_numbers=atomic_numbers,
        cart_coords=cart_coords,
        fermi_energy_ev=-1.2,
        magnetic_moments=moments,
    )


def _find_rotated_edge_perm(g_orig, g_rot) -> np.ndarray:
    """Match edges `(src, dst, cell_shift)` between original and transformed periodic graphs."""
    orig_keys = {
        (
            int(g_orig.edge_src[e]),
            int(g_orig.edge_dst[e]),
            int(g_orig.cell_shifts[e, 0]),
            int(g_orig.cell_shifts[e, 1]),
            int(g_orig.cell_shifts[e, 2]),
        ): e
        for e in range(g_orig.edge_src.shape[0])
    }
    perm = []
    for e in range(g_rot.edge_src.shape[0]):
        k = (
            int(g_rot.edge_src[e]),
            int(g_rot.edge_dst[e]),
            int(g_rot.cell_shifts[e, 0]),
            int(g_rot.cell_shifts[e, 1]),
            int(g_rot.cell_shifts[e, 2]),
        )
        perm.append(orig_keys[k])
    return np.array(perm, dtype=np.int32)


@pytest.mark.parametrize("activation_mode", ["strict", "s2"])
def test_magnetic_soc_joint_o3_su2_and_time_reversal_equivariance(
    activation_mode: str,
) -> None:
    """Verify locked `O(3)_{space+spin} x Z_2^T` equivariance, Hermiticity, and m=0 smoothness."""
    moments = np.array(
        [
            [2.4, -0.7, 1.3],
            [-0.15, 0.25, -0.10],
            [0.10, -0.20, 0.30],
        ],
        dtype=np.float64,
    )
    species_table = (24, 53)
    species_shells = ((0, 1, 2), (0, 1))  # Cr: 9 spatial (18 spinful), I: 4 spatial (8 spinful)

    cfg = GenerativeHConfig(
        shell_ls=species_shells[0],
        species_table=species_table,
        species_shell_ls=species_shells,
        lmax=5,
        c_model=12,
        num_layers=2,
        num_heads=3,
        ffn_hidden=16,
        num_radial_basis=10,
        radial_dim=16,
        cutoff=4.6,
        activation_mode=activation_mode,  # type: ignore[arg-type]
        spinful_soc=True,
        magnetic=True,
        lmax_mag=3,
    )
    assert cfg.n_sectors == 4
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(101))

    struct = _make_magnetic_hetero_crystal(moments)
    g = build_periodic_graph(struct, cutoff=cfg.cutoff, species_table=species_table)
    h_on, h_off = model(g)
    h_on_np, h_off_np = np.asarray(h_on), np.asarray(h_off)

    # 1. Exact complex Hermiticity on active heterogeneous spinful subblocks
    site_dims = [cfg.species_orbital_dims[int(s)] for s in np.asarray(g.species_idx)]
    for ia, di in enumerate(site_dims):
        blk = h_on_np[ia, :di, :di]
        np.testing.assert_allclose(blk, blk.conj().T, atol=1e-13)
        if di < h_on_np.shape[-1]:
            assert np.max(np.abs(h_on_np[ia, di:, :])) == 0.0
            assert np.max(np.abs(h_on_np[ia, :, di:])) == 0.0

    conj_idx = np.asarray(g.conj_edge_index)
    for e_i in range(h_off_np.shape[0]):
        di = site_dims[int(g.edge_src[e_i])]
        dj = site_dims[int(g.edge_dst[e_i])]
        e_c = int(conj_idx[e_i])
        np.testing.assert_allclose(
            h_off_np[e_i, :di, :dj],
            h_off_np[e_c, :dj, :di].conj().T,
            atol=1e-13,
        )

    # 2a. Exact 3D spatial inversion (-I_3, r -> -r, m -> +m) in BOTH 'strict' and 's2' modes!
    inv_mat = -np.eye(3, dtype=np.float64)
    d_inv_by_sp = [
        np.kron(
            np.eye(2, dtype=np.complex128),
            np.asarray(physical_wigner_d(_shell_irreps_str(sh), jnp.asarray(inv_mat))),
        )
        for sh in species_shells
    ]
    struct_inv = CrystalStructure(
        lattice=-struct.lattice,
        atomic_numbers=struct.atomic_numbers,
        cart_coords=-struct.cart_coords,
        magnetic_moments=moments,  # Axial vector: det(-I)*(-I)*m == +m
    )
    g_inv = build_periodic_graph(struct_inv, cutoff=cfg.cutoff, species_table=species_table)
    h_on_inv, _ = model(g_inv)
    for ia, di in enumerate(site_dims):
        u_i = d_inv_by_sp[int(g.species_idx[ia])]
        np.testing.assert_allclose(
            np.asarray(h_on_inv[ia, :di, :di]),
            u_i @ h_on_np[ia, :di, :di] @ u_i.conj().T,
            atol=1e-12,
        )

    # 2b. Joint O(3)_{space+spin} proper & improper rotation equivariance
    rot_atol = 1e-11 if activation_mode == "strict" else 3.5e-2
    rot_proper = Rotation.from_euler("zyx", [0.71, -0.48, 1.19]).as_matrix()
    for det_sign in (1.0, -1.0):
        o3_mat = det_sign * rot_proper
        u_spin = SpinorSOCConverter.su2_from_so3(o3_mat)
        d_orb_by_sp = [
            np.asarray(physical_wigner_d(_shell_irreps_str(sh), jnp.asarray(o3_mat)))
            for sh in species_shells
        ]
        u_tot_by_sp = [np.kron(u_spin, d_orb) for d_orb in d_orb_by_sp]

        rot_moments = det_sign * (moments @ o3_mat.T)
        struct_rot = CrystalStructure(
            lattice=struct.lattice @ o3_mat.T,
            atomic_numbers=struct.atomic_numbers,
            cart_coords=struct.cart_coords @ o3_mat.T,
            magnetic_moments=rot_moments,
        )
        g_rot = build_periodic_graph(struct_rot, cutoff=cfg.cutoff, species_table=species_table)
        h_on_rot, h_off_rot = model(g_rot)

        for ia in range(struct.num_atoms):
            sp_i = int(g.species_idx[ia])
            di = site_dims[ia]
            u_i = u_tot_by_sp[sp_i]
            expected_on = u_i @ h_on_np[ia, :di, :di] @ u_i.conj().T
            np.testing.assert_allclose(
                np.asarray(h_on_rot[ia, :di, :di]), expected_on, atol=rot_atol
            )

        perm = _find_rotated_edge_perm(g, g_rot)
        for e_rot_i, e_orig_i in enumerate(perm):
            sp_src = int(g.species_idx[int(g.edge_src[e_orig_i])])
            sp_dst = int(g.species_idx[int(g.edge_dst[e_orig_i])])
            di, dj = site_dims[int(g.edge_src[e_orig_i])], site_dims[int(g.edge_dst[e_orig_i])]
            u_src, u_dst = u_tot_by_sp[sp_src], u_tot_by_sp[sp_dst]
            expected_off = u_src @ h_off_np[e_orig_i, :di, :dj] @ u_dst.conj().T
            np.testing.assert_allclose(
                np.asarray(h_off_rot[e_rot_i, :di, :dj]), expected_off, atol=rot_atol
            )

    # 3. Generalized magnetic time reversal: H(r, -m) == T H(r, +m) T^{-1} (< 1e-12 in BOTH modes!)
    struct_tr = _make_magnetic_hetero_crystal(-moments)
    g_tr = build_periodic_graph(struct_tr, cutoff=cfg.cutoff, species_table=species_table)
    h_on_tr, h_off_tr = model(g_tr)
    for ia, di in enumerate(site_dims):
        tr_expected = np.asarray(
            SpinorSOCConverter.apply_time_reversal(jnp.asarray(h_on_np[ia, :di, :di]))
        )
        np.testing.assert_allclose(np.asarray(h_on_tr[ia, :di, :di]), tr_expected, atol=1e-12)
    for e_i in range(h_off_np.shape[0]):
        di = site_dims[int(g.edge_src[e_i])]
        dj = site_dims[int(g.edge_dst[e_i])]
        tr_off_exp = np.asarray(
            SpinorSOCConverter.apply_time_reversal(jnp.asarray(h_off_np[e_i, :di, :dj]))
        )
        np.testing.assert_allclose(np.asarray(h_off_tr[e_i, :di, :dj]), tr_off_exp, atol=1e-12)

    # 4. Zero-moment limit (m = 0): exact Kramers time-reversal invariance + finite gradient!
    zero_m = np.zeros_like(moments)
    g_zero = build_periodic_graph(
        _make_magnetic_hetero_crystal(zero_m), cutoff=cfg.cutoff, species_table=species_table
    )
    h_on_z, _ = model(g_zero)
    for ia, di in enumerate(site_dims):
        blk_z = h_on_z[ia, :di, :di]
        np.testing.assert_allclose(
            np.asarray(blk_z),
            np.asarray(SpinorSOCConverter.apply_time_reversal(blk_z)),
            atol=1e-13,
        )

    def _loss_wrt_m(m_var: jax.Array) -> jax.Array:
        g_m = eqx.tree_at(lambda x: x.magnetic_moments, g_zero, m_var)
        on_m, off_m = model(g_m)
        return jnp.sum(jnp.abs(on_m) ** 2) + jnp.sum(jnp.abs(off_m) ** 2)

    grad_at_zero = jax.grad(_loss_wrt_m)(jnp.zeros((3, 3), dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(grad_at_zero)))


def test_nonsoc_magnetic_decoupled_space_spin_and_collinear_limit() -> None:
    """Verify `O(3)_space x SO(3)_spin x Z_2^T` decoupled equivariance and collinear `nspin=2` limit."""
    moments = np.array(
        [
            [2.6, -0.5, 1.1],
            [0.0, 0.4, -0.9],
            [-0.8, 0.3, 0.7],
        ],
        dtype=np.float64,
    )
    species_table = (24, 53)
    species_shells = ((0, 1, 2), (0, 1))

    cfg = GenerativeHConfig(
        shell_ls=species_shells[0],
        species_table=species_table,
        species_shell_ls=species_shells,
        lmax=4,
        c_model=12,
        num_layers=2,
        num_heads=3,
        ffn_hidden=16,
        num_radial_basis=10,
        radial_dim=16,
        cutoff=4.6,
        spinful_soc=False,
        magnetic=True,
        lmax_mag=2,
    )
    assert cfg.n_sectors == 2
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(202))

    struct = _make_magnetic_hetero_crystal(moments)
    g = build_periodic_graph(struct, cutoff=cfg.cutoff, species_table=species_table)
    h_on, h_off = model(g)
    h_on_np, h_off_np = np.asarray(h_on), np.asarray(h_off)
    site_dims = [cfg.species_orbital_dims[int(s)] for s in np.asarray(g.species_idx)]

    # 1. Pure spin rotation R_s in SO(3)_spin at FIXED crystal geometry!
    r_spin = Rotation.from_euler("zyx", [-0.93, 0.64, 0.51]).as_matrix()
    u_spin = SpinorSOCConverter.su2_from_so3(r_spin)
    struct_spin_rot = _make_magnetic_hetero_crystal(moments @ r_spin.T)
    g_spin_rot = build_periodic_graph(
        struct_spin_rot, cutoff=cfg.cutoff, species_table=species_table
    )
    h_on_srot, h_off_srot = model(g_spin_rot)

    for ia, di in enumerate(site_dims):
        d_spatial = di // 2
        u_i = np.kron(u_spin, np.eye(d_spatial))
        np.testing.assert_allclose(
            np.asarray(h_on_srot[ia, :di, :di]),
            u_i @ h_on_np[ia, :di, :di] @ u_i.conj().T,
            atol=1e-12,
        )
    for e_i in range(h_off_np.shape[0]):
        di, dj = site_dims[int(g.edge_src[e_i])], site_dims[int(g.edge_dst[e_i])]
        u_src = np.kron(u_spin, np.eye(di // 2))
        u_dst = np.kron(u_spin, np.eye(dj // 2))
        np.testing.assert_allclose(
            np.asarray(h_off_srot[e_i, :di, :dj]),
            u_src @ h_off_np[e_i, :di, :dj] @ u_dst.conj().T,
            atol=1e-12,
        )

    # 2. Pure spatial improper rotation O_r in O(3)_space at FIXED magnetic moments!
    o_space = -Rotation.from_euler("zyx", [0.42, -0.77, 0.95]).as_matrix()
    d_space_by_sp = [
        np.kron(
            np.eye(2),
            np.asarray(physical_wigner_d(_shell_irreps_str(sh), jnp.asarray(o_space))),
        )
        for sh in species_shells
    ]
    struct_space_rot = CrystalStructure(
        lattice=struct.lattice @ o_space.T,
        atomic_numbers=struct.atomic_numbers,
        cart_coords=struct.cart_coords @ o_space.T,
        magnetic_moments=moments,
    )
    g_space_rot = build_periodic_graph(
        struct_space_rot, cutoff=cfg.cutoff, species_table=species_table
    )
    h_on_rrot, _ = model(g_space_rot)
    for ia, di in enumerate(site_dims):
        sp_i = int(g.species_idx[ia])
        u_i = d_space_by_sp[sp_i]
        np.testing.assert_allclose(
            np.asarray(h_on_rrot[ia, :di, :di]),
            u_i @ h_on_np[ia, :di, :di] @ u_i.T,
            atol=1e-12,
        )

    # 3. Collinear z-moment limit (m_x = m_y = 0, ligand m_I = 0):
    #    - Off-diagonal spin blocks H_{up,dn} must vanish identically!
    #    - Ligand atom (ia=1, m_1 = 0) still acquires transferred Weiss proximity splitting!
    collinear_m = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    g_col = build_periodic_graph(
        _make_magnetic_hetero_crystal(collinear_m), cutoff=cfg.cutoff, species_table=species_table
    )
    h_on_col, h_off_col = model(g_col)
    h_on_col_np, h_off_col_np = np.asarray(h_on_col), np.asarray(h_off_col)
    np.testing.assert_allclose(np.imag(h_on_col_np), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.imag(h_off_col_np), 0.0, atol=1e-14)

    for ia, di in enumerate(site_dims):
        d_sp = di // 2
        blk = h_on_col_np[ia, :di, :di]
        np.testing.assert_allclose(blk[:d_sp, d_sp:], 0.0, atol=1e-14)
        np.testing.assert_allclose(blk[d_sp:, :d_sp], 0.0, atol=1e-14)

    # Ligand atom 1 (m_1 == 0) receives nonzero neighbor Weiss exchange splitting (H_uu != H_dd)
    d_lig = site_dims[1] // 2
    lig_blk = np.real(h_on_col_np[1, : 2 * d_lig, : 2 * d_lig])
    assert np.max(np.abs(lig_blk[:d_lig, :d_lig] - lig_blk[d_lig:, d_lig:])) > 1e-4


def test_deeph_hdf5_magnetic_roundtrip_and_spinful_training(tmp_path: Path) -> None:
    """Verify DeepH HDF5 magnetic moment persistence and bucketed spinful training."""
    moments = np.array([[0.0, 0.0, 2.5], [0.0, 0.0, -0.1], [0.0, 0.0, -0.1]], dtype=np.float64)
    species_table = (24, 53)
    elem_orbs = {24: (0, 1), 53: (0,)}  # Cr: 4 spatial -> 8 spinful; I: 1 spatial -> 2 spinful
    struct = _make_magnetic_hetero_crystal(moments)
    g = build_periodic_graph(struct, cutoff=4.2, species_table=species_table)

    n_atoms = struct.num_atoms
    n_edges = int(g.edge_src.shape[0])
    h_on = np.zeros((n_atoms, 8, 8), dtype=np.complex128)
    s_on = np.zeros((n_atoms, 8, 8), dtype=np.complex128)
    h_on[0, :8, :8] = np.diag([-5.0, -2.1, -2.0, -1.9, -3.2, -1.1, -1.0, -0.9])
    h_on[1, :2, :2] = np.diag([-6.1, -6.0])
    h_on[2, :2, :2] = np.diag([-6.1, -6.0])
    s_on[0, :8, :8] = np.eye(8)
    s_on[1, :2, :2] = np.eye(2)
    s_on[2, :2, :2] = np.eye(2)

    h_off = np.zeros((n_edges, 8, 8), dtype=np.complex128)
    s_off = np.zeros((n_edges, 8, 8), dtype=np.complex128)

    sample = AbacusSample(
        name="cri2_mag_test",
        structure=struct,
        element_orbitals=elem_orbs,
        spinful=True,
        graph=g,
        h_onsite=h_on,
        h_offsite=h_off,
        s_onsite=s_on,
        s_offsite=s_off,
    )
    out_dir = tmp_path / "cri2_hdf5"
    export_deeph_hdf5(sample, out_dir)
    reloaded = load_deeph_hdf5(out_dir, cutoff=4.2, species_table=species_table)

    assert reloaded.spinful is True
    assert reloaded.structure.magnetic_moments is not None
    np.testing.assert_allclose(reloaded.structure.magnetic_moments, moments, atol=1e-14)
    np.testing.assert_allclose(reloaded.h_onsite, h_on, atol=1e-14)

    cfg = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=species_table,
        species_shell_ls=((0, 1), (0,)),
        lmax=2,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        num_radial_basis=6,
        radial_dim=12,
        cutoff=4.2,
        spinful_soc=False,
        magnetic=True,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(303))
    t_cfg = TrainConfig(epochs=3, batch_size=2, learning_rate=3e-3, log_every=3)
    trained, history = train_generative_h(model, [reloaded, reloaded], [reloaded], t_cfg)
    assert len(history) >= 1
    assert history[-1]["val_overall_mae_mev"] < 1500.0
    pred_on, _ = trained(reloaded.graph)
    assert pred_on.shape == (3, 8, 8)
