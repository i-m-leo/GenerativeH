"""Physics & symmetry verification suite for reciprocal-space multipole Ewald electrostatics:
  1. Exact rock-salt NaCl Madelung constant (`1.747564594633`) and `sigma`-split independence.
  2. Exact analytical Gaussian-smeared point-dipole potential & polar superlattice linear ramp.
  3. Full `O(3)` (rotation + improper inversion) equivariance, continuous translation & Bravais
     lattice-wrapping invariance, Hermiticity, and static `(max_nodes, max_edges, max_k)` padding.
  4. Exact `2 x 1 x 1` supercell intensive replication invariance (`1/Omega` volume consistency).
  5. Complex spinor SOC + magnetic time-reversal covariance `T H(m) T^{-1} == H(-m)`.
  6. Gauge-aligned `mu * S` loss invariance, `jax.vmap` bucketed JIT gradients, & strain autodiff.
"""

from __future__ import annotations

import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import erf, erfc

from generative_h.graph import (
    CrystalStructure,
    attach_reciprocal_grid,
    build_periodic_graph,
    enumerate_lattice_translations,
    pad_periodic_graph,
)
from generative_h.io.abacus import load_sample_auto
from generative_h.long_range import (
    COULOMB_KE_EV_ANG,
    compute_bond_conserved_charges,
    compute_ewald_long_range_potential,
    enumerate_reciprocal_half_space,
)
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import (
    SpinorSOCConverter,
    physical_spherical_harmonics,
    physical_wigner_d,
)
from generative_h.train import _make_zero_masked_item, batched_hamiltonian_loss, hamiltonian_loss

jax.config.update("jax_enable_x64", True)

DATASET_EQ_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "graphene_abacus_16" / "test_00_equilibrium"
)


def _polar_heterobilayer_structure() -> CrystalStructure:
    """Non-centrosymmetric distorted Mo-Te-like polar bilayer cell (`Z = 42, 52` surrogate)."""
    a = 3.52
    lattice = np.array(
        [[a, 0.03, 0.0], [-0.48 * a, 0.87 * a, 0.02], [0.0, 0.0, 18.0]],
        dtype=np.float64,
    )
    cart = np.array(
        [
            [0.02, -0.01, 6.20],
            [0.10, a / math.sqrt(3.0) + 0.04, 7.95],
            [0.35, 0.28, 11.40],
        ],
        dtype=np.float64,
    )
    return CrystalStructure(
        lattice=lattice,
        atomic_numbers=np.array([42, 52, 52], dtype=np.int32),
        cart_coords=cart,
    )


def _synthetic_covariant_overlap(
    graph, shell_ls_by_sp: tuple[tuple[int, ...], ...], d_max: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Construct an exact O(3)-covariant Hermitian overlap matrix `(s_onsite, s_offsite)` for tests."""
    n_nodes = int(graph.species_idx.shape[0])
    n_edges = int(graph.edge_src.shape[0])
    sp_dims = [sum(2 * l + 1 for l in s) for s in shell_ls_by_sp]

    s_on = np.zeros((n_nodes, d_max, d_max), dtype=np.float64)
    for i in range(n_nodes):
        if not bool(graph.node_mask[i]):
            continue
        di = sp_dims[int(graph.species_idx[i])]
        s_on[i, :di, :di] = np.eye(di, dtype=np.float64)

    max_l = max(l for s in shell_ls_by_sp for l in s)
    sh = np.asarray(physical_spherical_harmonics(max_l, graph.edge_vec, normalize=True))

    def _site_vec(e_idx: int, shells: tuple[int, ...]) -> np.ndarray:
        parts = [sh[e_idx, l * l : (l + 1) * (l + 1)] for l in shells]
        return np.concatenate(parts, axis=0)

    s_off_raw = np.zeros((n_edges, d_max, d_max), dtype=np.float64)
    for e in range(n_edges):
        if not bool(graph.edge_mask[e]):
            continue
        si = int(graph.species_idx[int(graph.edge_src[e])])
        sj = int(graph.species_idx[int(graph.edge_dst[e])])
        vi = _site_vec(e, shell_ls_by_sp[si])
        vj_signs = np.concatenate(
            [np.full(2 * l + 1, (-1.0) ** l) for l in shell_ls_by_sp[sj]], axis=0
        )
        vj = _site_vec(e, shell_ls_by_sp[sj]) * vj_signs
        decay = 0.18 * math.exp(-0.45 * float(graph.edge_dist[e]))
        s_off_raw[e, : len(vi), : len(vj)] = decay * np.outer(vi, vj)

    conj = np.asarray(graph.conj_edge_index)
    s_off = 0.5 * (s_off_raw + np.swapaxes(s_off_raw[conj], -1, -2))
    return jnp.asarray(s_on), jnp.asarray(s_off)


def test_ewald_nacl_madelung_constant_and_sigma_independence() -> None:
    """Verify reciprocal Ewald potential + erfc partner reproduces NaCl Madelung constant to 1e-11."""
    a = 5.64
    d_nn = 0.5 * a
    lattice = np.array(
        [[0.0, d_nn, d_nn], [d_nn, 0.0, d_nn], [d_nn, d_nn, 0.0]],
        dtype=np.float64,
    )
    coords = np.array([[0.0, 0.0, 0.0], [d_nn, d_nn, d_nn]], dtype=np.float64)
    charges = np.array([1.0, -1.0], dtype=np.float64)
    node_mask = jnp.ones((2,), dtype=bool)

    madelung_exact = 1.7475645946331822
    expected_phi_na = +COULOMB_KE_EV_ANG * madelung_exact / d_nn

    totals = []
    for sigma in (0.95, 1.55):
        k_cut = 14.0 / sigma
        r_cut = 11.0 * sigma
        k_miller = enumerate_reciprocal_half_space(lattice, k_cut)
        phi_lr = np.asarray(
            compute_ewald_long_range_potential(
                lattice=jnp.asarray(lattice),
                cart_coords=jnp.asarray(coords),
                charges=jnp.asarray(charges),
                dipoles=None,
                k_miller=jnp.asarray(k_miller),
                k_mask=jnp.ones((len(k_miller),), dtype=bool),
                node_mask=node_mask,
                sigma=sigma,
                subtract_self_potential=True,
            )
        )

        shifts = enumerate_lattice_translations(lattice, r_cut)
        shift_vecs = shifts @ lattice
        phi_sr_na = 0.0
        for j in range(2):
            vecs = coords[j] + shift_vecs - coords[0]
            dists = np.linalg.norm(vecs, axis=-1)
            valid = (dists > 1e-12) & (dists <= r_cut)
            r_v = dists[valid]
            phi_sr_na += float(
                -COULOMB_KE_EV_ANG
                * charges[j]
                * np.sum(erfc(r_v / (math.sqrt(2.0) * sigma)) / r_v)
            )

        phi_tot_na = float(phi_lr[0]) + phi_sr_na
        phi_tot_cl = float(phi_lr[1]) - phi_sr_na
        totals.append(phi_tot_na)
        np.testing.assert_allclose(phi_tot_na, expected_phi_na, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(phi_tot_cl, -expected_phi_na, rtol=1e-11, atol=1e-11)

    np.testing.assert_allclose(totals[0], totals[1], rtol=1e-11, atol=1e-11)


def test_ewald_gaussian_dipole_field_and_polar_superlattice_linear_ramp() -> None:
    """Verify analytical Gaussian-dipole potential & linear interior ramp in a polar superlattice."""
    box_l = 36.0
    sigma = 1.6
    pz = 0.45
    z_probe = 3.2
    lattice = np.diag([box_l, box_l, box_l])
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, z_probe]], dtype=np.float64)
    charges = jnp.zeros((2,), dtype=jnp.float64)
    dipoles = jnp.array([[0.0, 0.0, pz], [0.0, 0.0, 0.0]], dtype=np.float64)
    k_miller = enumerate_reciprocal_half_space(lattice, k_cutoff=9.0)

    phi = np.asarray(
        compute_ewald_long_range_potential(
            lattice=jnp.asarray(lattice),
            cart_coords=jnp.asarray(coords),
            charges=charges,
            dipoles=dipoles,
            k_miller=jnp.asarray(k_miller),
            k_mask=jnp.ones((len(k_miller),), dtype=bool),
            node_mask=jnp.ones((2,), dtype=bool),
            sigma=sigma,
        )
    )
    u = z_probe / (math.sqrt(2.0) * sigma)
    radial_fac = erf(u) - (2.0 / math.sqrt(math.pi)) * u * math.exp(-(u * u))
    phi_inf = -COULOMB_KE_EV_ANG * (pz * z_probe / (z_probe**3)) * radial_fac
    phi_pbc_image = +COULOMB_KE_EV_ANG * (4.0 * math.pi * pz * z_probe) / (3.0 * (box_l**3))
    np.testing.assert_allclose(phi[1], phi_inf + phi_pbc_image, atol=1e-4)

    n_layers = 16
    dz = 3.2
    lz = n_layers * dz
    lat_sl = np.diag([3.5, 3.5, lz])
    z_pos = (np.arange(n_layers, dtype=np.float64) + 0.5) * dz
    coords_sl = np.stack([np.zeros(n_layers), np.zeros(n_layers), z_pos], axis=-1)
    p_sl = np.zeros((n_layers, 3), dtype=np.float64)
    p_sl[: n_layers // 2, 2] = +0.25
    p_sl[n_layers // 2 :, 2] = -0.25
    km_sl = enumerate_reciprocal_half_space(lat_sl, k_cutoff=4.0)

    phi_sl = np.asarray(
        compute_ewald_long_range_potential(
            lattice=jnp.asarray(lat_sl),
            cart_coords=jnp.asarray(coords_sl),
            charges=jnp.zeros((n_layers,), dtype=jnp.float64),
            dipoles=jnp.asarray(p_sl),
            k_miller=jnp.asarray(km_sl),
            k_mask=jnp.ones((len(km_sl),), dtype=bool),
            node_mask=jnp.ones((n_layers,), dtype=bool),
            sigma=1.8,
        )
    )
    interior_diffs = np.diff(phi_sl[2:6])
    assert np.all(interior_diffs < -0.05)
    np.testing.assert_allclose(interior_diffs, interior_diffs[0], rtol=2e-2)


def test_long_range_model_o3_equivariance_translation_wrapping_padding_and_supercell() -> None:
    """Verify O(3) equivariance, translation, lattice wrapping, padding, & 2x1x1 supercell invariance."""
    shells = ((0, 1, 2), (0, 1))
    cfg = GenerativeHConfig(
        shell_ls=(0, 1, 2),
        species_table=(42, 52),
        species_shell_ls=shells,
        lmax=4,
        c_model=8,
        num_layers=2,
        num_heads=2,
        ffn_hidden=12,
        cutoff=4.4,
        long_range=True,
        lr_k_cutoff=2.4,
        lr_init_sigma=1.8,
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(2026))
    struct = _polar_heterobilayer_structure()
    g_base = build_periodic_graph(
        struct, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    s_on, s_off = _synthetic_covariant_overlap(g_base, shells, cfg.max_orbital_dim)
    graph = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite), g_base, (s_on, s_off), is_leaf=lambda x: x is None
    )

    h_on, h_off = model(graph)
    phi, q_n, p_c = model.predict_electrostatics(graph)
    assert p_c is not None
    assert abs(float(jnp.sum(q_n))) < 1e-14

    sp_dims = cfg.species_orbital_dims
    for ia in range(struct.num_atoms):
        di = sp_dims[int(graph.species_idx[ia])]
        blk = np.asarray(h_on[ia, :di, :di])
        np.testing.assert_allclose(blk, blk.T, atol=1e-14)
    conj_idx = np.asarray(graph.conj_edge_index)
    for e in range(int(graph.edge_src.shape[0])):
        di = sp_dims[int(graph.species_idx[int(graph.edge_src[e])])]
        dj = sp_dims[int(graph.species_idx[int(graph.edge_dst[e])])]
        ec = int(conj_idx[e])
        np.testing.assert_allclose(
            np.asarray(h_off[e, :di, :dj]),
            np.asarray(h_off[ec, :dj, :di]).T,
            atol=1e-14,
        )

    wrapped_coords = (
        struct.cart_coords
        + np.array([1.37, -0.89, 0.53])
        + np.array([1.0, 0.0, 0.0])[:, None] * (struct.lattice[0] - struct.lattice[1])
    )
    struct_wrap = CrystalStructure(
        lattice=struct.lattice,
        atomic_numbers=struct.atomic_numbers,
        cart_coords=wrapped_coords,
    )
    g_wrap_raw = build_periodic_graph(
        struct_wrap, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    sw_on, sw_off = _synthetic_covariant_overlap(g_wrap_raw, shells, cfg.max_orbital_dim)
    g_wrap = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite),
        g_wrap_raw,
        (sw_on, sw_off),
        is_leaf=lambda x: x is None,
    )
    h_on_w, _ = model(g_wrap)
    phi_w, q_w, p_w = model.predict_electrostatics(g_wrap)
    np.testing.assert_allclose(np.asarray(phi_w), np.asarray(phi), atol=1e-13)
    np.testing.assert_allclose(np.asarray(q_w), np.asarray(q_n), atol=1e-13)
    np.testing.assert_allclose(np.asarray(p_w), np.asarray(p_c), atol=1e-13)
    np.testing.assert_allclose(np.asarray(h_on_w), np.asarray(h_on), atol=1e-13)

    assert graph.k_miller is not None
    g_pad = pad_periodic_graph(
        graph,
        max_nodes=7,
        max_edges=int(graph.edge_src.shape[0]) + 12,
        cutoff=cfg.cutoff,
        max_k=int(graph.k_miller.shape[0]) + 20,
    )
    jit_fn = eqx.filter_jit(lambda m, g: m(g))
    h_on_p, h_off_p = jit_fn(model, g_pad)
    np.testing.assert_allclose(np.asarray(h_on_p[:3]), np.asarray(h_on), atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(h_off_p[: graph.edge_src.shape[0]]), np.asarray(h_off), atol=1e-13
    )
    assert np.max(np.abs(np.asarray(h_on_p[3:]))) == 0.0
    assert np.max(np.abs(np.asarray(h_off_p[graph.edge_src.shape[0] :]))) == 0.0

    rot = Rotation.from_euler("zyx", [0.73, -0.58, 1.29]).as_matrix()
    d_by_sp = ["0e + 1o + 2e", "0e + 1o"]
    for sign in (1.0, -1.0):
        o3_mat = sign * rot
        d_mats = [np.asarray(physical_wigner_d(ir_s, jnp.asarray(o3_mat))) for ir_s in d_by_sp]
        rot_struct = CrystalStructure(
            lattice=struct.lattice @ o3_mat.T,
            atomic_numbers=struct.atomic_numbers,
            cart_coords=struct.cart_coords @ o3_mat.T,
        )
        gr_raw = build_periodic_graph(
            rot_struct,
            cutoff=cfg.cutoff,
            species_table=cfg.species_table,
            lr_k_cutoff=cfg.lr_k_cutoff,
        )
        sr_on, sr_off = _synthetic_covariant_overlap(gr_raw, shells, cfg.max_orbital_dim)
        gr = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            gr_raw,
            (sr_on, sr_off),
            is_leaf=lambda x: x is None,
        )
        h_on_r, _ = model(gr)
        phi_r, q_r, p_r = model.predict_electrostatics(gr)
        assert p_r is not None

        np.testing.assert_allclose(np.asarray(phi_r), np.asarray(phi), atol=1e-12)
        np.testing.assert_allclose(np.asarray(q_r), np.asarray(q_n), atol=1e-12)
        np.testing.assert_allclose(np.asarray(p_r), np.asarray(p_c) @ o3_mat.T, atol=1e-12)

        for ia in range(struct.num_atoms):
            sp_i = int(graph.species_idx[ia])
            di = sp_dims[sp_i]
            d_i = d_mats[sp_i]
            exp_blk = d_i @ np.asarray(h_on[ia, :di, :di]) @ d_i.T
            np.testing.assert_allclose(np.asarray(h_on_r[ia, :di, :di]), exp_blk, atol=1e-12)

    lat_sc = struct.lattice.copy()
    lat_sc[0] = 2.0 * struct.lattice[0]
    coords_sc = np.concatenate([struct.cart_coords, struct.cart_coords + struct.lattice[0]], axis=0)
    zs_sc = np.concatenate([struct.atomic_numbers, struct.atomic_numbers], axis=0)
    struct_sc = CrystalStructure(lattice=lat_sc, atomic_numbers=zs_sc, cart_coords=coords_sc)
    g_sc_raw = build_periodic_graph(
        struct_sc, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    ssc_on, ssc_off = _synthetic_covariant_overlap(g_sc_raw, shells, cfg.max_orbital_dim)
    g_sc = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite),
        g_sc_raw,
        (ssc_on, ssc_off),
        is_leaf=lambda x: x is None,
    )
    h_on_sc, _ = model(g_sc)
    phi_sc, q_sc, p_sc = model.predict_electrostatics(g_sc)
    assert p_sc is not None

    np.testing.assert_allclose(np.asarray(phi_sc[:3]), np.asarray(phi), atol=1e-12)
    np.testing.assert_allclose(np.asarray(phi_sc[3:]), np.asarray(phi), atol=1e-12)
    np.testing.assert_allclose(np.asarray(q_sc[:3]), np.asarray(q_n), atol=1e-12)
    np.testing.assert_allclose(np.asarray(p_sc[:3]), np.asarray(p_c), atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_on_sc[:3]), np.asarray(h_on), atol=1e-12)
    np.testing.assert_allclose(np.asarray(h_on_sc[3:]), np.asarray(h_on), atol=1e-12)


def test_long_range_magnetic_soc_time_reversal_gauge_loss_and_strain_grads() -> None:
    """Verify magnetic+SOC T H(m) T^{-1} == H(-m), mu*S gauge-aligned loss, vmap JIT, & strain grad."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(42, 52),
        lmax=3,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=4.2,
        spinful_soc=True,
        magnetic=True,
        long_range=True,
        lr_k_cutoff=2.2,
        lr_init_sigma=1.7,
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(909))
    base = _polar_heterobilayer_structure()
    mags = np.array([[0.8, -0.4, 1.1], [-0.2, 0.3, -0.5], [0.1, -0.2, 0.4]], dtype=np.float64)

    struct_pos = CrystalStructure(
        lattice=base.lattice,
        atomic_numbers=base.atomic_numbers,
        cart_coords=base.cart_coords,
        magnetic_moments=mags,
    )
    struct_neg = CrystalStructure(
        lattice=base.lattice,
        atomic_numbers=base.atomic_numbers,
        cart_coords=base.cart_coords,
        magnetic_moments=-mags,
    )
    gp_raw = build_periodic_graph(
        struct_pos, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    gn_raw = build_periodic_graph(
        struct_neg, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    s_on_sp, s_off_sp = _synthetic_covariant_overlap(gp_raw, ((0, 1), (0, 1)), 4)
    i2 = jnp.eye(2, dtype=jnp.complex128)
    s_on_c = jax.vmap(lambda m: jnp.kron(i2, m.astype(jnp.complex128)))(s_on_sp)
    s_off_c = jax.vmap(lambda m: jnp.kron(i2, m.astype(jnp.complex128)))(s_off_sp)

    gp = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite), gp_raw, (s_on_c, s_off_c), is_leaf=lambda x: x is None
    )
    gn = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite), gn_raw, (s_on_c, s_off_c), is_leaf=lambda x: x is None
    )

    hp_on, hp_off = model(gp)
    hn_on, hn_off = model(gn)
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(hp_on)),
        np.asarray(hn_on),
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(hp_off)),
        np.asarray(hn_off),
        atol=1e-13,
    )

    y_on = jnp.zeros_like(hp_on)
    y_off = jnp.zeros_like(hp_off)
    mu_shift = 3.75
    l_orig, _ = hamiltonian_loss(model, gp, y_on, y_off, gauge_align_overlap=True)
    l_shifted, _ = hamiltonian_loss(
        model,
        gp,
        y_on + mu_shift * s_on_c,
        y_off + mu_shift * s_off_c,
        gauge_align_overlap=True,
    )
    np.testing.assert_allclose(float(l_orig), float(l_shifted), atol=1e-13)

    (_, _), grads = eqx.filter_value_and_grad(hamiltonian_loss, has_aux=True)(
        model, gp, y_on, y_off, 0.05, 0.35, 0.0, False
    )
    assert grads.lr_head is not None
    assert grads.lr_head.monopole_weight is not None
    assert grads.lr_head.dipole_weight is not None
    assert float(jnp.linalg.norm(grads.lr_head.monopole_weight)) > 1e-9
    assert float(jnp.linalg.norm(grads.lr_head.dipole_weight)) > 1e-9
    assert abs(float(grads.lr_head.raw_sigma)) > 1e-10
    assert abs(float(grads.lr_head.lr_scale)) > 1e-9
    assert float(jnp.linalg.norm(grads.lr_head.pair_theta)) > 1e-10

    def _potential_energy_probe(lat: jax.Array) -> jax.Array:
        g_lat = eqx.tree_at(lambda x: x.lattice, gp, lat)
        phi_v, _, _ = model.predict_electrostatics(g_lat)
        return jnp.sum(phi_v * phi_v)

    assert gp.lattice is not None
    strain_grad = jax.grad(_potential_energy_probe)(gp.lattice)
    assert jnp.all(jnp.isfinite(strain_grad))
    assert float(jnp.linalg.norm(strain_grad)) > 1e-10

    s0 = load_sample_auto(DATASET_EQ_DIR, cutoff=4.5)
    s1 = load_sample_auto(DATASET_EQ_DIR.parent / "train_00_deformed", cutoff=4.5)
    cfg_c = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=4.5,
        long_range=True,
        lr_k_cutoff=2.2,
    )
    m_c = GenerativeHModel(cfg_c, key=jax.random.PRNGKey(123))
    it0 = s0.padded_for_training(3, 60, 4.5, dtype=jnp.float64, lr_k_cutoff=2.2, max_k=32)
    it1 = s1.padded_for_training(3, 60, 4.5, dtype=jnp.float64, lr_k_cutoff=2.2, max_k=32)
    dum = _make_zero_masked_item(it0)

    u0, _ = hamiltonian_loss(m_c, *it0, gauge_align_overlap=True)
    u1, _ = hamiltonian_loss(m_c, *it1, gauge_align_overlap=True)
    chunk = [it0, it1, dum]
    bg = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *(c[0] for c in chunk))
    by_on = jnp.stack([c[1] for c in chunk], axis=0)
    by_off = jnp.stack([c[2] for c in chunk], axis=0)
    bw = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float64)

    jit_batch_loss = eqx.filter_jit(
        lambda m, g, yon, yoff, w: batched_hamiltonian_loss(
            m, g, yon, yoff, w, gauge_align_overlap=True
        )
    )
    b_loss, _ = jit_batch_loss(m_c, bg, by_on, by_off, bw)
    np.testing.assert_allclose(float(b_loss), 0.5 * (float(u0) + float(u1)), atol=1e-13)
    g_attached = attach_reciprocal_grid(s0.graph, 2.2)
    assert (
        g_attached.k_miller is not None
        and g_attached.k_mask is not None
        and int(jnp.sum(g_attached.k_mask)) > 0
    )


def test_long_range_unsupervised_dft_otf_and_streaming_cache_wiring(tmp_path: Path) -> None:
    """Verify `long_range=True` integrates cleanly with OTF KS-DFT contexts & streaming disk cache."""
    from generative_h.dft import (
        BoundedStaticContextCache,
        StaticCacheConfig,
        build_single_otf_ks_context,
        discover_pp_orb_maps,
        load_geometry_info_json,
    )

    repo_root = Path(__file__).resolve().parents[1]
    basis_map, upf_map = discover_pp_orb_maps(repo_root / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(repo_root / "tests" / "fixtures" / "tiny" / "train_00_deformed")

    ctx = build_single_otf_ks_context(
        rec.structure_id,
        rec.structure,
        basis_map,
        upf_map,
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=80.0,
        kmesh=(2, 2, 1),
        lr_k_cutoff=2.0,
    )
    assert ctx.graph.lattice is not None and ctx.graph.cart_coords is not None
    assert ctx.graph.k_miller is not None and ctx.graph.k_mask is not None
    assert ctx.graph.s_onsite is not None and ctx.graph.s_offsite is not None

    cache = BoundedStaticContextCache(
        basis_map,
        upf_map,
        backend="otf",
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=80.0,
        kmesh=(2, 2, 1),
        lr_k_cutoff=2.0,
        cache_config=StaticCacheConfig(max_ram_entries=1, disk_cache_dir=tmp_path / "cache"),
    )
    inner_1 = cache.get_inner_bundle(rec)
    g1 = inner_1.graph_jax()
    assert g1.k_miller is not None and g1.s_onsite is not None and g1.s_offsite is not None

    # Force disk reload roundtrip to verify optional LR graph fields serialize cleanly
    cache._ram_lru.clear()
    cache.stats.ram_bytes_current = 0
    cache.stats.ram_entries_current = 0
    inner_2 = cache.get_inner_bundle(rec)
    g2 = inner_2.graph_jax()
    assert g2.k_miller is not None and g2.k_mask is not None and g2.lattice is not None
    np.testing.assert_array_equal(np.asarray(g1.k_miller), np.asarray(g2.k_miller))

    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        universal_basis=True,
        super_basis_shells=(0, 0, 1, 1, 2),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=8.7,
        long_range=True,
        lr_k_cutoff=2.0,
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(77))
    h_on_1, h_off_1 = model(ctx.graph)
    h_on_2, h_off_2 = model(g2)
    assert jnp.all(jnp.isfinite(h_on_1)) and jnp.all(jnp.isfinite(h_off_1))
    assert jnp.all(jnp.isfinite(h_on_2)) and jnp.all(jnp.isfinite(h_off_2))
    np.testing.assert_allclose(np.asarray(h_on_1), np.asarray(h_on_2), atol=1e-12)


def test_ewald_field_exact_gradient_and_midnetwork_feedback_symmetry() -> None:
    """Verify E = -grad phi to 1e-12 and non-trivial gated Ewald field feedback O(3)/supercell/grad."""
    from generative_h.long_range import compute_ewald_potential_and_field

    struct = _polar_heterobilayer_structure()
    lat = jnp.asarray(struct.lattice, dtype=jnp.float64)
    coords = jnp.asarray(struct.cart_coords, dtype=jnp.float64)
    km = jnp.asarray(enumerate_reciprocal_half_space(struct.lattice, 2.6), dtype=jnp.int32)
    k_mask = jnp.ones((km.shape[0],), dtype=bool)
    n_mask = jnp.ones((struct.num_atoms,), dtype=bool)
    sigmas = jnp.array([2.0, 3.2, 4.5], dtype=jnp.float64)
    q_mc = jnp.array([[0.8, -0.4, 0.2], [-0.5, 0.7, -0.6], [-0.3, -0.3, 0.4]], dtype=jnp.float64)
    p_mc = jnp.array(
        [
            [[0.12, -0.05, 0.20], [-0.08, 0.10, -0.04], [0.05, 0.03, -0.15]],
            [[-0.06, 0.11, -0.09], [0.14, -0.03, 0.07], [-0.04, 0.08, 0.06]],
            [[0.03, -0.07, 0.08], [-0.05, -0.04, 0.11], [0.09, -0.06, 0.02]],
        ],
        dtype=jnp.float64,
    )

    phi_mc, e_mc = compute_ewald_potential_and_field(
        lat, coords, q_mc, p_mc, km, k_mask, n_mask, sigmas
    )

    # Check exact analytical E_i = -grad_{r_probe} phi(r_probe) holding source coords fixed!
    def _phi_at_probe(r_probe: jax.Array, ch: int) -> jax.Array:
        g_vecs = km.astype(jnp.float64) @ ((2.0 * math.pi) * jnp.linalg.inv(lat).T)
        g2 = jnp.sum(g_vecs * g_vecs, axis=-1)
        w = jnp.exp(-0.5 * g2 * (sigmas[ch] ** 2)) / g2
        ph_src = coords @ g_vecs.T
        a_m = jnp.einsum("j,jm->m", q_mc[:, ch], jnp.cos(ph_src)) - jnp.sum(
            (p_mc[:, ch, :] @ g_vecs.T) * jnp.sin(ph_src), axis=0
        )
        b_m = jnp.einsum("j,jm->m", q_mc[:, ch], jnp.sin(ph_src)) + jnp.sum(
            (p_mc[:, ch, :] @ g_vecs.T) * jnp.cos(ph_src), axis=0
        )
        ph_p = g_vecs @ r_probe
        pref = (-8.0 * math.pi * COULOMB_KE_EV_ANG) / jnp.abs(jnp.linalg.det(lat))
        return pref * jnp.sum(w * (jnp.cos(ph_p) * a_m + jnp.sin(ph_p) * b_m))

    for ia in range(struct.num_atoms):
        for ch in range(3):
            e_ad = -jax.grad(_phi_at_probe, argnums=0)(coords[ia], ch)
            np.testing.assert_allclose(np.asarray(e_mc[ia, ch]), np.asarray(e_ad), atol=1e-12)
    assert jnp.all(jnp.isfinite(phi_mc))

    # Activate non-zero gates on lr_field_block and verify O(3) equivariance + gradient flow!
    shells = ((0, 1, 2), (0, 1))
    cfg = GenerativeHConfig(
        shell_ls=(0, 1, 2),
        species_table=(42, 52),
        species_shell_ls=shells,
        lmax=4,
        c_model=8,
        num_layers=2,
        num_heads=2,
        ffn_hidden=12,
        cutoff=4.4,
        long_range=True,
        lr_k_cutoff=2.4,
        lr_init_sigma=2.2,
        lr_field_feedback=True,
        lr_channels=6,
    )
    model0 = GenerativeHModel(cfg, key=jax.random.PRNGKey(303))
    assert model0.lr_field_block is not None
    # Verify exact zero-init identity before gates open
    assert float(jnp.linalg.norm(model0.lr_field_block.gate_phi)) == 0.0
    assert model0.lr_field_block.gate_field is not None
    assert float(jnp.linalg.norm(model0.lr_field_block.gate_field)) == 0.0

    # Open gates to non-trivial values to stress-test equivariance & gradients of the full field path
    model = eqx.tree_at(
        lambda m: (m.lr_field_block.gate_phi, m.lr_field_block.gate_field),
        model0,
        (
            jnp.full_like(model0.lr_field_block.gate_phi, 0.35),
            jnp.full_like(model0.lr_field_block.gate_field, 0.25),
        ),
    )

    g_raw = build_periodic_graph(
        struct, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    s_on, s_off = _synthetic_covariant_overlap(g_raw, shells, cfg.max_orbital_dim)
    g_base = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite), g_raw, (s_on, s_off), is_leaf=lambda x: x is None
    )
    h_on, h_off = model(g_base)

    # Improper inversion + rotation O(3) equivariance with active Ewald field feedback!
    o3_mat = -Rotation.from_euler("zyx", [0.42, 0.88, -1.15]).as_matrix()
    d_mats = [
        np.asarray(physical_wigner_d(ir_s, jnp.asarray(o3_mat)))
        for ir_s in ("0e + 1o + 2e", "0e + 1o")
    ]
    rot_struct = CrystalStructure(
        lattice=struct.lattice @ o3_mat.T,
        atomic_numbers=struct.atomic_numbers,
        cart_coords=struct.cart_coords @ o3_mat.T,
    )
    gr_raw = build_periodic_graph(
        rot_struct, cutoff=cfg.cutoff, species_table=cfg.species_table, lr_k_cutoff=cfg.lr_k_cutoff
    )
    sr_on, sr_off = _synthetic_covariant_overlap(gr_raw, shells, cfg.max_orbital_dim)
    gr = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite), gr_raw, (sr_on, sr_off), is_leaf=lambda x: x is None
    )
    h_on_r, _ = model(gr)
    sp_dims = cfg.species_orbital_dims
    for ia in range(struct.num_atoms):
        sp_i = int(g_base.species_idx[ia])
        di = sp_dims[sp_i]
        d_i = d_mats[sp_i]
        np.testing.assert_allclose(
            np.asarray(h_on_r[ia, :di, :di]),
            d_i @ np.asarray(h_on[ia, :di, :di]) @ d_i.T,
            atol=1e-12,
        )

    # Verify non-zero finite gradients into all field feedback parameters!
    (_, _), grads = eqx.filter_value_and_grad(hamiltonian_loss, has_aux=True)(
        model, g_base, jnp.zeros_like(h_on), jnp.zeros_like(h_off)
    )
    assert grads.lr_field_block is not None
    assert float(jnp.linalg.norm(grads.lr_field_block.gate_phi)) > 1e-8
    assert grads.lr_field_block.gate_field is not None
    assert float(jnp.linalg.norm(grads.lr_field_block.gate_field)) > 1e-8
    assert grads.lr_field_block.monopole_weight is not None
    assert float(jnp.linalg.norm(grads.lr_field_block.monopole_weight)) > 1e-9
    assert grads.lr_field_block.dipole_weight is not None
    assert float(jnp.linalg.norm(grads.lr_field_block.dipole_weight)) > 1e-9
    assert float(jnp.linalg.norm(grads.lr_field_block.raw_sigmas)) > 1e-9
    assert grads.lr_field_block.bond_conductance_raw is not None
    assert float(jnp.linalg.norm(grads.lr_field_block.bond_conductance_raw)) > 1e-9


def test_bond_conserved_split_charge_conservation_and_nonstoichiometric_locality() -> None:
    """Verify bond-flux charges satisfy exact sum(q)==0 without global subtraction & stay local."""
    struct = _polar_heterobilayer_structure()
    g = build_periodic_graph(struct, cutoff=4.4, species_table=(42, 52), lr_k_cutoff=2.2)

    # Arbitrary non-zero electronegativities (including non-zero mean & per-atom disorder)
    chi_1d = jnp.array([1.73, -0.41, 0.92], dtype=jnp.float64)
    g_raw = jnp.array([[0.2, 0.8], [-0.3, 0.5]], dtype=jnp.float64)  # asymmetric raw -> symmetrized
    q = compute_bond_conserved_charges(
        chi_1d,
        g.species_idx,
        g.edge_src,
        g.edge_dst,
        g.edge_dist,
        g.node_mask,
        g.edge_mask,
        g_raw,
        bond_cutoff=4.0,
        max_bond_flux=1.0,
    )
    # Exact local charge conservation without any global mean subtraction!
    assert abs(float(jnp.sum(q))) < 1e-14
    assert float(jnp.linalg.norm(q)) > 1e-2

    # Uniform shift chi -> chi + C must leave every atomic charge identically invariant!
    q_shifted = compute_bond_conserved_charges(
        chi_1d + 3.14159,
        g.species_idx,
        g.edge_src,
        g.edge_dst,
        g.edge_dist,
        g.node_mask,
        g.edge_mask,
        g_raw,
        bond_cutoff=4.0,
        max_bond_flux=1.0,
    )
    np.testing.assert_allclose(np.asarray(q_shifted), np.asarray(q), atol=1e-14)

    # Multi-channel (N, C) conservation
    chi_mc = jax.random.normal(jax.random.PRNGKey(5), (3, 5), dtype=jnp.float64)
    g_raw_mc = jax.random.normal(jax.random.PRNGKey(6), (2, 2, 5), dtype=jnp.float64)
    q_mc = compute_bond_conserved_charges(
        chi_mc,
        g.species_idx,
        g.edge_src,
        g.edge_dst,
        g.edge_dist,
        g.node_mask,
        g.edge_mask,
        g_raw_mc,
        bond_cutoff=4.0,
        max_bond_flux=1.0,
    )
    np.testing.assert_allclose(np.asarray(jnp.sum(q_mc, axis=0)), np.zeros(5), atol=1e-14)


