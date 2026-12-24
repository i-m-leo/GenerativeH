"""End-to-end GenerativeHModel tests: O(3) equivariance, translation invariance, Hermiticity,
padding invariance, complex SOC time-reversal invariance, and JAX gradient flow.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from generative_h.graph import CrystalStructure, build_periodic_graph, pad_periodic_graph
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import SpinorSOCConverter, physical_wigner_d
from generative_h.train import hamiltonian_loss

jax.config.update("jax_enable_x64", True)


def _sample_distorted_graphene() -> CrystalStructure:
    a = 2.46
    lattice = np.array(
        [[a, 0.02, 0.0], [-0.49 * a, 0.86 * a, 0.01], [0.0, 0.0, 14.0]],
        dtype=np.float64,
    )
    cart = np.array(
        [[0.02, -0.01, 7.0], [0.05, a / np.sqrt(3) + 0.03, 7.14]],
        dtype=np.float64,
    )
    return CrystalStructure(
        lattice=lattice,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=cart,
    )


def _edge_lookup(graph) -> dict[tuple[int, int, int, int, int], int]:
    return {
        (
            int(graph.cell_shifts[e, 0]),
            int(graph.cell_shifts[e, 1]),
            int(graph.cell_shifts[e, 2]),
            int(graph.edge_src[e]),
            int(graph.edge_dst[e]),
        ): e
        for e in range(int(graph.edge_src.shape[0]))
    }


def test_generative_h_spinless_o3_equivariance_translation_hermiticity_and_padding() -> None:
    """Verify full O(3) equivariance (rotation + inversion), translation, Hermiticity, & padding."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        lmax=4,
        c_model=12,
        num_layers=2,
        num_heads=4,
        ffn_hidden=16,
        cutoff=4.2,
        activation_mode="strict",
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(303))
    struct = _sample_distorted_graphene()
    graph = build_periodic_graph(struct, cutoff=cfg.cutoff)

    h_on, h_off = model(graph)

    # 1. Exact algebraic Hermiticity: H_ii(0) == H_ii(0)^T and H_ij(R) == H_ji(-R)^T
    np.testing.assert_allclose(np.asarray(h_on), np.swapaxes(np.asarray(h_on), -1, -2), atol=1e-15)
    conj_idx = np.asarray(graph.conj_edge_index)
    np.testing.assert_allclose(
        np.asarray(h_off),
        np.swapaxes(np.asarray(h_off)[conj_idx], -1, -2),
        atol=1e-15,
    )

    # 2. Rigid 3D crystal translation invariance
    translated = CrystalStructure(
        lattice=struct.lattice,
        atomic_numbers=struct.atomic_numbers,
        cart_coords=struct.cart_coords + np.array([1.73, -2.41, 0.89]),
    )
    g_trans = build_periodic_graph(translated, cutoff=cfg.cutoff)
    h_on_t, h_off_t = model(g_trans)
    np.testing.assert_allclose(np.asarray(h_on_t), np.asarray(h_on), atol=1e-14)
    np.testing.assert_allclose(np.asarray(h_off_t), np.asarray(h_off), atol=1e-14)

    # 3. Static bucket padding invariance
    g_pad = pad_periodic_graph(
        graph, max_nodes=6, max_edges=int(graph.edge_src.shape[0]) + 15, cutoff=cfg.cutoff
    )
    h_on_p, h_off_p = model(g_pad)
    np.testing.assert_allclose(np.asarray(h_on_p[:2]), np.asarray(h_on), atol=1e-14)
    np.testing.assert_allclose(
        np.asarray(h_off_p[: graph.edge_src.shape[0]]), np.asarray(h_off), atol=1e-14
    )
    assert np.max(np.abs(np.asarray(h_on_p[2:]))) == 0.0
    assert np.max(np.abs(np.asarray(h_off_p[graph.edge_src.shape[0] :]))) == 0.0

    # 4. Exact O(3) equivariance under 3D rotation AND improper roto-inversion!
    rot = Rotation.from_euler("zyx", [0.91, -0.64, 1.52]).as_matrix()
    site_irreps = "0e + 0e + 1o + 1o + 2e"
    map_orig = _edge_lookup(graph)

    for sign in (1.0, -1.0):
        o3_mat = sign * rot
        d_site = np.asarray(physical_wigner_d(site_irreps, jnp.asarray(o3_mat)))

        rot_struct = CrystalStructure(
            lattice=struct.lattice @ o3_mat.T,
            atomic_numbers=struct.atomic_numbers,
            cart_coords=struct.cart_coords @ o3_mat.T,
        )
        g_rot = build_periodic_graph(rot_struct, cutoff=cfg.cutoff)
        h_on_r, h_off_r = model(g_rot)

        h_on_expected = np.einsum("ab,nbc,dc->nad", d_site, np.asarray(h_on), d_site)
        np.testing.assert_allclose(np.asarray(h_on_r), h_on_expected, atol=1e-12)

        map_rot = _edge_lookup(g_rot)
        for key_tuple, idx_orig in map_orig.items():
            idx_rot = map_rot[key_tuple]
            blk_exp = d_site @ np.asarray(h_off[idx_orig]) @ d_site.T
            np.testing.assert_allclose(np.asarray(h_off_r[idx_rot]), blk_exp, atol=1e-12)


def test_generative_h_s2_mode_and_gradient_flow() -> None:
    """Verify SwiGLU-S^2 mode forward + backward JIT gradient flow."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(6,),
        lmax=2,
        c_model=8,
        num_layers=2,
        num_heads=2,
        ffn_hidden=12,
        cutoff=3.5,
        activation_mode="s2",
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(404))
    struct = _sample_distorted_graphene()
    graph = build_periodic_graph(struct, cutoff=cfg.cutoff)

    target_on = jnp.zeros((2, 4, 4), dtype=jnp.float64)
    target_off = jnp.zeros((graph.edge_src.shape[0], 4, 4), dtype=jnp.float64)

    (loss_val, _), grads = eqx.filter_value_and_grad(hamiltonian_loss, has_aux=True)(
        model, graph, target_on, target_off
    )
    assert jnp.isfinite(loss_val)
    grad_leaves = [g for g in jax.tree_util.tree_leaves(grads) if eqx.is_array(g)]
    assert any(float(jnp.linalg.norm(g)) > 1e-8 for g in grad_leaves)


def test_generative_h_spinful_soc_su2_o3_and_time_reversal() -> None:
    """Verify reserved complex SOC head satisfies Hermiticity, T H T^-1 == H, and SU(2)xO(3) equivariance."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 1),  # 4 spatial -> 8 spinor orbitals per site; max coupled L = 1+1+1 = 3
        species_table=(6,),
        lmax=3,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=3.5,
        activation_mode="strict",
        spinful_soc=True,
        magnetic=False,
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(505))
    struct = _sample_distorted_graphene()
    graph = build_periodic_graph(struct, cutoff=cfg.cutoff)

    h_on, h_off = model(graph)
    assert h_on.shape == (2, 8, 8)
    assert jnp.iscomplexobj(h_on)

    # 1. Complex Hermiticity
    np.testing.assert_allclose(
        np.asarray(h_on), np.conj(np.swapaxes(np.asarray(h_on), -1, -2)), atol=1e-14
    )
    conj_idx = np.asarray(graph.conj_edge_index)
    np.testing.assert_allclose(
        np.asarray(h_off),
        np.conj(np.swapaxes(np.asarray(h_off)[conj_idx], -1, -2)),
        atol=1e-14,
    )

    # 2. Exact time-reversal invariance T H T^{-1} == H for non-magnetic SOC
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(h_on)), np.asarray(h_on), atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(SpinorSOCConverter.apply_time_reversal(h_off)), np.asarray(h_off), atol=1e-14
    )

    # 3. Simultaneous SU(2) spinor x O(3) orbital rotation + spatial inversion equivariance!
    rot = Rotation.from_euler("zyx", [0.55, -0.78, 1.19]).as_matrix()
    for sign in (1.0, -1.0):
        o3_mat = sign * rot
        u_spin = SpinorSOCConverter.su2_from_so3(o3_mat)
        d_orb = np.asarray(physical_wigner_d("0e + 1o", jnp.asarray(o3_mat)))
        u_tot = np.kron(u_spin, d_orb)

        rot_struct = CrystalStructure(
            lattice=struct.lattice @ o3_mat.T,
            atomic_numbers=struct.atomic_numbers,
            cart_coords=struct.cart_coords @ o3_mat.T,
        )
        g_rot = build_periodic_graph(rot_struct, cutoff=cfg.cutoff)
        h_on_r, _ = model(g_rot)

        h_on_exp = np.einsum("ab,nbc,dc->nad", u_tot, np.asarray(h_on), np.conj(u_tot))
        np.testing.assert_allclose(np.asarray(h_on_r), h_on_exp, atol=1e-12)


def test_generative_h_channel_flexible_o3_equivariance_and_grad() -> None:
    """Verify channel-flexible eSCN (`channels_by_l`) reduces params, keeps O(3) equivariance, and trains."""
    cfg_uni = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(6,),
        lmax=2,
        c_model=16,
        num_layers=2,
        num_heads=4,
        ffn_hidden=24,
        cutoff=3.5,
        activation_mode="strict",
    )
    cfg_flex = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(6,),
        lmax=2,
        c_model=16,
        channels_by_l=(16, 8, 4),
        num_layers=2,
        num_heads=4,
        ffn_hidden=24,
        cutoff=3.5,
        activation_mode="strict",
    )
    m_uni = GenerativeHModel(cfg_uni, key=jax.random.PRNGKey(606))
    m_flex = GenerativeHModel(cfg_flex, key=jax.random.PRNGKey(606))
    p_uni = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(m_uni, eqx.is_inexact_array)))
    p_flex = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(m_flex, eqx.is_inexact_array))
    )
    assert p_flex < 0.65 * p_uni

    struct = _sample_distorted_graphene()
    graph = build_periodic_graph(struct, cutoff=cfg_flex.cutoff)
    h_on, h_off = m_flex(graph)

    rot = Rotation.from_euler("zyx", [0.42, -0.91, 0.77]).as_matrix()
    for sign in (1.0, -1.0):
        o3_mat = sign * rot
        d_site = np.asarray(physical_wigner_d("0e + 1o", jnp.asarray(o3_mat)))
        rot_struct = CrystalStructure(
            lattice=struct.lattice @ o3_mat.T,
            atomic_numbers=struct.atomic_numbers,
            cart_coords=struct.cart_coords @ o3_mat.T,
        )
        g_rot = build_periodic_graph(rot_struct, cutoff=cfg_flex.cutoff)
        h_on_r, h_off_r = m_flex(g_rot)

        h_on_exp = np.einsum("ab,nbc,dc->nad", d_site, np.asarray(h_on), d_site)
        np.testing.assert_allclose(np.asarray(h_on_r), h_on_exp, atol=1e-12)

        map_orig = _edge_lookup(graph)
        map_rot = _edge_lookup(g_rot)
        for key_tuple, idx_orig in map_orig.items():
            idx_rot = map_rot[key_tuple]
            blk_exp = d_site @ np.asarray(h_off[idx_orig]) @ d_site.T
            np.testing.assert_allclose(np.asarray(h_off_r[idx_rot]), blk_exp, atol=1e-12)

    target_on = jnp.zeros_like(h_on)
    target_off = jnp.zeros_like(h_off)
    (loss_val, _), grads = eqx.filter_value_and_grad(hamiltonian_loss, has_aux=True)(
        m_flex, graph, target_on, target_off
    )
    assert jnp.isfinite(loss_val)
    grad_leaves = [g for g in jax.tree_util.tree_leaves(grads) if eqx.is_array(g)]
    assert any(float(jnp.linalg.norm(g)) > 1e-8 for g in grad_leaves)
