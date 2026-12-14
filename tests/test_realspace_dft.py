"""Unit tests for the basis-free pure-JAX Real-Space Finite-Difference Kohn-Sham DFT engine
and Unsupervised Real-Space Equivariant Density Trainer (`generative_h.dft.realspace_*`).
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from generative_h.dft import (
    BasisFreeRealSpaceDensityModel,
    RealSpaceUnsupervisedConfig,
    apply_realspace_ks_hamiltonian,
    build_realspace_ks_contexts,
    evaluate_realspace_hartree_xc_jit,
    load_geometry_info_json,
    parse_upf_v2,
    realspace_hk_inner_loss_tensors,
    run_realspace_scf,
    selling_superbase_directions,
    train_unsupervised_realspace_dft,
)
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.io.abacus import BOHR_TO_ANGSTROM
from generative_h.model import GenerativeHConfig

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
UPF_PATH = REPO_ROOT / "data/pp_orb/C_ONCV_PBE-1.0.upf"
EQ_INFO = REPO_ROOT / "data/graphene_abacus_16/test_00_equilibrium/info.json"
ROT_INFO = REPO_ROOT / "data/graphene_abacus_16/test_01_strained_rotated3d/info.json"
DEF_INFO = REPO_ROOT / "data/graphene_abacus_16/train_00_deformed/info.json"


def _random_o3_matrix(seed: int, improper: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    if improper:
        q[:, 2] = -q[:, 2]
    return q


def test_selling_superbase_metric_exactness_and_o3_invariance() -> None:
    """Selling superbase directions must reconstruct `G = A_vox^{-1} A_vox^{-T}` with `w_d >= 0`."""
    q_rot = _random_o3_matrix(19, improper=True)
    for info_path in (EQ_INFO, ROT_INFO, DEF_INFO):
        st = load_geometry_info_json(info_path).structure
        vox = (st.lattice / BOHR_TO_ANGSTROM) / np.array([[18.0], [18.0], [90.0]])
        dirs, weights = selling_superbase_directions(vox)
        assert np.all(weights >= 0.0)

        g_exact = np.linalg.inv(vox).T @ np.linalg.inv(vox)
        g_recon = sum(w * np.outer(d, d) for d, w in zip(dirs, weights, strict=True))
        assert np.max(np.abs(g_recon - g_exact)) < 1e-12

        dirs_q, weights_q = selling_superbase_directions(vox @ q_rot.T)
        assert np.array_equal(dirs, dirs_q)
        assert np.max(np.abs(weights - weights_q)) < 1e-12


def test_matrix_free_hamiltonian_hermiticity_and_time_reversal() -> None:
    """`apply_realspace_ks_hamiltonian` must be strictly Hermitian and satisfy `H(-k) = H(k)^*`."""
    upf = parse_upf_v2(UPF_PATH)
    st = load_geometry_info_json(EQ_INFO).structure
    graph = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    ctx = build_realspace_ks_contexts(
        [("eq", st, graph)],
        {6: upf},
        ecut_grid_ry=55.0,
        slab_vacuum_cut_bohr=4.5,
        base_kmesh=(3, 3, 1),
    )[0]

    _, veff_ha = evaluate_realspace_hartree_xc_jit(
        ctx.n_atomic_init,
        ctx.vloc_active_ha,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.g_cart_masked,
        ctx.coulomb_kernel,
        ctx.omega_bohr3,
        ctx.dv_bohr3,
        ctx.grid_shape,
        "PBE",
        ctx.rho_core_full_bohr3,
    )

    rng = np.random.default_rng(11)
    n_act_pad = int(ctx.active_point_mask.shape[0])
    phi = (
        jnp.asarray(rng.standard_normal((n_act_pad, 3)) + 1.0j * rng.standard_normal((n_act_pad, 3)))
        * ctx.active_point_mask[:, None]
    )
    phi = phi / jnp.linalg.norm(phi, axis=0, keepdims=True)
    psi = (
        jnp.asarray(rng.standard_normal((n_act_pad, 3)) + 1.0j * rng.standard_normal((n_act_pad, 3)))
        * ctx.active_point_mask[:, None]
    )
    psi = psi / jnp.linalg.norm(psi, axis=0, keepdims=True)

    ik = 1
    h_psi = apply_realspace_ks_hamiltonian(
        psi,
        veff_ha,
        ctx.active_point_mask,
        ctx.k_frac[ik],
        ctx.weights_fd,
        ctx.nb_plus,
        ctx.nb_minus,
        ctx.dir_frac_step,
        ctx.p_kb_act[ik],
        ctx.d_kb_ha,
        ctx.dv_bohr3,
    )
    h_phi = apply_realspace_ks_hamiltonian(
        phi,
        veff_ha,
        ctx.active_point_mask,
        ctx.k_frac[ik],
        ctx.weights_fd,
        ctx.nb_plus,
        ctx.nb_minus,
        ctx.dir_frac_step,
        ctx.p_kb_act[ik],
        ctx.d_kb_ha,
        ctx.dv_bohr3,
    )
    lhs = phi.conj().T @ h_psi
    rhs = h_phi.conj().T @ psi
    assert float(jnp.max(jnp.abs(lhs - rhs))) < 1e-13

    h_minus_k_conj = apply_realspace_ks_hamiltonian(
        jnp.conj(psi),
        veff_ha,
        ctx.active_point_mask,
        -ctx.k_frac[ik],
        ctx.weights_fd,
        ctx.nb_plus,
        ctx.nb_minus,
        ctx.dir_frac_step,
        jnp.conj(ctx.p_kb_act[ik]),
        ctx.d_kb_ha,
        ctx.dv_bohr3,
    )
    assert float(jnp.max(jnp.abs(h_minus_k_conj - jnp.conj(h_psi)))) < 1e-13


def test_realspace_scf_dirac_degeneracy_and_3d_rotation_invariance() -> None:
    """`.orb`-free `run_realspace_scf` must preserve Graphene's Dirac degeneracy and `O(3)` invariance."""
    upf = parse_upf_v2(UPF_PATH)
    st = load_geometry_info_json(EQ_INFO).structure
    graph = build_periodic_graph(st, cutoff=8.7, species_table=(6,))

    q_o3 = _random_o3_matrix(73, improper=True)
    st_rot = CrystalStructure(
        lattice=st.lattice @ q_o3.T,
        atomic_numbers=st.atomic_numbers.copy(),
        cart_coords=st.cart_coords @ q_o3.T,
    )
    graph_rot = build_periodic_graph(st_rot, cutoff=8.7, species_table=(6,))

    ctxs = build_realspace_ks_contexts(
        [("eq", st, graph), ("eq_o3_rot", st_rot, graph_rot)],
        {6: upf},
        ecut_grid_ry=58.0,
        slab_vacuum_cut_bohr=4.6,
        base_kmesh=(3, 3, 1),
    )
    scf_eq = run_realspace_scf(
        ctxs[0],
        max_iter=15,
        cold_lobpcg_iters=20,
        warm_lobpcg_iters=6,
        tol_pot_ev=1e-2,
        seed=5,
    )
    scf_rot = run_realspace_scf(
        ctxs[1],
        max_iter=15,
        cold_lobpcg_iters=20,
        warm_lobpcg_iters=6,
        tol_pot_ev=1e-2,
        seed=5,
    )

    assert scf_eq.converged and scf_rot.converged
    assert abs(scf_eq.total_energy_ev - scf_rot.total_energy_ev) < 1e-5
    assert np.max(np.abs(scf_eq.eigenvalues_ev[:, :6] - scf_rot.eigenvalues_ev[:, :6])) < 1e-3

    gaps_ev = scf_eq.eigenvalues_ev[:, 4] - scf_eq.eigenvalues_ev[:, 3]
    min_dirac_gap_mev = float(np.min(gaps_ev) * 1e3)
    assert min_dirac_gap_mev < 1.5


def test_universal_118_equivariant_density_o3_invariance_and_unsupervised_descent() -> None:
    """Verify universal 118-element `BasisFreeRealSpaceDensityModel` `O(3)` invariance and training."""
    upf = parse_upf_v2(UPF_PATH)
    st = load_geometry_info_json(EQ_INFO).structure
    all_species = tuple(range(1, 119))
    graph_eq = build_periodic_graph(st, cutoff=8.7, species_table=all_species)

    q_o3 = _random_o3_matrix(101, improper=True)
    st_rot = CrystalStructure(
        lattice=st.lattice @ q_o3.T,
        atomic_numbers=st.atomic_numbers.copy(),
        cart_coords=st.cart_coords @ q_o3.T,
    )
    graph_rot = build_periodic_graph(st_rot, cutoff=8.7, species_table=all_species)

    ctxs = build_realspace_ks_contexts(
        [("eq", st, graph_eq), ("rot", st_rot, graph_rot)],
        {6: upf},
        ecut_grid_ry=52.0,
        slab_vacuum_cut_bohr=4.4,
        base_kmesh=(3, 3, 1),
        lmax_den=2,
        n_rad_den=3,
    )
    ctx_eq, ctx_rot = ctxs[0], ctxs[1]

    b_cfg = GenerativeHConfig(
        shell_ls=(0,),
        species_table=all_species,
        universal_basis=True,
        lmax=2,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = BasisFreeRealSpaceDensityModel(
        b_cfg,
        lmax_den=2,
        n_rad_den=3,
        k_channels=3,
        species_valence_charges={6: 4.0},
        dtype=jnp.float64,
        key=jax.random.PRNGKey(9),
    )

    n_eq = model(ctx_eq)
    n_rot = model(ctx_rot)
    assert bool(jnp.all(n_eq >= 0.0))
    assert abs(float(ctx_eq.dv_bohr3 * jnp.sum(n_eq)) - 8.0) < 1e-12
    assert float(jnp.max(jnp.abs(n_eq - n_rot))) < 1e-12

    _, veff_eq = evaluate_realspace_hartree_xc_jit(
        n_eq,
        ctx_eq.vloc_active_ha,
        ctx_eq.active_grid_idx,
        ctx_eq.active_point_mask,
        ctx_eq.g_cart_masked,
        ctx_eq.coulomb_kernel,
        ctx_eq.omega_bohr3,
        ctx_eq.dv_bohr3,
        ctx_eq.grid_shape,
        "PBE",
        ctx_eq.rho_core_full_bohr3,
    )
    grad_at_fixed_point = eqx.filter_grad(
        lambda m: realspace_hk_inner_loss_tensors(
            m,
            ctx_eq.graph,
            ctx_eq.chi_den_grid,
            ctx_eq.img_den_atom_idx,
            ctx_eq.img_den_mask,
            jax.lax.stop_gradient(n_eq),
            jax.lax.stop_gradient(veff_eq),
            ctx_eq.vloc_active_ha,
            ctx_eq.active_grid_idx,
            ctx_eq.active_point_mask,
            ctx_eq.g_cart_masked,
            ctx_eq.coulomb_kernel,
            ctx_eq.omega_bohr3,
            ctx_eq.dv_bohr3,
            ctx_eq.rho_core_full_bohr3,
            n_real_atoms=ctx_eq.n_real_atoms,
            n_electrons=ctx_eq.n_electrons,
            grid_shape=ctx_eq.grid_shape,
        )[0]
    )(model)
    max_g = max(
        float(jnp.max(jnp.abs(leaf)))
        for leaf in jax.tree_util.tree_leaves(grad_at_fixed_point)
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact)
    )
    assert max_g < 1e-11

    u_cfg = RealSpaceUnsupervisedConfig(
        inner_steps=4,
        target_mix_beta=0.6,
        cold_lobpcg_iters=22,
        warm_lobpcg_iters=6,
        epochs=3,
        learning_rate=4.0e-3,
        warmup_epochs=1,
        log_every=1,
    )
    _, hist = train_unsupervised_realspace_dft(model, [ctx_eq], u_cfg, verbose=False)
    assert hist[-1].scf_coulomb_residual_mev_per_atom < hist[0].scf_coulomb_residual_mev_per_atom
    assert hist[-1].scf_density_l1_per_electron < hist[0].scf_density_l1_per_electron
