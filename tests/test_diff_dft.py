"""Unit tests for the pure-JAX Periodic NAO Differentiable Kohn-Sham DFT & Unsupervised
Training subpackage (`generative_h.dft`).
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from generative_h.dft import (
    UnsupervisedDFTConfig,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    build_periodic_ks_contexts,
    compute_ewald_ion_energy_ev,
    compute_one_electron_matrices,
    compute_unsupervised_dft_loss,
    make_monkhorst_pack_kmesh,
    parse_abacus_orb,
    parse_upf_v2,
    pbe_exc_density,
    run_nao_scf,
    solve_bloch_density_matrix_jax,
    train_unsupervised_dft,
)
from generative_h.io.abacus import load_deeph_hdf5
from generative_h.model import GenerativeHConfig, GenerativeHModel

REPO_ROOT = Path(__file__).resolve().parents[1]
ORB_PATH = REPO_ROOT / "data/pp_orb/C_gga_8au_100Ry_2s2p1d.orb"
UPF_PATH = REPO_ROOT / "data/pp_orb/C_ONCV_PBE-1.0.upf"
EQ_SAMPLE_DIR = REPO_ROOT / "data/graphene_abacus_16/test_00_equilibrium"


def test_orb_and_upf_parsers_and_abacus_overlap_agreement() -> None:
    """Verify `.orb`/`.upf` parsing and `< 1e-4` two-center overlap match against ABACUS v3.10.1."""
    orb = parse_abacus_orb(ORB_PATH)
    upf = parse_upf_v2(UPF_PATH)
    assert orb.atomic_number == 6
    assert orb.shell_ls == (0, 0, 1, 1, 2)
    assert orb.num_orbitals == 13
    for sh in orb.shells:
        norm = np.trapezoid((sh.values**2) * (orb.r_grid_bohr**2), orb.r_grid_bohr)
        assert abs(norm - 1.0) < 1e-6

    assert upf.atomic_number == 6
    assert upf.z_valence == 4.0
    assert len(upf.projectors) == 4

    sample = load_deeph_hdf5(EQ_SAMPLE_DIR, cutoff=8.7)
    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices(
        sample.structure, sample.graph, {6: orb}, {6: upf}
    )
    assert np.max(np.abs(s_on - sample.s_onsite)) < 1e-4
    assert np.max(np.abs(s_off - sample.s_offsite)) < 1e-4
    assert np.all(np.isfinite(h1_on)) and np.all(np.isfinite(h1_off))


def test_ewald_eta_invariance_and_pbe_vacuum_safety() -> None:
    """Ewald ion-ion energy must be invariant to splitting `eta` and PBE AD NaN-free in vacuum."""
    upf = parse_upf_v2(UPF_PATH)
    sample = load_deeph_hdf5(EQ_SAMPLE_DIR, cutoff=8.7)
    e_low = compute_ewald_ion_energy_ev(sample.structure, {6: upf}, eta_bohr_inv=0.35)
    e_high = compute_ewald_ion_energy_ev(sample.structure, {6: upf}, eta_bohr_inv=0.75)
    assert abs(e_low - e_high) < 1e-9

    n_test = jnp.array([0.0, 1e-24, 1e-6, 0.25], dtype=jnp.float64)
    sig_test = jnp.array([0.0, 1e-45, 1e-10, 0.08], dtype=jnp.float64)
    grad_n, grad_sig = jax.grad(lambda n, s: jnp.sum(pbe_exc_density(n, s)), argnums=(0, 1))(
        n_test, sig_test
    )
    assert bool(jnp.all(jnp.isfinite(grad_n))) and bool(jnp.all(jnp.isfinite(grad_sig)))


def test_daleckii_krein_dirac_degeneracy_custom_vjp_and_mermin_stationarity() -> None:
    """Verify exact finite-difference AD across Graphene's `K`-point Dirac cone degeneracy."""
    orb = parse_abacus_orb(ORB_PATH)
    upf = parse_upf_v2(UPF_PATH)
    sample = load_deeph_hdf5(EQ_SAMPLE_DIR, cutoff=8.7)
    p_graph, h_on_ref, h_off_ref = sample.padded_for_training(3, 184, cutoff=8.7, dtype=jnp.float64)
    s_on, s_off, _, _ = compute_one_electron_matrices(
        sample.structure, p_graph, {6: orb}, {6: upf}
    )

    # 6x6x1 Gamma-centered mesh explicitly includes Dirac point K = (1/3, 1/3, 0)
    k_frac, wk = make_monkhorst_pack_kmesh(6, 6, 1, time_reversal_reduce=True)
    wk_j = jnp.asarray(wk)
    phases = jnp.exp(2.0j * jnp.pi * (jnp.asarray(k_frac) @ p_graph.cell_shifts.T))
    sk = assemble_bloch_jax(
        jnp.asarray(s_on),
        jnp.asarray(s_off),
        phases,
        p_graph.edge_src,
        p_graph.edge_dst,
        2,
        edge_mask=p_graph.edge_mask,
    )
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=jnp.complex128), sk.shape)
    chol_inv = jax.vmap(lambda l_m, e_m: jax.scipy.linalg.solve_triangular(l_m, e_m, lower=True))(
        chol_l, eye_m
    )

    rng = np.random.default_rng(7)
    w_on = jnp.asarray(rng.standard_normal(h_on_ref.shape))
    w_off = jnp.asarray(rng.standard_normal(h_off_ref.shape))

    def obj_fn(h_on: jax.Array, h_off: jax.Array) -> jax.Array:
        hk = assemble_bloch_jax(
            h_on, h_off, phases, p_graph.edge_src, p_graph.edge_dst, 2, edge_mask=p_graph.edge_mask
        )
        rk, minus_ts, mu = solve_bloch_density_matrix_jax(
            hk, chol_inv, wk_j, n_electrons=8.0, smearing_ev=0.05
        )
        r_on, r_off = bloch_to_real_space_density_jax(
            rk, wk_j, phases, p_graph.edge_src, p_graph.edge_dst, 2, 3, edge_mask=p_graph.edge_mask
        )
        return jnp.sum(r_on * w_on) + jnp.sum(r_off * w_off) + 1.3 * minus_ts - 0.4 * mu

    g_on, g_off = jax.grad(obj_fn, argnums=(0, 1))(h_on_ref, h_off_ref)
    assert bool(jnp.all(jnp.isfinite(g_on))) and bool(jnp.all(jnp.isfinite(g_off)))

    d_on_raw = rng.standard_normal(h_on_ref.shape)
    d_on = jnp.asarray(0.5 * (d_on_raw + np.swapaxes(d_on_raw, -1, -2)))
    conj_idx = np.asarray(p_graph.conj_edge_index)
    d_off_raw = rng.standard_normal(h_off_ref.shape)
    d_off = jnp.asarray(0.5 * (d_off_raw + np.swapaxes(d_off_raw[conj_idx], -1, -2)))

    eps = 1e-6
    fd = float(
        obj_fn(h_on_ref + eps * d_on, h_off_ref + eps * d_off)
        - obj_fn(h_on_ref - eps * d_on, h_off_ref - eps * d_off)
    ) / (2.0 * eps)
    ad = float(jnp.sum(g_on * d_on) + jnp.sum(g_off * d_off))
    assert abs(ad - fd) < 1e-5

    # Mermin free-energy stationarity at H = H_ref
    def mermin_fn(h_on: jax.Array, h_off: jax.Array) -> jax.Array:
        hk = assemble_bloch_jax(
            h_on, h_off, phases, p_graph.edge_src, p_graph.edge_dst, 2, edge_mask=p_graph.edge_mask
        )
        rk, minus_ts, _ = solve_bloch_density_matrix_jax(
            hk, chol_inv, wk_j, n_electrons=8.0, smearing_ev=0.05
        )
        r_on, r_off = bloch_to_real_space_density_jax(
            rk, wk_j, phases, p_graph.edge_src, p_graph.edge_dst, 2, 3, edge_mask=p_graph.edge_mask
        )
        return (
            jnp.sum(r_on * jax.lax.stop_gradient(h_on_ref))
            + jnp.sum(r_off * jax.lax.stop_gradient(h_off_ref))
            + minus_ts
        )

    sg_on, sg_off = jax.grad(mermin_fn, argnums=(0, 1))(h_on_ref, h_off_ref)
    assert float(jnp.max(jnp.abs(sg_on))) < 1e-11
    assert float(jnp.max(jnp.abs(sg_off))) < 1e-11


def test_standalone_scf_and_both_unsupervised_training_modes() -> None:
    """Verify standalone JAX-NAO SCF accuracy vs ABACUS and both switchable unsupervised losses."""
    orb = parse_abacus_orb(ORB_PATH)
    upf = parse_upf_v2(UPF_PATH)
    sample = load_deeph_hdf5(EQ_SAMPLE_DIR, cutoff=8.7)

    ctxs = build_periodic_ks_contexts(
        [(sample.name, sample.structure, sample.graph)],
        {6: orb},
        {6: upf},
        ecut_rho_ry=110.0,
        base_kmesh=(6, 6, 1),
    )
    ctx = ctxs[0]

    scf = run_nao_scf(ctx, {6: orb}, {6: upf}, smearing_ev=0.02, tol_fock_ev=5e-4, max_iter=20)
    assert scf.converged
    on_mae_mev = float(np.mean(np.abs(scf.h_onsite_ev[:2] - sample.h_onsite)) * 1e3)
    off_mae_mev = float(np.mean(np.abs(scf.h_offsite_ev[:180] - sample.h_offsite)) * 1e3)
    assert on_mae_mev < 15.0
    assert off_mae_mev < 2.0

    m_cfg = GenerativeHConfig(
        shell_ls=orb.shell_ls,
        species_table=(6,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    for mode in ("generalized_variational", "full_scf_residual"):
        model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(3))
        u_cfg = UnsupervisedDFTConfig(
            loss_mode=mode,  # type: ignore[arg-type]
            variational_weight=0.03,
            ortho_kspace_weight=0.25,
            lowdin_reg_eps=0.25,
            inner_steps=2,
            target_mix_beta=0.6,
            epochs=3,
            learning_rate=3.0e-3,
            warmup_epochs=1,
            init_from_atomic_fock=True,
        )
        trained_m, hist = train_unsupervised_dft(
            model, [ctx], {6: orb}, {6: upf}, u_cfg, verbose=False
        )
        assert hist[-1].scf_overall_mae_mev < hist[0].scf_overall_mae_mev
        # Verify PeriodicKSContext & UnsupervisedDFTConfig work directly under eqx.filter_jit
        loss_val, (e_atom, mae_on, mae_off, mae_all) = eqx.filter_jit(
            compute_unsupervised_dft_loss
        )(trained_m, ctx, u_cfg)
        assert bool(jnp.isfinite(loss_val)) and bool(jnp.isfinite(e_atom))
        assert bool(jnp.isfinite(mae_on)) and bool(jnp.isfinite(mae_off)) and bool(jnp.isfinite(mae_all))
