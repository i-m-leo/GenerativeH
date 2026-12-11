"""Switchable Physics-Informed Unsupervised Kohn-Sham DFT Training Engine for `GenerativeHModel`.

Supports two switchable unsupervised loss modes via `UnsupervisedDFTConfig.loss_mode`:
  1. `"generalized_variational"` (AI2DFT generalized Mermin variational functional):
       `L(theta) = w_var * (Tr(sg(H_tilde) * rho(H_theta)) - T*S_ent(H_theta)) / N_atom`
                   `+ w_fock * R_Huber_MAE(H_theta, sg(H_tilde))`
     Combines the exact Mermin variational free-energy gradient `dF_Mermin / d(theta)` (which
     filters high-energy occupied-manifold errors) with detached Fock reconstruction to uniquely
     pin down the unoccupied conduction bands, without backpropagating second-order VJPs through
     the 3D FFT Hartree-XC grid integrals.
  2. `"full_scf_residual"` (End-to-end differentiable SCF fixed-point residual):
       `L(theta) = R_Huber_MAE(H_theta, H_tilde[rho(H_theta)])`
     Differentiates end-to-end *through* `H_tilde[rho(H_theta)]` (`d H_tilde / d rho`), capturing
     the dielectric screening / Hartree-XC response Jacobian against long-wavelength charge sloshing.

Supports both **from-scratch 100% label-free training** (initializing on-site scalar trace biases
from atomic initial densities `rho^(0)` with zero DFT `H` labels) and **unsupervised fine-tuning**
from a pretrained `GenerativeHModel`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from generative_h.dft.density_matrix import (
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.ks_engine import (
    PeriodicKSContext,
    build_label_free_atomic_density,
    evaluate_ks_energy_and_fock_jit,
    evaluate_ks_energy_and_fock_tensors,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import PeriodicCrystalGraph
from generative_h.model import GenerativeHModel

UnsupervisedLossMode = Literal["generalized_variational", "full_scf_residual"]


@dataclass(frozen=True)
class UnsupervisedDFTConfig:
    """Configuration for unsupervised differentiable Kohn-Sham DFT training of `GenerativeHModel`."""

    loss_mode: UnsupervisedLossMode = "generalized_variational"
    xc_functional: XCFunctionalName = "PBE"
    smearing_ev: float = 0.05
    variational_weight: float = 0.25
    fock_weight: float = 1.0
    huber_delta: float = 0.05
    mae_loss_weight: float = 0.35
    onsite_loss_weight: float = 0.25
    epochs: int = 80
    learning_rate: float = 1.5e-3
    min_learning_rate: float = 2.0e-5
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 4
    init_from_atomic_fock: bool = True
    checkpoint_path: str | Path | None = None
    log_every: int = 10
    seed: int = 42


@dataclass
class UnsupervisedEpochMetrics:
    """Per-epoch physics & self-consistency diagnostics during unsupervised DFT training."""

    epoch: int
    loss: float
    mean_total_energy_ev_per_atom: float
    scf_onsite_mae_mev: float
    scf_offsite_mae_mev: float
    scf_overall_mae_mev: float
    oracle_val_mae_mev: float | None = None


def compute_label_free_species_onsite_init(
    contexts: Sequence[PeriodicKSContext],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    species_table: Sequence[int] = (6,),
    *,
    xc_functional: XCFunctionalName = "PBE",
) -> np.ndarray:
    """Compute label-free initial species on-site blocks from atomic superposition `H_tilde[rho^(0)]`."""
    z_to_idx = {int(z): i for i, z in enumerate(species_table)}
    d_max = max(basis_map[int(z)].num_orbitals for z in species_table)
    sums = np.zeros((len(species_table), d_max, d_max), dtype=np.float64)
    counts = np.zeros((len(species_table),), dtype=np.int64)

    for ctx in contexts:
        r0_on, r0_off = build_label_free_atomic_density(ctx, basis_map, upf_map)
        _, h0_on, _ = evaluate_ks_energy_and_fock_jit(
            ctx, r0_on, r0_off, xc_functional=xc_functional
        )
        h0_np = np.asarray(h0_on)
        for ia in range(ctx.n_real_atoms):
            z = int(ctx.structure.atomic_numbers[ia])
            sp = z_to_idx[z]
            di = basis_map[z].num_orbitals
            sums[sp, :di, :di] += h0_np[ia, :di, :di]
            counts[sp] += 1

    for sp in range(len(species_table)):
        if counts[sp] > 0:
            sums[sp] /= float(counts[sp])
    return sums


def _masked_huber_mae_residual(
    pred_on: Array,
    pred_off: Array,
    target_on: Array,
    target_off: Array,
    graph: PeriodicCrystalGraph,
    model: GenerativeHModel,
    huber_delta: float,
    mae_weight: float,
    onsite_loss_weight: float,
) -> tuple[Array, Array, Array, Array]:
    """Compute masked Huber+MAE Fock discrepancy `(res_loss, mae_on, mae_off, mae_all)` in eV."""
    r_dt = jnp.real(pred_on).dtype
    n_mask = graph.node_mask[:, None, None].astype(r_dt)
    e_mask = graph.edge_mask[:, None, None].astype(r_dt)

    if model.config.is_heterogeneous_basis:
        d_max = model.config.max_orbital_dim
        sp_dims = jnp.asarray(model.config.species_orbital_dims, dtype=jnp.int32)
        node_d = sp_dims[graph.species_idx]
        idx_orb = jnp.arange(d_max, dtype=jnp.int32)
        on_orb = (idx_orb[None, :, None] < node_d[:, None, None]) & (
            idx_orb[None, None, :] < node_d[:, None, None]
        )
        src_d = node_d[graph.edge_src]
        dst_d = node_d[graph.edge_dst]
        off_orb = (idx_orb[None, :, None] < src_d[:, None, None]) & (
            idx_orb[None, None, :] < dst_d[:, None, None]
        )
        n_mask_full = n_mask * on_orb.astype(r_dt)
        e_mask_full = e_mask * off_orb.astype(r_dt)
    else:
        n_mask_full = jnp.broadcast_to(n_mask, pred_on.shape)
        e_mask_full = jnp.broadcast_to(e_mask, pred_off.shape)

    diff_on = jnp.abs(pred_on - target_on) * n_mask_full
    diff_off = jnp.abs(pred_off - target_off) * e_mask_full

    n_valid = jnp.maximum(jnp.sum(n_mask_full), jnp.ones((), dtype=r_dt))
    e_valid = jnp.maximum(jnp.sum(e_mask_full), jnp.ones((), dtype=r_dt))
    tot_valid = n_valid + e_valid

    huber_on = optax.huber_loss(diff_on, delta=huber_delta) * n_mask_full
    huber_off = optax.huber_loss(diff_off, delta=huber_delta) * e_mask_full

    delta_arr = jnp.asarray(huber_delta, dtype=r_dt)
    w_mae = jnp.asarray(mae_weight, dtype=r_dt)
    one = jnp.ones((), dtype=r_dt)

    mae_on = jnp.sum(diff_on) / n_valid
    mae_off = jnp.sum(diff_off) / e_valid
    mae_all = (jnp.sum(diff_on) + jnp.sum(diff_off)) / tot_valid

    if onsite_loss_weight > 0.0:
        lh_on = jnp.sum(huber_on) / (n_valid * delta_arr)
        lh_off = jnp.sum(huber_off) / (e_valid * delta_arr)
        l_on = (one - w_mae) * lh_on + w_mae * mae_on
        l_off = (one - w_mae) * lh_off + w_mae * mae_off
        w_on = jnp.asarray(onsite_loss_weight, dtype=r_dt)
        res_loss = (w_on * l_on + l_off) / (w_on + one)
    else:
        lh_all = (jnp.sum(huber_on) + jnp.sum(huber_off)) / (tot_valid * delta_arr)
        res_loss = (one - w_mae) * lh_all + w_mae * mae_all

    return res_loss, mae_on, mae_off, mae_all


def unsupervised_dft_loss_tensors(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    phases_fwd: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    psi_grid: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    on_pair_img: Array,
    on_pair_atom: Array,
    off_pair_img1: Array,
    off_pair_img2: Array,
    off_pair_edge: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    e_ewald_ev: Array,
    *,
    n_real_atoms: int,
    n_nodes_pad: int,
    n_electrons: float,
    n_img_pad: int,
    d_orb: int,
    grid_shape: tuple[int, int, int],
    loss_mode: UnsupervisedLossMode = "generalized_variational",
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    variational_weight: float = 0.25,
    fock_weight: float = 1.0,
    huber_delta: float = 0.05,
    mae_loss_weight: float = 0.35,
    onsite_loss_weight: float = 0.25,
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Compute switchable unsupervised Kohn-Sham DFT loss & physical diagnostics."""
    pred_on, pred_off = model(graph)

    hk = assemble_bloch_jax(
        pred_on,
        pred_off,
        phases_fwd,
        graph.edge_src,
        graph.edge_dst,
        n_real_atoms,
        edge_mask=graph.edge_mask,
    )
    rho_k, minus_ts_ev, _ = solve_bloch_density_matrix_jax(
        hk,
        chol_inv_sk,
        k_weights,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
    )
    rho_on, rho_off = bloch_to_real_space_density_jax(
        rho_k,
        k_weights,
        phases_fwd,
        graph.edge_src,
        graph.edge_dst,
        n_real_atoms,
        n_nodes_pad,
        edge_mask=graph.edge_mask,
    )

    if loss_mode == "generalized_variational":
        # Detach rho entering 3D FFT Hartree-XC rebuild: zero 2nd-order grid VJP overhead!
        rho_on_ks = jax.lax.stop_gradient(rho_on)
        rho_off_ks = jax.lax.stop_gradient(rho_off)
        e_tot_ev, h_tilde_on, h_tilde_off = evaluate_ks_energy_and_fock_tensors(
            rho_on_ks,
            rho_off_ks,
            psi_grid,
            h1e_onsite_ev,
            h1e_offsite_ev,
            vloc_active_ha,
            active_grid_idx,
            active_point_mask,
            g_cart_masked,
            coulomb_kernel,
            on_pair_img,
            on_pair_atom,
            off_pair_img1,
            off_pair_img2,
            off_pair_edge,
            graph.node_mask,
            graph.edge_mask,
            graph.conj_edge_index,
            omega_bohr3,
            dv_bohr3,
            e_ewald_ev,
            n_img_pad,
            d_orb,
            grid_shape,
            xc_functional,
        )
        h_tilde_on_sg = jax.lax.stop_gradient(h_tilde_on)
        h_tilde_off_sg = jax.lax.stop_gradient(h_tilde_off)

        # Exact Mermin variational surrogate: d/d(theta) [Tr(sg(H_tilde) * rho) - T*S_ent] == dF_Mermin / d(theta)!
        mermin_surrogate_per_atom = (
            jnp.sum(h_tilde_on_sg * rho_on) + jnp.sum(h_tilde_off_sg * rho_off) + minus_ts_ev
        ) / float(n_real_atoms)

        res_loss, mae_on, mae_off, mae_all = _masked_huber_mae_residual(
            pred_on,
            pred_off,
            h_tilde_on_sg,
            h_tilde_off_sg,
            graph,
            model,
            huber_delta,
            mae_loss_weight,
            onsite_loss_weight,
        )
        total_loss = variational_weight * mermin_surrogate_per_atom + fock_weight * res_loss
    elif loss_mode == "full_scf_residual":
        # End-to-end differentiable Fock reconstruction: gradients penetrate through H_tilde[rho(H_theta)]!
        e_tot_ev, h_tilde_on, h_tilde_off = evaluate_ks_energy_and_fock_tensors(
            rho_on,
            rho_off,
            psi_grid,
            h1e_onsite_ev,
            h1e_offsite_ev,
            vloc_active_ha,
            active_grid_idx,
            active_point_mask,
            g_cart_masked,
            coulomb_kernel,
            on_pair_img,
            on_pair_atom,
            off_pair_img1,
            off_pair_img2,
            off_pair_edge,
            graph.node_mask,
            graph.edge_mask,
            graph.conj_edge_index,
            omega_bohr3,
            dv_bohr3,
            e_ewald_ev,
            n_img_pad,
            d_orb,
            grid_shape,
            xc_functional,
        )
        res_loss, mae_on, mae_off, mae_all = _masked_huber_mae_residual(
            pred_on,
            pred_off,
            h_tilde_on,
            h_tilde_off,
            graph,
            model,
            huber_delta,
            mae_loss_weight,
            onsite_loss_weight,
        )
        total_loss = res_loss
    else:
        raise ValueError(f"Unsupported unsupervised loss_mode: {loss_mode!r}")

    e_per_atom = jax.lax.stop_gradient(e_tot_ev + minus_ts_ev) / float(n_real_atoms)
    return total_loss, (e_per_atom, mae_on, mae_off, mae_all)


def compute_unsupervised_dft_loss(
    model: GenerativeHModel,
    ctx: PeriodicKSContext,
    config: UnsupervisedDFTConfig,
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Convenience wrapper evaluating `unsupervised_dft_loss_tensors` on a `PeriodicKSContext`."""
    return unsupervised_dft_loss_tensors(
        model,
        ctx.graph,
        ctx.phases_fwd,
        ctx.chol_inv_sk,
        ctx.k_weights,
        ctx.psi_grid,
        ctx.h1e_onsite_ev,
        ctx.h1e_offsite_ev,
        ctx.vloc_active_ha,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.g_cart_masked,
        ctx.coulomb_kernel,
        ctx.on_pair_img,
        ctx.on_pair_atom,
        ctx.off_pair_img1,
        ctx.off_pair_img2,
        ctx.off_pair_edge,
        jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
        n_real_atoms=ctx.n_real_atoms,
        n_nodes_pad=int(ctx.s_onsite.shape[0]),
        n_electrons=ctx.n_electrons,
        n_img_pad=ctx.n_img_pad,
        d_orb=ctx.d_orb,
        grid_shape=ctx.grid_shape,
        loss_mode=config.loss_mode,
        xc_functional=config.xc_functional,
        smearing_ev=config.smearing_ev,
        variational_weight=config.variational_weight,
        fock_weight=config.fock_weight,
        huber_delta=config.huber_delta,
        mae_loss_weight=config.mae_loss_weight,
        onsite_loss_weight=config.onsite_loss_weight,
    )


def evaluate_against_oracle_samples(
    model: GenerativeHModel,
    oracle_items: Sequence[tuple[PeriodicCrystalGraph, np.ndarray, np.ndarray]],
    *,
    align_constant_potential_shift: tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, float, float]:
    """Evaluate `(onsite_mae_mev, offsite_mae_mev, overall_mae_mev)` against untouched DFT oracle `H`."""
    on_errs: list[np.ndarray] = []
    off_errs: list[np.ndarray] = []

    for idx, (p_graph, ref_on, ref_off) in enumerate(oracle_items):
        pred_on, pred_off = model(p_graph)
        p_on = np.asarray(pred_on)[: len(ref_on)]
        p_off = np.asarray(pred_off)[np.asarray(p_graph.edge_mask, dtype=bool)]

        if isinstance(align_constant_potential_shift, list):
            s_on_i, s_off_i = align_constant_potential_shift[idx]
            c = float(np.sum((ref_on - p_on) * s_on_i) / np.sum(s_on_i * s_on_i))
            p_on = p_on + c * s_on_i
            p_off = p_off + c * s_off_i

        on_errs.append(np.abs(p_on - ref_on).ravel())
        off_errs.append(np.abs(p_off - ref_off).ravel())

    cat_on = np.concatenate(on_errs) * 1e3
    cat_off = np.concatenate(off_errs) * 1e3
    cat_all = np.concatenate([cat_on, cat_off])
    return float(cat_on.mean()), float(cat_off.mean()), float(cat_all.mean())


def train_unsupervised_dft(
    model: GenerativeHModel,
    train_contexts: Sequence[PeriodicKSContext],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    config: UnsupervisedDFTConfig | None = None,
    *,
    val_oracle: Sequence[tuple[PeriodicCrystalGraph, np.ndarray, np.ndarray]] | None = None,
    verbose: bool = True,
) -> tuple[GenerativeHModel, list[UnsupervisedEpochMetrics]]:
    """Train or fine-tune `GenerativeHModel` end-to-end via differentiable NAO Kohn-Sham DFT.

    Requires **zero DFT Hamiltonian labels**: uses only crystal coordinates, `.orb` numerical
    atomic orbitals, and `.upf` norm-conserving pseudopotentials.
    """
    cfg = UnsupervisedDFTConfig() if config is None else config
    if not train_contexts:
        raise ValueError("train_contexts must be non-empty.")

    if cfg.init_from_atomic_fock:
        init_blocks = compute_label_free_species_onsite_init(
            train_contexts,
            basis_map,
            upf_map,
            species_table=model.config.species_table,
            xc_functional=cfg.xc_functional,
        )
        model = model.with_onsite_trace_init(init_blocks)

    steps_per_epoch = len(train_contexts)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = min(cfg.warmup_epochs * steps_per_epoch, max(1, total_steps // 2))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=min(1e-4, cfg.learning_rate * 0.2),
        peak_value=cfg.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=cfg.min_learning_rate,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adamw(learning_rate=schedule, weight_decay=cfg.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def _train_step(
        m: GenerativeHModel,
        o_state: optax.OptState,
        graph: PeriodicCrystalGraph,
        phases_fwd: Array,
        chol_inv_sk: Array,
        k_weights: Array,
        psi_grid: Array,
        h1e_on: Array,
        h1e_off: Array,
        vloc_act: Array,
        act_idx: Array,
        act_mask: Array,
        g_cart_m: Array,
        coul_k: Array,
        on_m: Array,
        on_ia: Array,
        off_m1: Array,
        off_m2: Array,
        off_ee: Array,
        omega_b: Array,
        dv_b: Array,
        e_ewald: Array,
        n_real: int,
        n_pad: int,
        n_elec: float,
        n_img: int,
        d_orb: int,
        g_shape: tuple[int, int, int],
    ):
        (loss_val, aux), grads = eqx.filter_value_and_grad(
            unsupervised_dft_loss_tensors, has_aux=True
        )(
            m,
            graph,
            phases_fwd,
            chol_inv_sk,
            k_weights,
            psi_grid,
            h1e_on,
            h1e_off,
            vloc_act,
            act_idx,
            act_mask,
            g_cart_m,
            coul_k,
            on_m,
            on_ia,
            off_m1,
            off_m2,
            off_ee,
            omega_b,
            dv_b,
            e_ewald,
            n_real_atoms=n_real,
            n_nodes_pad=n_pad,
            n_electrons=n_elec,
            n_img_pad=n_img,
            d_orb=d_orb,
            grid_shape=g_shape,
            loss_mode=cfg.loss_mode,
            xc_functional=cfg.xc_functional,
            smearing_ev=cfg.smearing_ev,
            variational_weight=cfg.variational_weight,
            fock_weight=cfg.fock_weight,
            huber_delta=cfg.huber_delta,
            mae_loss_weight=cfg.mae_loss_weight,
            onsite_loss_weight=cfg.onsite_loss_weight,
        )
        updates, new_o_state = optimizer.update(
            grads, o_state, eqx.filter(m, eqx.is_inexact_array)
        )
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_o_state, loss_val, aux

    rng = np.random.default_rng(cfg.seed)
    history: list[UnsupervisedEpochMetrics] = []
    best_scf_mae = float("inf")
    best_model = model
    t_start = time.perf_counter()

    for ep in range(1, cfg.epochs + 1):
        perm = rng.permutation(len(train_contexts))
        ep_losses: list[float] = []
        ep_energies: list[float] = []
        ep_on_maes: list[float] = []
        ep_off_maes: list[float] = []
        ep_all_maes: list[float] = []

        for idx_c in perm:
            ctx = train_contexts[int(idx_c)]
            model, opt_state, l_val, (e_atom, m_on, m_off, m_all) = _train_step(
                model,
                opt_state,
                ctx.graph,
                ctx.phases_fwd,
                ctx.chol_inv_sk,
                ctx.k_weights,
                ctx.psi_grid,
                ctx.h1e_onsite_ev,
                ctx.h1e_offsite_ev,
                ctx.vloc_active_ha,
                ctx.active_grid_idx,
                ctx.active_point_mask,
                ctx.g_cart_masked,
                ctx.coulomb_kernel,
                ctx.on_pair_img,
                ctx.on_pair_atom,
                ctx.off_pair_img1,
                ctx.off_pair_img2,
                ctx.off_pair_edge,
                jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
                ctx.n_real_atoms,
                int(ctx.s_onsite.shape[0]),
                ctx.n_electrons,
                ctx.n_img_pad,
                ctx.d_orb,
                ctx.grid_shape,
            )
            ep_losses.append(float(l_val))
            ep_energies.append(float(e_atom))
            ep_on_maes.append(float(m_on) * 1e3)
            ep_off_maes.append(float(m_off) * 1e3)
            ep_all_maes.append(float(m_all) * 1e3)

        mean_scf_mae = float(np.mean(ep_all_maes))
        if mean_scf_mae < best_scf_mae:
            best_scf_mae = mean_scf_mae
            best_model = model
            if cfg.checkpoint_path is not None:
                ckpt = Path(cfg.checkpoint_path)
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                eqx.tree_serialise_leaves(ckpt, best_model)

        oracle_mae: float | None = None
        if val_oracle is not None and (ep == 1 or ep % cfg.log_every == 0 or ep == cfg.epochs):
            _, _, oracle_mae = evaluate_against_oracle_samples(model, val_oracle)

        rec = UnsupervisedEpochMetrics(
            epoch=ep,
            loss=float(np.mean(ep_losses)),
            mean_total_energy_ev_per_atom=float(np.mean(ep_energies)),
            scf_onsite_mae_mev=float(np.mean(ep_on_maes)),
            scf_offsite_mae_mev=float(np.mean(ep_off_maes)),
            scf_overall_mae_mev=mean_scf_mae,
            oracle_val_mae_mev=oracle_mae,
        )
        history.append(rec)

        if verbose and (ep == 1 or ep % cfg.log_every == 0 or ep == cfg.epochs):
            elapsed = time.perf_counter() - t_start
            orc_str = f" | ABACUS Val MAE: {oracle_mae:.3f} meV" if oracle_mae is not None else ""
            print(
                f"[Epoch {ep:03d}/{cfg.epochs:03d} | {cfg.loss_mode} | {elapsed:5.1f}s] "
                f"E_KS/atom: {rec.mean_total_energy_ev_per_atom:.6f} eV | "
                f"SCF Residual MAE: {rec.scf_overall_mae_mev:.3f} meV "
                f"(on={rec.scf_onsite_mae_mev:.2f}, off={rec.scf_offsite_mae_mev:.2f}){orc_str}"
            )

    return best_model, history
