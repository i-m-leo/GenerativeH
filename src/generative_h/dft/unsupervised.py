"""Switchable Physics-Informed Unsupervised Kohn-Sham DFT Training Engine for `GenerativeHModel`.

Supports two switchable unsupervised loss modes via `UnsupervisedDFTConfig.loss_mode`:
  1. `"generalized_variational"` (AI2DFT Mermin variational functional + damped outer Fock target
     + Tikhonov-regularized Lowdin k-space Bloch residual), supported on both `"dense"` and `"otf"`
     backends with host-resident ID-keyed target storage and zero persistent GPU `w_reg` / `ht_reg`
     lists (`R1`, `R4`).
  2. `"full_scf_residual"` (End-to-end differentiable SCF fixed-point residual), retained on
     `"dense"` backend (`PeriodicKSContext`).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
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
    SmearingType,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    normalize_smearing_type,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.geometry_io import validate_dft_backend_options
from generative_h.dft.ks_engine import (
    AnyKSContext,
    _jit_diag_density_step,
    build_label_free_atomic_density,
    evaluate_ks_energy_and_fock_jit,
    evaluate_ks_energy_and_fock_tensors,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.dft.otf_blocks import (
    CompiledOrbitalBasisTable,
    PeriodicOTFContext,
    evaluate_otf_energy_and_fock_tensors,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import PeriodicCrystalGraph
from generative_h.model import GenerativeHModel

UnsupervisedLossMode = Literal["generalized_variational", "full_scf_residual"]


@dataclass(frozen=True)
class UnsupervisedDFTConfig:
    """Configuration for unsupervised differentiable Kohn-Sham DFT training of `GenerativeHModel`."""

    loss_mode: UnsupervisedLossMode = "generalized_variational"
    xc_functional: XCFunctionalName = "PBE"
    smearing_ev: float = 0.03
    smearing_type: SmearingType = "fd"
    variational_weight: float = 0.03
    fock_weight: float = 1.0
    ortho_kspace_weight: float = 0.25
    spectral_band_weight: float = 0.0
    spectral_extra_bands: int = 8
    lowdin_reg_eps: float = 0.25
    project_constant_shift: bool = False
    inner_steps: int = 4
    target_mix_beta: float = 0.6
    target_mixing_mode: Literal["ema", "prediction_anchored"] = "ema"
    bootstrap_from_atomic_fock: bool = False
    bootstrap_epochs: int = 1
    refresh_every_epochs: int = 1
    residual_refresh_threshold_mev: float = 0.0
    residual_skip_max_epochs: int = 4
    cached_target_supervised_epochs: int = 0
    target_cache_load_path: str | Path | None = None
    target_cache_save_path: str | Path | None = None
    select_best_by: Literal["ortho_kspace", "scf_residual"] = "ortho_kspace"
    energy_gate_ev_per_atom: float = 2.0
    divergence_factor: float | None = None
    huber_delta: float = 0.05
    mae_loss_weight: float = 0.35
    onsite_loss_weight: float = 0.5
    epochs: int = 80
    learning_rate: float = 1.5e-3
    min_learning_rate: float = 2.0e-5
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 4
    init_from_atomic_fock: bool = True
    checkpoint_path: str | Path | None = None
    max_host_w_reg_cache_entries: int = 8
    log_every: int = 10
    seed: int = 42


@dataclass
class UnsupervisedEpochMetrics:
    """Per-epoch physics & self-consistency diagnostics during unsupervised DFT training."""

    epoch: int
    loss: float
    mean_total_energy_ev_per_atom: float
    scf_onsite_mae_mev: float | None
    scf_offsite_mae_mev: float | None
    scf_overall_mae_mev: float | None
    oracle_val_mae_mev: float | None = None
    ortho_kspace_mae_mev: float = 0.0
    scf_after_epoch: int | None = None
    is_bootstrap_epoch: bool = False
    fock_refreshes: int = 0
    fock_skips: int = 0


def compute_label_free_species_onsite_init(
    contexts: Iterable[AnyKSContext],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    species_table: Sequence[int] = (6,),
    *,
    xc_functional: XCFunctionalName = "PBE",
) -> np.ndarray:
    """Stream atom-count-weighted species on-site blocks from atomic superposition `H_tilde[rho^(0)]`."""
    z_to_idx = {int(z): i for i, z in enumerate(species_table)}
    d_max = max(basis_map[int(z)].num_orbitals for z in species_table)
    sums = np.zeros((len(species_table), d_max, d_max), dtype=np.float64)
    counts = np.zeros((len(species_table),), dtype=np.int64)

    for ctx in contexts:
        backend_name = "otf" if isinstance(ctx, PeriodicOTFContext) else "dense"
        validate_dft_backend_options(backend_name, xc_functional=xc_functional, dtype=ctx.s_onsite.dtype)
        r0_on, r0_off = build_label_free_atomic_density(ctx, basis_map, upf_map)
        _, h0_on, _ = evaluate_ks_energy_and_fock_jit(
            ctx, r0_on, r0_off, xc_functional=xc_functional
        )
        h0_np = np.asarray(h0_on)
        z_tuple = ctx.atomic_numbers_tuple
        for ia in range(ctx.n_real_atoms):
            z = int(z_tuple[ia])
            sp = z_to_idx[z]
            di = basis_map[z].num_orbitals
            sums[sp, :di, :di] += h0_np[ia, :di, :di]
            counts[sp] += 1

    for sp in range(len(species_table)):
        if counts[sp] > 0:
            sums[sp] /= float(counts[sp])
    return sums


def _compute_valid_orbital_mae_mev_np(
    pred_on_np: np.ndarray,
    pred_off_np: np.ndarray,
    ref_on_np: np.ndarray,
    ref_off_np: np.ndarray,
    graph: PeriodicCrystalGraph,
    species_orbital_dims: Sequence[int],
) -> tuple[float, float, float]:
    """Compute exact valid-orbital `(onsite_mae_mev, offsite_mae_mev, overall_mae_mev)` excluding zero-padded entries."""
    d_eff = int(ref_on_np.shape[-1])
    p_on = pred_on_np[:, :d_eff, :d_eff]
    p_off = pred_off_np[:, :d_eff, :d_eff]
    nm = np.asarray(graph.node_mask, dtype=bool)
    em = np.asarray(graph.edge_mask, dtype=bool)
    sp_idx = np.asarray(graph.species_idx, dtype=np.int32)
    src = np.asarray(graph.edge_src, dtype=np.int32)
    dst = np.asarray(graph.edge_dst, dtype=np.int32)
    sp_dims = np.asarray(species_orbital_dims, dtype=np.int32)

    node_d = sp_dims[sp_idx]
    idx = np.arange(d_eff, dtype=np.int32)
    on_mask = nm[:, None, None] & (idx[None, :, None] < node_d[:, None, None]) & (
        idx[None, None, :] < node_d[:, None, None]
    )
    src_d = node_d[src]
    dst_d = node_d[dst]
    off_mask = em[:, None, None] & (idx[None, :, None] < src_d[:, None, None]) & (
        idx[None, None, :] < dst_d[:, None, None]
    )

    don = np.abs(p_on[on_mask] - ref_on_np[on_mask])
    doff = np.abs(p_off[off_mask] - ref_off_np[off_mask])
    m_on = float(np.mean(don)) * 1e3 if don.size > 0 else 0.0
    m_off = float(np.mean(doff)) * 1e3 if doff.size > 0 else 0.0
    tot = don.size + doff.size
    m_all = (
        float((np.sum(don) + np.sum(doff)) / float(tot)) * 1e3
        if tot > 0
        else 0.0
    )
    return m_on, m_off, m_all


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
    """Compute masked real-space Huber+MAE Fock discrepancy `(res_loss, mae_on, mae_off, mae_all)` in eV."""
    d_t = int(target_on.shape[-1])
    if int(pred_on.shape[-1]) > d_t:
        pred_on = pred_on[:, :d_t, :d_t]
        pred_off = pred_off[:, :d_t, :d_t]
    r_dt = jnp.real(pred_on).dtype
    n_mask = graph.node_mask[:, None, None].astype(r_dt)
    e_mask = graph.edge_mask[:, None, None].astype(r_dt)

    if model.config.is_heterogeneous_basis or d_t != model.config.max_orbital_dim:
        sp_dims = jnp.asarray(model.config.species_orbital_dims, dtype=jnp.int32)
        node_d = sp_dims[graph.species_idx]
        idx_orb = jnp.arange(d_t, dtype=jnp.int32)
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


@jax.jit
def _compute_regularized_lowdin_metric(
    chol_inv_sk: Array,
    lowdin_reg_eps: Array,
) -> Array:
    """Compute `W_reg(k) = (S(k) + eps_S * I)^{-1/2}` from `chol_inv_sk = L(k)^{-1}`."""
    eps_s = jnp.maximum(lowdin_reg_eps, 1e-4)
    sinv = jnp.einsum("kji,kjl->kil", jnp.conj(chol_inv_sk), chol_inv_sk)
    sinv = 0.5 * (sinv + jnp.conj(jnp.swapaxes(sinv, -1, -2)))
    inv_lam, u_s = jax.vmap(jnp.linalg.eigh)(sinv)
    lam_s = 1.0 / jnp.maximum(inv_lam, 1e-12)
    reg_inv_sqrt = 1.0 / jnp.sqrt(lam_s + eps_s)
    w_reg = jnp.einsum("kin,kn,kjn->kij", u_s, reg_inv_sqrt.astype(u_s.dtype), jnp.conj(u_s))
    return 0.5 * (w_reg + jnp.conj(jnp.swapaxes(w_reg, -1, -2)))


@jax.jit
def _transform_bloch_with_metric(hk: Array, w_reg: Array) -> Array:
    """Evaluate Hermitian `W_reg(k) @ H(k) @ W_reg(k)`."""
    tmp = jnp.einsum("kij,kjl->kil", w_reg, hk)
    h_reg = jnp.einsum("kil,klm->kim", tmp, w_reg)
    return 0.5 * (h_reg + jnp.conj(jnp.swapaxes(h_reg, -1, -2)))


def _lowdin_kspace_fock_residual(
    hk_pred: Array,
    ht_reg_target: Array,
    w_reg: Array,
    k_weights: Array,
    *,
    huber_delta: float,
    mae_weight: float,
    project_constant_shift: bool = False,
) -> tuple[Array, Array]:
    """Compute Tikhonov-regularized Lowdin Bloch residual `(ortho_loss, reg_band_rms_ev)`."""
    r_dt = k_weights.dtype
    hp_reg = _transform_bloch_with_metric(hk_pred, w_reg)
    dh_reg = hp_reg - ht_reg_target
    m_tot = int(dh_reg.shape[-1])

    if project_constant_shift:
        eye_m = jnp.eye(m_tot, dtype=dh_reg.dtype)[None, :, :]
        c_shift = jnp.sum(
            k_weights * jnp.real(jnp.trace(dh_reg, axis1=-2, axis2=-1))
        ) / float(m_tot)
        dh_reg = dh_reg - c_shift * eye_m

    eps = 1e-12
    abs_elem = jnp.sqrt(jnp.real(dh_reg) ** 2 + jnp.imag(dh_reg) ** 2 + eps * eps) - eps
    scaled_elem = jnp.sqrt(float(m_tot)) * abs_elem

    kw = k_weights[:, None, None]
    delta_arr = jnp.asarray(huber_delta, dtype=r_dt)
    w_mae = jnp.asarray(mae_weight, dtype=r_dt)
    one = jnp.ones((), dtype=r_dt)

    huber_k = optax.huber_loss(scaled_elem, delta=huber_delta) / delta_arr
    loss_huber = jnp.sum(kw * jnp.mean(huber_k, axis=(-2, -1), keepdims=True))
    loss_mae = jnp.sum(kw * jnp.mean(scaled_elem, axis=(-2, -1), keepdims=True))
    ortho_loss = (one - w_mae) * loss_huber + w_mae * loss_mae

    frob2_per_band = jnp.sum(jnp.real(dh_reg) ** 2 + jnp.imag(dh_reg) ** 2, axis=(-2, -1)) / float(
        m_tot
    )
    band_rms_ev = jnp.sqrt(jnp.sum(k_weights * frob2_per_band) + 1e-24)
    return ortho_loss, band_rms_ev


def _low_energy_spectral_loss(
    hk_pred: Array,
    eig_target_low: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    *,
    n_occ: int,
    n_spec_bands: int,
    huber_delta: float,
    mae_weight: float,
) -> Array:
    """Strictly non-negative generalized-eigenvalue Huber+MAE loss on the lowest `n_spec_bands`
    (`0 : n_occ + extra`) plus extra focus on the frontier-8 window (`n_occ - 4 : n_occ + 4`).

    Uses `eigvalsh` on the exact Cholesky-whitened Hamiltonian `L^{-1} H L^{-H}`, whose VJP
    depends only on `v_n v_n^H` (no `1/(E_n - E_m)` degeneracy denominator), preventing ghost
    states from entering the occupied/frontier spectrum without over-constraining high-energy
    unoccupied near-nullspace modes of `S(k)`.
    """
    r_dt = k_weights.dtype
    w_dag = jnp.conj(jnp.swapaxes(chol_inv_sk, -1, -2))
    hp_ortho = chol_inv_sk @ hk_pred @ w_dag
    hp_ortho = 0.5 * (hp_ortho + jnp.conj(jnp.swapaxes(hp_ortho, -1, -2)))
    eig_pred = jax.vmap(jnp.linalg.eigvalsh)(hp_ortho)  # (N_k, M)

    m_tot = int(eig_pred.shape[-1])
    n_low = min(m_tot, max(1, int(n_spec_bands)))
    delta_arr = jnp.asarray(huber_delta, dtype=r_dt)
    w_mae = jnp.asarray(mae_weight, dtype=r_dt)
    one = jnp.ones((), dtype=r_dt)

    de_low = jnp.abs(eig_pred[:, :n_low] - eig_target_low[:, :n_low])
    h_low = optax.huber_loss(de_low, delta=huber_delta) / delta_arr
    l_low = (one - w_mae) * jnp.sum(k_weights * jnp.mean(h_low, axis=-1)) + w_mae * jnp.sum(
        k_weights * jnp.mean(de_low, axis=-1)
    )

    f0 = max(0, min(m_tot - 1, int(n_occ) - 4))
    f1 = max(f0 + 1, min(m_tot, int(n_occ) + 4))
    de_f8 = jnp.abs(eig_pred[:, f0:f1] - eig_target_low[:, f0:f1])
    h_f8 = optax.huber_loss(de_f8, delta=huber_delta) / delta_arr
    l_f8 = (one - w_mae) * jnp.sum(k_weights * jnp.mean(h_f8, axis=-1)) + w_mae * jnp.sum(
        k_weights * jnp.mean(de_f8, axis=-1)
    )
    return 0.5 * l_low + 0.5 * l_f8


def _variational_inner_loss_against_target(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    target_on_sg: Array,
    target_off_sg: Array,
    ht_reg_sg: Array,
    w_reg_sg: Array,
    s_onsite: Array,
    s_offsite: Array,
    phases_fwd: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    *,
    n_real_atoms: int,
    n_nodes_pad: int,
    n_electrons: float,
    smearing_ev: float,
    variational_weight: float,
    fock_weight: float,
    ortho_kspace_weight: float,
    project_constant_shift: bool,
    huber_delta: float,
    mae_loss_weight: float,
    onsite_loss_weight: float,
    spectral_band_weight: float = 0.0,
    spectral_extra_bands: int = 8,
    eig_target_low_sg: Array | None = None,
    valid_orb_indices: Array | None = None,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Fast inner loss against a stabilized/damped Fock target `H_bar` (zero 3D-FFT grid ops)."""
    pred_on, pred_off = model(graph)
    d_ctx = int(target_on_sg.shape[-1])
    if int(pred_on.shape[-1]) > d_ctx:
        pred_on = pred_on[:, :d_ctx, :d_ctx]
        pred_off = pred_off[:, :d_ctx, :d_ctx]

    need_hk = (variational_weight > 0.0) or (ortho_kspace_weight > 0.0) or (spectral_band_weight > 0.0)
    if need_hk:
        hk_pred = assemble_bloch_jax(
            pred_on,
            pred_off,
            phases_fwd,
            graph.edge_src,
            graph.edge_dst,
            n_real_atoms,
            edge_mask=graph.edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
    else:
        hk_pred = None

    if variational_weight > 0.0:
        assert hk_pred is not None
        rho_k, minus_ts_ev, _ = solve_bloch_density_matrix_jax(
            hk_pred,
            chol_inv_sk,
            k_weights,
            n_electrons=n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=smearing_type,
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
            d_orb=d_ctx,
            valid_orb_indices=valid_orb_indices,
        )
        mermin_surrogate_per_atom = (
            jnp.sum(target_on_sg * rho_on) + jnp.sum(target_off_sg * rho_off) + minus_ts_ev
        ) / float(n_real_atoms)
    else:
        mermin_surrogate_per_atom = jnp.zeros((), dtype=jnp.real(pred_on).dtype)

    if project_constant_shift:
        r_dt = jnp.real(pred_on).dtype
        nm = graph.node_mask[:, None, None].astype(r_dt)
        em = graph.edge_mask[:, None, None].astype(r_dt)
        num_c = jnp.sum((pred_on - target_on_sg) * s_onsite * nm) + jnp.sum(
            (pred_off - target_off_sg) * s_offsite * em
        )
        den_c = jnp.maximum(
            jnp.sum(s_onsite * s_onsite * nm) + jnp.sum(s_offsite * s_offsite * em),
            jnp.asarray(1e-12, dtype=r_dt),
        )
        c_real = num_c / den_c
        pred_on_eff = pred_on - c_real * s_onsite
        pred_off_eff = pred_off - c_real * s_offsite
    else:
        pred_on_eff = pred_on
        pred_off_eff = pred_off

    res_loss, mae_on, mae_off, mae_all = _masked_huber_mae_residual(
        pred_on_eff,
        pred_off_eff,
        target_on_sg,
        target_off_sg,
        graph,
        model,
        huber_delta,
        mae_loss_weight,
        onsite_loss_weight,
    )

    if ortho_kspace_weight > 0.0:
        assert hk_pred is not None
        ortho_loss, ortho_rms = _lowdin_kspace_fock_residual(
            hk_pred,
            ht_reg_sg,
            w_reg_sg,
            k_weights,
            huber_delta=huber_delta,
            mae_weight=mae_loss_weight,
            project_constant_shift=project_constant_shift,
        )
    else:
        ortho_loss = jnp.zeros_like(res_loss)
        ortho_rms = jnp.zeros_like(res_loss)

    if spectral_band_weight > 0.0:
        assert hk_pred is not None and eig_target_low_sg is not None
        n_occ = int(round(n_electrons / 2.0))
        spec_loss = _low_energy_spectral_loss(
            hk_pred,
            eig_target_low_sg,
            chol_inv_sk,
            k_weights,
            n_occ=n_occ,
            n_spec_bands=n_occ + max(4, int(spectral_extra_bands)),
            huber_delta=huber_delta,
            mae_weight=mae_loss_weight,
        )
    else:
        spec_loss = jnp.zeros_like(res_loss)

    total_loss = (
        variational_weight * mermin_surrogate_per_atom
        + fock_weight * res_loss
        + ortho_kspace_weight * ortho_loss
        + spectral_band_weight * spec_loss
    )
    return total_loss, (mae_on, mae_off, mae_all, ortho_rms)


def unsupervised_dft_loss_tensors(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    s_onsite: Array,
    s_offsite: Array,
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
    smearing_ev: float = 0.03,
    variational_weight: float = 0.03,
    fock_weight: float = 1.0,
    ortho_kspace_weight: float = 0.25,
    lowdin_reg_eps: float = 0.25,
    project_constant_shift: bool = False,
    huber_delta: float = 0.05,
    mae_loss_weight: float = 0.35,
    onsite_loss_weight: float = 0.5,
    valid_orb_indices: Array | None = None,
    rho_core_full: Array | None = None,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Compute switchable single-step unsupervised Kohn-Sham DFT loss & physical diagnostics (`dense`)."""
    validate_dft_backend_options(
        "dense", xc_functional=xc_functional, loss_mode=loss_mode, dtype=s_onsite.dtype
    )
    pred_on, pred_off = model(graph)
    if int(pred_on.shape[-1]) > d_orb:
        pred_on = pred_on[:, :d_orb, :d_orb]
        pred_off = pred_off[:, :d_orb, :d_orb]

    hk = assemble_bloch_jax(
        pred_on,
        pred_off,
        phases_fwd,
        graph.edge_src,
        graph.edge_dst,
        n_real_atoms,
        edge_mask=graph.edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    rho_k, minus_ts_ev, _ = solve_bloch_density_matrix_jax(
        hk,
        chol_inv_sk,
        k_weights,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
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
        d_orb=d_orb,
        valid_orb_indices=valid_orb_indices,
    )

    if loss_mode == "generalized_variational":
        rho_on_ks = jax.lax.stop_gradient(rho_on)
        rho_off_ks = jax.lax.stop_gradient(rho_off)
    elif loss_mode == "full_scf_residual":
        rho_on_ks = rho_on
        rho_off_ks = rho_off
    else:
        raise ValueError(f"Unsupported unsupervised loss_mode: {loss_mode!r}")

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
        rho_core_full,
    )

    if loss_mode == "generalized_variational":
        target_on = jax.lax.stop_gradient(h_tilde_on)
        target_off = jax.lax.stop_gradient(h_tilde_off)
    else:
        target_on = h_tilde_on
        target_off = h_tilde_off

    res_loss, mae_on, mae_off, mae_all = _masked_huber_mae_residual(
        pred_on,
        pred_off,
        target_on,
        target_off,
        graph,
        model,
        huber_delta,
        mae_loss_weight,
        onsite_loss_weight,
    )

    if ortho_kspace_weight > 0.0:
        w_reg = jax.lax.stop_gradient(
            _compute_regularized_lowdin_metric(
                chol_inv_sk, jnp.asarray(lowdin_reg_eps, dtype=k_weights.dtype)
            )
        )
        hk_target = assemble_bloch_jax(
            target_on,
            target_off,
            phases_fwd,
            graph.edge_src,
            graph.edge_dst,
            n_real_atoms,
            edge_mask=graph.edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
        ht_reg = _transform_bloch_with_metric(hk_target, w_reg)
        ortho_loss, _ = _lowdin_kspace_fock_residual(
            hk,
            ht_reg,
            w_reg,
            k_weights,
            huber_delta=huber_delta,
            mae_weight=mae_loss_weight,
            project_constant_shift=project_constant_shift,
        )
    else:
        ortho_loss = jnp.zeros_like(res_loss)

    if loss_mode == "generalized_variational":
        mermin_surrogate_per_atom = (
            jnp.sum(target_on * rho_on) + jnp.sum(target_off * rho_off) + minus_ts_ev
        ) / float(n_real_atoms)
        total_loss = (
            variational_weight * mermin_surrogate_per_atom
            + fock_weight * res_loss
            + ortho_kspace_weight * ortho_loss
        )
    else:
        total_loss = fock_weight * res_loss + ortho_kspace_weight * ortho_loss

    e_per_atom = jax.lax.stop_gradient(e_tot_ev + minus_ts_ev) / float(n_real_atoms)
    return total_loss, (e_per_atom, mae_on, mae_off, mae_all)


def unsupervised_dft_loss_otf_tensors(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    s_onsite: Array,
    s_offsite: Array,
    phases_fwd: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    lattice_bohr: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    blk_pair_is_onsite: Array,
    blk_pair_is_offsite: Array,
    blk_pair_idx: Array,
    basis_table: CompiledOrbitalBasisTable,
    omega_bohr3: Array,
    dv_bohr3: Array,
    e_ewald_ev: Array,
    *,
    n_real_atoms: int,
    n_nodes_pad: int,
    n_electrons: float,
    grid_shape: tuple[int, int, int],
    loss_mode: UnsupervisedLossMode = "generalized_variational",
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.03,
    variational_weight: float = 0.03,
    fock_weight: float = 1.0,
    ortho_kspace_weight: float = 0.25,
    lowdin_reg_eps: float = 0.25,
    project_constant_shift: bool = False,
    huber_delta: float = 0.05,
    mae_loss_weight: float = 0.35,
    onsite_loss_weight: float = 0.5,
    valid_orb_indices: Array | None = None,
    rho_core_full: Array | None = None,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Compute single-step unsupervised Kohn-Sham DFT loss on `PeriodicOTFContext` (`otf` backend)."""
    validate_dft_backend_options(
        "otf", xc_functional=xc_functional, loss_mode=loss_mode, dtype=s_onsite.dtype
    )
    pred_on, pred_off = model(graph)
    d_ctx = int(basis_table.d_orb)
    if int(pred_on.shape[-1]) > d_ctx:
        pred_on = pred_on[:, :d_ctx, :d_ctx]
        pred_off = pred_off[:, :d_ctx, :d_ctx]

    hk = assemble_bloch_jax(
        pred_on,
        pred_off,
        phases_fwd,
        graph.edge_src,
        graph.edge_dst,
        n_real_atoms,
        edge_mask=graph.edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    rho_k, minus_ts_ev, _ = solve_bloch_density_matrix_jax(
        hk,
        chol_inv_sk,
        k_weights,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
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
        d_orb=d_ctx,
        valid_orb_indices=valid_orb_indices,
    )

    rho_on_ks = jax.lax.stop_gradient(rho_on)
    rho_off_ks = jax.lax.stop_gradient(rho_off)

    e_tot_ev, h_tilde_on, h_tilde_off = evaluate_otf_energy_and_fock_tensors(
        rho_on_ks,
        rho_off_ks,
        lattice_bohr,
        h1e_onsite_ev,
        h1e_offsite_ev,
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
        basis_table,
        graph.node_mask,
        graph.edge_mask,
        graph.conj_edge_index,
        omega_bohr3,
        dv_bohr3,
        e_ewald_ev,
        grid_shape,
        xc_functional,
        rho_core_full,
    )

    target_on = jax.lax.stop_gradient(h_tilde_on)
    target_off = jax.lax.stop_gradient(h_tilde_off)

    w_reg = jax.lax.stop_gradient(
        _compute_regularized_lowdin_metric(
            chol_inv_sk, jnp.asarray(lowdin_reg_eps, dtype=k_weights.dtype)
        )
    )
    hk_target = assemble_bloch_jax(
        target_on,
        target_off,
        phases_fwd,
        graph.edge_src,
        graph.edge_dst,
        n_real_atoms,
        edge_mask=graph.edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    ht_reg = _transform_bloch_with_metric(hk_target, w_reg)

    total_loss, (mae_on, mae_off, mae_all, _) = _variational_inner_loss_against_target(
        model,
        graph,
        target_on,
        target_off,
        ht_reg,
        w_reg,
        s_onsite,
        s_offsite,
        phases_fwd,
        chol_inv_sk,
        k_weights,
        n_real_atoms=n_real_atoms,
        n_nodes_pad=n_nodes_pad,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        variational_weight=variational_weight,
        fock_weight=fock_weight,
        ortho_kspace_weight=ortho_kspace_weight,
        project_constant_shift=project_constant_shift,
        huber_delta=huber_delta,
        mae_loss_weight=mae_loss_weight,
        onsite_loss_weight=onsite_loss_weight,
        valid_orb_indices=valid_orb_indices,
        smearing_type=smearing_type,
    )
    e_per_atom = jax.lax.stop_gradient(e_tot_ev + minus_ts_ev) / float(n_real_atoms)
    return total_loss, (e_per_atom, mae_on, mae_off, mae_all)


def compute_unsupervised_dft_loss(
    model: GenerativeHModel,
    ctx: AnyKSContext,
    config: UnsupervisedDFTConfig,
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    """Evaluate single-step unsupervised Kohn-Sham DFT loss on either `PeriodicKSContext` or `PeriodicOTFContext`."""
    if isinstance(ctx, PeriodicOTFContext):
        validate_dft_backend_options(
            "otf",
            xc_functional=config.xc_functional,
            loss_mode=config.loss_mode,
            dtype=ctx.s_onsite.dtype,
        )
        return unsupervised_dft_loss_otf_tensors(
            model,
            ctx.graph,
            ctx.s_onsite,
            ctx.s_offsite,
            ctx.phases_fwd,
            ctx.chol_inv_sk,
            ctx.k_weights,
            ctx.lattice_bohr,
            ctx.h1e_onsite_ev,
            ctx.h1e_offsite_ev,
            ctx.vloc_full_ha,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            ctx.blk_grid_idx,
            ctx.blk_point_mask,
            ctx.blk_img_centers_bohr,
            ctx.blk_img_sp_idx,
            ctx.blk_img_valid,
            ctx.blk_pair_is_onsite,
            ctx.blk_pair_is_offsite,
            ctx.blk_pair_idx,
            ctx.basis_table,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
            n_real_atoms=ctx.n_real_atoms,
            n_nodes_pad=int(ctx.s_onsite.shape[0]),
            n_electrons=ctx.n_electrons,
            grid_shape=ctx.grid_shape,
            loss_mode=config.loss_mode,
            xc_functional=config.xc_functional,
            smearing_ev=config.smearing_ev,
            variational_weight=config.variational_weight,
            fock_weight=config.fock_weight,
            ortho_kspace_weight=config.ortho_kspace_weight,
            lowdin_reg_eps=config.lowdin_reg_eps,
            project_constant_shift=config.project_constant_shift,
            huber_delta=config.huber_delta,
            mae_loss_weight=config.mae_loss_weight,
            onsite_loss_weight=config.onsite_loss_weight,
            valid_orb_indices=ctx.valid_orb_indices,
            rho_core_full=ctx.rho_core_full_bohr3,
            smearing_type=normalize_smearing_type(config.smearing_type),
        )

    validate_dft_backend_options(
        "dense",
        xc_functional=config.xc_functional,
        loss_mode=config.loss_mode,
        dtype=ctx.s_onsite.dtype,
    )
    return unsupervised_dft_loss_tensors(
        model,
        ctx.graph,
        ctx.s_onsite,
        ctx.s_offsite,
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
        ortho_kspace_weight=config.ortho_kspace_weight,
        lowdin_reg_eps=config.lowdin_reg_eps,
        project_constant_shift=config.project_constant_shift,
        huber_delta=config.huber_delta,
        mae_loss_weight=config.mae_loss_weight,
        onsite_loss_weight=config.onsite_loss_weight,
        valid_orb_indices=ctx.valid_orb_indices,
        rho_core_full=ctx.rho_core_full_bohr3,
        smearing_type=normalize_smearing_type(config.smearing_type),
    )


def evaluate_against_oracle_samples(
    model: GenerativeHModel,
    oracle_items: Sequence[tuple[PeriodicCrystalGraph, np.ndarray, np.ndarray]],
    *,
    align_constant_potential_shift: tuple[np.ndarray, np.ndarray]
    | list[tuple[np.ndarray, np.ndarray]]
    | None = None,
) -> tuple[float, float, float]:
    """Evaluate `(onsite_mae_mev, offsite_mae_mev, overall_mae_mev)` against untouched DFT oracle `H`."""
    on_errs: list[np.ndarray] = []
    off_errs: list[np.ndarray] = []

    for idx, (p_graph, ref_on, ref_off) in enumerate(oracle_items):
        pred_on, pred_off = model(p_graph)
        p_on = np.asarray(pred_on)[: len(ref_on)]
        p_off = np.asarray(pred_off)[np.asarray(p_graph.edge_mask, dtype=bool)]

        if align_constant_potential_shift is not None:
            if isinstance(align_constant_potential_shift, list):
                s_on_i, s_off_i = align_constant_potential_shift[idx]
            else:
                s_on_i, s_off_i = align_constant_potential_shift
            s_on_sub = s_on_i[: len(ref_on)]
            s_off_sub = s_off_i[: len(ref_off)]
            num = float(np.sum((p_on - ref_on) * s_on_sub) + np.sum((p_off - ref_off) * s_off_sub))
            den = float(np.sum(s_on_sub * s_on_sub) + np.sum(s_off_sub * s_off_sub))
            c = num / max(den, 1e-12)
            p_on = p_on - c * s_on_sub
            p_off = p_off - c * s_off_sub

        on_errs.append(np.abs(p_on - ref_on).ravel())
        off_errs.append(np.abs(p_off - ref_off).ravel())

    cat_on = np.concatenate(on_errs) * 1e3
    cat_off = np.concatenate(off_errs) * 1e3
    cat_all = np.concatenate([cat_on, cat_off])
    return float(cat_on.mean()), float(cat_off.mean()), float(cat_all.mean())


def train_unsupervised_dft(
    model: GenerativeHModel,
    train_contexts: Iterable[AnyKSContext],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    config: UnsupervisedDFTConfig | None = None,
    *,
    val_oracle: Sequence[tuple[PeriodicCrystalGraph, np.ndarray, np.ndarray]] | None = None,
    verbose: bool = True,
) -> tuple[GenerativeHModel, list[UnsupervisedEpochMetrics]]:
    """Train or fine-tune `GenerativeHModel` via differentiable NAO Kohn-Sham DFT (`dense` or `otf`).

    Eliminates unbounded GPU-resident `w_reg_list`, `damped_targets`, and `ht_reg_caches`:
    mixed targets live in host RAM keyed by unique `structure_id`, `W_reg(k)` is cached in a bounded
    host-RAM LRU, and `ht_reg(k)` is recomputed on demand inside each inner step (`R1`, `R4`).
    """
    cfg = UnsupervisedDFTConfig() if config is None else config
    if isinstance(train_contexts, Iterator):
        raise TypeError(
            "train_contexts must be a multi-pass re-iterable collection, not a one-shot Iterator."
        )

    ordered_ids: list[str] = []
    seen_names: set[str] = set()
    for idx_check, ctx in enumerate(train_contexts):
        b_name = "otf" if isinstance(ctx, PeriodicOTFContext) else "dense"
        validate_dft_backend_options(
            b_name,
            xc_functional=cfg.xc_functional,
            loss_mode=cfg.loss_mode,
            dtype=ctx.s_onsite.dtype,
        )
        sid = ctx.name if ctx.name else f"structure_{idx_check}"
        if sid in seen_names:
            raise ValueError(
                f"Duplicate structure ID/name {sid!r} in train_contexts; IDs must be unique."
            )
        seen_names.add(sid)
        ordered_ids.append(sid)

    n_train = len(ordered_ids)
    if n_train == 0:
        raise ValueError("train_contexts must be non-empty.")

    def _get_ctx_by_id(target_sid: str) -> AnyKSContext:
        if isinstance(train_contexts, Sequence):
            pos = ordered_ids.index(target_sid)
            return train_contexts[pos]
        for idx_it, c_it in enumerate(train_contexts):
            cur_sid = c_it.name if c_it.name else f"structure_{idx_it}"
            if cur_sid == target_sid:
                return c_it
        raise KeyError(f"Structure ID {target_sid!r} not found in train_contexts.")

    if cfg.init_from_atomic_fock:
        init_blocks = compute_label_free_species_onsite_init(
            train_contexts,
            basis_map,
            upf_map,
            species_table=model.config.species_table,
            xc_functional=cfg.xc_functional,
        )
        model = model.with_onsite_trace_init(init_blocks)

    eps_arr = jnp.asarray(cfg.lowdin_reg_eps, dtype=jnp.float64)
    max_w_lru = max(1, int(cfg.max_host_w_reg_cache_entries))
    w_reg_host_lru: OrderedDict[str, np.ndarray] = OrderedDict()

    def _get_w_reg_jax(sid: str, ctx: AnyKSContext) -> Array:
        if sid in w_reg_host_lru:
            arr_np = w_reg_host_lru.pop(sid)
            w_reg_host_lru[sid] = arr_np
            return jnp.asarray(arr_np, dtype=jnp.complex128)
        w_j = _compute_regularized_lowdin_metric(ctx.chol_inv_sk, eps_arr)
        arr_np = np.asarray(w_j, dtype=np.complex128)
        w_reg_host_lru[sid] = arr_np
        while len(w_reg_host_lru) > max_w_lru:
            w_reg_host_lru.popitem(last=False)
        return w_j

    n_inner = max(1, int(cfg.inner_steps)) if cfg.loss_mode == "generalized_variational" else 1
    steps_per_epoch = n_train * n_inner
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = min(cfg.warmup_epochs * steps_per_epoch, max(1, total_steps // 3))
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
    def _predict_forward(m: GenerativeHModel, g: PeriodicCrystalGraph) -> tuple[Array, Array]:
        return m(g)

    @eqx.filter_jit
    def _inner_var_step(
        m: GenerativeHModel,
        o_state: optax.OptState,
        graph: PeriodicCrystalGraph,
        target_on: Array,
        target_off: Array,
        w_reg: Array,
        s_on: Array,
        s_off: Array,
        phases_fwd: Array,
        chol_inv_sk: Array,
        k_weights: Array,
        valid_orb_indices: Array,
        n_real: int,
        n_pad: int,
        n_elec: float,
    ):
        hk_t = assemble_bloch_jax(
            target_on,
            target_off,
            phases_fwd,
            graph.edge_src,
            graph.edge_dst,
            n_real,
            edge_mask=graph.edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
        ht_reg = _transform_bloch_with_metric(hk_t, w_reg)
        (loss_val, aux), grads = eqx.filter_value_and_grad(
            _variational_inner_loss_against_target, has_aux=True
        )(
            m,
            graph,
            target_on,
            target_off,
            ht_reg,
            w_reg,
            s_on,
            s_off,
            phases_fwd,
            chol_inv_sk,
            k_weights,
            n_real_atoms=n_real,
            n_nodes_pad=n_pad,
            n_electrons=n_elec,
            smearing_ev=cfg.smearing_ev,
            variational_weight=cfg.variational_weight,
            fock_weight=cfg.fock_weight,
            ortho_kspace_weight=cfg.ortho_kspace_weight,
            project_constant_shift=cfg.project_constant_shift,
            huber_delta=cfg.huber_delta,
            mae_loss_weight=cfg.mae_loss_weight,
            onsite_loss_weight=cfg.onsite_loss_weight,
            valid_orb_indices=valid_orb_indices,
            smearing_type=normalize_smearing_type(cfg.smearing_type),
        )
        updates, new_o_state = optimizer.update(
            grads, o_state, eqx.filter(m, eqx.is_inexact_array)
        )
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_o_state, loss_val, aux

    @eqx.filter_jit
    def _full_scf_step(
        m: GenerativeHModel,
        o_state: optax.OptState,
        graph: PeriodicCrystalGraph,
        s_on: Array,
        s_off: Array,
        phases_fwd: Array,
        chol_inv_sk: Array,
        k_weights: Array,
        valid_orb_indices: Array,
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
        rho_core_full: Array | None,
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
            s_on,
            s_off,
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
            ortho_kspace_weight=cfg.ortho_kspace_weight,
            lowdin_reg_eps=cfg.lowdin_reg_eps,
            project_constant_shift=cfg.project_constant_shift,
            huber_delta=cfg.huber_delta,
            mae_loss_weight=cfg.mae_loss_weight,
            onsite_loss_weight=cfg.onsite_loss_weight,
            valid_orb_indices=valid_orb_indices,
            rho_core_full=rho_core_full,
            smearing_type=normalize_smearing_type(cfg.smearing_type),
        )
        updates, new_o_state = optimizer.update(
            grads, o_state, eqx.filter(m, eqx.is_inexact_array)
        )
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_o_state, loss_val, aux

    rng = np.random.default_rng(cfg.seed)
    history: list[UnsupervisedEpochMetrics] = []
    best_metric = float("inf")
    best_model = model
    t_start = time.perf_counter()
    # Host-RAM dynamic targets keyed strictly by structure_id (zero persistent GPU residency)
    damped_targets_host: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mix_beta = float(np.clip(cfg.target_mix_beta, 0.05, 1.0))

    for ep in range(1, cfg.epochs + 1):
        perm = rng.permutation(n_train)
        ep_losses: list[float] = []
        ep_energies: list[float] = []
        ep_on_maes: list[float] = []
        ep_off_maes: list[float] = []
        ep_all_maes: list[float] = []
        ep_ortho_maes: list[float] = []

        if cfg.loss_mode == "generalized_variational":
            raw_scf_on: list[float] = []
            raw_scf_off: list[float] = []
            raw_scf_all: list[float] = []
            frozen_model = model

            for ci, ctx in enumerate(train_contexts):
                sid = ctx.name if ctx.name else f"structure_{ci}"
                p_on, p_off = _predict_forward(frozen_model, ctx.graph)
                d_ctx = int(ctx.d_orb)
                if int(p_on.shape[-1]) > d_ctx:
                    p_on = p_on[:, :d_ctx, :d_ctx]
                    p_off = p_off[:, :d_ctx, :d_ctx]
                n_pad = int(ctx.s_onsite.shape[0])
                r_on, r_off, minus_ts, _ = _jit_diag_density_step(
                    p_on,
                    p_off,
                    ctx.phases_fwd,
                    ctx.chol_inv_sk,
                    ctx.k_weights,
                    ctx.graph.edge_src,
                    ctx.graph.edge_dst,
                    ctx.graph.edge_mask,
                    ctx.n_real_atoms,
                    n_pad,
                    ctx.n_electrons,
                    cfg.smearing_ev,
                    ctx.valid_orb_indices,
                    ctx.d_orb,
                    normalize_smearing_type(cfg.smearing_type),
                )
                e_tot, ht_on, ht_off = evaluate_ks_energy_and_fock_jit(
                    ctx, r_on, r_off, xc_functional=cfg.xc_functional
                )
                ep_energies.append(float(e_tot + minus_ts) / float(ctx.n_real_atoms))

                ht_on_np = np.asarray(ht_on, dtype=np.float64)
                ht_off_np = np.asarray(ht_off, dtype=np.float64)
                m_on_mev, m_off_mev, m_all_mev = _compute_valid_orbital_mae_mev_np(
                    np.asarray(p_on, dtype=np.float64),
                    np.asarray(p_off, dtype=np.float64),
                    ht_on_np,
                    ht_off_np,
                    ctx.graph,
                    frozen_model.config.species_orbital_dims,
                )
                raw_scf_on.append(m_on_mev)
                raw_scf_off.append(m_off_mev)
                raw_scf_all.append(m_all_mev)

                prev_t = damped_targets_host.get(sid)
                if prev_t is None or mix_beta >= 0.999:
                    damped_targets_host[sid] = (ht_on_np.copy(), ht_off_np.copy())
                else:
                    damped_targets_host[sid] = (
                        (1.0 - mix_beta) * prev_t[0] + mix_beta * ht_on_np,
                        (1.0 - mix_beta) * prev_t[1] + mix_beta * ht_off_np,
                    )

            for _ in range(n_inner):
                inner_perm = rng.permutation(n_train)
                for idx_c in inner_perm:
                    sid = ordered_ids[int(idx_c)]
                    ctx = _get_ctx_by_id(sid)
                    t_on_np, t_off_np = damped_targets_host[sid]
                    w_reg_j = _get_w_reg_jax(sid, ctx)
                    model, opt_state, l_val, (_, _, _, o_rms) = _inner_var_step(
                        model,
                        opt_state,
                        ctx.graph,
                        jnp.asarray(t_on_np, dtype=jnp.float64),
                        jnp.asarray(t_off_np, dtype=jnp.float64),
                        w_reg_j,
                        ctx.s_onsite,
                        ctx.s_offsite,
                        ctx.phases_fwd,
                        ctx.chol_inv_sk,
                        ctx.k_weights,
                        ctx.valid_orb_indices,
                        ctx.n_real_atoms,
                        int(ctx.s_onsite.shape[0]),
                        ctx.n_electrons,
                    )
                    ep_losses.append(float(l_val))
                    ep_ortho_maes.append(float(o_rms) * 1e3)

            ep_on_maes = raw_scf_on
            ep_off_maes = raw_scf_off
            ep_all_maes = raw_scf_all
        else:
            for idx_c in perm:
                sid = ordered_ids[int(idx_c)]
                ctx = _get_ctx_by_id(sid)
                assert not isinstance(ctx, PeriodicOTFContext)
                model, opt_state, l_val, (e_atom, m_on, m_off, m_all) = _full_scf_step(
                    model,
                    opt_state,
                    ctx.graph,
                    ctx.s_onsite,
                    ctx.s_offsite,
                    ctx.phases_fwd,
                    ctx.chol_inv_sk,
                    ctx.k_weights,
                    ctx.valid_orb_indices,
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
                    ctx.rho_core_full_bohr3,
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

        if cfg.loss_mode == "generalized_variational" and ep == cfg.epochs:
            post_on, post_off, post_all, post_e = [], [], [], []
            for ctx in train_contexts:
                p_on, p_off = _predict_forward(model, ctx.graph)
                d_ctx = int(ctx.d_orb)
                if int(p_on.shape[-1]) > d_ctx:
                    p_on = p_on[:, :d_ctx, :d_ctx]
                    p_off = p_off[:, :d_ctx, :d_ctx]
                r_on, r_off, minus_ts, _ = _jit_diag_density_step(
                    p_on,
                    p_off,
                    ctx.phases_fwd,
                    ctx.chol_inv_sk,
                    ctx.k_weights,
                    ctx.graph.edge_src,
                    ctx.graph.edge_dst,
                    ctx.graph.edge_mask,
                    ctx.n_real_atoms,
                    int(ctx.s_onsite.shape[0]),
                    ctx.n_electrons,
                    cfg.smearing_ev,
                    ctx.valid_orb_indices,
                    ctx.d_orb,
                    normalize_smearing_type(cfg.smearing_type),
                )
                e_tot, ht_on, ht_off = evaluate_ks_energy_and_fock_jit(
                    ctx, r_on, r_off, xc_functional=cfg.xc_functional
                )
                post_e.append(float(e_tot + minus_ts) / float(ctx.n_real_atoms))
                m_on_mev, m_off_mev, m_all_mev = _compute_valid_orbital_mae_mev_np(
                    np.asarray(p_on, dtype=np.float64),
                    np.asarray(p_off, dtype=np.float64),
                    np.asarray(ht_on, dtype=np.float64),
                    np.asarray(ht_off, dtype=np.float64),
                    ctx.graph,
                    model.config.species_orbital_dims,
                )
                post_on.append(m_on_mev)
                post_off.append(m_off_mev)
                post_all.append(m_all_mev)
            ep_energies = post_e
            ep_on_maes = post_on
            ep_off_maes = post_off
            ep_all_maes = post_all

        mean_scf_mae = float(np.mean(ep_all_maes))
        select_metric = (
            float(np.mean(ep_ortho_maes))
            if (cfg.ortho_kspace_weight > 0.0 and ep_ortho_maes)
            else mean_scf_mae
        )
        if select_metric < best_metric:
            best_metric = select_metric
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
            ortho_kspace_mae_mev=float(np.mean(ep_ortho_maes)) if ep_ortho_maes else 0.0,
        )
        history.append(rec)

        if verbose and (ep == 1 or ep % cfg.log_every == 0 or ep == cfg.epochs):
            elapsed = time.perf_counter() - t_start
            orc_str = f" | ABACUS Val MAE: {oracle_mae:.3f} meV" if oracle_mae is not None else ""
            ortho_str = (
                f" | Lowdin-Bloch RMS: {rec.ortho_kspace_mae_mev:.2f} meV"
                if rec.ortho_kspace_mae_mev > 0.0
                else ""
            )
            print(
                f"[Epoch {ep:03d}/{cfg.epochs:03d} | {cfg.loss_mode} | {elapsed:5.1f}s] "
                f"E_KS/atom: {rec.mean_total_energy_ev_per_atom:.6f} eV | "
                f"SCF Residual MAE: {rec.scf_overall_mae_mev:.3f} meV "
                f"(on={rec.scf_onsite_mae_mev:.2f}, off={rec.scf_offsite_mae_mev:.2f})"
                f"{ortho_str}{orc_str}",
                flush=True,
            )

    return best_model, history
