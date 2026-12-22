"""JIT-compiled Optax training & evaluation engine for `GenerativeHModel` with `jax.vmap`
mini-batching within static shape buckets (including static reciprocal Ewald buckets and optional
overlap-proportional `mu * S` gauge-invariant loss alignment).
"""

from __future__ import annotations

import dataclasses
import json
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from generative_h.graph import PeriodicCrystalGraph, _cast_overlap_array
from generative_h.io.abacus import AbacusSample
from generative_h.io.shards import ShardedHamiltonianDataset
from generative_h.long_range import enumerate_reciprocal_half_space
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.symmetry import SpinorSOCConverter

SchedulerMode = Literal["cosine", "plateau"]


@dataclass
class TrainConfig:
    """Training hyperparameters for `GenerativeHModel`."""

    epochs: int = 240
    batch_size: int = 4
    learning_rate: float = 2.5e-3
    min_learning_rate: float = 2.0e-5
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    huber_delta: float = 0.05
    mae_loss_weight: float = 0.35
    onsite_loss_weight: float = 0.0
    soc_loss_weight: float = 0.0
    spectral_loss_weight: float = 0.0
    spectral_num_kpoints: int = 3
    spectral_s_floor: float = 1.0e-4
    spectral_s_cut: float = 1.0e-5
    gauge_align_overlap: bool = False
    scheduler: SchedulerMode = "cosine"
    lr_factor: float = 0.5
    lr_patience: int = 5
    lr_min_rel_delta: float = 0.01
    warmup_epochs: int = 5
    num_buckets: int = 4
    init_onsite_bias: bool = True
    checkpoint_path: str | Path | None = None
    log_every: int = 20
    seed: int = 42


@dataclass
class EvaluationMetrics:
    """Hamiltonian matrix element accuracy metrics in eV and meV."""

    onsite_mae_mev: float
    offsite_mae_mev: float
    overall_mae_mev: float
    overall_rmse_mev: float
    max_error_mev: float = 0.0


def compute_shape_buckets(
    samples: Sequence[AbacusSample],
    num_buckets: int = 4,
) -> list[tuple[int, int]]:
    """Compute sorted static `(max_nodes, max_edges)` padding buckets for single/multi-size datasets."""
    if not samples:
        raise ValueError("Cannot compute shape buckets from empty sample list.")
    n_buckets = max(1, int(num_buckets))

    by_nodes: dict[int, list[int]] = {}
    for s in samples:
        n_real = int(s.h_onsite.shape[0])
        e_real = int(s.h_offsite.shape[0])
        by_nodes.setdefault(n_real, []).append(e_real)

    if len(by_nodes) <= n_buckets:
        raw = [(n + 1, max(es) + 1) for n, es in sorted(by_nodes.items())]
    else:
        pairs = sorted((int(s.h_offsite.shape[0]), int(s.h_onsite.shape[0])) for s in samples)
        chunks = np.array_split(np.arange(len(pairs)), n_buckets)
        raw = []
        for ch in chunks:
            if len(ch) == 0:
                continue
            max_e = max(pairs[int(i)][0] for i in ch) + 1
            max_n = max(pairs[int(i)][1] for i in ch) + 1
            raw.append((max_n, max_e))

    return sorted(set(raw), key=lambda pair: (pair[1], pair[0]))


def select_shape_bucket(
    buckets: Sequence[tuple[int, int]],
    n_real: int,
    e_real: int,
) -> tuple[int, int]:
    """Return the smallest bucket `(max_n, max_e)` fitting `(n_real + 1, e_real + 1)`."""
    for bn, be in buckets:
        if bn >= n_real + 1 and be >= e_real + 1:
            return bn, be
    return max(n_real + 1, buckets[-1][0]), max(e_real + 1, buckets[-1][1])


def _aligned_max_k(lattice: np.ndarray, lr_k_cutoff: float, align: int = 32) -> int:
    """Round reciprocal positive-half-space vector count up to a static multiple for `jax.jit`."""
    mk = int(enumerate_reciprocal_half_space(lattice, lr_k_cutoff).shape[0])
    return max(16, ((max(mk, 1) + align - 1) // align) * align)


def compute_species_mean_onsite(
    samples: Sequence[AbacusSample],
    species_table: Sequence[int] = (6,),
    *,
    species_spatial_dims: Sequence[int] | None = None,
) -> np.ndarray:
    """Compute training-set average `0ee` spatial on-site Hamiltonian blocks per species.

    Supports both spinless `(d_i, d_i)` real blocks and spinful (`nspin=2` or `nspin=4`)
    `(2*d_i, 2*d_i)` complex blocks by extracting the `l_s = 0` spin-trace mean
    `0.5 * Re(H_uu + H_dd)` of shape `(num_species, d_max_spatial, d_max_spatial)`.
    """
    num_sp = len(species_table)
    z_to_idx = {int(z): i for i, z in enumerate(species_table)}

    if species_spatial_dims is None:
        all_orbs: dict[int, tuple[int, ...]] = {}
        for s in samples:
            for z, ls in s.element_orbitals.items():
                all_orbs[int(z)] = tuple(ls)
        sp_dims = tuple(sum(2 * l + 1 for l in all_orbs[int(z)]) for z in species_table)
    else:
        sp_dims = tuple(int(d) for d in species_spatial_dims)

    d_max = max(sp_dims)
    sums = np.zeros((num_sp, d_max, d_max), dtype=np.float64)
    counts = np.zeros((num_sp,), dtype=np.int64)

    for s in samples:
        for ia, z in enumerate(s.structure.atomic_numbers):
            sp = z_to_idx[int(z)]
            d_sp = sp_dims[sp]
            if s.spinful:
                blk = s.h_onsite[ia, : 2 * d_sp, : 2 * d_sp]
                c0_real = 0.5 * np.real(blk[:d_sp, :d_sp] + blk[d_sp : 2 * d_sp, d_sp : 2 * d_sp])
            else:
                c0_real = np.real(s.h_onsite[ia, :d_sp, :d_sp])
            sums[sp, :d_sp, :d_sp] += c0_real
            counts[sp] += 1

    for sp in range(num_sp):
        if counts[sp] > 0:
            sums[sp] /= float(counts[sp])
    return sums


def optimal_overlap_gauge_shift(
    delta_on: Array,
    delta_off: Array,
    s_on: Array,
    s_off: Array,
    n_mask_full: Array,
    e_mask_full: Array,
) -> Array:
    """Compute optimal real energy-reference shift `c_H` minimizing `||delta_H - c_H S||_F^2`.

    Implements gauge-invariant supervision (`DeepH-Polar` Eq. 20, `arXiv:2610.36839`;
    `UniTB` Eq. S9, `arXiv:2610.36135`) removing arbitrary DFT `G = 0` potential reference offsets.
    """
    r_dt = n_mask_full.dtype
    s_on_m = s_on * n_mask_full
    s_off_m = s_off * e_mask_full
    d_on_m = delta_on * n_mask_full
    d_off_m = delta_off * e_mask_full

    num = jnp.sum(jnp.real(jnp.conj(s_on_m) * d_on_m)) + jnp.sum(
        jnp.real(jnp.conj(s_off_m) * d_off_m)
    )
    den = (
        jnp.sum(jnp.real(jnp.conj(s_on_m) * s_on_m))
        + jnp.sum(jnp.real(jnp.conj(s_off_m) * s_off_m))
        + jnp.asarray(1e-12, dtype=r_dt)
    )
    return (num / den).astype(r_dt)


def lowdin_whitened_kspace_loss(
    raw_on: Array,
    raw_off: Array,
    s_on: Array,
    s_off: Array,
    n_mask_full: Array,
    e_mask_full: Array,
    graph: PeriodicCrystalGraph,
    k_points: Array,
    *,
    s_floor: float = 1.0e-4,
    s_cut: float = 1.0e-5,
) -> Array:
    """Compute the Löwdin-whitened Bloch k-space RMS spectral residual (in eV).

    Assembles `dH(k)` and `S(k)` on `k_points` of shape `(K, 3)`, forms the stop-gradient
    orthogonalization operator `W(k) = S(k)^{-1/2}` on well-conditioned active subspaces
    (`lambda > s_cut`, bounded by `s_floor`), and returns the mean Hoffman-Wielandt RMS bound
    `mean_k sqrt(||W(k) dH(k) W(k)^dagger||_F^2 / M_active + eps)`.
    """
    r_dt = n_mask_full.dtype
    c_dt = jnp.complex128 if r_dt == jnp.float64 else jnp.complex64
    one = jnp.ones((), dtype=r_dt)

    n_nodes, d_orb, _ = raw_on.shape
    m_tot = n_nodes * d_orb
    n_k = k_points.shape[0]

    dh_on = (raw_on * n_mask_full).astype(c_dt)
    dh_off = (raw_off * e_mask_full).astype(c_dt)
    so_m = (s_on * n_mask_full).astype(c_dt)
    sf_m = (s_off * e_mask_full).astype(c_dt)

    active_flat = jnp.diagonal(n_mask_full, axis1=-2, axis2=-1).reshape((m_tot,)) > 0.5
    m_act = jnp.maximum(jnp.sum(active_flat.astype(r_dt)), one)

    shifts = graph.cell_shifts.astype(r_dt)
    k_r = k_points.astype(r_dt)
    angles = (2.0 * jnp.pi) * (k_r @ shifts.T)  # (K, E)
    phases = (jnp.cos(angles) + 1.0j * jnp.sin(angles)).astype(c_dt)
    phases = phases * graph.edge_mask[None, :].astype(r_dt)

    idx_n = jnp.arange(n_nodes, dtype=jnp.int32)
    src = graph.edge_src
    dst = graph.edge_dst

    def _assemble_bloch(on_blk: Array, off_blk: Array) -> Array:
        blk = jnp.zeros((n_k, n_nodes, n_nodes, d_orb, d_orb), dtype=c_dt)
        blk = blk.at[:, idx_n, idx_n, :, :].set(on_blk[None, :, :, :])
        blk = blk.at[:, src, dst, :, :].add(phases[:, :, None, None] * off_blk[None, :, :, :])
        mat = blk.transpose(0, 1, 3, 2, 4).reshape((n_k, m_tot, m_tot))
        return 0.5 * (mat + jnp.conj(jnp.swapaxes(mat, -1, -2)))

    dh_k = _assemble_bloch(dh_on, dh_off)
    s_k = _assemble_bloch(so_m, sf_m)

    # Set unit diagonal on inactive/padded orbital slots so `eigh(S(k))` stays strictly well-posed
    inactive_diag = jnp.diag((~active_flat).astype(r_dt)).astype(c_dt)
    s_k_reg = jax.lax.stop_gradient(s_k + inactive_diag[None, :, :])

    s_vals, s_vecs = jnp.linalg.eigh(s_k_reg)
    inv_sqrt = jnp.where(
        s_vals > jnp.asarray(s_cut, dtype=r_dt),
        jax.lax.rsqrt(jnp.maximum(s_vals, jnp.asarray(s_floor, dtype=r_dt))),
        jnp.zeros_like(s_vals),
    )
    w_mat = jax.lax.stop_gradient(
        jnp.einsum("kij,kj,klj->kil", s_vecs, inv_sqrt.astype(c_dt), jnp.conj(s_vecs))
    )

    dh_w = w_mat @ dh_k @ jnp.conj(jnp.swapaxes(w_mat, -1, -2))
    frob2 = jnp.sum(jnp.real(dh_w * jnp.conj(dh_w)), axis=(-2, -1)) / m_act
    rms_ev = jnp.sqrt(jnp.maximum(frob2, jnp.zeros_like(frob2)) + jnp.asarray(1.0e-8, dtype=r_dt))
    return jnp.mean(rms_ev).astype(r_dt)


def hamiltonian_loss(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    target_onsite: Array,
    target_offsite: Array,
    huber_delta: float = 0.05,
    mae_weight: float = 0.35,
    onsite_loss_weight: float = 0.0,
    gauge_align_overlap: bool = False,
    soc_loss_weight: float = 0.0,
    spectral_loss_weight: float = 0.0,
    spectral_k_points: Array | None = None,
    spectral_s_floor: float = 1.0e-4,
    spectral_s_cut: float = 1.0e-5,
) -> tuple[Array, tuple[Array, Array]]:
    """Masked Huber + L1 Hamiltonian block loss over valid (non-padded) nodes and edges."""
    pred_on, pred_off = model(graph)

    n_mask = graph.node_mask[:, None, None].astype(jnp.real(pred_on).dtype)
    e_mask = graph.edge_mask[:, None, None].astype(jnp.real(pred_off).dtype)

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
        n_mask_full = n_mask * on_orb.astype(n_mask.dtype)
        e_mask_full = e_mask * off_orb.astype(e_mask.dtype)
    else:
        n_mask_full = jnp.broadcast_to(n_mask, pred_on.shape)
        e_mask_full = jnp.broadcast_to(e_mask, pred_off.shape)

    raw_on = pred_on - target_onsite
    raw_off = pred_off - target_offsite
    if gauge_align_overlap and graph.s_onsite is not None and graph.s_offsite is not None:
        c_shift = optimal_overlap_gauge_shift(
            raw_on,
            raw_off,
            graph.s_onsite.astype(pred_on.dtype),
            graph.s_offsite.astype(pred_off.dtype),
            n_mask_full,
            e_mask_full,
        )
        raw_on = raw_on - c_shift.astype(pred_on.dtype) * graph.s_onsite.astype(pred_on.dtype)
        raw_off = raw_off - c_shift.astype(pred_off.dtype) * graph.s_offsite.astype(pred_off.dtype)

    diff_on = jnp.abs(raw_on) * n_mask_full
    diff_off = jnp.abs(raw_off) * e_mask_full

    r_dt = n_mask.dtype
    n_valid_entries = jnp.maximum(jnp.sum(n_mask_full), jnp.ones((), dtype=r_dt))
    e_valid_entries = jnp.maximum(jnp.sum(e_mask_full), jnp.ones((), dtype=r_dt))
    tot_entries = n_valid_entries + e_valid_entries

    huber_on = optax.huber_loss(diff_on, delta=huber_delta) * n_mask_full
    huber_off = optax.huber_loss(diff_off, delta=huber_delta) * e_mask_full

    delta_arr = jnp.asarray(huber_delta, dtype=r_dt)
    w_mae = jnp.asarray(mae_weight, dtype=r_dt)
    one = jnp.ones((), dtype=r_dt)

    mae_on = jnp.sum(diff_on) / n_valid_entries
    mae_off = jnp.sum(diff_off) / e_valid_entries

    if onsite_loss_weight > 0.0:
        loss_huber_on = jnp.sum(huber_on) / (n_valid_entries * delta_arr)
        loss_huber_off = jnp.sum(huber_off) / (e_valid_entries * delta_arr)
        loss_on = (one - w_mae) * loss_huber_on + w_mae * mae_on
        loss_off = (one - w_mae) * loss_huber_off + w_mae * mae_off
        w_on = jnp.asarray(onsite_loss_weight, dtype=r_dt)
        total_loss = (w_on * loss_on + loss_off) / (w_on + one)
    else:
        loss_huber = (jnp.sum(huber_on) + jnp.sum(huber_off)) / (tot_entries * delta_arr)
        mae_all = (jnp.sum(diff_on) + jnp.sum(diff_off)) / tot_entries
        total_loss = (one - w_mae) * loss_huber + w_mae * mae_all

    if model.config.spinful_soc and soc_loss_weight > 0.0:
        # Scale-balanced supervision on l_s = 1 spin-orbit coupling channels
        d_sp_max = model.config.max_orbital_dim // 2
        if model.config.is_heterogeneous_basis:
            sp_d_arr = jnp.asarray(model.config.species_spatial_dims, dtype=jnp.int32)
            node_ds = sp_d_arr[graph.species_idx]
            idx_sp = jnp.arange(d_sp_max, dtype=jnp.int32)
            on_sp = (idx_sp[None, :, None] < node_ds[:, None, None]) & (
                idx_sp[None, None, :] < node_ds[:, None, None]
            )
            off_sp = (idx_sp[None, :, None] < node_ds[graph.edge_src][:, None, None]) & (
                idx_sp[None, None, :] < node_ds[graph.edge_dst][:, None, None]
            )
            # Repack packed [:2*d_i, :2*d_j] blocks into uniform 2x2 [d_sp_max, d_sp_max] quadrants
            def _unpack_quad(blk: Array, dr: Array, dc: Array) -> Array:
                b_n = blk.shape[0]
                ar_b = jnp.arange(b_n, dtype=jnp.int32)
                idx_q = jnp.arange(d_sp_max, dtype=jnp.int32)[None, :]
                r_dn = jnp.clip(dr[:, None] + idx_q, 0, 2 * d_sp_max - 1)
                c_dn = jnp.clip(dc[:, None] + idx_q, 0, 2 * d_sp_max - 1)
                r_up = jnp.clip(idx_q, 0, 2 * d_sp_max - 1)
                c_up = jnp.clip(idx_q, 0, 2 * d_sp_max - 1)
                uu = blk[ar_b[:, None, None], r_up[:, :, None], c_up[:, None, :]]
                ud = blk[ar_b[:, None, None], r_up[:, :, None], c_dn[:, None, :]]
                du = blk[ar_b[:, None, None], r_dn[:, :, None], c_up[:, None, :]]
                dd = blk[ar_b[:, None, None], r_dn[:, :, None], c_dn[:, None, :]]
                return jnp.concatenate(
                    [jnp.concatenate([uu, ud], axis=-1), jnp.concatenate([du, dd], axis=-1)],
                    axis=-2,
                )

            raw_on_q = _unpack_quad(raw_on, node_ds, node_ds)
            raw_off_q = _unpack_quad(raw_off, node_ds[graph.edge_src], node_ds[graph.edge_dst])
            n_sp_m = (n_mask * on_sp.astype(r_dt))[:, None, :, :]
            e_sp_m = (e_mask * off_sp.astype(r_dt))[:, None, :, :]
        else:
            raw_on_q = raw_on
            raw_off_q = raw_off
            n_sp_m = jnp.broadcast_to(n_mask[:, None, :, :], (raw_on.shape[0], 3, d_sp_max, d_sp_max))
            e_sp_m = jnp.broadcast_to(e_mask[:, None, :, :], (raw_off.shape[0], 3, d_sp_max, d_sp_max))

        dec_on = SpinorSOCConverter.decompose_spin_block(raw_on_q)
        dec_off = SpinorSOCConverter.decompose_spin_block(raw_off_q)
        soc_on = jnp.abs(dec_on["ls1_t_even"]) + (
            jnp.abs(dec_on["ls1_t_odd"]) if model.config.magnetic else 0.0
        )
        soc_off = jnp.abs(dec_off["ls1_t_even"]) + (
            jnp.abs(dec_off["ls1_t_odd"]) if model.config.magnetic else 0.0
        )
        soc_tot_m = jnp.maximum(
            jnp.sum(jnp.broadcast_to(n_sp_m, soc_on.shape))
            + jnp.sum(jnp.broadcast_to(e_sp_m, soc_off.shape)),
            one,
        )
        soc_mae = (jnp.sum(soc_on * n_sp_m) + jnp.sum(soc_off * e_sp_m)) / soc_tot_m
        total_loss = total_loss + jnp.asarray(soc_loss_weight, dtype=r_dt) * soc_mae

    if (
        spectral_loss_weight > 0.0
        and spectral_k_points is not None
        and graph.s_onsite is not None
        and graph.s_offsite is not None
    ):
        spec_rms = lowdin_whitened_kspace_loss(
            raw_on,
            raw_off,
            graph.s_onsite.astype(pred_on.dtype),
            graph.s_offsite.astype(pred_off.dtype),
            n_mask_full,
            e_mask_full,
            graph,
            spectral_k_points,
            s_floor=spectral_s_floor,
            s_cut=spectral_s_cut,
        )
        total_loss = total_loss + jnp.asarray(spectral_loss_weight, dtype=r_dt) * spec_rms

    return total_loss, (mae_on, mae_off)


def batched_hamiltonian_loss(
    model: GenerativeHModel,
    batched_graph: PeriodicCrystalGraph,
    batched_onsite: Array,
    batched_offsite: Array,
    sample_weights: Array,
    huber_delta: float = 0.05,
    mae_weight: float = 0.35,
    onsite_loss_weight: float = 0.0,
    gauge_align_overlap: bool = False,
    soc_loss_weight: float = 0.0,
    spectral_loss_weight: float = 0.0,
    spectral_k_points: Array | None = None,
    spectral_s_floor: float = 1.0e-4,
    spectral_s_cut: float = 1.0e-5,
) -> tuple[Array, tuple[Array, Array]]:
    """Vectorized `jax.vmap` mini-batch loss normalized over valid (non-dummy) batch items."""
    losses, (maes_on, maes_off) = jax.vmap(
        hamiltonian_loss,
        in_axes=(None, 0, 0, 0, None, None, None, None, None, None, None, None, None),
    )(
        model,
        batched_graph,
        batched_onsite,
        batched_offsite,
        huber_delta,
        mae_weight,
        onsite_loss_weight,
        gauge_align_overlap,
        soc_loss_weight,
        spectral_loss_weight,
        spectral_k_points,
        spectral_s_floor,
        spectral_s_cut,
    )
    w = sample_weights.astype(losses.dtype)
    denom = jnp.maximum(jnp.sum(w), jnp.ones((), dtype=losses.dtype))
    return (
        jnp.sum(losses * w) / denom,
        (jnp.sum(maes_on * w) / denom, jnp.sum(maes_off * w) / denom),
    )


def _make_zero_masked_item(
    template: tuple[PeriodicCrystalGraph, Array, Array],
) -> tuple[PeriodicCrystalGraph, Array, Array]:
    """Create a zero-masked dummy sample matching `template`'s static shapes for tail batches."""
    g, y_on, y_off = template
    g_zero = eqx.tree_at(
        lambda x: (x.node_mask, x.edge_mask, x.magnetic_moments),
        g,
        (
            jnp.zeros_like(g.node_mask),
            jnp.zeros_like(g.edge_mask),
            jnp.zeros_like(g.magnetic_moments),
        ),
    )
    if g_zero.k_mask is not None:
        g_zero = eqx.tree_at(lambda x: x.k_mask, g_zero, jnp.zeros_like(g_zero.k_mask))
    return g_zero, jnp.zeros_like(y_on), jnp.zeros_like(y_off)


def predict_sample(
    model: GenerativeHModel,
    sample: AbacusSample,
    *,
    jit_eval_fn=None,
    buckets: Sequence[tuple[int, int]] | None = None,
    max_nodes: int | None = None,
    max_edges: int | None = None,
    padded_graph: PeriodicCrystalGraph | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict unpadded `(pred_onsite, pred_offsite)` numpy arrays for one crystal sample."""
    n_real = sample.h_onsite.shape[0]
    e_real = sample.h_offsite.shape[0]
    lr_k_cut = model.config.lr_k_cutoff if model.config.long_range else None
    max_k = (
        _aligned_max_k(sample.structure.lattice, model.config.lr_k_cutoff)
        if model.config.long_range
        else None
    )
    m_dt = model.node_species_emb.dtype

    if jit_eval_fn is not None:
        d_orb_m = model.config.max_orbital_dim
        if padded_graph is not None:
            p_graph = padded_graph
        elif buckets is not None:
            bn, be = select_shape_bucket(buckets, n_real, e_real)
            p_graph, _, _ = sample.padded_for_training(
                bn,
                be,
                model.config.cutoff,
                dtype=m_dt,
                max_orb_dim=d_orb_m,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        elif max_nodes is not None and max_edges is not None:
            p_graph, _, _ = sample.padded_for_training(
                max_nodes,
                max_edges,
                model.config.cutoff,
                dtype=m_dt,
                max_orb_dim=d_orb_m,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        else:
            p_graph, _, _ = sample.padded_for_training(
                n_real,
                e_real,
                model.config.cutoff,
                dtype=m_dt,
                max_orb_dim=d_orb_m,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        pred_on_p, pred_off_p = jit_eval_fn(model, p_graph)
        return np.asarray(pred_on_p)[:n_real], np.asarray(pred_off_p)[:e_real]

    g_eager = sample.graph
    d_orb_m = model.config.max_orbital_dim
    d_cur = int(sample.s_onsite.shape[-1])
    if (
        g_eager.s_onsite is None
        or g_eager.s_offsite is None
        or int(g_eager.s_onsite.shape[-1]) != d_orb_m
    ):
        d_pad = max(0, d_orb_m - d_cur)
        s_on_a = (
            np.pad(sample.s_onsite, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0)
            if d_pad > 0
            else sample.s_onsite
        )
        s_off_a = (
            np.pad(sample.s_offsite, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0)
            if d_pad > 0
            else sample.s_offsite
        )
        g_eager = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            g_eager,
            (
                _cast_overlap_array(s_on_a, m_dt),
                _cast_overlap_array(s_off_a, m_dt),
            ),
            is_leaf=lambda x: x is None,
        )
    pred_on_j, pred_off_j = model(g_eager)
    return np.asarray(pred_on_j), np.asarray(pred_off_j)


def predict_hamiltonian_blocks(
    model: GenerativeHModel,
    sample: AbacusSample,
    *,
    gauge_align_to_reference: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Predict crystal Hamiltonian blocks `(h_onsite, h_offsite)` trimmed to `sample`'s orbital width.

    When `gauge_align_to_reference=True`, removes the optimal overlap-proportional constant energy
    reference offset `c_H * S` against `sample.h_onsite / h_offsite` and returns `c_H` (in eV).
    """
    pred_on_full, pred_off_full = predict_sample(model, sample)
    d_loc = int(sample.h_onsite.shape[-1])
    h_on = np.asarray(pred_on_full[:, :d_loc, :d_loc])
    h_off = np.asarray(pred_off_full[:, :d_loc, :d_loc])

    gauge_shift_ev = 0.0
    if gauge_align_to_reference:
        spin_fac = 2 if sample.spinful else 1
        site_norbs = [
            spin_fac * sum(2 * l + 1 for l in sample.element_orbitals[int(z)])
            for z in sample.structure.atomic_numbers
        ]
        n_atoms = len(site_norbs)
        n_edges = int(sample.h_offsite.shape[0])
        src_np = np.asarray(sample.graph.edge_src, dtype=np.int32)
        dst_np = np.asarray(sample.graph.edge_dst, dtype=np.int32)

        mask_on = np.zeros((n_atoms, d_loc, d_loc), dtype=np.float64)
        for ia, di in enumerate(site_norbs):
            mask_on[ia, :di, :di] = 1.0
        mask_off = np.zeros((n_edges, d_loc, d_loc), dtype=np.float64)
        for e in range(n_edges):
            mask_off[e, : site_norbs[src_np[e]], : site_norbs[dst_np[e]]] = 1.0

        c_arr = optimal_overlap_gauge_shift(
            jnp.asarray(h_on - sample.h_onsite),
            jnp.asarray(h_off - sample.h_offsite),
            jnp.asarray(sample.s_onsite),
            jnp.asarray(sample.s_offsite),
            jnp.asarray(mask_on),
            jnp.asarray(mask_off),
        )
        gauge_shift_ev = float(c_arr)
        h_on = h_on - gauge_shift_ev * np.asarray(sample.s_onsite)
        h_off = h_off - gauge_shift_ev * np.asarray(sample.s_offsite)

    return h_on, h_off, gauge_shift_ev


def evaluate_samples(
    model: GenerativeHModel,
    samples: Sequence[AbacusSample],
    *,
    jit_eval_fn=None,
    buckets: Sequence[tuple[int, int]] | None = None,
    max_nodes: int | None = None,
    max_edges: int | None = None,
    padded_graphs: Sequence[PeriodicCrystalGraph] | None = None,
    gauge_align_overlap: bool = False,
) -> EvaluationMetrics:
    """Compute exact unpadded on-site, off-site, overall MAE/RMSE, and max error (in meV)."""
    abs_on_list: list[np.ndarray] = []
    abs_off_list: list[np.ndarray] = []
    sq_all_list: list[np.ndarray] = []

    for idx, s in enumerate(samples):
        p_g = padded_graphs[idx] if padded_graphs is not None else None
        pred_on, pred_off = predict_sample(
            model,
            s,
            jit_eval_fn=jit_eval_fn,
            buckets=buckets,
            max_nodes=max_nodes,
            max_edges=max_edges,
            padded_graph=p_g,
        )
        d_s = int(s.h_onsite.shape[-1])
        raw_on = pred_on[:, :d_s, :d_s] - s.h_onsite
        raw_off = pred_off[:, :d_s, :d_s] - s.h_offsite

        if gauge_align_overlap:
            if model.config.is_heterogeneous_basis:
                spin_fac = 2 if s.spinful else 1
                site_d = [
                    spin_fac * sum(2 * l + 1 for l in s.element_orbitals[int(z)])
                    for z in s.structure.atomic_numbers
                ]
                num, den = 0.0, 1e-12
                for ia, di in enumerate(site_d):
                    s_sub = s.s_onsite[ia, :di, :di]
                    d_sub = raw_on[ia, :di, :di]
                    num += float(np.sum(np.real(np.conj(s_sub) * d_sub)))
                    den += float(np.sum(np.abs(s_sub) ** 2))
                src_np = np.asarray(s.graph.edge_src)
                dst_np = np.asarray(s.graph.edge_dst)
                for e_i in range(len(src_np)):
                    di, dj = site_d[int(src_np[e_i])], site_d[int(dst_np[e_i])]
                    s_sub = s.s_offsite[e_i, :di, :dj]
                    d_sub = raw_off[e_i, :di, :dj]
                    num += float(np.sum(np.real(np.conj(s_sub) * d_sub)))
                    den += float(np.sum(np.abs(s_sub) ** 2))
                c_shift = num / den
            else:
                num = float(np.sum(np.real(np.conj(s.s_onsite) * raw_on))) + float(
                    np.sum(np.real(np.conj(s.s_offsite) * raw_off))
                )
                den = (
                    float(np.sum(np.abs(s.s_onsite) ** 2))
                    + float(np.sum(np.abs(s.s_offsite) ** 2))
                    + 1e-12
                )
                c_shift = num / den
            raw_on = raw_on - c_shift * s.s_onsite
            raw_off = raw_off - c_shift * s.s_offsite

        err_on = np.abs(raw_on)
        err_off = np.abs(raw_off)
        if model.config.is_heterogeneous_basis:
            spin_fac = 2 if s.spinful else 1
            site_d = [
                spin_fac * sum(2 * l + 1 for l in s.element_orbitals[int(z)])
                for z in s.structure.atomic_numbers
            ]
            for ia, di in enumerate(site_d):
                sub_on = err_on[ia, :di, :di].reshape(-1)
                abs_on_list.append(sub_on)
                sq_all_list.append(sub_on**2)
            src_np = np.asarray(s.graph.edge_src)
            dst_np = np.asarray(s.graph.edge_dst)
            for e_i in range(len(src_np)):
                di, dj = site_d[int(src_np[e_i])], site_d[int(dst_np[e_i])]
                sub_off = err_off[e_i, :di, :dj].reshape(-1)
                abs_off_list.append(sub_off)
                sq_all_list.append(sub_off**2)
        else:
            abs_on_list.append(err_on.reshape(-1))
            abs_off_list.append(err_off.reshape(-1))
            sq_all_list.append((err_on**2).reshape(-1))
            sq_all_list.append((err_off**2).reshape(-1))

    all_on = np.concatenate(abs_on_list)
    all_off = np.concatenate(abs_off_list)
    all_abs = np.concatenate([all_on, all_off])
    all_sq = np.concatenate(sq_all_list)

    return EvaluationMetrics(
        onsite_mae_mev=float(np.mean(all_on) * 1e3),
        offsite_mae_mev=float(np.mean(all_off) * 1e3),
        overall_mae_mev=float(np.mean(all_abs) * 1e3),
        overall_rmse_mev=float(np.sqrt(np.mean(all_sq)) * 1e3),
        max_error_mev=float(np.max(all_abs) * 1e3),
    )


def evaluate_species_pairs(
    model: GenerativeHModel,
    samples: Sequence[AbacusSample],
    *,
    jit_eval_fn=None,
    buckets: Sequence[tuple[int, int]] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-species-pair (`Z_i-Z_j`) MAE and max absolute error (in meV)."""
    pair_errs: dict[str, list[np.ndarray]] = {}
    pair_on_errs: dict[str, list[np.ndarray]] = {}
    pair_off_errs: dict[str, list[np.ndarray]] = {}

    for s in samples:
        pred_on, pred_off = predict_sample(model, s, jit_eval_fn=jit_eval_fn, buckets=buckets)
        zs = s.structure.atomic_numbers
        spin_fac = 2 if s.spinful else 1
        dim_by_z = {
            int(z): spin_fac * sum(2 * l + 1 for l in ls) for z, ls in s.element_orbitals.items()
        }
        d_s = int(s.h_onsite.shape[-1])
        err_on = np.abs(pred_on[:, :d_s, :d_s] - s.h_onsite)
        err_off = np.abs(pred_off[:, :d_s, :d_s] - s.h_offsite)

        for ia, zi in enumerate(zs):
            di = dim_by_z[int(zi)]
            key = f"{int(zi)}-{int(zi)}"
            flat = err_on[ia, :di, :di].reshape(-1)
            pair_errs.setdefault(key, []).append(flat)
            pair_on_errs.setdefault(key, []).append(flat)

        src = np.asarray(s.graph.edge_src)
        dst = np.asarray(s.graph.edge_dst)
        z_src = zs[src]
        z_dst = zs[dst]
        for zi in np.unique(zs):
            di = dim_by_z[int(zi)]
            for zj in np.unique(zs):
                dj = dim_by_z[int(zj)]
                sel = (z_src == zi) & (z_dst == zj)
                if not np.any(sel):
                    continue
                key = f"{int(zi)}-{int(zj)}"
                flat = err_off[sel, :di, :dj].reshape(-1)
                pair_errs.setdefault(key, []).append(flat)
                pair_off_errs.setdefault(key, []).append(flat)

    report: dict[str, dict[str, float]] = {}
    for key in sorted(pair_errs):
        all_e = np.concatenate(pair_errs[key])
        rec: dict[str, float] = {
            "overall_mae_mev": float(np.mean(all_e) * 1e3),
            "max_error_mev": float(np.max(all_e) * 1e3),
        }
        if key in pair_on_errs:
            on_e = np.concatenate(pair_on_errs[key])
            rec["onsite_mae_mev"] = float(np.mean(on_e) * 1e3)
        if key in pair_off_errs:
            off_e = np.concatenate(pair_off_errs[key])
            rec["offsite_mae_mev"] = float(np.mean(off_e) * 1e3)
        report[key] = rec
    return report


def train_generative_h(
    model: GenerativeHModel,
    train_samples: Sequence[AbacusSample],
    val_samples: Sequence[AbacusSample],
    train_cfg: TrainConfig,
) -> tuple[GenerativeHModel, list[dict[str, float]]]:
    """Train `GenerativeHModel` with bucketed `jax.vmap` mini-batching and AdamW."""
    if not train_samples:
        raise ValueError("train_samples cannot be empty.")

    if train_cfg.init_onsite_bias:
        mean_onsite = compute_species_mean_onsite(
            train_samples,
            model.config.species_table,
            species_spatial_dims=model.config.species_spatial_dims,
        )
        model = model.with_onsite_trace_init(mean_onsite)

    all_pool = list(train_samples) + list(val_samples)
    buckets = compute_shape_buckets(all_pool, num_buckets=train_cfg.num_buckets)
    cutoff = model.config.cutoff
    m_dtype = model.node_species_emb.dtype
    req_batch_size = max(1, int(train_cfg.batch_size))
    lr_k_cut = model.config.lr_k_cutoff if model.config.long_range else None

    bucket_max_k: dict[tuple[int, int], int | None] = {b: None for b in buckets}
    if model.config.long_range:
        max_k_raw: dict[tuple[int, int], int] = {b: 1 for b in buckets}
        for s in all_pool:
            b_key = select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0])
            mk = int(
                enumerate_reciprocal_half_space(
                    s.structure.lattice, model.config.lr_k_cutoff
                ).shape[0]
            )
            max_k_raw[b_key] = max(max_k_raw.get(b_key, 1), mk, 1)
        for b_key, mk in max_k_raw.items():
            bucket_max_k[b_key] = mk

    bucket_groups: dict[tuple[int, int], list[tuple[PeriodicCrystalGraph, Array, Array]]] = {}
    d_orb_m = model.config.max_orbital_dim
    for s in train_samples:
        b_key = select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0])
        bucket_groups.setdefault(b_key, []).append(
            s.padded_for_training(
                b_key[0],
                b_key[1],
                cutoff,
                dtype=m_dtype,
                max_orb_dim=d_orb_m,
                lr_k_cutoff=lr_k_cut,
                max_k=bucket_max_k.get(b_key),
            )
        )

    eval_pool = val_samples if val_samples else train_samples
    padded_val_graphs = []
    for s in eval_pool:
        b_key = select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0])
        pg, _, _ = s.padded_for_training(
            b_key[0],
            b_key[1],
            cutoff,
            dtype=m_dtype,
            max_orb_dim=d_orb_m,
            lr_k_cutoff=lr_k_cut,
            max_k=bucket_max_k.get(b_key),
        )
        padded_val_graphs.append(pg)

    steps_per_epoch = sum(
        (len(items) + min(req_batch_size, len(items)) - 1) // min(req_batch_size, len(items))
        for items in bucket_groups.values()
    )
    print(
        f"Static shape buckets ({len(buckets)}, batch_size<={req_batch_size}, "
        f"steps/epoch={steps_per_epoch}): "
        + ", ".join(f"(N<={bn}, E<={be})" for bn, be in buckets),
        flush=True,
    )

    total_steps = max(train_cfg.epochs * steps_per_epoch, 10)
    warmup_steps = min(max(steps_per_epoch * train_cfg.warmup_epochs, 5), max(total_steps // 5, 1))

    use_plateau = train_cfg.scheduler == "plateau"
    if use_plateau:
        current_lr = float(train_cfg.learning_rate)
        optimizer = optax.chain(
            optax.clip_by_global_norm(train_cfg.grad_clip_norm),
            optax.inject_hyperparams(optax.adamw)(
                learning_rate=jnp.asarray(current_lr, dtype=jnp.float64),
                weight_decay=train_cfg.weight_decay,
            ),
        )
        schedule_fn = None
    else:
        schedule_fn = optax.warmup_cosine_decay_schedule(
            init_value=train_cfg.learning_rate * 0.1,
            peak_value=train_cfg.learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=train_cfg.min_learning_rate,
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(train_cfg.grad_clip_norm),
            optax.adamw(learning_rate=schedule_fn, weight_decay=train_cfg.weight_decay),
        )
        current_lr = float(train_cfg.learning_rate)

    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def _batched_train_step(
        m: GenerativeHModel,
        state: optax.OptState,
        b_g: PeriodicCrystalGraph,
        b_yon: Array,
        b_yoff: Array,
        b_weights: Array,
    ) -> tuple[GenerativeHModel, optax.OptState, Array, Array, Array]:
        (loss_val, (mae_on, mae_off)), grads = eqx.filter_value_and_grad(
            batched_hamiltonian_loss, has_aux=True
        )(
            m,
            b_g,
            b_yon,
            b_yoff,
            b_weights,
            train_cfg.huber_delta,
            train_cfg.mae_loss_weight,
            train_cfg.onsite_loss_weight,
            train_cfg.gauge_align_overlap,
            train_cfg.soc_loss_weight,
        )
        updates, new_state = optimizer.update(grads, state, eqx.filter(m, eqx.is_inexact_array))
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_state, loss_val, mae_on, mae_off

    @eqx.filter_jit
    def _eval_forward(m: GenerativeHModel, g: PeriodicCrystalGraph) -> tuple[Array, Array]:
        return m(g)

    def _set_plateau_lr(state: optax.OptState, lr_val: float) -> optax.OptState:
        state_list = list(state)
        hp = dict(state_list[1].hyperparams)
        hp["learning_rate"] = jnp.asarray(lr_val, dtype=jnp.float64)
        state_list[1] = state_list[1]._replace(hyperparams=hp)
        return tuple(state_list)

    dummy_by_bucket = {
        b_key: _make_zero_masked_item(items[0]) for b_key, items in bucket_groups.items()
    }

    rng = np.random.default_rng(train_cfg.seed)
    best_model = model
    best_val_mae = float("inf")
    plateau_ref_mae = float("inf")
    bad_evals = 0
    step_count = 0
    history: list[dict[str, float]] = []
    t_start = time.time()

    ckpt_path = Path(train_cfg.checkpoint_path) if train_cfg.checkpoint_path is not None else None
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, train_cfg.epochs + 1):
        if use_plateau and epoch <= train_cfg.warmup_epochs:
            warm_frac = 0.1 + 0.9 * (epoch / max(train_cfg.warmup_epochs, 1))
            opt_state = _set_plateau_lr(opt_state, current_lr * warm_frac)
        elif use_plateau and epoch == train_cfg.warmup_epochs + 1:
            opt_state = _set_plateau_lr(opt_state, current_lr)

        epoch_batches: list[tuple[PeriodicCrystalGraph, Array, Array, Array, float]] = []
        for b_key, items in bucket_groups.items():
            eff_b = min(req_batch_size, len(items))
            perm = rng.permutation(len(items))
            dummy_item = dummy_by_bucket[b_key]
            for start in range(0, len(items), eff_b):
                sel = perm[start : start + eff_b]
                real_count = len(sel)
                chunk = [items[int(i)] for i in sel]
                weights = [1.0] * real_count
                while len(chunk) < eff_b:
                    chunk.append(dummy_item)
                    weights.append(0.0)
                b_g = jax.tree_util.tree_map(
                    lambda *xs: jnp.stack(xs, axis=0), *(c[0] for c in chunk)
                )
                b_yon = jnp.stack([c[1] for c in chunk], axis=0)
                b_yoff = jnp.stack([c[2] for c in chunk], axis=0)
                b_w = jnp.asarray(weights, dtype=jnp.float32)
                epoch_batches.append((b_g, b_yon, b_yoff, b_w, float(real_count)))

        batch_order = rng.permutation(len(epoch_batches))
        ep_loss_sum, ep_on_sum, ep_off_sum, ep_weight_sum = 0.0, 0.0, 0.0, 0.0
        for b_idx in batch_order:
            b_g, b_yon, b_yoff, b_w, n_real_in_batch = epoch_batches[int(b_idx)]
            model, opt_state, l_val, m_on, m_off = _batched_train_step(
                model, opt_state, b_g, b_yon, b_yoff, b_w
            )
            step_count += 1
            ep_loss_sum += float(l_val) * n_real_in_batch
            ep_on_sum += float(m_on) * 1e3 * n_real_in_batch
            ep_off_sum += float(m_off) * 1e3 * n_real_in_batch
            ep_weight_sum += n_real_in_batch

        if epoch == 1 or epoch % train_cfg.log_every == 0 or epoch == train_cfg.epochs:
            val_metrics = evaluate_samples(
                model,
                eval_pool,
                jit_eval_fn=_eval_forward,
                padded_graphs=padded_val_graphs,
                gauge_align_overlap=train_cfg.gauge_align_overlap,
            )
            if val_metrics.overall_mae_mev < best_val_mae:
                best_val_mae = val_metrics.overall_mae_mev
                best_model = model
                if ckpt_path is not None:
                    eqx.tree_serialise_leaves(ckpt_path, best_model)

            if use_plateau and epoch > train_cfg.warmup_epochs:
                if val_metrics.overall_mae_mev < plateau_ref_mae * (
                    1.0 - train_cfg.lr_min_rel_delta
                ):
                    plateau_ref_mae = val_metrics.overall_mae_mev
                    bad_evals = 0
                else:
                    bad_evals += 1
                    if bad_evals >= train_cfg.lr_patience:
                        new_lr = max(
                            current_lr * train_cfg.lr_factor, float(train_cfg.min_learning_rate)
                        )
                        if new_lr < current_lr - 1e-12:
                            print(
                                f"  [ReduceLROnPlateau] epoch={epoch}: "
                                f"val_MAE={val_metrics.overall_mae_mev:.4f} meV (ref={plateau_ref_mae:.4f}) "
                                f"-> lr {current_lr:.3e} -> {new_lr:.3e}",
                                flush=True,
                            )
                            current_lr = new_lr
                            opt_state = _set_plateau_lr(opt_state, current_lr)
                        bad_evals = 0

            effective_lr = (
                current_lr
                if use_plateau
                else float(schedule_fn(step_count))
                if schedule_fn is not None
                else current_lr
            )
            denom_w = max(ep_weight_sum, 1.0)
            rec = {
                "epoch": float(epoch),
                "lr": effective_lr,
                "train_loss": ep_loss_sum / denom_w,
                "train_onsite_mae_mev": ep_on_sum / denom_w,
                "train_offsite_mae_mev": ep_off_sum / denom_w,
                "val_overall_mae_mev": val_metrics.overall_mae_mev,
                "val_onsite_mae_mev": val_metrics.onsite_mae_mev,
                "val_offsite_mae_mev": val_metrics.offsite_mae_mev,
                "val_max_error_mev": val_metrics.max_error_mev,
                "elapsed_sec": time.time() - t_start,
            }
            history.append(rec)
            print(
                f"[Epoch {epoch:03d}/{train_cfg.epochs:03d}] "
                f"lr={effective_lr:.2e} | "
                f"train_on={rec['train_onsite_mae_mev']:.3f} meV | "
                f"train_off={rec['train_offsite_mae_mev']:.3f} meV | "
                f"val_MAE={rec['val_overall_mae_mev']:.3f} meV "
                f"(on={rec['val_onsite_mae_mev']:.3f}, off={rec['val_offsite_mae_mev']:.3f}, "
                f"best={best_val_mae:.3f}) [{rec['elapsed_sec']:.1f}s]",
                flush=True,
            )

    return best_model, history


def _config_to_json_dict(cfg: GenerativeHConfig, dtype: jnp.dtype) -> dict:
    raw = dataclasses.asdict(cfg)
    raw["dtype"] = "float32" if jnp.dtype(dtype) == jnp.float32 else "float64"
    return raw


def _config_from_json_dict(raw: dict) -> tuple[GenerativeHConfig, jnp.dtype]:
    d = dict(raw)
    dt_str = str(d.pop("dtype", "float64"))
    dt = jnp.float32 if dt_str == "float32" else jnp.float64
    if d.get("shell_ls") is not None:
        d["shell_ls"] = tuple(int(x) for x in d["shell_ls"])
    if d.get("species_table") is not None:
        d["species_table"] = tuple(int(x) for x in d["species_table"])
    if d.get("species_shell_ls") is not None:
        d["species_shell_ls"] = tuple(tuple(int(x) for x in row) for row in d["species_shell_ls"])
    if d.get("super_basis_shells") is not None:
        d["super_basis_shells"] = tuple(int(x) for x in d["super_basis_shells"])
    if d.get("channels_by_l") is not None:
        d["channels_by_l"] = tuple(int(x) for x in d["channels_by_l"])
    return GenerativeHConfig(**d), dt


def cast_model_dtype(model: GenerativeHModel, target_dtype: jnp.dtype) -> GenerativeHModel:
    """Cast all floating-point leaves of `model` to `target_dtype` (`float32` or `float64`)."""
    t_dt = jnp.dtype(target_dtype)

    def _cast_leaf(x):
        if eqx.is_inexact_array(x):
            if jnp.iscomplexobj(x):
                c_dt = jnp.complex64 if t_dt == jnp.float32 else jnp.complex128
                return x.astype(c_dt)
            return x.astype(t_dt)
        return x

    return jax.tree_util.tree_map(_cast_leaf, model)


def save_model_checkpoint(model: GenerativeHModel, checkpoint_path: str | Path) -> Path:
    """Atomically save `model` weights (`.eqx`) and companion `.config.json` metadata."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt.with_name(ckpt.name + ".tmp")
    eqx.tree_serialise_leaves(tmp_ckpt, model)
    tmp_ckpt.replace(ckpt)

    cfg_path = ckpt.with_suffix(".config.json")
    cfg_dict = _config_to_json_dict(model.config, model.node_species_emb.dtype)
    tmp_cfg = cfg_path.with_name(cfg_path.name + ".tmp")
    tmp_cfg.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    tmp_cfg.replace(cfg_path)
    return ckpt


def load_model_checkpoint(
    checkpoint_path: str | Path,
    *,
    dtype: jnp.dtype | None = None,
) -> GenerativeHModel:
    """Load a self-describing `GenerativeHModel` checkpoint (`.eqx` + `.config.json`)."""
    ckpt = Path(checkpoint_path)
    cfg_path = ckpt.with_suffix(".config.json")
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Companion config metadata not found: {cfg_path}; pass explicit model skeleton to "
            f"eqx.tree_deserialise_leaves for legacy checkpoints."
        )
    cfg, saved_dt = _config_from_json_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    skeleton = eqx.filter_eval_shape(
        lambda k: GenerativeHModel(cfg, dtype=saved_dt, key=k),
        jax.random.PRNGKey(0),
    )
    loaded = eqx.tree_deserialise_leaves(ckpt, skeleton)
    if dtype is not None and jnp.dtype(dtype) != saved_dt:
        loaded = cast_model_dtype(loaded, jnp.dtype(dtype))
    return loaded


def _run_streaming_phase(
    model: GenerativeHModel,
    dataset: ShardedHamiltonianDataset,
    train_indices: list[int],
    val_indices: list[int],
    buckets: list[tuple[int, int]],
    train_cfg: TrainConfig,
    *,
    epochs: int,
    learning_rate: float,
    min_learning_rate: float,
    grad_accum_steps: int,
    ckpt_path: Path | None,
    phase_label: str,
) -> tuple[GenerativeHModel, list[dict[str, float]]]:
    cutoff = model.config.cutoff
    m_dtype = model.node_species_emb.dtype
    d_orb_m = model.config.max_orbital_dim
    req_batch_size = max(1, int(train_cfg.batch_size))
    accum_steps = max(1, int(grad_accum_steps))
    lr_k_cut = model.config.lr_k_cutoff if model.config.long_range else None

    bucket_index_groups: dict[tuple[int, int], list[int]] = {}
    for idx in train_indices:
        meta = dataset.manifest.samples[idx]
        b_key = select_shape_bucket(buckets, meta.n_atoms, meta.n_edges)
        bucket_index_groups.setdefault(b_key, []).append(idx)

    # Pre-plan max_k per bucket only when long_range=True
    bucket_max_k: dict[tuple[int, int], int | None] = {b: None for b in buckets}
    if model.config.long_range:
        max_k_raw: dict[tuple[int, int], int] = {b: 1 for b in buckets}
        for idx in train_indices + val_indices:
            meta = dataset.manifest.samples[idx]
            b_key = select_shape_bucket(buckets, meta.n_atoms, meta.n_edges)
            s_tmp = dataset.load_sample(idx, dtype=m_dtype)
            mk = int(
                enumerate_reciprocal_half_space(
                    s_tmp.structure.lattice, model.config.lr_k_cutoff
                ).shape[0]
            )
            max_k_raw[b_key] = max(max_k_raw.get(b_key, 1), mk, 1)
        for b_key, mk in max_k_raw.items():
            bucket_max_k[b_key] = mk

    micro_steps_per_epoch = sum(
        (len(idxs) + min(req_batch_size, len(idxs)) - 1) // min(req_batch_size, len(idxs))
        for idxs in bucket_index_groups.values()
    )
    opt_steps_per_epoch = max(1, (micro_steps_per_epoch + accum_steps - 1) // accum_steps)
    total_opt_steps = max(epochs * opt_steps_per_epoch, 10)
    warmup_steps = min(
        max(opt_steps_per_epoch * train_cfg.warmup_epochs, 5),
        max(total_opt_steps // 5, 1),
    )

    schedule_fn = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate * 0.1,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_opt_steps,
        end_value=min_learning_rate,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(train_cfg.grad_clip_norm),
        optax.adamw(learning_rate=schedule_fn, weight_decay=train_cfg.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    use_spectral = float(train_cfg.spectral_loss_weight) > 0.0
    n_spec_k = max(1, int(train_cfg.spectral_num_kpoints))
    _hs_k_pool = np.array(
        [
            [0.5, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.5],
            [1.0 / 3.0, 1.0 / 3.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    val_spec_k_jax = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.5, 0.5, 0.5],
        ],
        dtype=m_dtype,
    )

    @eqx.filter_jit
    def _micro_grad_fn(
        m: GenerativeHModel,
        b_g: PeriodicCrystalGraph,
        b_yon: Array,
        b_yoff: Array,
        b_weights: Array,
        k_pts: Array | None,
    ):
        (loss_val, (mae_on, mae_off)), grads = eqx.filter_value_and_grad(
            batched_hamiltonian_loss, has_aux=True
        )(
            m,
            b_g,
            b_yon,
            b_yoff,
            b_weights,
            train_cfg.huber_delta,
            train_cfg.mae_loss_weight,
            train_cfg.onsite_loss_weight,
            train_cfg.gauge_align_overlap,
            train_cfg.soc_loss_weight,
            train_cfg.spectral_loss_weight if use_spectral else 0.0,
            k_pts if use_spectral else None,
            train_cfg.spectral_s_floor,
            train_cfg.spectral_s_cut,
        )
        return loss_val, mae_on, mae_off, grads

    @eqx.filter_jit
    def _eval_whitened_rms_single(
        m: GenerativeHModel,
        g: PeriodicCrystalGraph,
        y_on: Array,
        y_off: Array,
    ) -> Array:
        pred_on, pred_off = m(g)
        r_dt = jnp.real(pred_on).dtype
        n_m = g.node_mask[:, None, None].astype(r_dt)
        e_m = g.edge_mask[:, None, None].astype(r_dt)
        if m.config.is_heterogeneous_basis:
            d_max = m.config.max_orbital_dim
            sp_dims = jnp.asarray(m.config.species_orbital_dims, dtype=jnp.int32)
            node_d = sp_dims[g.species_idx]
            idx_orb = jnp.arange(d_max, dtype=jnp.int32)
            on_orb = (idx_orb[None, :, None] < node_d[:, None, None]) & (
                idx_orb[None, None, :] < node_d[:, None, None]
            )
            off_orb = (idx_orb[None, :, None] < node_d[g.edge_src][:, None, None]) & (
                idx_orb[None, None, :] < node_d[g.edge_dst][:, None, None]
            )
            n_mf = n_m * on_orb.astype(r_dt)
            e_mf = e_m * off_orb.astype(r_dt)
        else:
            n_mf = jnp.broadcast_to(n_m, pred_on.shape)
            e_mf = jnp.broadcast_to(e_m, pred_off.shape)
        raw_on = pred_on - y_on
        raw_off = pred_off - y_off
        if train_cfg.gauge_align_overlap and g.s_onsite is not None and g.s_offsite is not None:
            c_sh = optimal_overlap_gauge_shift(
                raw_on,
                raw_off,
                g.s_onsite.astype(pred_on.dtype),
                g.s_offsite.astype(pred_off.dtype),
                n_mf,
                e_mf,
            )
            raw_on = raw_on - c_sh.astype(pred_on.dtype) * g.s_onsite.astype(pred_on.dtype)
            raw_off = raw_off - c_sh.astype(pred_off.dtype) * g.s_offsite.astype(pred_off.dtype)
        return lowdin_whitened_kspace_loss(
            raw_on,
            raw_off,
            g.s_onsite.astype(pred_on.dtype),
            g.s_offsite.astype(pred_off.dtype),
            n_mf,
            e_mf,
            g,
            val_spec_k_jax,
            s_floor=train_cfg.spectral_s_floor,
            s_cut=train_cfg.spectral_s_cut,
        )

    @eqx.filter_jit
    def _apply_grads(m: GenerativeHModel, state: optax.OptState, grads):
        updates, new_state = optimizer.update(grads, state, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), new_state

    @eqx.filter_jit
    def _scale_grads(grads, scale: Array):
        return jax.tree_util.tree_map(
            lambda g: g * scale.astype(g.dtype) if g is not None else None, grads
        )

    @eqx.filter_jit
    def _add_scaled_grads(acc, grads, scale: Array):
        return jax.tree_util.tree_map(
            lambda a, g: (a + g * scale.astype(g.dtype)) if (a is not None and g is not None) else a,
            acc,
            grads,
        )

    @eqx.filter_jit
    def _apply_scaled_grads(m: GenerativeHModel, state: optax.OptState, acc, inv_scale: Array):
        mean_grads = jax.tree_util.tree_map(
            lambda g: g * inv_scale.astype(g.dtype) if g is not None else None, acc
        )
        updates, new_state = optimizer.update(
            mean_grads, state, eqx.filter(m, eqx.is_inexact_array)
        )
        return eqx.apply_updates(m, updates), new_state

    @eqx.filter_jit
    def _eval_forward(m: GenerativeHModel, g: PeriodicCrystalGraph) -> tuple[Array, Array]:
        return m(g)

    def _batch_np_to_jax(
        g_np: dict[str, np.ndarray | None],
        hon_np: np.ndarray,
        hoff_np: np.ndarray,
        w_np: np.ndarray,
    ) -> tuple[PeriodicCrystalGraph, Array, Array, Array]:
        b_g = PeriodicCrystalGraph(
            atomic_numbers=jnp.asarray(g_np["atomic_numbers"]),
            species_idx=jnp.asarray(g_np["species_idx"]),
            magnetic_moments=jnp.asarray(g_np["magnetic_moments"]),
            edge_src=jnp.asarray(g_np["edge_src"]),
            edge_dst=jnp.asarray(g_np["edge_dst"]),
            cell_shifts=jnp.asarray(g_np["cell_shifts"]),
            edge_vec=jnp.asarray(g_np["edge_vec"]),
            edge_dist=jnp.asarray(g_np["edge_dist"]),
            conj_edge_index=jnp.asarray(g_np["conj_edge_index"]),
            node_mask=jnp.asarray(g_np["node_mask"]),
            edge_mask=jnp.asarray(g_np["edge_mask"]),
            lattice=jnp.asarray(g_np["lattice"]),
            cart_coords=jnp.asarray(g_np["cart_coords"]),
            k_miller=jnp.asarray(g_np["k_miller"]) if g_np["k_miller"] is not None else None,
            k_mask=jnp.asarray(g_np["k_mask"]) if g_np["k_mask"] is not None else None,
            s_onsite=jnp.asarray(g_np["s_onsite"]),
            s_offsite=jnp.asarray(g_np["s_offsite"]),
        )
        return b_g, jnp.asarray(hon_np), jnp.asarray(hoff_np), jnp.asarray(w_np)

    eval_indices = val_indices if val_indices else train_indices[: min(len(train_indices), 64)]
    cached_val_samples = [dataset.load_sample(i, dtype=m_dtype) for i in eval_indices]
    cached_val_padded_triples = [
        s.padded_for_training(
            *select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0]),
            cutoff,
            dtype=m_dtype,
            max_orb_dim=d_orb_m,
            lr_k_cutoff=lr_k_cut,
            max_k=bucket_max_k.get(
                select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0])
            ),
        )
        for s in cached_val_samples
    ]
    cached_padded_val = [t[0] for t in cached_val_padded_triples]

    def _evaluate_streaming(m: GenerativeHModel) -> tuple[EvaluationMetrics, float]:
        ev_m = evaluate_samples(
            m,
            cached_val_samples,
            jit_eval_fn=_eval_forward,
            padded_graphs=cached_padded_val,
            gauge_align_overlap=train_cfg.gauge_align_overlap,
        )
        if not use_spectral:
            return ev_m, 0.0
        rms_vals = [
            float(_eval_whitened_rms_single(m, pg, pyon, pyoff)) * 1e3
            for pg, pyon, pyoff in cached_val_padded_triples
        ]
        return ev_m, float(np.mean(rms_vals)) if rms_vals else 0.0

    spec_msg = (
        f" | spectral_w={train_cfg.spectral_loss_weight:g} (K={n_spec_k}, s_floor={train_cfg.spectral_s_floor:.0e})"
        if use_spectral
        else ""
    )
    print(
        f"[Streaming {phase_label}] dtype={m_dtype} | train={len(train_indices)} | "
        f"val={len(eval_indices)} | buckets={len(bucket_index_groups)} | "
        f"batch<={req_batch_size} | grad_accum={accum_steps}{spec_msg} | "
        + ", ".join(f"(N<={bn}, E<={be})" for bn, be in sorted(bucket_index_groups.keys())),
        flush=True,
    )

    rng = np.random.default_rng(train_cfg.seed)
    best_model = model
    best_val_score = float("inf")
    best_val_mae = float("inf")
    opt_step_count = 0
    history: list[dict[str, float]] = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        # Build shuffled schedule of (b_key, sample_idx_chunk, eff_b) without preloading arrays
        batch_plan: list[tuple[tuple[int, int], list[int], int]] = []
        for b_key, idxs in bucket_index_groups.items():
            eff_b = min(req_batch_size, len(idxs))
            perm = rng.permutation(len(idxs))
            for start in range(0, len(idxs), eff_b):
                chunk_ids = [idxs[int(p)] for p in perm[start : start + eff_b]]
                batch_plan.append((b_key, chunk_ids, eff_b))
        plan_order = rng.permutation(len(batch_plan))
        ordered_plan = [batch_plan[int(p)] for p in plan_order]

        # Single-thread pure-NumPy HDF5 prefetch queue (thread-safe for h5py, overlaps I/O with GPU)
        prefetch_q: queue.Queue = queue.Queue(maxsize=4)
        stop_event = threading.Event()
        sentinel = object()
        prefetch_exc: list[BaseException] = []

        def _prefetch_worker(
            plan: list[tuple[tuple[int, int], list[int], int]],
            out_q: queue.Queue,
            ev: threading.Event,
            done_token: object,
            exc_box: list[BaseException],
        ) -> None:
            try:
                for b_key, chunk_ids, eff_b in plan:
                    if ev.is_set():
                        break
                    batch_np = dataset.load_padded_batch_numpy(
                        chunk_ids,
                        eff_b,
                        b_key[0],
                        b_key[1],
                        cutoff,
                        max_orb_dim=d_orb_m,
                        dtype=m_dtype,
                        lr_k_cutoff=lr_k_cut,
                        max_k=bucket_max_k.get(b_key),
                    )
                    while not ev.is_set():
                        try:
                            out_q.put(batch_np, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                exc_box.append(exc)
            finally:
                while True:
                    try:
                        out_q.put(done_token, timeout=0.5)
                        break
                    except queue.Full:
                        if ev.is_set():
                            break

        loader_thread = threading.Thread(
            target=_prefetch_worker,
            args=(ordered_plan, prefetch_q, stop_event, sentinel, prefetch_exc),
            daemon=True,
        )
        loader_thread.start()

        ep_loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
        ep_on_sum = jnp.asarray(0.0, dtype=jnp.float32)
        ep_off_sum = jnp.asarray(0.0, dtype=jnp.float32)
        ep_weight_sum = 0.0
        accum_grads = None
        accum_weight = 0.0
        micro_in_accum = 0

        try:
            while True:
                item = prefetch_q.get()
                if item is sentinel:
                    break
                g_np, hon_np, hoff_np, w_np, real_count = item
                b_g, b_yon, b_yoff, b_w = _batch_np_to_jax(g_np, hon_np, hoff_np, w_np)

                if use_spectral:
                    k_rows = [np.zeros((3,), dtype=np.float64)]
                    for _ in range(n_spec_k - 1):
                        if float(rng.random()) < 0.5:
                            k_rows.append(_hs_k_pool[int(rng.integers(0, len(_hs_k_pool)))])
                        else:
                            k_rows.append(rng.random(3))
                    k_pts_j: Array | None = jnp.asarray(np.stack(k_rows, axis=0), dtype=m_dtype)
                else:
                    k_pts_j = None

                l_val, m_on, m_off, grads = _micro_grad_fn(model, b_g, b_yon, b_yoff, b_w, k_pts_j)
                w_f = float(real_count)
                w_arr = jnp.asarray(w_f, dtype=jnp.float32)
                ep_loss_sum = ep_loss_sum + l_val.astype(jnp.float32) * w_arr
                ep_on_sum = ep_on_sum + m_on.astype(jnp.float32) * (1e3 * w_arr)
                ep_off_sum = ep_off_sum + m_off.astype(jnp.float32) * (1e3 * w_arr)
                ep_weight_sum += w_f

                if accum_steps == 1:
                    model, opt_state = _apply_grads(model, opt_state, grads)
                    opt_step_count += 1
                else:
                    if accum_grads is None:
                        accum_grads = _scale_grads(grads, w_arr)
                    else:
                        accum_grads = _add_scaled_grads(accum_grads, grads, w_arr)
                    accum_weight += w_f
                    micro_in_accum += 1
                    if micro_in_accum >= accum_steps:
                        inv_w = jnp.asarray(1.0 / max(accum_weight, 1.0), dtype=jnp.float32)
                        model, opt_state = _apply_scaled_grads(model, opt_state, accum_grads, inv_w)
                        opt_step_count += 1
                        accum_grads = None
                        accum_weight = 0.0
                        micro_in_accum = 0
        finally:
            stop_event.set()
            while not prefetch_q.empty():
                try:
                    prefetch_q.get_nowait()
                except queue.Empty:
                    break
            loader_thread.join(timeout=5.0)

        if prefetch_exc:
            raise prefetch_exc[0]

        if accum_grads is not None and accum_weight > 0.0:
            inv_w = jnp.asarray(1.0 / accum_weight, dtype=jnp.float32)
            model, opt_state = _apply_scaled_grads(model, opt_state, accum_grads, inv_w)
            opt_step_count += 1

        if epoch == 1 or epoch % train_cfg.log_every == 0 or epoch == epochs:
            val_metrics, val_whiten_rms_mev = _evaluate_streaming(model)
            val_score = (
                val_metrics.overall_mae_mev
                + float(train_cfg.spectral_loss_weight) * val_whiten_rms_mev
                if use_spectral
                else val_metrics.overall_mae_mev
            )
            if val_score < best_val_score:
                best_val_score = val_score
                best_val_mae = val_metrics.overall_mae_mev
                best_model = model
                if ckpt_path is not None:
                    save_model_checkpoint(best_model, ckpt_path)

            denom_w = max(ep_weight_sum, 1.0)
            rec = {
                "epoch": float(epoch),
                "lr": float(schedule_fn(opt_step_count)),
                "train_loss": float(ep_loss_sum) / denom_w,
                "train_onsite_mae_mev": float(ep_on_sum) / denom_w,
                "train_offsite_mae_mev": float(ep_off_sum) / denom_w,
                "val_overall_mae_mev": val_metrics.overall_mae_mev,
                "val_onsite_mae_mev": val_metrics.onsite_mae_mev,
                "val_offsite_mae_mev": val_metrics.offsite_mae_mev,
                "val_max_error_mev": val_metrics.max_error_mev,
                "val_whitened_rms_mev": val_whiten_rms_mev,
                "elapsed_sec": time.time() - t_start,
            }
            history.append(rec)
            spec_log = (
                f" | val_spec_RMS={val_whiten_rms_mev:.1f} meV"
                if use_spectral
                else ""
            )
            print(
                f"[{phase_label} {epoch:03d}/{epochs:03d}] "
                f"lr={rec['lr']:.2e} | "
                f"train_on={rec['train_onsite_mae_mev']:.3f} meV | "
                f"train_off={rec['train_offsite_mae_mev']:.3f} meV | "
                f"val_MAE={rec['val_overall_mae_mev']:.3f} meV "
                f"(on={rec['val_onsite_mae_mev']:.3f}, off={rec['val_offsite_mae_mev']:.3f}, "
                f"best={best_val_mae:.3f}){spec_log} [{rec['elapsed_sec']:.1f}s]",
                flush=True,
            )

    return best_model, history


def train_generative_h_streaming(
    model: GenerativeHModel,
    dataset: ShardedHamiltonianDataset,
    train_cfg: TrainConfig,
    *,
    train_split: str = "train",
    val_split: str = "val",
    grad_accum_steps: int = 1,
    val_max_samples: int | None = None,
    refine_float64_epochs: int = 0,
    refine_lr_scale: float = 0.2,
) -> tuple[GenerativeHModel, list[dict[str, float]]]:
    """Stream-train `GenerativeHModel` on a sharded multi-material HDF5 dataset.

    Supports bounded-memory shard loading, global streaming `L=0` on-site trace initialization,
    static bucket compilation, gradient accumulation, and optional two-stage `float32 -> float64`
    refinement for large-scale universal OpenMX / ABACUS training.
    """
    train_indices = dataset.split_indices(train_split)
    if not train_indices:
        raise ValueError(f"No samples found in split {train_split!r} of {dataset.dataset_dir}.")
    val_indices = dataset.split_indices(val_split)
    if val_max_samples is not None and len(val_indices) > val_max_samples:
        val_indices = val_indices[: int(val_max_samples)]

    if train_cfg.init_onsite_bias:
        mean_onsite = dataset.compute_species_mean_onsite(split=train_split)
        model = model.with_onsite_trace_init(mean_onsite)

    buckets = dataset.compute_shape_buckets(
        splits=(train_split, val_split), num_buckets=train_cfg.num_buckets
    )
    ckpt_path = Path(train_cfg.checkpoint_path) if train_cfg.checkpoint_path is not None else None

    best_model, history = _run_streaming_phase(
        model=model,
        dataset=dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        buckets=buckets,
        train_cfg=train_cfg,
        epochs=train_cfg.epochs,
        learning_rate=train_cfg.learning_rate,
        min_learning_rate=train_cfg.min_learning_rate,
        grad_accum_steps=grad_accum_steps,
        ckpt_path=ckpt_path,
        phase_label="Stage1",
    )

    if refine_float64_epochs > 0:
        jax.clear_caches()
        if jnp.dtype(best_model.node_species_emb.dtype) != jnp.float64:
            best_model = cast_model_dtype(best_model, jnp.float64)
        f64_batch = max(1, train_cfg.batch_size // 2) if train_cfg.batch_size >= 4 else train_cfg.batch_size
        f64_accum = max(1, int(grad_accum_steps) * (train_cfg.batch_size // f64_batch))
        f64_cfg = dataclasses.replace(train_cfg, batch_size=f64_batch)
        best_model, hist_f64 = _run_streaming_phase(
            model=best_model,
            dataset=dataset,
            train_indices=train_indices,
            val_indices=val_indices,
            buckets=buckets,
            train_cfg=f64_cfg,
            epochs=int(refine_float64_epochs),
            learning_rate=train_cfg.learning_rate * float(refine_lr_scale),
            min_learning_rate=train_cfg.min_learning_rate * 0.5,
            grad_accum_steps=f64_accum,
            ckpt_path=ckpt_path,
            phase_label="Stage2-FP64",
        )
        epoch_offset = float(train_cfg.epochs)
        for rec in hist_f64:
            rec_copy = dict(rec)
            rec_copy["epoch"] = rec_copy["epoch"] + epoch_offset
            history.append(rec_copy)

    return best_model, history
