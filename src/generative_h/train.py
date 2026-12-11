"""JIT-compiled Optax training & evaluation engine for `GenerativeHModel` with `jax.vmap`
mini-batching within static shape buckets (including static reciprocal Ewald buckets and optional
overlap-proportional `mu * S` gauge-invariant loss alignment).
"""

from __future__ import annotations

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
from generative_h.long_range import enumerate_reciprocal_half_space
from generative_h.model import GenerativeHModel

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
        first = samples[0]
        sp_dims = tuple(
            sum(2 * l + 1 for l in first.element_orbitals[int(z)]) for z in species_table
        )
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


def hamiltonian_loss(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    target_onsite: Array,
    target_offsite: Array,
    huber_delta: float = 0.05,
    mae_weight: float = 0.35,
    onsite_loss_weight: float = 0.0,
    gauge_align_overlap: bool = False,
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
) -> tuple[Array, tuple[Array, Array]]:
    """Vectorized `jax.vmap` mini-batch loss normalized over valid (non-dummy) batch items."""
    losses, (maes_on, maes_off) = jax.vmap(
        hamiltonian_loss, in_axes=(None, 0, 0, 0, None, None, None, None)
    )(
        model,
        batched_graph,
        batched_onsite,
        batched_offsite,
        huber_delta,
        mae_weight,
        onsite_loss_weight,
        gauge_align_overlap,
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
        if padded_graph is not None:
            p_graph = padded_graph
        elif buckets is not None:
            bn, be = select_shape_bucket(buckets, n_real, e_real)
            p_graph, _, _ = sample.padded_for_training(
                bn,
                be,
                model.config.cutoff,
                dtype=m_dt,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        elif max_nodes is not None and max_edges is not None:
            p_graph, _, _ = sample.padded_for_training(
                max_nodes,
                max_edges,
                model.config.cutoff,
                dtype=m_dt,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        else:
            p_graph, _, _ = sample.padded_for_training(
                n_real,
                e_real,
                model.config.cutoff,
                dtype=m_dt,
                lr_k_cutoff=lr_k_cut,
                max_k=max_k,
            )
        pred_on_p, pred_off_p = jit_eval_fn(model, p_graph)
        return np.asarray(pred_on_p)[:n_real], np.asarray(pred_off_p)[:e_real]

    g_eager = sample.graph
    if g_eager.s_onsite is None or g_eager.s_offsite is None:
        g_eager = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            g_eager,
            (
                _cast_overlap_array(sample.s_onsite, m_dt),
                _cast_overlap_array(sample.s_offsite, m_dt),
            ),
            is_leaf=lambda x: x is None,
        )
    pred_on_j, pred_off_j = model(g_eager)
    return np.asarray(pred_on_j), np.asarray(pred_off_j)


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
        raw_on = pred_on - s.h_onsite
        raw_off = pred_off - s.h_offsite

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
        err_on = np.abs(pred_on - s.h_onsite)
        err_off = np.abs(pred_off - s.h_offsite)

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
    for s in train_samples:
        b_key = select_shape_bucket(buckets, s.h_onsite.shape[0], s.h_offsite.shape[0])
        bucket_groups.setdefault(b_key, []).append(
            s.padded_for_training(
                b_key[0],
                b_key[1],
                cutoff,
                dtype=m_dtype,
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
