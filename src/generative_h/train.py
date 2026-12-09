"""JIT-compiled Optax training & evaluation engine for `GenerativeHModel`."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from generative_h.graph import PeriodicCrystalGraph
from generative_h.io.abacus import AbacusSample
from generative_h.model import GenerativeHModel


@dataclass
class TrainConfig:
    """Training hyperparameters for `GenerativeHModel`."""

    epochs: int = 240
    learning_rate: float = 2.5e-3
    min_learning_rate: float = 2.0e-5
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    huber_delta: float = 0.05
    mae_loss_weight: float = 0.35
    log_every: int = 20
    seed: int = 42


@dataclass
class EvaluationMetrics:
    """Hamiltonian matrix element accuracy metrics in eV and meV."""

    onsite_mae_mev: float
    offsite_mae_mev: float
    overall_mae_mev: float
    overall_rmse_mev: float


def compute_species_mean_onsite(
    samples: Sequence[AbacusSample],
    species_table: Sequence[int] = (6,),
) -> np.ndarray:
    """Compute training-set average on-site Hamiltonian blocks per species for L=0 trace init."""
    d_orb = samples[0].h_onsite.shape[-1]
    num_sp = len(species_table)
    sums = np.zeros((num_sp, d_orb, d_orb), dtype=np.float64)
    counts = np.zeros((num_sp,), dtype=np.int64)
    z_to_idx = {int(z): i for i, z in enumerate(species_table)}

    for s in samples:
        for ia, z in enumerate(s.structure.atomic_numbers):
            sp = z_to_idx[int(z)]
            sums[sp] += np.real(s.h_onsite[ia])
            counts[sp] += 1

    for sp in range(num_sp):
        if counts[sp] > 0:
            sums[sp] /= float(counts[sp])
    return sums


def hamiltonian_loss(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    target_onsite: Array,
    target_offsite: Array,
    huber_delta: float = 0.05,
    mae_weight: float = 0.35,
) -> tuple[Array, tuple[Array, Array]]:
    """Masked MSE/Huber + L1 Hamiltonian block loss over valid (non-padded) nodes and edges."""
    pred_on, pred_off = model(graph)

    n_mask = graph.node_mask[:, None, None].astype(jnp.real(pred_on).dtype)
    e_mask = graph.edge_mask[:, None, None].astype(jnp.real(pred_off).dtype)

    diff_on = jnp.abs(pred_on - target_onsite) * n_mask
    diff_off = jnp.abs(pred_off - target_offsite) * e_mask

    d_orb_sq = float(pred_on.shape[-1] * pred_on.shape[-2])
    r_dt = n_mask.dtype
    n_valid_entries = jnp.maximum(
        jnp.sum(n_mask) * jnp.asarray(d_orb_sq, dtype=r_dt), jnp.ones((), dtype=r_dt)
    )
    e_valid_entries = jnp.maximum(
        jnp.sum(e_mask) * jnp.asarray(d_orb_sq, dtype=r_dt), jnp.ones((), dtype=r_dt)
    )
    tot_entries = n_valid_entries + e_valid_entries

    # Smooth Huber + L1 drives fast initial descent AND sharp sub-meV fine convergence
    huber_on = optax.huber_loss(diff_on, delta=huber_delta) * n_mask
    huber_off = optax.huber_loss(diff_off, delta=huber_delta) * e_mask

    loss_huber = (jnp.sum(huber_on) + jnp.sum(huber_off)) / (
        tot_entries * jnp.asarray(huber_delta, dtype=r_dt)
    )
    mae_all = (jnp.sum(diff_on) + jnp.sum(diff_off)) / tot_entries
    w_mae = jnp.asarray(mae_weight, dtype=r_dt)
    total_loss = (jnp.ones((), dtype=r_dt) - w_mae) * loss_huber + w_mae * mae_all

    mae_on = jnp.sum(diff_on) / n_valid_entries
    mae_off = jnp.sum(diff_off) / e_valid_entries
    return total_loss, (mae_on, mae_off)


def evaluate_samples(
    model: GenerativeHModel,
    samples: Sequence[AbacusSample],
    *,
    jit_eval_fn=None,
    max_nodes: int | None = None,
    max_edges: int | None = None,
) -> EvaluationMetrics:
    """Compute exact unpadded on-site, off-site, and overall MAE/RMSE (in meV) across samples."""
    abs_on_list: list[np.ndarray] = []
    abs_off_list: list[np.ndarray] = []
    sq_all_list: list[np.ndarray] = []

    cutoff = model.config.cutoff
    for s in samples:
        if jit_eval_fn is not None and max_nodes is not None and max_edges is not None:
            p_graph, _, _ = s.padded_for_training(
                max_nodes, max_edges, cutoff, dtype=model.node_species_emb.dtype
            )
            pred_on_p, pred_off_p = jit_eval_fn(model, p_graph)
            n_real = s.h_onsite.shape[0]
            e_real = s.h_offsite.shape[0]
            pred_on = np.asarray(pred_on_p)[:n_real]
            pred_off = np.asarray(pred_off_p)[:e_real]
        else:
            pred_on_j, pred_off_j = model(s.graph)
            pred_on = np.asarray(pred_on_j)
            pred_off = np.asarray(pred_off_j)

        err_on = np.abs(pred_on - s.h_onsite)
        err_off = np.abs(pred_off - s.h_offsite)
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
    )


def train_generative_h(
    model: GenerativeHModel,
    train_samples: Sequence[AbacusSample],
    val_samples: Sequence[AbacusSample],
    train_cfg: TrainConfig,
) -> tuple[GenerativeHModel, list[dict[str, float]]]:
    """Train `GenerativeHModel` with single-compile static bucket padding and AdamW cosine decay."""
    if not train_samples:
        raise ValueError("train_samples cannot be empty.")

    # 1. Initialize O(3)-invariant L=0 on-site scalar trace bias from training data
    mean_onsite = compute_species_mean_onsite(train_samples, model.config.species_table)
    model = model.with_onsite_trace_init(mean_onsite)

    # 2. Compute static padding bounds across train + val (+1 dummy node slot for padded edges)
    all_pool = list(train_samples) + list(val_samples)
    max_nodes = max(s.h_onsite.shape[0] for s in all_pool) + 1
    max_edges = max(s.h_offsite.shape[0] for s in all_pool) + 1
    cutoff = model.config.cutoff

    m_dtype = model.node_species_emb.dtype
    padded_train = [
        s.padded_for_training(max_nodes, max_edges, cutoff, dtype=m_dtype) for s in train_samples
    ]

    total_steps = max(train_cfg.epochs * len(padded_train), 10)
    warmup_steps = min(max(len(padded_train) * 5, 5), total_steps // 5)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=train_cfg.learning_rate * 0.1,
        peak_value=train_cfg.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=train_cfg.min_learning_rate,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(train_cfg.grad_clip_norm),
        optax.adamw(learning_rate=schedule, weight_decay=train_cfg.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def _train_step(
        m: GenerativeHModel,
        state: optax.OptState,
        g: PeriodicCrystalGraph,
        y_on: Array,
        y_off: Array,
    ) -> tuple[GenerativeHModel, optax.OptState, Array, Array, Array]:
        (loss_val, (mae_on, mae_off)), grads = eqx.filter_value_and_grad(
            hamiltonian_loss, has_aux=True
        )(m, g, y_on, y_off, train_cfg.huber_delta, train_cfg.mae_loss_weight)
        updates, new_state = optimizer.update(grads, state, eqx.filter(m, eqx.is_inexact_array))
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_state, loss_val, mae_on, mae_off

    @eqx.filter_jit
    def _eval_forward(m: GenerativeHModel, g: PeriodicCrystalGraph) -> tuple[Array, Array]:
        return m(g)

    rng = np.random.default_rng(train_cfg.seed)
    best_model = model
    best_val_mae = float("inf")
    history: list[dict[str, float]] = []
    t_start = time.time()

    for epoch in range(1, train_cfg.epochs + 1):
        order = rng.permutation(len(padded_train))
        ep_losses, ep_on, ep_off = [], [], []
        for idx in order:
            p_graph, y_on, y_off = padded_train[int(idx)]
            model, opt_state, l_val, m_on, m_off = _train_step(
                model, opt_state, p_graph, y_on, y_off
            )
            ep_losses.append(float(l_val))
            ep_on.append(float(m_on) * 1e3)
            ep_off.append(float(m_off) * 1e3)

        if epoch == 1 or epoch % train_cfg.log_every == 0 or epoch == train_cfg.epochs:
            val_metrics = evaluate_samples(
                model,
                val_samples if val_samples else train_samples,
                jit_eval_fn=_eval_forward,
                max_nodes=max_nodes,
                max_edges=max_edges,
            )
            if val_metrics.overall_mae_mev < best_val_mae:
                best_val_mae = val_metrics.overall_mae_mev
                best_model = model

            rec = {
                "epoch": float(epoch),
                "train_loss": float(np.mean(ep_losses)),
                "train_onsite_mae_mev": float(np.mean(ep_on)),
                "train_offsite_mae_mev": float(np.mean(ep_off)),
                "val_overall_mae_mev": val_metrics.overall_mae_mev,
                "val_onsite_mae_mev": val_metrics.onsite_mae_mev,
                "val_offsite_mae_mev": val_metrics.offsite_mae_mev,
                "elapsed_sec": time.time() - t_start,
            }
            history.append(rec)
            print(
                f"[Epoch {epoch:03d}/{train_cfg.epochs:03d}] "
                f"train_on={rec['train_onsite_mae_mev']:.3f} meV | "
                f"train_off={rec['train_offsite_mae_mev']:.3f} meV | "
                f"val_MAE={rec['val_overall_mae_mev']:.3f} meV "
                f"(best={best_val_mae:.3f} meV) [{rec['elapsed_sec']:.1f}s]"
            )

    return best_model, history
