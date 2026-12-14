"""Basis-Free Equivariant Real-Space Density Model & Unsupervised Kohn-Sham DFT Trainer.

Supports arbitrary multi-element periodic crystals (`Z = 1..118`, including `universal_basis=True`
and UPF Nonlinear Core Correction `rho_core`) with zero `.orb` files and zero DFT labels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from generative_h.dft.orb_upf import NormConservingUPF
from generative_h.dft.realspace_ks import (
    RealSpaceKSContext,
    compute_realspace_band_structure,
    compute_realspace_ks_step,
    evaluate_coulomb_metric_energy_ev_jit,
    evaluate_realspace_hartree_xc_jit,
    init_random_bloch_wavefunctions,
    kerker_mix_density_jax,
    realspace_pot_energy_ha_core,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import PeriodicCrystalGraph
from generative_h.io.abacus import HARTREE_TO_EV
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import BandPathResult


class BasisFreeRealSpaceDensityModel(eqx.Module):
    """`O(3)`-invariant basis-free real-space electron density predictor built on `ELCTBlock`."""

    backbone: GenerativeHModel
    lmax_den: int = eqx.field(static=True)
    n_rad_den: int = eqx.field(static=True)
    k_channels: int = eqx.field(static=True)
    proj_weights: tuple[Array, ...]
    scalar_bias_l0: Array

    def __init__(
        self,
        backbone_config: GenerativeHConfig,
        *,
        lmax_den: int = 2,
        n_rad_den: int = 4,
        k_channels: int = 4,
        species_valence_charges: Sequence[float] | Mapping[int, float] | None = None,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        if lmax_den > backbone_config.lmax:
            raise ValueError(
                f"lmax_den={lmax_den} exceeds backbone_config.lmax={backbone_config.lmax}."
            )
        rs_backbone_cfg = GenerativeHConfig(
            shell_ls=(0,),
            species_table=backbone_config.species_table,
            species_shell_ls=None,
            universal_basis=backbone_config.universal_basis,
            super_basis_shells=(0,) if backbone_config.universal_basis else None,
            lmax=backbone_config.lmax,
            c_model=backbone_config.c_model,
            channels_by_l=backbone_config.channels_by_l,
            num_layers=backbone_config.num_layers,
            num_heads=backbone_config.num_heads,
            ffn_hidden=backbone_config.ffn_hidden,
            num_radial_basis=backbone_config.num_radial_basis,
            radial_dim=backbone_config.radial_dim,
            cutoff=backbone_config.cutoff,
            activation_mode=backbone_config.activation_mode,
        )
        keys = jax.random.split(key, 2 + lmax_den)
        self.backbone = GenerativeHModel(rs_backbone_cfg, dtype=dtype, key=keys[0])
        self.lmax_den = int(lmax_den)
        self.n_rad_den = int(n_rad_den)
        self.k_channels = int(k_channels)

        num_species = len(rs_backbone_cfg.species_table)
        c_by_l = rs_backbone_cfg.resolved_channels_by_l

        p_list: list[Array] = []
        for l in range(lmax_den + 1):
            c_l = c_by_l[l]
            scale = 0.05 / math.sqrt(max(1, c_l))
            w_l = (
                jax.random.normal(
                    keys[1 + l],
                    (num_species, c_l, k_channels, n_rad_den),
                    dtype=dtype,
                )
                * scale
            )
            p_list.append(w_l)
        self.proj_weights = tuple(p_list)

        bias_np = np.zeros((num_species, k_channels, n_rad_den, 1), dtype=np.float64)
        if species_valence_charges is None:
            z_vals = [1.0] * num_species
        elif isinstance(species_valence_charges, Mapping):
            z_vals = [
                max(float(species_valence_charges.get(int(z), 1.0)), 0.1)
                for z in rs_backbone_cfg.species_table
            ]
        else:
            z_vals = [max(float(z), 0.1) for z in species_valence_charges]
        for sp_i, zv in enumerate(z_vals):
            bias_np[sp_i, 0, 0, 0] = math.sqrt(zv)
            if n_rad_den > 1 and k_channels > 1:
                bias_np[sp_i, 1, 1, 0] = 0.35 * math.sqrt(zv)
        self.scalar_bias_l0 = jnp.asarray(bias_np, dtype=dtype)

    def predict_density_tensors(
        self,
        graph: PeriodicCrystalGraph,
        chi_den_grid: Array,
        img_den_atom_idx: Array,
        img_den_mask: Array,
        active_point_mask: Array,
        dv_bohr3: Array,
        n_electrons: float,
    ) -> Array:
        """Predict strictly positive, `O(3)`-invariant electron density `n_theta(r_g)` (`Bohr^{-3}`)."""
        v, _ = self.backbone.encode_graph(graph)
        sp_idx = graph.species_idx
        node_m = graph.node_mask[:, None, None, None].astype(chi_den_grid.dtype)

        per_l_blocks: list[Array] = []
        for l in range(self.lmax_den + 1):
            v_l = v[l][:, :, 0, :]
            w_sp = self.proj_weights[l][sp_idx]
            c_l = jnp.einsum("ncm,nckr->nkrm", v_l, w_sp)
            if l == 0:
                c_l = c_l + self.scalar_bias_l0[sp_idx]
            per_l_blocks.append(c_l * node_m)

        node_coeffs = jnp.concatenate(per_l_blocks, axis=-1)
        n_nodes, k_ch, n_rad, n_lm = node_coeffs.shape
        d_den = n_rad * n_lm
        node_flat = node_coeffs.reshape(n_nodes, k_ch, d_den)

        img_coeffs = node_flat[img_den_atom_idx] * img_den_mask[:, None, None]
        n_img = img_coeffs.shape[0]
        amp_weights = img_coeffs.transpose(1, 0, 2).reshape(k_ch, n_img * d_den)

        phi_k = amp_weights @ chi_den_grid
        raw_n = jnp.sum(phi_k**2, axis=0) * active_point_mask
        norm_e = dv_bohr3 * jnp.sum(raw_n)
        return raw_n * (n_electrons / jnp.maximum(norm_e, 1.0e-30))

    def __call__(self, ctx: RealSpaceKSContext) -> Array:
        """Convenience call returning `n_theta(r_g)` (`Bohr^{-3}`) for `ctx`."""
        return self.predict_density_tensors(
            ctx.graph,
            ctx.chi_den_grid,
            ctx.img_den_atom_idx,
            ctx.img_den_mask,
            ctx.active_point_mask,
            ctx.dv_bohr3,
            ctx.n_electrons,
        )


@dataclass(frozen=True)
class RealSpaceUnsupervisedConfig:
    """Configuration for `.orb`-free unsupervised real-space Kohn-Sham DFT training."""

    xc_functional: XCFunctionalName = "PBE"
    smearing_ev: float = 0.02
    hk_variational_weight: float = 0.25
    coulomb_metric_weight: float = 1.0
    density_huber_weight: float = 2.0
    huber_delta: float = 0.02
    inner_steps: int = 5
    target_mix_beta: float = 0.5
    kerker_q0_bohr_inv: float = 0.6
    cold_lobpcg_iters: int = 24
    warm_lobpcg_iters: int = 7
    epochs: int = 40
    learning_rate: float = 2.0e-3
    min_learning_rate: float = 2.0e-5
    weight_decay: float = 1.0e-5
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 3
    checkpoint_path: str | Path | None = None
    log_every: int = 5
    seed: int = 42


@dataclass
class RealSpaceEpochMetrics:
    """Per-epoch physics & self-consistency diagnostics for unsupervised real-space DFT."""

    epoch: int
    loss: float
    mean_total_energy_ev_per_atom: float
    scf_density_l1_per_electron: float
    scf_coulomb_residual_mev_per_atom: float
    scf_potential_rms_mev: float


def realspace_hk_inner_loss_tensors(
    model: BasisFreeRealSpaceDensityModel,
    graph: PeriodicCrystalGraph,
    chi_den_grid: Array,
    img_den_atom_idx: Array,
    img_den_mask: Array,
    target_n_sg: Array,
    target_veff_ha_sg: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    rho_core_full_bohr3: Array | None = None,
    *,
    n_real_atoms: int,
    n_electrons: float,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    hk_variational_weight: float = 0.25,
    coulomb_metric_weight: float = 1.0,
    density_huber_weight: float = 2.0,
    huber_delta: float = 0.02,
) -> tuple[Array, tuple[Array, Array]]:
    """Fast eigensolver-free inner unsupervised real-space loss against damped KS target `(n_bar, V_bar)`."""
    n_pred = model.predict_density_tensors(
        graph,
        chi_den_grid,
        img_den_atom_idx,
        img_den_mask,
        active_point_mask,
        dv_bohr3,
        n_electrons,
    )

    e_pot_pred_ha = realspace_pot_energy_ha_core(
        n_pred,
        vloc_active_ha,
        active_grid_idx,
        active_point_mask,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        grid_shape,
        xc_functional,
        rho_core_full_bohr3,
    )
    f_hk_lin_ev_per_atom = (
        (e_pot_pred_ha - dv_bohr3 * jnp.sum(target_veff_ha_sg * n_pred))
        * HARTREE_TO_EV
        / float(n_real_atoms)
    )

    dn = (n_pred - target_n_sg) * active_point_mask
    coulomb_ev_per_atom = evaluate_coulomb_metric_energy_ev_jit(
        dn,
        active_grid_idx,
        active_point_mask,
        coulomb_kernel,
        omega_bohr3,
        grid_shape,
    ) / float(n_real_atoms)

    huber_dn = (optax.huber_loss(dn, delta=huber_delta) / huber_delta) * active_point_mask
    den_loss = (dv_bohr3 * jnp.sum(huber_dn)) / float(n_electrons)
    l1_per_e = jax.lax.stop_gradient((dv_bohr3 * jnp.sum(jnp.abs(dn))) / float(n_electrons))

    total_loss = (
        hk_variational_weight * f_hk_lin_ev_per_atom
        + coulomb_metric_weight * coulomb_ev_per_atom
        + density_huber_weight * den_loss
    )
    return total_loss, (l1_per_e, coulomb_ev_per_atom)


def train_unsupervised_realspace_dft(
    model: BasisFreeRealSpaceDensityModel,
    train_contexts: Sequence[RealSpaceKSContext],
    config: RealSpaceUnsupervisedConfig | None = None,
    *,
    verbose: bool = True,
) -> tuple[BasisFreeRealSpaceDensityModel, list[RealSpaceEpochMetrics]]:
    """Train `BasisFreeRealSpaceDensityModel` 100% unsupervised via real-space Kohn-Sham DFT."""
    cfg = RealSpaceUnsupervisedConfig() if config is None else config
    if not train_contexts:
        raise ValueError("train_contexts must be non-empty.")

    n_inner = max(1, int(cfg.inner_steps))
    steps_per_epoch = len(train_contexts) * n_inner
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = min(cfg.warmup_epochs * steps_per_epoch, max(1, total_steps // 3))

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=min(1.0e-4, cfg.learning_rate * 0.2),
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
    def _predict_n(
        m: BasisFreeRealSpaceDensityModel,
        g: PeriodicCrystalGraph,
        chi_g: Array,
        im_idx: Array,
        im_m: Array,
        pt_m: Array,
        dv_b: Array,
        n_elec: float,
    ) -> Array:
        return m.predict_density_tensors(g, chi_g, im_idx, im_m, pt_m, dv_b, n_elec)

    @eqx.filter_jit
    def _inner_step(
        m: BasisFreeRealSpaceDensityModel,
        o_state: optax.OptState,
        g: PeriodicCrystalGraph,
        chi_g: Array,
        im_idx: Array,
        im_m: Array,
        target_n: Array,
        target_veff: Array,
        vloc_act: Array,
        act_idx: Array,
        pt_m: Array,
        g_cart_m: Array,
        coul_k: Array,
        omega_b: Array,
        dv_b: Array,
        rho_core: Array | None,
        n_real: int,
        n_elec: float,
        g_shape: tuple[int, int, int],
    ):
        (loss_val, aux), grads = eqx.filter_value_and_grad(
            realspace_hk_inner_loss_tensors, has_aux=True
        )(
            m,
            g,
            chi_g,
            im_idx,
            im_m,
            target_n,
            target_veff,
            vloc_act,
            act_idx,
            pt_m,
            g_cart_m,
            coul_k,
            omega_b,
            dv_b,
            rho_core,
            n_real_atoms=n_real,
            n_electrons=n_elec,
            grid_shape=g_shape,
            xc_functional=cfg.xc_functional,
            hk_variational_weight=cfg.hk_variational_weight,
            coulomb_metric_weight=cfg.coulomb_metric_weight,
            density_huber_weight=cfg.density_huber_weight,
            huber_delta=cfg.huber_delta,
        )
        updates, new_o_state = optimizer.update(
            grads, o_state, eqx.filter(m, eqx.is_inexact_array)
        )
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_o_state, loss_val, aux

    u_states: list[Array] = [
        init_random_bloch_wavefunctions(ctx, seed=cfg.seed + idx)
        for idx, ctx in enumerate(train_contexts)
    ]
    n_targets: list[Array | None] = [None] * len(train_contexts)

    rng = np.random.default_rng(cfg.seed)
    history: list[RealSpaceEpochMetrics] = []
    best_coul_res = float("inf")
    best_model = model

    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(train_contexts))
        ep_losses: list[float] = []
        ep_energies: list[float] = []
        ep_dn_l1: list[float] = []
        ep_coul_mev: list[float] = []
        ep_dv_rms_mev: list[float] = []

        for idx in order:
            ctx = train_contexts[int(idx)]
            n_pred = _predict_n(
                model,
                ctx.graph,
                ctx.chi_den_grid,
                ctx.img_den_atom_idx,
                ctx.img_den_mask,
                ctx.active_point_mask,
                ctx.dv_bohr3,
                ctx.n_electrons,
            )
            _, veff_pred_ha = evaluate_realspace_hartree_xc_jit(
                n_pred,
                ctx.vloc_active_ha,
                ctx.active_grid_idx,
                ctx.active_point_mask,
                ctx.g_cart_masked,
                ctx.coulomb_kernel,
                ctx.omega_bohr3,
                ctx.dv_bohr3,
                ctx.grid_shape,
                cfg.xc_functional,
                ctx.rho_core_full_bohr3,
            )

            lob_iters = (
                cfg.cold_lobpcg_iters if n_targets[int(idx)] is None else cfg.warm_lobpcg_iters
            )
            u_next, _, _, n_ks, veff_ks_ha, e_tot_ev = compute_realspace_ks_step(
                ctx,
                u_states[int(idx)],
                veff_pred_ha,
                xc_functional=cfg.xc_functional,
                smearing_ev=cfg.smearing_ev,
                lobpcg_iters=lob_iters,
            )
            u_states[int(idx)] = jax.lax.stop_gradient(u_next)

            dn_scf = (n_pred - n_ks) * ctx.active_point_mask
            scf_l1_e = float((ctx.dv_bohr3 * jnp.sum(jnp.abs(dn_scf))) / ctx.n_electrons)
            scf_coul_ev_atom = (
                float(
                    evaluate_coulomb_metric_energy_ev_jit(
                        dn_scf,
                        ctx.active_grid_idx,
                        ctx.active_point_mask,
                        ctx.coulomb_kernel,
                        ctx.omega_bohr3,
                        ctx.grid_shape,
                    )
                )
                / float(ctx.n_real_atoms)
            )
            dv_ha = (veff_pred_ha - veff_ks_ha) * ctx.active_point_mask
            n_act_pts = max(1.0, float(jnp.sum(ctx.active_point_mask)))
            dv_rms_mev = float(jnp.sqrt(jnp.sum(dv_ha**2) / n_act_pts) * HARTREE_TO_EV * 1e3)

            ep_energies.append(float(e_tot_ev) / float(ctx.n_real_atoms))
            ep_dn_l1.append(scf_l1_e)
            ep_coul_mev.append(scf_coul_ev_atom * 1e3)
            ep_dv_rms_mev.append(dv_rms_mev)

            prev_n_bar = n_targets[int(idx)]
            if prev_n_bar is None:
                n_bar = jax.lax.stop_gradient(n_ks)
            else:
                n_bar = jax.lax.stop_gradient(
                    kerker_mix_density_jax(
                        prev_n_bar,
                        n_ks,
                        ctx.active_grid_idx,
                        ctx.active_point_mask,
                        ctx.g2_masked,
                        ctx.dv_bohr3,
                        ctx.n_electrons,
                        cfg.target_mix_beta,
                        cfg.kerker_q0_bohr_inv,
                        ctx.grid_shape,
                    )
                )
            n_targets[int(idx)] = n_bar

            _, v_bar_ha = evaluate_realspace_hartree_xc_jit(
                n_bar,
                ctx.vloc_active_ha,
                ctx.active_grid_idx,
                ctx.active_point_mask,
                ctx.g_cart_masked,
                ctx.coulomb_kernel,
                ctx.omega_bohr3,
                ctx.dv_bohr3,
                ctx.grid_shape,
                cfg.xc_functional,
                ctx.rho_core_full_bohr3,
            )
            v_bar_ha = jax.lax.stop_gradient(v_bar_ha)

            last_loss = 0.0
            for _ in range(n_inner):
                model, opt_state, l_val, _ = _inner_step(
                    model,
                    opt_state,
                    ctx.graph,
                    ctx.chi_den_grid,
                    ctx.img_den_atom_idx,
                    ctx.img_den_mask,
                    n_bar,
                    v_bar_ha,
                    ctx.vloc_active_ha,
                    ctx.active_grid_idx,
                    ctx.active_point_mask,
                    ctx.g_cart_masked,
                    ctx.coulomb_kernel,
                    ctx.omega_bohr3,
                    ctx.dv_bohr3,
                    ctx.rho_core_full_bohr3,
                    ctx.n_real_atoms,
                    ctx.n_electrons,
                    ctx.grid_shape,
                )
                last_loss = float(l_val)
            ep_losses.append(last_loss)

        metrics = RealSpaceEpochMetrics(
            epoch=epoch,
            loss=float(np.mean(ep_losses)),
            mean_total_energy_ev_per_atom=float(np.mean(ep_energies)),
            scf_density_l1_per_electron=float(np.mean(ep_dn_l1)),
            scf_coulomb_residual_mev_per_atom=float(np.mean(ep_coul_mev)),
            scf_potential_rms_mev=float(np.mean(ep_dv_rms_mev)),
        )
        history.append(metrics)

        if metrics.scf_coulomb_residual_mev_per_atom < best_coul_res:
            best_coul_res = metrics.scf_coulomb_residual_mev_per_atom
            best_model = model
            if cfg.checkpoint_path is not None:
                ckpt = Path(cfg.checkpoint_path)
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                eqx.tree_serialise_leaves(ckpt, best_model)

        if verbose and (epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs):
            print(
                f"[RealSpace-Unsup Epoch {epoch:03d}/{cfg.epochs:03d}] "
                f"loss={metrics.loss:.5f} | E/atom={metrics.mean_total_energy_ev_per_atom:.6f} eV | "
                f"dN_L1/e={metrics.scf_density_l1_per_electron:.4e} | "
                f"E_Coul_res={metrics.scf_coulomb_residual_mev_per_atom:.4f} meV/atom | "
                f"dV_rms={metrics.scf_potential_rms_mev:.2f} meV",
                flush=True,
            )

    return best_model, history


def evaluate_realspace_model_bands_and_dirac(
    model: BasisFreeRealSpaceDensityModel,
    ctx: RealSpaceKSContext,
    upf_map: Mapping[int, NormConservingUPF],
    *,
    xc_functional: XCFunctionalName = "PBE",
    points_per_segment: int = 25,
    lobpcg_iters: int = 28,
) -> tuple[BandPathResult, float, Array]:
    """Predict `V_eff[n_theta](r)` from `model` and compute real-space band structure & `K` Dirac gap."""
    n_pred = model(ctx)
    _, veff_ha = evaluate_realspace_hartree_xc_jit(
        n_pred,
        ctx.vloc_active_ha,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.g_cart_masked,
        ctx.coulomb_kernel,
        ctx.omega_bohr3,
        ctx.dv_bohr3,
        ctx.grid_shape,
        xc_functional,
        ctx.rho_core_full_bohr3,
    )
    raw_band = compute_realspace_band_structure(
        ctx,
        upf_map,
        veff_ha[: ctx.n_act_real],
        points_per_segment=points_per_segment,
        fermi_energy_ev=0.0,
        lobpcg_iters=lobpcg_iters,
    )
    k_idx = raw_band.tick_labels.index("K") if "K" in raw_band.tick_labels else 2
    k_pos = raw_band.tick_positions[k_idx]
    ik_dirac = int(np.argmin(np.abs(raw_band.k_dist - k_pos)))
    occ_top = int(round(ctx.n_electrons / 2.0)) - 1
    ef_ev = float(
        0.5
        * (
            raw_band.eigenvalues_ev[ik_dirac, occ_top]
            + raw_band.eigenvalues_ev[ik_dirac, occ_top + 1]
        )
    )
    dirac_gap_mev = float(
        abs(
            raw_band.eigenvalues_ev[ik_dirac, occ_top + 1]
            - raw_band.eigenvalues_ev[ik_dirac, occ_top]
        )
        * 1e3
    )
    shifted_band = BandPathResult(
        k_frac=raw_band.k_frac,
        k_dist=raw_band.k_dist,
        eigenvalues_ev=raw_band.eigenvalues_ev - ef_ev,
        fermi_energy_ev=ef_ev,
        tick_positions=raw_band.tick_positions,
        tick_labels=raw_band.tick_labels,
    )
    return shifted_band, dirac_gap_mev, veff_ha
