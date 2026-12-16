"""Top-level `GenerativeHModel` periodic DFT Hamiltonian neural network in JAX + Equinox.

Synthesizes:
  1. Parity- and time-reversal-complete local `O(2) x Z_2^T` frames (`arXiv:2608.16592v2`),
  2. DeepH-2 Equivariant Local-Coordinate Transformer (`ELCTBlock`, `jax.lax.scan`-folded),
  3. DeepH-E3 spinor Wigner-Eckart `1/2 (x) 1/2* = 0e (+) 1e` Clebsch-Gordan readout,
  4. xDeepH magnetic symmetry (`G_SOC = O(3)_{space+spin} x Z_2^T` and
     `G_non-SOC = O(3)_space x SO(3)_spin x Z_2^T`), and
  5. Optional physics-informed reciprocal-space multipole Ewald electrostatics (`long_range=True`,
     `HamGNN-LR` `arXiv:2603.20007` + `DeepH-Polar` `arXiv:2610.36839` + `UniTB` `arXiv:2610.36135`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.activation import ActivationMode, RadialBesselMLP
from generative_h.elct import ELCTBlock
from generative_h.graph import PeriodicCrystalGraph, attach_reciprocal_grid
from generative_h.heads import Mapping_or_Array, WignerEckartHamiltonianHead
from generative_h.long_range import EquivariantEwaldFieldBlock, LongRangeElectrostaticHead
from generative_h.magnetic import MagneticNodeEdgeInjector
from generative_h.so2_ops import (
    IrrepTuple,
    _is_uniform_channels,
    _resolve_channels_tuple,
    compute_bond_wigner_d_per_l,
)
from generative_h.symmetry import physical_spherical_harmonics


@dataclass(frozen=True)
class GenerativeHConfig:
    """Hyperparameter & symmetry configuration for `GenerativeHModel`."""

    shell_ls: tuple[int, ...] = (0, 0, 1, 1, 2)
    species_table: tuple[int, ...] = (6,)
    species_shell_ls: tuple[tuple[int, ...], ...] | None = None
    universal_basis: bool = False
    super_basis_shells: tuple[int, ...] | None = None
    lmax: int = 4
    c_model: int = 32
    channels_by_l: tuple[int, ...] | None = None
    num_layers: int = 3
    num_heads: int = 4
    ffn_hidden: int = 48
    num_radial_basis: int = 24
    radial_dim: int = 48
    cutoff: float = 8.7
    activation_mode: ActivationMode = "strict"
    spinful_soc: bool = False
    magnetic: bool = False
    lmax_mag: int = 2
    num_mag_radial: int = 8
    mag_cutoff: float = 5.0
    long_range: bool = False
    lr_k_cutoff: float = 2.5
    lr_init_sigma: float = 3.8
    lr_use_monopole: bool = True
    lr_use_dipole: bool = True
    lr_field_feedback: bool = True
    lr_channels: int = 16
    lr_charge_mode: Literal["bond_flux", "atomic"] = "bond_flux"
    lr_potential_feedback: bool = False
    lr_subtract_self_potential: bool = False
    lr_bond_cutoff: float = 3.5

    @property
    def n_sectors(self) -> int:
        """Number of `(t, q)` symmetry sectors: `4` for magnetic+SOC, `2` otherwise."""
        return 4 if (self.spinful_soc and self.magnetic) else 2

    @property
    def is_spinful_output(self) -> bool:
        """True whenever output blocks carry explicit `2 x 2` spin indices (`SOC` or `magnetic`)."""
        return self.spinful_soc or self.magnetic

    @property
    def resolved_species_shells(self) -> tuple[tuple[int, ...], ...]:
        if self.species_shell_ls is not None:
            return tuple(tuple(s) for s in self.species_shell_ls)
        return (tuple(self.shell_ls),) * len(self.species_table)

    @property
    def species_spatial_dims(self) -> tuple[int, ...]:
        return tuple(sum(2 * l + 1 for l in s) for s in self.resolved_species_shells)

    @property
    def species_orbital_dims(self) -> tuple[int, ...]:
        fac = 2 if self.is_spinful_output else 1
        return tuple(fac * d for d in self.species_spatial_dims)

    @property
    def max_orbital_dim(self) -> int:
        return max(self.species_orbital_dims)

    @property
    def resolved_channels_by_l(self) -> tuple[int, ...]:
        """Per-degree channel counts `(C_0, ..., C_{lmax})`."""
        return _resolve_channels_tuple(self.channels_by_l, self.c_model, self.lmax)

    @property
    def resolved_c_model(self) -> int:
        """Maximum channel width across degrees."""
        return max(self.resolved_channels_by_l)

    @property
    def is_heterogeneous_basis(self) -> bool:
        return len(set(self.resolved_species_shells)) > 1


def _resolve_graph_reciprocal_grid(
    graph: PeriodicCrystalGraph, lr_k_cutoff: float
) -> tuple[Array, Array]:
    """Retrieve precomputed `(k_miller, k_mask)` or construct eagerly outside `jax.jit`."""
    if graph.lattice is None or graph.cart_coords is None:
        raise ValueError(
            "Long-range electrostatics (`long_range=True`) requires `graph.lattice` and "
            "`graph.cart_coords` on `PeriodicCrystalGraph`."
        )
    if graph.k_miller is not None and graph.k_mask is not None:
        return graph.k_miller, graph.k_mask
    if isinstance(graph.lattice, jax.core.Tracer):
        raise ValueError(
            "`PeriodicCrystalGraph.k_miller` is None inside `jax.jit`; pass `lr_k_cutoff` to "
            "`build_periodic_graph` / `padded_for_training` or call `attach_reciprocal_grid` first."
        )
    g_k = attach_reciprocal_grid(graph, lr_k_cutoff)
    assert g_k.k_miller is not None and g_k.k_mask is not None
    return g_k.k_miller, g_k.k_mask


class GenerativeHModel(eqx.Module):
    """`O(2) x Z_2^T` Local-Coordinate Transformer for Non-Magnetic, Magnetic & SOC Hamiltonians."""

    config: GenerativeHConfig = eqx.field(static=True)
    node_species_emb: Array
    radial_mlp: RadialBesselMLP
    edge_radial_to_l: Array
    edge_src_species_emb: Array | None
    edge_dst_species_emb: Array | None
    edge_pair_mlp_w: Array | None
    edge_pair_mlp_b: Array | None
    mag_injector: MagneticNodeEdgeInjector | None
    stacked_blocks: ELCTBlock
    lr_field_block: EquivariantEwaldFieldBlock | None
    head: WignerEckartHamiltonianHead
    lr_head: LongRangeElectrostaticHead | None

    def __init__(
        self,
        config: GenerativeHConfig,
        *,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        all_shell_ls = list(config.resolved_species_shells)
        if config.super_basis_shells is not None:
            all_shell_ls.append(tuple(config.super_basis_shells))
        max_l_orb = max(l for shells in all_shell_ls for l in shells)
        min_lmax = max(
            2 * max_l_orb + (1 if config.spinful_soc else 0),
            1 if (config.long_range and config.lr_use_dipole) else 0,
        )
        if config.lmax < min_lmax:
            raise ValueError(
                f"config.lmax={config.lmax} is smaller than required {min_lmax} for shells "
                f"{config.resolved_species_shells} (long_range={config.long_range})."
            )
        self.config = config
        num_species = len(config.species_table)
        num_pairs = 1 if config.universal_basis else (num_species * num_species)
        n_sectors = config.n_sectors

        c_by_l = config.resolved_channels_by_l
        c_max = max(c_by_l)
        c_is_uniform = _is_uniform_channels(c_by_l, c_max)

        # Preserve identical PRNG split sequence when `long_range=False`
        keys = jax.random.split(key, 5 + config.num_layers)
        self.node_species_emb = jax.random.normal(
            keys[0], (num_species, c_max), dtype=dtype
        ) / math.sqrt(c_max)

        self.radial_mlp = RadialBesselMLP(
            cutoff=config.cutoff,
            num_basis=config.num_radial_basis,
            out_dim=config.radial_dim,
            dtype=dtype,
            key=keys[1],
        )
        e_rad = jax.random.normal(
            keys[2],
            (num_pairs, config.radial_dim, c_max, config.lmax + 1),
            dtype=dtype,
        ) / math.sqrt(config.radial_dim)
        if not c_is_uniform:
            rad_mask = np.zeros((1, 1, c_max, config.lmax + 1), dtype=np.float64)
            for l, c_l in enumerate(c_by_l):
                rad_mask[0, 0, :c_l, l] = 1.0
            e_rad = e_rad * jnp.asarray(rad_mask, dtype=dtype)
        self.edge_radial_to_l = e_rad

        if config.universal_basis:
            u_keys = jax.random.split(jax.random.fold_in(keys[2], 991), 3)
            r_scale = 1.0 / math.sqrt(config.radial_dim)
            self.edge_src_species_emb = (
                jax.random.normal(u_keys[0], (num_species, config.radial_dim), dtype=dtype) * r_scale
            )
            self.edge_dst_species_emb = (
                jax.random.normal(u_keys[1], (num_species, config.radial_dim), dtype=dtype) * r_scale
            )
            self.edge_pair_mlp_w = (
                jax.random.normal(u_keys[2], (config.radial_dim, config.radial_dim), dtype=dtype)
                * r_scale
            )
            self.edge_pair_mlp_b = jnp.zeros((config.radial_dim,), dtype=dtype)
        else:
            self.edge_src_species_emb = None
            self.edge_dst_species_emb = None
            self.edge_pair_mlp_w = None
            self.edge_pair_mlp_b = None

        if config.magnetic:
            self.mag_injector = MagneticNodeEdgeInjector(
                num_species=num_species,
                lmax=config.lmax,
                c_model=c_max,
                radial_dim=config.radial_dim,
                lmax_mag=config.lmax_mag,
                num_mag_radial=config.num_mag_radial,
                mag_cutoff=config.mag_cutoff,
                spinful_soc=config.spinful_soc,
                dtype=dtype,
                key=keys[3],
            )
        else:
            self.mag_injector = None

        block_list = [
            ELCTBlock(
                lmax=config.lmax,
                c_model=c_max,
                num_heads=config.num_heads,
                ffn_hidden=config.ffn_hidden,
                radial_dim=config.radial_dim,
                cutoff=config.cutoff,
                channels_by_l=c_by_l,
                n_sectors=n_sectors,
                activation_mode=config.activation_mode,
                dtype=dtype,
                key=keys[4 + i],
            )
            for i in range(config.num_layers)
        ]
        dyn_list = [eqx.filter(b, eqx.is_array) for b in block_list]
        stat_blk = eqx.filter(block_list[0], lambda x: not eqx.is_array(x))
        stacked_dyn = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *dyn_list)
        self.stacked_blocks = eqx.combine(stacked_dyn, stat_blk)

        if config.long_range:
            head_key, lr_key = jax.random.split(keys[-1])
        else:
            head_key = keys[-1]
            lr_key = None

        self.head = WignerEckartHamiltonianHead(
            shell_ls=config.shell_ls,
            lmax=config.lmax,
            c_model=c_max,
            cutoff=config.cutoff,
            num_species=num_species,
            species_shell_ls=config.species_shell_ls,
            universal_basis=config.universal_basis,
            super_basis_shells=config.super_basis_shells,
            spinful_soc=config.spinful_soc,
            magnetic=config.magnetic,
            dtype=dtype,
            key=head_key,
        )

        if config.long_range:
            assert lr_key is not None
            lr_head_key, lr_field_key = jax.random.split(lr_key, 2)
            self.lr_head = LongRangeElectrostaticHead(
                num_species=num_species,
                lmax=config.lmax,
                c_model=c_max,
                species_orbital_dims=config.species_orbital_dims,
                channels_by_l=c_by_l,
                use_monopole=config.lr_use_monopole,
                use_dipole=config.lr_use_dipole,
                charge_mode=config.lr_charge_mode,
                subtract_self_potential=config.lr_subtract_self_potential,
                bond_cutoff=config.lr_bond_cutoff,
                init_sigma=config.lr_init_sigma,
                dtype=dtype,
                key=lr_head_key,
            )
            if config.lr_field_feedback:
                self.lr_field_block = EquivariantEwaldFieldBlock(
                    num_species=num_species,
                    lmax=config.lmax,
                    c_model=c_max,
                    channels_by_l=c_by_l,
                    lr_channels=config.lr_channels,
                    use_monopole=config.lr_use_monopole,
                    use_dipole=config.lr_use_dipole,
                    charge_mode=config.lr_charge_mode,
                    use_potential_feedback=config.lr_potential_feedback,
                    subtract_self_potential=config.lr_subtract_self_potential,
                    bond_cutoff=config.lr_bond_cutoff,
                    dtype=dtype,
                    key=lr_field_key,
                )
            else:
                self.lr_field_block = None
        else:
            self.lr_head = None
            self.lr_field_block = None

    @property
    def blocks(self) -> tuple[ELCTBlock, ...]:
        """Unstack `stacked_blocks` on demand for layer-by-layer inspection."""
        dyn, stat = eqx.partition(self.stacked_blocks, eqx.is_array)
        return tuple(
            eqx.combine(jax.tree_util.tree_map(lambda a, idx=i: a[idx], dyn), stat)
            for i in range(self.config.num_layers)
        )

    def with_onsite_trace_init(self, mean_onsite_blocks: Mapping_or_Array) -> GenerativeHModel:
        """Initialize the O(3)-invariant L=0 scalar on-site bias from training-set averages."""
        new_onsite = self.head.onsite_ls0_even.with_initialized_scalar_bias(mean_onsite_blocks)
        return eqx.tree_at(lambda m: m.head.onsite_ls0_even, self, new_onsite)

    def encode_features(self, graph: PeriodicCrystalGraph) -> tuple[IrrepTuple, IrrepTuple]:
        """Run local equivariant message passing and return final `(v, e)` per-degree tuples."""
        cfg = self.config
        dtype = self.node_species_emb.dtype
        n_sectors = cfg.n_sectors
        c_by_l = cfg.resolved_channels_by_l
        n_nodes = graph.species_idx.shape[0]
        n_edges = graph.edge_src.shape[0]

        # 1. Zero-padding scatter-free per-l vertex initialization in (sector=0 [0ee], l=0, m=0)
        v0 = self.node_species_emb[graph.species_idx] * graph.node_mask[:, None].astype(dtype)
        v_0_full = jnp.zeros((n_nodes, c_by_l[0], n_sectors, 1), dtype=dtype).at[:, :, 0, 0].set(
            v0[:, : c_by_l[0]]
        )
        v: IrrepTuple = (v_0_full,) + tuple(
            jnp.zeros((n_nodes, c_l, n_sectors, 2 * l + 1), dtype=dtype)
            for l, c_l in enumerate(c_by_l[1:], start=1)
        )

        # 2. Radial basis + optional smooth magnetic node/edge injection (mTACE + xDeepH)
        radial_emb = self.radial_mlp(graph.edge_dist) * graph.edge_mask[:, None].astype(dtype)
        if self.mag_injector is not None:
            v_inj, radial_emb = self.mag_injector(
                v_init=v,
                radial_emb=radial_emb,
                mag_moments=graph.magnetic_moments.astype(dtype),
                species_idx=graph.species_idx,
                edge_src=graph.edge_src,
                edge_dst=graph.edge_dst,
                node_mask=graph.node_mask,
                edge_mask=graph.edge_mask,
            )
            assert isinstance(v_inj, tuple)
            v = v_inj

        # 3. Zero-padding per-l edge initialization: radial basis * Y_l(r_hat) in sector 0
        sh_edge = physical_spherical_harmonics(cfg.lmax, graph.edge_vec, normalize=True)
        if self.edge_src_species_emb is not None:
            assert (
                self.edge_dst_species_emb is not None
                and self.edge_pair_mlp_w is not None
                and self.edge_pair_mlp_b is not None
            )
            pair_h = (
                radial_emb
                + self.edge_src_species_emb[graph.species_idx[graph.edge_src]]
                + self.edge_dst_species_emb[graph.species_idx[graph.edge_dst]]
            )
            pair_rad = (
                jax.nn.silu(pair_h) @ self.edge_pair_mlp_w + self.edge_pair_mlp_b
            ) * graph.edge_mask[:, None].astype(dtype)
            rad_weights = jnp.einsum("er,rcl->ecl", pair_rad, self.edge_radial_to_l[0])
        elif self.edge_radial_to_l.shape[0] == 1:
            rad_weights = jnp.einsum("er,rcl->ecl", radial_emb, self.edge_radial_to_l[0])
        else:
            pair_idx = (
                graph.species_idx[graph.edge_src] * len(cfg.species_table)
                + graph.species_idx[graph.edge_dst]
            )
            all_rad = jnp.einsum("er,prcl->epcl", radial_emb, self.edge_radial_to_l)
            rad_weights = all_rad[jnp.arange(n_edges, dtype=jnp.int32), pair_idx]

        e_mask_f = graph.edge_mask[:, None, None].astype(dtype)
        e_list: list[Array] = []
        for l, c_l in enumerate(c_by_l):
            sh_l = sh_edge[:, l * l : (l + 1) * (l + 1)]
            e_pos_l = (rad_weights[:, :c_l, l : l + 1] * sh_l[:, None, :]) * e_mask_f
            e_l = jnp.zeros((n_edges, c_l, n_sectors, 2 * l + 1), dtype=dtype)
            e_l = e_l.at[:, :, 0, :].set(e_pos_l)
            e_list.append(e_l)
        e: IrrepTuple = tuple(e_list)

        # 4. Precompute per-degree J-absorbed bond-frame O(2) x Z_2^T Wigner-D blocks (zero padding!)
        bond_wigner_d = compute_bond_wigner_d_per_l(graph.edge_vec, cfg.lmax, n_sectors=n_sectors)

        # 5. Execute stacked ELCT blocks via `jax.lax.scan` (single-layer XLA compilation!)
        dyn_blocks, static_block = eqx.partition(self.stacked_blocks, eqx.is_array)

        def _scan_step(
            carry: tuple[IrrepTuple, IrrepTuple], dyn_blk: ELCTBlock
        ) -> tuple[tuple[IrrepTuple, IrrepTuple], None]:
            v_curr, e_curr = carry
            blk = eqx.combine(dyn_blk, static_block)
            v_next, e_next = blk(
                v=v_curr,
                e=e_curr,
                edge_src=graph.edge_src,
                edge_dst=graph.edge_dst,
                edge_dist=graph.edge_dist,
                radial_emb=radial_emb,
                bond_wigner_d=bond_wigner_d,
                node_mask=graph.node_mask,
                edge_mask=graph.edge_mask,
            )
            assert isinstance(v_next, tuple) and isinstance(e_next, tuple)
            return (v_next, e_next), None

        if self.lr_field_block is None:
            (v, e), _ = jax.lax.scan(_scan_step, (v, e), dyn_blocks)
        else:
            k_miller, k_mask = _resolve_graph_reciprocal_grid(graph, cfg.lr_k_cutoff)
            assert graph.lattice is not None and graph.cart_coords is not None
            if cfg.num_layers >= 2:
                split_idx = max(1, cfg.num_layers // 2)
                pre_blocks = jax.tree_util.tree_map(lambda a: a[:split_idx], dyn_blocks)
                post_blocks = jax.tree_util.tree_map(lambda a: a[split_idx:], dyn_blocks)
                (v, e), _ = jax.lax.scan(_scan_step, (v, e), pre_blocks)
                v = self.lr_field_block(
                    v=v,
                    species_idx=graph.species_idx,
                    lattice=graph.lattice,
                    cart_coords=graph.cart_coords,
                    k_miller=k_miller,
                    k_mask=k_mask,
                    node_mask=graph.node_mask,
                    edge_src=graph.edge_src,
                    edge_dst=graph.edge_dst,
                    edge_dist=graph.edge_dist,
                    edge_mask=graph.edge_mask,
                )
                (v, e), _ = jax.lax.scan(_scan_step, (v, e), post_blocks)
            else:
                (v, e), _ = jax.lax.scan(_scan_step, (v, e), dyn_blocks)
                v = self.lr_field_block(
                    v=v,
                    species_idx=graph.species_idx,
                    lattice=graph.lattice,
                    cart_coords=graph.cart_coords,
                    k_miller=k_miller,
                    k_mask=k_mask,
                    node_mask=graph.node_mask,
                    edge_src=graph.edge_src,
                    edge_dst=graph.edge_dst,
                    edge_dist=graph.edge_dist,
                    edge_mask=graph.edge_mask,
                )
        return v, e

    def predict_electrostatics(
        self, graph: PeriodicCrystalGraph
    ) -> tuple[Array, Array, Array | None]:
        """Inspect learned `(phi_ev, q_neutral, p_cart)` from the reciprocal multipole Ewald head."""
        if self.lr_head is None:
            raise ValueError("`predict_electrostatics` requires `config.long_range=True`.")
        k_miller, k_mask = _resolve_graph_reciprocal_grid(graph, self.config.lr_k_cutoff)
        assert graph.lattice is not None and graph.cart_coords is not None
        v, _ = self.encode_features(graph)
        return self.lr_head.compute_site_potentials(
            v=v,
            species_idx=graph.species_idx,
            lattice=graph.lattice,
            cart_coords=graph.cart_coords,
            k_miller=k_miller,
            k_mask=k_mask,
            node_mask=graph.node_mask,
            edge_src=graph.edge_src,
            edge_dst=graph.edge_dst,
            edge_dist=graph.edge_dist,
            edge_mask=graph.edge_mask,
        )

    def __call__(self, graph: PeriodicCrystalGraph) -> tuple[Array, Array]:
        """Predict Hermitian `(H_onsite, H_offsite)` blocks in eV for a `PeriodicCrystalGraph`."""
        v, e = self.encode_features(graph)

        # 6. Short-range Hermitian orbital blocks via Wigner-Eckart Clebsch-Gordan head
        h_on, h_off = self.head(
            v=v,
            e=e,
            species_idx=graph.species_idx,
            edge_src=graph.edge_src,
            edge_dst=graph.edge_dst,
            edge_dist=graph.edge_dist,
            conj_edge_index=graph.conj_edge_index,
            node_mask=graph.node_mask,
            edge_mask=graph.edge_mask,
            magnetic_moments=graph.magnetic_moments,
        )

        # 7. Optional physics-informed reciprocal-space multipole Ewald electrostatic correction
        if self.lr_head is not None:
            k_miller, k_mask = _resolve_graph_reciprocal_grid(graph, self.config.lr_k_cutoff)
            assert graph.lattice is not None and graph.cart_coords is not None
            h_lr_on, h_lr_off = self.lr_head(
                v=v,
                species_idx=graph.species_idx,
                edge_src=graph.edge_src,
                edge_dst=graph.edge_dst,
                lattice=graph.lattice,
                cart_coords=graph.cart_coords,
                k_miller=k_miller,
                k_mask=k_mask,
                node_mask=graph.node_mask,
                edge_mask=graph.edge_mask,
                edge_dist=graph.edge_dist,
                s_onsite=graph.s_onsite,
                s_offsite=graph.s_offsite,
                out_dtype=h_on.dtype,
            )
            h_on = h_on + h_lr_on
            h_off = h_off + h_lr_off
            h_on = 0.5 * (h_on + jnp.conj(jnp.swapaxes(h_on, -1, -2)))
            h_off = 0.5 * (
                h_off + jnp.conj(jnp.swapaxes(h_off[graph.conj_edge_index], -1, -2))
            )

        return h_on, h_off
