"""Top-level `GenerativeHModel` periodic DFT Hamiltonian neural network in JAX + Equinox.

Synthesizes:
  1. Parity- and time-reversal-complete local `O(2) x Z_2^T` frames (`arXiv:2608.16592v2`),
  2. DeepH-2 Equivariant Local-Coordinate Transformer (`ELCTBlock`, `jax.lax.scan`-folded),
  3. DeepH-E3 spinor Wigner-Eckart `1/2 (x) 1/2* = 0e (+) 1e` Clebsch-Gordan readout, and
  4. xDeepH magnetic symmetry (`G_SOC = O(3)_{space+spin} x Z_2^T` and
     `G_non-SOC = O(3)_space x SO(3)_spin x Z_2^T`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.activation import ActivationMode, RadialBesselMLP
from generative_h.elct import ELCTBlock
from generative_h.graph import PeriodicCrystalGraph
from generative_h.heads import Mapping_or_Array, WignerEckartHamiltonianHead
from generative_h.magnetic import MagneticNodeEdgeInjector
from generative_h.so2_ops import (
    _active_cl_mask,
    _degree_index_map,
    _is_uniform_channels,
    _resolve_channels_tuple,
    _scalar_00_mask,
    compute_bond_wigner_d,
)
from generative_h.symmetry import physical_spherical_harmonics


@dataclass(frozen=True)
class GenerativeHConfig:
    """Hyperparameter & symmetry configuration for `GenerativeHModel`."""

    shell_ls: tuple[int, ...] = (0, 0, 1, 1, 2)
    species_table: tuple[int, ...] = (6,)
    species_shell_ls: tuple[tuple[int, ...], ...] | None = None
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


class GenerativeHModel(eqx.Module):
    """`O(2) x Z_2^T` Local-Coordinate Transformer for Non-Magnetic, Magnetic & SOC Hamiltonians."""

    config: GenerativeHConfig = eqx.field(static=True)
    node_species_emb: Array
    radial_mlp: RadialBesselMLP
    edge_radial_to_l: Array
    mag_injector: MagneticNodeEdgeInjector | None
    stacked_blocks: ELCTBlock
    head: WignerEckartHamiltonianHead

    def __init__(
        self,
        config: GenerativeHConfig,
        *,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        max_l_orb = max(l for shells in config.resolved_species_shells for l in shells)
        min_lmax = 2 * max_l_orb + (1 if config.spinful_soc else 0)
        if config.lmax < min_lmax:
            raise ValueError(
                f"config.lmax={config.lmax} is smaller than required {min_lmax} for shells {config.resolved_species_shells}."
            )
        self.config = config
        num_species = len(config.species_table)
        num_pairs = num_species * num_species
        n_sectors = config.n_sectors

        c_by_l = config.resolved_channels_by_l
        c_max = max(c_by_l)
        c_is_uniform = _is_uniform_channels(c_by_l, c_max)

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

        self.head = WignerEckartHamiltonianHead(
            shell_ls=config.shell_ls,
            lmax=config.lmax,
            c_model=c_max,
            cutoff=config.cutoff,
            num_species=num_species,
            species_shell_ls=config.species_shell_ls,
            spinful_soc=config.spinful_soc,
            magnetic=config.magnetic,
            dtype=dtype,
            key=keys[-1],
        )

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

    def __call__(self, graph: PeriodicCrystalGraph) -> tuple[Array, Array]:
        """Predict Hermitian `(H_onsite, H_offsite)` blocks in eV for a `PeriodicCrystalGraph`."""
        cfg = self.config
        dtype = self.node_species_emb.dtype
        d_sh = (cfg.lmax + 1) ** 2
        n_sectors = cfg.n_sectors

        # 1. Vectorized scatter-free vertex initialization in (sector=0 [0ee], l=0, m=0)
        v0 = self.node_species_emb[graph.species_idx] * graph.node_mask[:, None].astype(dtype)
        mask_00 = jnp.asarray(_scalar_00_mask(d_sh, n_sectors), dtype=dtype)
        v = v0[:, :, None, None] * mask_00  # (N, C, n_sectors, D)

        # 2. Radial basis + optional smooth magnetic node/edge injection (mTACE + xDeepH)
        radial_emb = self.radial_mlp(graph.edge_dist) * graph.edge_mask[:, None].astype(dtype)
        if self.mag_injector is not None:
            v, radial_emb = self.mag_injector(
                v_init=v,
                radial_emb=radial_emb,
                mag_moments=graph.magnetic_moments.astype(dtype),
                species_idx=graph.species_idx,
                edge_src=graph.edge_src,
                edge_dst=graph.edge_dst,
                node_mask=graph.node_mask,
                edge_mask=graph.edge_mask,
            )

        # 3. Vectorized loop-free edge initialization: radial basis * Y_l(r_hat) in sector 0
        sh_edge = physical_spherical_harmonics(cfg.lmax, graph.edge_vec, normalize=True)
        if self.edge_radial_to_l.shape[0] == 1:
            rad_weights = jnp.einsum("er,rcl->ecl", radial_emb, self.edge_radial_to_l[0])
        else:
            pair_idx = (
                graph.species_idx[graph.edge_src] * len(cfg.species_table)
                + graph.species_idx[graph.edge_dst]
            )
            all_rad = jnp.einsum("er,prcl->epcl", radial_emb, self.edge_radial_to_l)
            rad_weights = all_rad[jnp.arange(graph.edge_src.shape[0], dtype=jnp.int32), pair_idx]
        l_map = _degree_index_map(cfg.lmax)
        e_pos = (rad_weights[:, :, l_map] * sh_edge[:, None, :]) * graph.edge_mask[
            :, None, None
        ].astype(dtype)
        z_sec = jnp.zeros_like(e_pos)
        e = (
            jnp.stack([e_pos, z_sec], axis=2)
            if n_sectors == 2
            else jnp.stack([e_pos, z_sec, z_sec, z_sec], axis=2)
        )
        c_by_l = cfg.resolved_channels_by_l
        if not _is_uniform_channels(c_by_l, max(c_by_l)):
            e = e * jnp.asarray(_active_cl_mask(c_by_l, cfg.lmax), dtype=dtype)

        # 4. Precompute J-absorbed bond-frame O(2) x Z_2^T Wigner-D matrices once
        bond_wigner_d = compute_bond_wigner_d(graph.edge_vec, cfg.lmax, n_sectors=n_sectors)

        # 5. Execute stacked ELCT blocks via `jax.lax.scan` (single-layer XLA compilation!)
        dyn_blocks, static_block = eqx.partition(self.stacked_blocks, eqx.is_array)

        def _scan_step(
            carry: tuple[Array, Array], dyn_blk: ELCTBlock
        ) -> tuple[tuple[Array, Array], None]:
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
            return (v_next, e_next), None

        (v, e), _ = jax.lax.scan(_scan_step, (v, e), dyn_blocks)

        # 6. Reconstruct Hermitian orbital blocks via Wigner-Eckart Clebsch-Gordan head
        return self.head(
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
