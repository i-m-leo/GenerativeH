"""Top-level `GenerativeHModel` periodic DFT Hamiltonian neural network in JAX + Equinox."""

from __future__ import annotations

import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from generative_h.activation import ActivationMode, RadialBesselMLP
from generative_h.elct import ELCTBlock
from generative_h.graph import PeriodicCrystalGraph
from generative_h.heads import Mapping_or_Array, WignerEckartHamiltonianHead
from generative_h.so2_ops import compute_bond_wigner_d
from generative_h.symmetry import physical_spherical_harmonics


@dataclass(frozen=True)
class GenerativeHConfig:
    """Hyperparameter & symmetry configuration for `GenerativeHModel`.

    Attributes
    ----------
    shell_ls:
        Orbital angular momentum shells per site, e.g. `(0, 0, 1, 1, 2)` (`2s2p1d`, 13 orbitals)
        for Carbon in ABACUS.
    species_table:
        Supported atomic numbers `(Z_0, Z_1, ...)`, e.g. `(6,)` for Graphene.
    lmax:
        Maximum internal spherical harmonic degree (`lmax >= 2 * max(shell_ls)`, or `+1` with SOC).
    c_model:
        Equivariant channel multiplicity per `(sigma, l)` irrep.
    num_layers:
        Number of stacked DeepH-2 / EquiformerV3 `ELCTBlock` layers.
    num_heads:
        Number of attention heads in `SO2MultiHeadVertexAttention`.
    ffn_hidden:
        Hidden channel width inside vertex and edge equivariant SwiGLU FFNs.
    num_radial_basis:
        Number of smooth Bessel radial basis functions.
    radial_dim:
        Dimension of MLP-projected radial bond embeddings.
    cutoff:
        Spatial cutoff radius in Angstrom (`8.7` A covers full `2 * 8.0 Bohr` ABACUS NAO pairs).
    activation_mode:
        `'strict'` (default, exact machine-precision O(3) equivariance protecting k-space band
        degeneracies) or `'s2'` (EquiformerV3 `SwiGLU-S²` spherical quadrature activation).
    spinful_soc:
        Enable complex `2*N_orb x 2*N_orb` Spin-Orbit Coupling output head (`SU(2) x O(3) x {I, T}`).
    magnetic:
        When `spinful_soc=True`, also enable time-reversal-odd (`t = -1`) magnetic channels.
    """

    shell_ls: tuple[int, ...] = (0, 0, 1, 1, 2)
    species_table: tuple[int, ...] = (6,)
    species_shell_ls: tuple[tuple[int, ...], ...] | None = None
    lmax: int = 4
    c_model: int = 32
    num_layers: int = 3
    num_heads: int = 4
    ffn_hidden: int = 48
    num_radial_basis: int = 24
    radial_dim: int = 48
    cutoff: float = 8.7
    activation_mode: ActivationMode = "strict"
    spinful_soc: bool = False
    magnetic: bool = False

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
        fac = 2 if self.spinful_soc else 1
        return tuple(fac * d for d in self.species_spatial_dims)

    @property
    def max_orbital_dim(self) -> int:
        return max(self.species_orbital_dims)

    @property
    def is_heterogeneous_basis(self) -> bool:
        return len(set(self.resolved_species_shells)) > 1


class GenerativeHModel(eqx.Module):
    """EquiformerV3 + DeepH-2 SO(2)/O(2) Local-Coordinate Transformer for Periodic Hamiltonians."""

    config: GenerativeHConfig = eqx.field(static=True)
    node_species_emb: Array  # (num_species, c_model) -> initializes (sigma=+1, l=0)
    radial_mlp: RadialBesselMLP
    edge_radial_to_l: Array  # (num_species^2, radial_dim, c_model, lmax + 1)
    blocks: tuple[ELCTBlock, ...]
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

        keys = jax.random.split(key, 4 + config.num_layers)
        self.node_species_emb = jax.random.normal(
            keys[0], (num_species, config.c_model), dtype=dtype
        ) / math.sqrt(config.c_model)

        self.radial_mlp = RadialBesselMLP(
            cutoff=config.cutoff,
            num_basis=config.num_radial_basis,
            out_dim=config.radial_dim,
            dtype=dtype,
            key=keys[1],
        )
        self.edge_radial_to_l = jax.random.normal(
            keys[2],
            (num_pairs, config.radial_dim, config.c_model, config.lmax + 1),
            dtype=dtype,
        ) / math.sqrt(config.radial_dim)

        self.blocks = tuple(
            ELCTBlock(
                lmax=config.lmax,
                c_model=config.c_model,
                num_heads=config.num_heads,
                ffn_hidden=config.ffn_hidden,
                radial_dim=config.radial_dim,
                cutoff=config.cutoff,
                activation_mode=config.activation_mode,
                dtype=dtype,
                key=keys[3 + i],
            )
            for i in range(config.num_layers)
        )

        self.head = WignerEckartHamiltonianHead(
            shell_ls=config.shell_ls,
            lmax=config.lmax,
            c_model=config.c_model,
            cutoff=config.cutoff,
            num_species=num_species,
            species_shell_ls=config.species_shell_ls,
            spinful_soc=config.spinful_soc,
            magnetic=config.magnetic,
            dtype=dtype,
            key=keys[-1],
        )

    def with_onsite_trace_init(self, mean_onsite_blocks: Mapping_or_Array) -> GenerativeHModel:
        """Initialize the O(3)-invariant L=0 scalar on-site bias from training-set averages."""
        new_onsite = self.head.onsite_ls0_even.with_initialized_scalar_bias(mean_onsite_blocks)
        return eqx.tree_at(lambda m: m.head.onsite_ls0_even, self, new_onsite)

    def __call__(self, graph: PeriodicCrystalGraph) -> tuple[Array, Array]:
        """Predict `(H_onsite, H_offsite)` blocks in eV for a `PeriodicCrystalGraph`.

        Returns
        -------
        `H_onsite`:
            `(N, D_orb, D_orb)` Hermitian on-site blocks `H_{ii}(0)`.
        `H_offsite`:
            `(E, D_orb, D_orb)` off-site blocks `H_{ij}(R)` satisfying `H_{ij}(R) = H_{ji}(-R)^dagger`.
        """
        cfg = self.config
        dtype = self.node_species_emb.dtype
        n_nodes = graph.species_idx.shape[0]
        n_edges = graph.edge_src.shape[0]
        d_sh = (cfg.lmax + 1) ** 2

        # 1. Initialize vertex features v_i: species scalar embedding in (sigma=+1, l=0)
        v = jnp.zeros((n_nodes, cfg.c_model, 2, d_sh), dtype=dtype)
        v0 = self.node_species_emb[graph.species_idx] * graph.node_mask[:, None].astype(dtype)
        v = v.at[:, :, 0, 0].set(v0)

        # 2. Initialize edge features e_{ij}(R): radial basis * spherical harmonics Y_l(r_hat)
        # Note: Y_l(r_hat) has natural spatial parity p = (-1)^l -> sigma = p*(-1)^l = +1 (index 0)!
        radial_emb = self.radial_mlp(graph.edge_dist) * graph.edge_mask[:, None].astype(dtype)
        sh_edge = physical_spherical_harmonics(cfg.lmax, graph.edge_vec, normalize=True)  # (E, D)
        pair_idx = (
            graph.species_idx[graph.edge_src] * len(cfg.species_table)
            + graph.species_idx[graph.edge_dst]
        )
        rad_weights = jnp.einsum(
            "er,ercl->ecl", radial_emb, self.edge_radial_to_l[pair_idx]
        )  # (E, C, lmax + 1)

        e_pos = jnp.zeros((n_edges, cfg.c_model, d_sh), dtype=dtype)
        for l in range(cfg.lmax + 1):
            sl = slice(l * l, (l + 1) * (l + 1))
            e_pos = e_pos.at[:, :, sl].set(rad_weights[:, :, l : l + 1] * sh_edge[:, None, sl])
        e_pos = e_pos * graph.edge_mask[:, None, None].astype(dtype)
        e = jnp.stack([e_pos, jnp.zeros_like(e_pos)], axis=2)  # (E, C, 2, D)

        # 3. Precompute bond-frame Wigner-D matrices once for the entire ELCT stack
        bond_wigner_d = compute_bond_wigner_d(graph.edge_vec, cfg.lmax)

        # 4. Run stacked DeepH-2 / EquiformerV3 ELCT blocks
        for block in self.blocks:
            v, e = block(
                v=v,
                e=e,
                edge_src=graph.edge_src,
                edge_dst=graph.edge_dst,
                edge_dist=graph.edge_dist,
                radial_emb=radial_emb,
                bond_wigner_d=bond_wigner_d,
                node_mask=graph.node_mask,
                edge_mask=graph.edge_mask,
            )

        # 5. Reconstruct Hermitian orbital blocks via Wigner-Eckart Clebsch-Gordan head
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
        )
