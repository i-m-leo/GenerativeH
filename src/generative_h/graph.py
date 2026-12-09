"""Periodic crystal structure, neighbor multi-graph construction, conjugate-pair indexing,
and static bucket padding for single-compile JAX/XLA execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array


@dataclass(frozen=True)
class OrbitalBasisSpec:
    """Atomic orbital shell specification for an element or uniform basis set.

    Parameters
    ----------
    element_orbitals:
        Mapping from atomic number `Z` (e.g. `6` for Carbon) to sequence of shell
        angular momenta `l` (e.g. `(0, 0, 1, 1, 2)` for `2s2p1d`, 13 orbitals/atom).
    spinful:
        Whether Hamiltonian blocks carry explicit spin-1/2 SOC degrees of freedom.
    """

    element_orbitals: Mapping[int, tuple[int, ...]]
    spinful: bool = False

    def orbitals_for_z(self, z: int) -> tuple[int, ...]:
        return tuple(self.element_orbitals[int(z)])

    def num_spatial_orbitals(self, z: int) -> int:
        return sum(2 * l + 1 for l in self.orbitals_for_z(z))

    def num_orbitals(self, z: int) -> int:
        factor = 2 if self.spinful else 1
        return factor * self.num_spatial_orbitals(z)

    @property
    def max_orbital_l(self) -> int:
        return max(max(ls) for ls in self.element_orbitals.values())

    @property
    def max_coupled_l(self) -> int:
        """Maximum coupled angular momentum L_max = 2 * l_orb_max (+ 1 if spinful SOC)."""
        return 2 * self.max_orbital_l + (1 if self.spinful else 0)


@dataclass(frozen=True)
class CrystalStructure:
    """3D periodic crystal unit cell in Cartesian physical coordinates (Angstrom)."""

    lattice: np.ndarray  # (3, 3) row-wise lattice vectors [a1; a2; a3] in Angstrom
    atomic_numbers: np.ndarray  # (N,) int32 atomic numbers Z_i
    cart_coords: np.ndarray  # (N, 3) Cartesian positions in Angstrom
    fermi_energy_ev: float = 0.0

    @property
    def num_atoms(self) -> int:
        return int(self.atomic_numbers.shape[0])

    @property
    def reciprocal_lattice(self) -> np.ndarray:
        """Row-wise reciprocal lattice vectors `[b1; b2; b3]` satisfying `a_i . b_j = 2*pi delta_ij`."""
        return 2.0 * np.pi * np.linalg.inv(self.lattice).T


class PeriodicCrystalGraph(eqx.Module):
    """JAX PyTree representing a periodic crystal multi-graph for GenerativeH.

    Every directed off-site bond `e` represents an atom pair `(src=i, dst=j)` across
    integer lattice translation `R = cell_shifts[e]` with relative displacement:
        `edge_vec[e] = cart_coords[j] + cell_shifts[e] @ lattice - cart_coords[i]`
    matching the Hamiltonian block convention `H_{ij}(R) = <phi_{i, 0} | H | phi_{j, R}>`.

    Each edge `e = (i, j, R)` has an exact conjugate index `conj_edge_index[e] = e_bar`
    corresponding to `(j, i, -R)` so exact Hermiticity `H_{ij}(R) = H_{ji}(-R)^dagger`
    is guaranteed algebraically.
    """

    atomic_numbers: Array  # (N,) int32
    species_idx: Array  # (N,) int32 mapped into 0..num_species-1
    edge_src: Array  # (E,) int32 row atom index i
    edge_dst: Array  # (E,) int32 col atom index j
    cell_shifts: Array  # (E, 3) int32 lattice translation (R1, R2, R3)
    edge_vec: Array  # (E, 3) float Cartesian vector r_j + R @ L - r_i
    edge_dist: Array  # (E,) float Euclidean distance ||edge_vec||
    conj_edge_index: Array  # (E,) int32 index of conjugate edge (j, i, -R)
    node_mask: Array  # (N,) bool (False on padded dummy nodes)
    edge_mask: Array  # (E,) bool (False on padded dummy edges)


def enumerate_lattice_translations(lattice: np.ndarray, cutoff: float) -> np.ndarray:
    """Compute integer lattice shifts `(R1, R2, R3)` capable of intersecting a sphere of `cutoff`."""
    # Perpendicular heights of the parallelopiped faces = 1 / ||b_i / (2 pi)||
    inv_lat_cols = np.linalg.norm(np.linalg.inv(lattice), axis=0)
    max_n = np.ceil(cutoff * inv_lat_cols).astype(int) + 1
    r1 = np.arange(-max_n[0], max_n[0] + 1)
    r2 = np.arange(-max_n[1], max_n[1] + 1)
    r3 = np.arange(-max_n[2], max_n[2] + 1)
    grid = np.stack(np.meshgrid(r1, r2, r3, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid.astype(np.int32)


def build_periodic_graph(
    structure: CrystalStructure,
    cutoff: float,
    species_table: Sequence[int] = (6,),
    explicit_pairs: np.ndarray | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> PeriodicCrystalGraph:
    """Construct a periodic crystal multi-graph with exact conjugate-pair indexing.

    Parameters
    ----------
    structure:
        Periodic crystal structure (`lattice`, `atomic_numbers`, `cart_coords`).
    cutoff:
        Spatial cutoff radius in Angstrom (`d_ij <= cutoff`).
    species_table:
        Ordered list of supported atomic numbers `Z`, mapping `Z -> 0..len-1`.
    explicit_pairs:
        Optional `(M, 5)` integer array `[R1, R2, R3, i_atom, j_atom]` (e.g. from ABACUS CSR
        sparsity pattern). Off-site pairs `(i != j or R != 0)` within `cutoff` (plus any missing
        conjugate partners) are included in deterministic lexicographic order.
    dtype:
        Floating-point precision (`jnp.float64` or `jnp.float32`).
    """
    n_atoms = structure.num_atoms
    z_to_idx = {int(z): idx for idx, z in enumerate(species_table)}
    species_idx = np.array([z_to_idx[int(z)] for z in structure.atomic_numbers], dtype=np.int32)

    if explicit_pairs is not None:
        pair_set: set[tuple[int, int, int, int, int]] = set()
        for row in explicit_pairs:
            r1, r2, r3, ia, ja = (int(x) for x in row)
            if ia == ja and r1 == 0 and r2 == 0 and r3 == 0:
                continue
            vec = (
                structure.cart_coords[ja]
                + (
                    r1 * structure.lattice[0]
                    + r2 * structure.lattice[1]
                    + r3 * structure.lattice[2]
                )
                - structure.cart_coords[ia]
            )
            if float(np.linalg.norm(vec)) <= cutoff:
                pair_set.add((r1, r2, r3, ia, ja))
                pair_set.add((-r1, -r2, -r3, ja, ia))
        sorted_keys = sorted(pair_set)
        if sorted_keys:
            arr = np.array(sorted_keys, dtype=np.int32)
            shifts = arr[:, :3]
            src = arr[:, 3]
            dst = arr[:, 4]
        else:
            shifts = np.zeros((0, 3), dtype=np.int32)
            src = np.zeros((0,), dtype=np.int32)
            dst = np.zeros((0,), dtype=np.int32)
    else:
        grid_r = enumerate_lattice_translations(structure.lattice, cutoff)
        shift_cart = grid_r @ structure.lattice  # (G, 3)
        # Compute all (G, N, N, 3) displacements: r_j + R - r_i
        diff = (
            structure.cart_coords[None, None, :, :]
            + shift_cart[:, None, None, :]
            - structure.cart_coords[None, :, None, :]
        )
        dist = np.linalg.norm(diff, axis=-1)  # (G, N, N)
        is_zero_r = np.all(grid_r == 0, axis=-1)[:, None, None]
        is_diag = np.eye(n_atoms, dtype=bool)[None, :, :]
        valid = (dist <= cutoff) & ~(is_zero_r & is_diag)
        g_idx, i_idx, j_idx = np.where(valid)

        tuples = [
            (int(grid_r[g, 0]), int(grid_r[g, 1]), int(grid_r[g, 2]), int(i), int(j))
            for g, i, j in zip(g_idx, i_idx, j_idx, strict=True)
        ]
        tuples.sort()
        arr = np.array(tuples, dtype=np.int32)
        shifts = arr[:, :3]
        src = arr[:, 3]
        dst = arr[:, 4]

    edge_vec = structure.cart_coords[dst] + shifts @ structure.lattice - structure.cart_coords[src]
    edge_dist = np.linalg.norm(edge_vec, axis=-1)

    # Build exact conjugate index mapping (R1, R2, R3, i, j) <-> (-R1, -R2, -R3, j, i)
    key_to_idx = {
        (int(shifts[e, 0]), int(shifts[e, 1]), int(shifts[e, 2]), int(src[e]), int(dst[e])): e
        for e in range(len(src))
    }
    conj_idx = np.array(
        [
            key_to_idx[
                (
                    -int(shifts[e, 0]),
                    -int(shifts[e, 1]),
                    -int(shifts[e, 2]),
                    int(dst[e]),
                    int(src[e]),
                )
            ]
            for e in range(len(src))
        ],
        dtype=np.int32,
    )

    return PeriodicCrystalGraph(
        atomic_numbers=jnp.asarray(structure.atomic_numbers, dtype=jnp.int32),
        species_idx=jnp.asarray(species_idx, dtype=jnp.int32),
        edge_src=jnp.asarray(src, dtype=jnp.int32),
        edge_dst=jnp.asarray(dst, dtype=jnp.int32),
        cell_shifts=jnp.asarray(shifts, dtype=jnp.int32),
        edge_vec=jnp.asarray(edge_vec, dtype=dtype),
        edge_dist=jnp.asarray(edge_dist, dtype=dtype),
        conj_edge_index=jnp.asarray(conj_idx, dtype=jnp.int32),
        node_mask=jnp.ones((n_atoms,), dtype=bool),
        edge_mask=jnp.ones((len(src),), dtype=bool),
    )


def pad_periodic_graph(
    graph: PeriodicCrystalGraph,
    max_nodes: int,
    max_edges: int,
    cutoff: float,
    dtype: jnp.dtype | None = None,
) -> PeriodicCrystalGraph:
    """Pad a `PeriodicCrystalGraph` to static `(max_nodes, max_edges)` shapes for `jax.jit`.

    Dummy nodes are isolated and dummy edges are placed beyond `cutoff` (`cutoff + 1.0`)
    along `[0, 0, cutoff + 1.0]` with `edge_mask = False` and self-conjugate indexing,
    guaranteeing zero message leakage into real nodes or real edges.
    """
    n_real = int(graph.atomic_numbers.shape[0])
    e_real = int(graph.edge_src.shape[0])
    # Ensure at least 1 dummy node slot so dummy edges never scatter into real nodes!
    if max_nodes < n_real + 1 and max_edges > e_real:
        raise ValueError(
            f"When padding edges ({e_real} -> {max_edges}), max_nodes ({max_nodes}) "
            f"must be >= n_real + 1 ({n_real + 1}) so dummy edges target a dummy node."
        )
    if max_nodes < n_real or max_edges < e_real:
        raise ValueError(
            f"Target ({max_nodes}, {max_edges}) smaller than graph ({n_real}, {e_real})."
        )

    dn = max_nodes - n_real
    de = max_edges - e_real
    target_dtype = graph.edge_vec.dtype if dtype is None else jnp.dtype(dtype)
    dummy_node = n_real if dn > 0 else 0

    atomic_numbers = jnp.pad(
        graph.atomic_numbers, (0, dn), constant_values=int(graph.atomic_numbers[0])
    )
    species_idx = jnp.pad(graph.species_idx, (0, dn), constant_values=0)
    node_mask = jnp.pad(graph.node_mask, (0, dn), constant_values=False)

    edge_src = jnp.pad(graph.edge_src, (0, de), constant_values=dummy_node)
    edge_dst = jnp.pad(graph.edge_dst, (0, de), constant_values=dummy_node)
    cell_shifts = jnp.pad(graph.cell_shifts, ((0, de), (0, 0)), constant_values=0)

    dummy_vec = jnp.broadcast_to(jnp.array([0.0, 0.0, cutoff + 1.0], dtype=target_dtype), (de, 3))
    edge_vec = jnp.concatenate([graph.edge_vec.astype(target_dtype), dummy_vec], axis=0)
    edge_dist = jnp.concatenate(
        [
            graph.edge_dist.astype(target_dtype),
            jnp.full((de,), cutoff + 1.0, dtype=target_dtype),
        ],
        axis=0,
    )
    dummy_conj = jnp.arange(e_real, max_edges, dtype=jnp.int32)
    conj_edge_index = jnp.concatenate([graph.conj_edge_index, dummy_conj], axis=0)
    edge_mask = jnp.pad(graph.edge_mask, (0, de), constant_values=False)

    return PeriodicCrystalGraph(
        atomic_numbers=atomic_numbers,
        species_idx=species_idx,
        edge_src=edge_src,
        edge_dst=edge_dst,
        cell_shifts=cell_shifts,
        edge_vec=edge_vec,
        edge_dist=edge_dist,
        conj_edge_index=conj_edge_index,
        node_mask=node_mask,
        edge_mask=edge_mask,
    )
