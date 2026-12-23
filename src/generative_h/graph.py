"""Periodic crystal structure, neighbor multi-graph construction, conjugate-pair indexing,
atomic magnetic moment representation, reciprocal Ewald wavevector grids, and static bucket
padding for JAX/XLA execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.long_range import enumerate_reciprocal_half_space


@dataclass(frozen=True)
class OrbitalBasisSpec:
    """Atomic orbital shell specification for an element or uniform basis set."""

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
        return 2 * self.max_orbital_l + (1 if self.spinful else 0)


@dataclass(frozen=True)
class CrystalStructure:
    """3D periodic crystal unit cell in Cartesian physical coordinates (Angstrom)
    with optional atomic magnetic moments `(N, 3)` in Bohr magnetons (`mu_B`).
    """

    lattice: np.ndarray  # (3, 3) row-wise lattice vectors [a1; a2; a3] in Angstrom
    atomic_numbers: np.ndarray  # (N,) int32 atomic numbers Z_i
    cart_coords: np.ndarray  # (N, 3) Cartesian positions in Angstrom
    fermi_energy_ev: float = 0.0
    magnetic_moments: np.ndarray | None = None  # Optional (N, 3) axial magnetic moments in mu_B
    net_charge: float = 0.0  # Net cell charge Q in elementary charge units (N_e = Z_ion - Q)

    @property
    def num_atoms(self) -> int:
        return int(self.atomic_numbers.shape[0])

    @property
    def reciprocal_lattice(self) -> np.ndarray:
        """Row-wise reciprocal lattice vectors `[b1; b2; b3]` satisfying `a_i . b_j = 2*pi delta_ij`."""
        return 2.0 * np.pi * np.linalg.inv(self.lattice).T


class PeriodicCrystalGraph(eqx.Module):
    """JAX PyTree representing a periodic crystal multi-graph for GenerativeH."""

    atomic_numbers: Array  # (N,) int32
    species_idx: Array  # (N,) int32 mapped into 0..num_species-1
    magnetic_moments: Array  # (N, 3) float axial magnetic moments in mu_B (zeros if non-magnetic)
    edge_src: Array  # (E,) int32 row atom index i
    edge_dst: Array  # (E,) int32 col atom index j
    cell_shifts: Array  # (E, 3) int32 lattice translation (R1, R2, R3)
    edge_vec: Array  # (E, 3) float Cartesian vector r_j + R @ L - r_i
    edge_dist: Array  # (E,) float Euclidean distance ||edge_vec||
    conj_edge_index: Array  # (E,) int32 index of conjugate edge (j, i, -R)
    node_mask: Array  # (N,) bool (False on padded dummy nodes)
    edge_mask: Array  # (E,) bool (False on padded dummy edges)
    lattice: Array | None = None  # Optional (3, 3) float row-wise lattice [a1; a2; a3] in Angstrom
    cart_coords: Array | None = None  # Optional (N, 3) float Cartesian positions in Angstrom
    k_miller: Array | None = None  # Optional (M_k, 3) int32 positive-half-space reciprocal indices
    k_mask: Array | None = None  # Optional (M_k,) bool valid reciprocal-vector mask
    s_onsite: Array | None = None  # Optional (N, D_orb, D_orb) overlap matrix blocks
    s_offsite: Array | None = None  # Optional (E, D_orb, D_orb) overlap matrix blocks


def _make_padded_k_arrays(
    lattice_np: np.ndarray,
    k_cutoff: float,
    max_k: int | None = None,
) -> tuple[Array, Array]:
    """Build `(k_miller, k_mask)` arrays of shape `(>=1, 3)` and `(>=1,)` for `jax.jit`."""
    miller_np = enumerate_reciprocal_half_space(lattice_np, k_cutoff)
    m_real = int(miller_np.shape[0])
    target_mk = max(1, m_real) if max_k is None else max(1, int(max_k))
    if target_mk < m_real:
        raise ValueError(
            f"Target max_k ({target_mk}) is smaller than active reciprocal count ({m_real})."
        )
    k_miller_np = np.zeros((target_mk, 3), dtype=np.int32)
    k_miller_np[:, 0] = 1  # Safe dummy non-zero Miller index `(1, 0, 0)` on masked slots
    if m_real > 0:
        k_miller_np[:m_real] = miller_np
    k_mask_np = np.zeros((target_mk,), dtype=bool)
    k_mask_np[:m_real] = True
    return jnp.asarray(k_miller_np, dtype=jnp.int32), jnp.asarray(k_mask_np, dtype=bool)


def attach_reciprocal_grid(
    graph: PeriodicCrystalGraph,
    k_cutoff: float,
    *,
    max_k: int | None = None,
) -> PeriodicCrystalGraph:
    """Return a copy of `graph` with positive-half-space reciprocal Miller grid `(k_miller, k_mask)`."""
    if graph.lattice is None:
        raise ValueError("Cannot attach reciprocal grid when `graph.lattice` is None.")
    k_miller, k_mask = _make_padded_k_arrays(np.asarray(graph.lattice), k_cutoff, max_k=max_k)
    return eqx.tree_at(
        lambda g: (g.k_miller, g.k_mask),
        graph,
        (k_miller, k_mask),
        is_leaf=lambda x: x is None,
    )


def _cast_overlap_array(arr: np.ndarray | Array, real_dtype: jnp.dtype) -> Array:
    r_dt = jnp.dtype(real_dtype)
    is_cplx = jnp.iscomplexobj(arr) if isinstance(arr, Array) else np.iscomplexobj(arr)
    if is_cplx:
        c_dt = jnp.complex64 if r_dt == jnp.float32 else jnp.complex128
        return jnp.asarray(arr, dtype=c_dt)
    return jnp.asarray(arr, dtype=r_dt)


def enumerate_lattice_translations(lattice: np.ndarray, cutoff: float) -> np.ndarray:
    """Compute integer lattice shifts `(R1, R2, R3)` capable of intersecting a sphere of `cutoff`."""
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
    *,
    species_cutoffs: Mapping[int, float] | None = None,
    lr_k_cutoff: float | None = None,
    max_k: int | None = None,
    s_onsite: np.ndarray | Array | None = None,
    s_offsite: np.ndarray | Array | None = None,
) -> PeriodicCrystalGraph:
    """Construct a periodic crystal multi-graph with exact conjugate-pair indexing.

    Parameters
    ----------
    species_cutoffs:
        Optional mapping `{Z: r_c_angstrom}` specifying per-element orbital cutoff radii
        (in Angstrom). When provided, pair `(i, j)` is connected iff
        `r_ij <= min(cutoff, r_c(Z_i) + r_c(Z_j))`, which is symmetric in `(i, j)` and
        eliminates redundant zero-overlap edges in heterogeneous multi-element crystals.
    """
    n_atoms = structure.num_atoms
    z_to_idx = {int(z): idx for idx, z in enumerate(species_table)}
    species_idx = np.array([z_to_idx[int(z)] for z in structure.atomic_numbers], dtype=np.int32)

    site_rcut: np.ndarray | None = None
    if species_cutoffs is not None:
        rcut_map = {int(k): float(v) for k, v in species_cutoffs.items()}
        missing = [int(z) for z in np.unique(structure.atomic_numbers) if int(z) not in rcut_map]
        if missing:
            raise KeyError(
                f"species_cutoffs is missing orbital radii for atomic numbers {missing}."
            )
        site_rcut = np.array(
            [rcut_map[int(z)] for z in structure.atomic_numbers], dtype=np.float64
        )
        effective_search_cutoff = min(float(cutoff), float(2.0 * np.max(site_rcut)))
    else:
        effective_search_cutoff = float(cutoff)

    if structure.magnetic_moments is None:
        mag_np = np.zeros((n_atoms, 3), dtype=np.float64)
    else:
        mag_raw = np.asarray(structure.magnetic_moments, dtype=np.float64)
        if mag_raw.ndim == 1 and mag_raw.shape[0] == n_atoms:
            # Collinear scalar magnetic moments along z
            mag_np = np.stack([np.zeros_like(mag_raw), np.zeros_like(mag_raw), mag_raw], axis=-1)
        elif mag_raw.shape == (n_atoms, 3):
            mag_np = mag_raw
        else:
            raise ValueError(
                f"Expected magnetic_moments shape ({n_atoms}, 3) or ({n_atoms},), got {mag_raw.shape}"
            )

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
            pair_limit = (
                min(float(cutoff), float(site_rcut[ia] + site_rcut[ja]))
                if site_rcut is not None
                else float(cutoff)
            )
            if float(np.linalg.norm(vec)) <= pair_limit:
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
        grid_r = enumerate_lattice_translations(structure.lattice, effective_search_cutoff)
        shift_cart = grid_r @ structure.lattice
        diff = (
            structure.cart_coords[None, None, :, :]
            + shift_cart[:, None, None, :]
            - structure.cart_coords[None, :, None, :]
        )
        dist = np.linalg.norm(diff, axis=-1)
        is_zero_r = np.all(grid_r == 0, axis=-1)[:, None, None]
        is_diag = np.eye(n_atoms, dtype=bool)[None, :, :]
        if site_rcut is not None:
            pair_limit_mat = np.minimum(float(cutoff), site_rcut[:, None] + site_rcut[None, :])
            valid = (dist <= pair_limit_mat[None, :, :]) & ~(is_zero_r & is_diag)
        else:
            valid = (dist <= cutoff) & ~(is_zero_r & is_diag)
        g_idx, i_idx, j_idx = np.where(valid)

        tuples = [
            (int(grid_r[g, 0]), int(grid_r[g, 1]), int(grid_r[g, 2]), int(i), int(j))
            for g, i, j in zip(g_idx, i_idx, j_idx, strict=True)
        ]
        tuples.sort()
        if tuples:
            arr = np.array(tuples, dtype=np.int32)
            shifts = arr[:, :3]
            src = arr[:, 3]
            dst = arr[:, 4]
        else:
            shifts = np.zeros((0, 3), dtype=np.int32)
            src = np.zeros((0,), dtype=np.int32)
            dst = np.zeros((0,), dtype=np.int32)

    edge_vec = structure.cart_coords[dst] + shifts @ structure.lattice - structure.cart_coords[src]
    edge_dist = np.linalg.norm(edge_vec, axis=-1)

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

    if lr_k_cutoff is not None and lr_k_cutoff > 0.0:
        k_miller, k_mask = _make_padded_k_arrays(structure.lattice, lr_k_cutoff, max_k=max_k)
    else:
        k_miller, k_mask = None, None

    s_on_j = _cast_overlap_array(s_onsite, dtype) if s_onsite is not None else None
    s_off_j = _cast_overlap_array(s_offsite, dtype) if s_offsite is not None else None

    return PeriodicCrystalGraph(
        atomic_numbers=jnp.asarray(structure.atomic_numbers, dtype=jnp.int32),
        species_idx=jnp.asarray(species_idx, dtype=jnp.int32),
        magnetic_moments=jnp.asarray(mag_np, dtype=dtype),
        edge_src=jnp.asarray(src, dtype=jnp.int32),
        edge_dst=jnp.asarray(dst, dtype=jnp.int32),
        cell_shifts=jnp.asarray(shifts, dtype=jnp.int32),
        edge_vec=jnp.asarray(edge_vec, dtype=dtype),
        edge_dist=jnp.asarray(edge_dist, dtype=dtype),
        conj_edge_index=jnp.asarray(conj_idx, dtype=jnp.int32),
        node_mask=jnp.ones((n_atoms,), dtype=bool),
        edge_mask=jnp.ones((len(src),), dtype=bool),
        lattice=jnp.asarray(structure.lattice, dtype=dtype),
        cart_coords=jnp.asarray(structure.cart_coords, dtype=dtype),
        k_miller=k_miller,
        k_mask=k_mask,
        s_onsite=s_on_j,
        s_offsite=s_off_j,
    )


def pad_periodic_graph(
    graph: PeriodicCrystalGraph,
    max_nodes: int,
    max_edges: int,
    cutoff: float,
    dtype: jnp.dtype | None = None,
    *,
    max_k: int | None = None,
) -> PeriodicCrystalGraph:
    """Pad a `PeriodicCrystalGraph` to static `(max_nodes, max_edges[, max_k])` shapes for `jax.jit`."""
    n_real = int(graph.atomic_numbers.shape[0])
    e_real = int(graph.edge_src.shape[0])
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
    np_r_dtype = np.float32 if target_dtype == jnp.float32 else np.float64
    dummy_node = n_real if dn > 0 else 0

    # Pad in NumPy on host so variable `(n_real, e_real)` never triggers per-shape XLA/ptxas compiles.
    an_np = np.asarray(graph.atomic_numbers, dtype=np.int32)
    atomic_numbers = jnp.asarray(
        np.pad(an_np, (0, dn), constant_values=int(an_np[0])), dtype=jnp.int32
    )
    species_idx = jnp.asarray(
        np.pad(np.asarray(graph.species_idx, dtype=np.int32), (0, dn), constant_values=0),
        dtype=jnp.int32,
    )
    magnetic_moments = jnp.asarray(
        np.pad(
            np.asarray(graph.magnetic_moments, dtype=np_r_dtype),
            ((0, dn), (0, 0)),
            constant_values=0.0,
        ),
        dtype=target_dtype,
    )
    node_mask = jnp.asarray(
        np.pad(np.asarray(graph.node_mask, dtype=bool), (0, dn), constant_values=False),
        dtype=bool,
    )

    edge_src = jnp.asarray(
        np.pad(np.asarray(graph.edge_src, dtype=np.int32), (0, de), constant_values=dummy_node),
        dtype=jnp.int32,
    )
    edge_dst = jnp.asarray(
        np.pad(np.asarray(graph.edge_dst, dtype=np.int32), (0, de), constant_values=dummy_node),
        dtype=jnp.int32,
    )
    cell_shifts = jnp.asarray(
        np.pad(np.asarray(graph.cell_shifts, dtype=np.int32), ((0, de), (0, 0)), constant_values=0),
        dtype=jnp.int32,
    )

    ev_buf = np.zeros((max_edges, 3), dtype=np_r_dtype)
    if e_real > 0:
        ev_buf[:e_real] = np.asarray(graph.edge_vec, dtype=np_r_dtype)
    if de > 0:
        ev_buf[e_real:, 2] = cutoff + 1.0
    edge_vec = jnp.asarray(ev_buf, dtype=target_dtype)

    ed_buf = np.full((max_edges,), cutoff + 1.0, dtype=np_r_dtype)
    if e_real > 0:
        ed_buf[:e_real] = np.asarray(graph.edge_dist, dtype=np_r_dtype)
    edge_dist = jnp.asarray(ed_buf, dtype=target_dtype)

    conj_buf = np.arange(max_edges, dtype=np.int32)
    if e_real > 0:
        conj_buf[:e_real] = np.asarray(graph.conj_edge_index, dtype=np.int32)
    conj_edge_index = jnp.asarray(conj_buf, dtype=jnp.int32)

    edge_mask = jnp.asarray(
        np.pad(np.asarray(graph.edge_mask, dtype=bool), (0, de), constant_values=False),
        dtype=bool,
    )

    lattice = (
        jnp.asarray(np.asarray(graph.lattice, dtype=np_r_dtype), dtype=target_dtype)
        if graph.lattice is not None
        else None
    )
    cart_coords = (
        jnp.asarray(
            np.pad(
                np.asarray(graph.cart_coords, dtype=np_r_dtype),
                ((0, dn), (0, 0)),
                constant_values=0.0,
            ),
            dtype=target_dtype,
        )
        if graph.cart_coords is not None
        else None
    )

    if graph.k_miller is not None and graph.k_mask is not None:
        mk_cur = int(graph.k_miller.shape[0])
        target_mk = mk_cur if max_k is None else int(max_k)
        if target_mk < mk_cur:
            raise ValueError(
                f"Target max_k ({target_mk}) smaller than graph k_miller ({mk_cur})."
            )
        dk = target_mk - mk_cur
        km_buf = np.zeros((target_mk, 3), dtype=np.int32)
        if mk_cur > 0:
            km_buf[:mk_cur] = np.asarray(graph.k_miller, dtype=np.int32)
        if dk > 0:
            km_buf[mk_cur:, 0] = 1
        k_miller = jnp.asarray(km_buf, dtype=jnp.int32)
        k_mask = jnp.asarray(
            np.pad(np.asarray(graph.k_mask, dtype=bool), (0, dk), constant_values=False),
            dtype=bool,
        )
    else:
        k_miller, k_mask = None, None

    if graph.s_onsite is not None:
        son_np = np.asarray(graph.s_onsite)
        son_np = np.pad(son_np, ((0, dn), (0, 0), (0, 0)), constant_values=0.0)
        s_onsite = _cast_overlap_array(son_np, target_dtype)
    else:
        s_onsite = None

    if graph.s_offsite is not None:
        soff_np = np.asarray(graph.s_offsite)
        soff_np = np.pad(soff_np, ((0, de), (0, 0), (0, 0)), constant_values=0.0)
        s_offsite = _cast_overlap_array(soff_np, target_dtype)
    else:
        s_offsite = None

    return PeriodicCrystalGraph(
        atomic_numbers=atomic_numbers,
        species_idx=species_idx,
        magnetic_moments=magnetic_moments,
        edge_src=edge_src,
        edge_dst=edge_dst,
        cell_shifts=cell_shifts,
        edge_vec=edge_vec,
        edge_dist=edge_dist,
        conj_edge_index=conj_edge_index,
        node_mask=node_mask,
        edge_mask=edge_mask,
        lattice=lattice,
        cart_coords=cart_coords,
        k_miller=k_miller,
        k_mask=k_mask,
        s_onsite=s_onsite,
        s_offsite=s_offsite,
    )
