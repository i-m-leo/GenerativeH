"""General crystal space-group symmetry detection & equivariant DFPT perturbation reduction.

Works for arbitrary 1D/2D/3D crystals, orientations, multi-species lattices, and supercells
without external symmetry-library dependencies. Automatically detects the exact space group
`(R_g, t_g)`, reduces `3 * N_sel` atomic displacement perturbations to the minimal irreducible
basis (e.g., 3 -> 1 on fcc Pb [3x], 6 -> 2 on graphene [3x], 6 -> 1 on diamond Si [6x]), and
reconstructs BOTH full interatomic force constants `Phi` AND real-space Hamiltonian derivatives
`dH_onsite/dR`, `dH_offsite/dR` via exact orthogonal Cartesian + real-spherical-harmonic
Wigner-D equivariance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from generative_h.dft.orb_upf import NumericalOrbitalBasis
from generative_h.graph import CrystalStructure, PeriodicCrystalGraph
from generative_h.symmetry import physical_wigner_d


@dataclass(frozen=True)
class SpaceGroupOperation:
    """Single crystal space-group symmetry operation `(rot_frac, trans_frac)`."""

    rot_frac: np.ndarray  # (3, 3) int32: f' = f @ rot_frac + trans_frac (mod 1)
    trans_frac: np.ndarray  # (3,) float64 in [0, 1)
    rot_cart: np.ndarray  # (3, 3) float64 orthogonal: v_col' = rot_cart @ v_col
    atom_perm: np.ndarray  # (N_atoms,) int32: atom i maps to atom_perm[i]


@dataclass(frozen=True)
class PerturbationReconstructionTerm:
    """One term `coeff * g(irred_pert)` in the linear reconstruction of a target `(sel_pos, beta)`."""

    irred_index: int
    op_index: int
    coeff: float


@dataclass(frozen=True)
class PerturbationSymmetryPlan:
    """Minimal irreducible displacement perturbation set and exact reconstruction table."""

    selected_atom_indices: np.ndarray  # (N_sel,) int32
    irreducible_perturbations: tuple[tuple[int, int], ...]  # tuple of (sel_pos, alpha)
    ops: tuple[SpaceGroupOperation, ...]
    # reconstructions[sel_pos][beta] = tuple of PerturbationReconstructionTerm
    reconstructions: tuple[tuple[tuple[PerturbationReconstructionTerm, ...], ...], ...]
    total_space_group_ops: int

    @property
    def n_total(self) -> int:
        return 3 * len(self.selected_atom_indices)

    @property
    def n_irreducible(self) -> int:
        return len(self.irreducible_perturbations)

    @property
    def speedup_factor(self) -> float:
        return float(self.n_total) / float(max(1, self.n_irreducible))


def _find_lattice_point_group(
    lattice: np.ndarray,
    *,
    tol: float = 1.0e-4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find all exact integer unimodular Bravais point-group matrices `M` with `M G M^T = G`.

    Row-vector convention: `L` has lattice vectors as rows, so `G = L @ L.T`,
    `f' = f @ M`, `v_row' = v_row @ (L^{-1} M L)`, and `R_cart = (L^{-1} M L)^T`.
    """
    lat = np.asarray(lattice, dtype=np.float64)
    g_mat = lat @ lat.T
    g_inv = np.linalg.inv(g_mat)
    a_lens = np.linalg.norm(lat, axis=1)
    max_len = float(np.max(a_lens)) + tol

    # Exact ellipsoid integer bounds: |n_k| <= max_len * sqrt((G^{-1})_{kk})
    bounds = [int(math.ceil(max_len * math.sqrt(max(float(g_inv[k, k]), 0.0)))) for k in range(3)]
    n1 = np.arange(-bounds[0], bounds[0] + 1, dtype=np.int32)
    n2 = np.arange(-bounds[1], bounds[1] + 1, dtype=np.int32)
    n3 = np.arange(-bounds[2], bounds[2] + 1, dtype=np.int32)
    grid = np.stack(np.meshgrid(n1, n2, n3, indexing="ij"), axis=-1).reshape(-1, 3)
    vecs = grid.astype(np.float64) @ lat
    norms = np.linalg.norm(vecs, axis=1)

    # Candidate rows for each basis vector a_0, a_1, a_2 matching |n @ L| == |a_k|
    row_cands: list[np.ndarray] = []
    for k in range(3):
        mask = np.abs(norms - a_lens[k]) <= tol * max(1.0, float(a_lens[k]))
        row_cands.append(grid[mask])

    lat_inv = np.linalg.inv(lat)
    ops: list[tuple[np.ndarray, np.ndarray]] = []
    g_scale = max(1.0, float(np.max(np.abs(g_mat))))
    for r0 in row_cands[0]:
        v0 = r0.astype(np.float64) @ lat
        for r1 in row_cands[1]:
            v1 = r1.astype(np.float64) @ lat
            if abs(float(np.dot(v0, v1)) - float(g_mat[0, 1])) > tol * g_scale:
                continue
            for r2 in row_cands[2]:
                v2 = r2.astype(np.float64) @ lat
                if abs(float(np.dot(v0, v2)) - float(g_mat[0, 2])) > tol * g_scale:
                    continue
                if abs(float(np.dot(v1, v2)) - float(g_mat[1, 2])) > tol * g_scale:
                    continue
                m_int = np.stack([r0, r1, r2], axis=0).astype(np.int32)
                det_m = int(round(float(np.linalg.det(m_int))))
                if abs(det_m) != 1:
                    continue
                r_cart = (lat_inv @ m_int.astype(np.float64) @ lat).T
                if np.max(np.abs(r_cart @ r_cart.T - np.eye(3))) > 1.0e-3:
                    continue
                # Polar-reorthogonalize to machine precision for exact downstream rotations
                u_svd, _, vt_svd = np.linalg.svd(r_cart)
                r_orth = u_svd @ vt_svd
                if np.linalg.det(r_orth) * float(det_m) < 0.0:
                    u_svd[:, -1] *= -1.0
                    r_orth = u_svd @ vt_svd
                ops.append((m_int, r_orth))
    return ops


def find_crystal_space_group(
    structure: CrystalStructure,
    *,
    symprec: float = 1.0e-4,
    selected_atom_indices: Sequence[int] | None = None,
    restrict_to_selected: bool = False,
) -> list[SpaceGroupOperation]:
    """Detect exact crystal space-group operations `(rot_frac, trans_frac, rot_cart, atom_perm)`.

    Parameters
    ----------
    structure:
        Periodic crystal (primitive cell or supercell).
    symprec:
        Cartesian matching tolerance in Angstroms (default `1e-4 A`).
    selected_atom_indices:
        Optional subset of atom indices (e.g. central primitive atoms in a supercell).
    restrict_to_selected:
        If `True` and `selected_atom_indices` is provided, only keep operations that map at
        least one selected atom onto a selected atom (avoids enumerating redundant supercell
        pure-translation copies when reducing DFPT perturbations).
    """
    lat = np.asarray(structure.lattice, dtype=np.float64)
    lat_inv = np.linalg.inv(lat)
    z_arr = np.asarray(structure.atomic_numbers, dtype=np.int32)
    n_atoms = len(z_arr)
    frac = (np.asarray(structure.cart_coords, dtype=np.float64) @ lat_inv) % 1.0

    pg_ops = _find_lattice_point_group(lat, tol=max(symprec, 1.0e-4))

    # Anchor candidate translation search on an atom of the smallest-multiplicity species
    # (or inside selected_atom_indices when restricting to selected atoms)
    sel_set: set[int] | None = (
        None if selected_atom_indices is None else {int(i) for i in selected_atom_indices}
    )
    if restrict_to_selected and sel_set:
        anchor_candidates = sorted(sel_set)
    else:
        uniq_z, counts = np.unique(z_arr, return_counts=True)
        min_z = int(uniq_z[int(np.argmin(counts))])
        anchor_candidates = [int(i) for i in np.where(z_arr == min_z)[0]]
    anchor = anchor_candidates[0]
    anchor_z = int(z_arr[anchor])

    # Group atom indices by species for fast permutation matching
    species_indices: dict[int, np.ndarray] = {}
    for z_val in np.unique(z_arr):
        species_indices[int(z_val)] = np.where(z_arr == int(z_val))[0].astype(np.int32)

    if restrict_to_selected and sel_set:
        # Collect candidate translations mapping ANY selected atom onto ANY same-species selected atom
        cand_pairs = [
            (a_src, a_dst)
            for a_src in sorted(sel_set)
            for a_dst in sorted(sel_set)
            if int(z_arr[a_src]) == int(z_arr[a_dst])
        ]
    else:
        cand_pairs = [(anchor, int(j)) for j in species_indices[anchor_z]]

    symprec_sq = float(symprec) * float(symprec)
    found: list[SpaceGroupOperation] = []
    seen_keys: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    for m_int, r_cart in pg_ops:
        rot_key = tuple(int(x) for x in m_int.ravel())
        f_rot = frac @ m_int.astype(np.float64)  # (N, 3)
        tried_t: list[np.ndarray] = []

        for a_src, a_dst in cand_pairs:
            t_cand = (frac[a_dst] - f_rot[a_src]) % 1.0
            # Quick deduplication of identical candidate translations
            dup = False
            for t_prev in tried_t:
                dt = t_cand - t_prev
                dt -= np.round(dt)
                if float(np.sum((dt @ lat) ** 2)) <= symprec_sq:
                    dup = True
                    break
            if dup:
                continue
            tried_t.append(t_cand)

            f_mapped = (f_rot + t_cand[None, :]) % 1.0
            perm = np.full((n_atoms,), -1, dtype=np.int32)
            valid = True

            for _z_val, idxs in species_indices.items():
                f_src = f_mapped[idxs]  # (Ns, 3)
                f_dst = frac[idxs]  # (Ns, 3)
                df = f_src[:, None, :] - f_dst[None, :, :]
                df -= np.round(df)
                d_cart = df @ lat  # (Ns, Ns, 3)
                d2 = np.sum(d_cart * d_cart, axis=-1)
                best_j = np.argmin(d2, axis=1)
                best_d2 = d2[np.arange(len(idxs)), best_j]
                if float(np.max(best_d2)) > symprec_sq:
                    valid = False
                    break
                mapped_ids = idxs[best_j]
                if len(np.unique(mapped_ids)) != len(idxs):
                    valid = False
                    break
                perm[idxs] = mapped_ids

            if not valid:
                continue

            if restrict_to_selected and sel_set:
                if not any(int(perm[s]) in sel_set for s in sel_set):
                    continue

            perm_key = tuple(int(x) for x in perm.tolist())
            if (rot_key, perm_key) in seen_keys:
                continue
            seen_keys.add((rot_key, perm_key))
            found.append(
                SpaceGroupOperation(
                    rot_frac=m_int,
                    trans_frac=t_cand,
                    rot_cart=r_cart,
                    atom_perm=perm,
                )
            )

    # Ensure identity operation is always first
    if not found:
        found.append(
            SpaceGroupOperation(
                rot_frac=np.eye(3, dtype=np.int32),
                trans_frac=np.zeros((3,), dtype=np.float64),
                rot_cart=np.eye(3, dtype=np.float64),
                atom_perm=np.arange(n_atoms, dtype=np.int32),
            )
        )
    else:
        id_idx = next(
            (
                idx
                for idx, op in enumerate(found)
                if np.array_equal(op.rot_frac, np.eye(3, dtype=np.int32))
                and np.array_equal(op.atom_perm, np.arange(n_atoms, dtype=np.int32))
            ),
            None,
        )
        if id_idx is not None and id_idx != 0:
            found[0], found[id_idx] = found[id_idx], found[0]
    return found


def build_nao_wigner_d_batch_per_species(
    rot_carts: np.ndarray,
    species_table: Sequence[int],
    d_max: int,
    *,
    basis_map: Mapping[int, NumericalOrbitalBasis] | None = None,
    shell_ls_by_sp: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Build exact `(N_ops, N_species, d_max, d_max)` real-SH NAO rotation matrices in one batched call."""
    rots_arr = np.asarray(rot_carts, dtype=np.float64)
    n_ops = rots_arr.shape[0]
    n_sp = len(species_table)
    out = np.zeros((n_ops, n_sp, d_max, d_max), dtype=np.float64)
    if n_ops == 0:
        return out
    r_j = jnp.asarray(rots_arr, dtype=jnp.float64)
    for sp_idx, z_val in enumerate(species_table):
        if shell_ls_by_sp is not None:
            s_ls = shell_ls_by_sp[sp_idx]
        elif basis_map is not None:
            s_ls = basis_map[int(z_val)].shell_ls
        else:
            raise ValueError("Provide either `basis_map` or `shell_ls_by_sp`.")
        irreps_str = " + ".join(f"{int(l_v)}{'e' if int(l_v) % 2 == 0 else 'o'}" for l_v in s_ls)
        d_mat = np.asarray(physical_wigner_d(irreps_str, r_j), dtype=np.float64)
        d_sp = d_mat.shape[-1]
        out[:, sp_idx, :d_sp, :d_sp] = d_mat
    return out


def build_nao_wigner_d_per_species(
    rot_cart: np.ndarray,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    species_table: Sequence[int],
    d_max: int,
) -> np.ndarray:
    """Build exact `(N_species, d_max, d_max)` real-SH NAO rotation matrices for `rot_cart in O(3)`.

    Matches `regular_solid_harmonics_jax` / `physical_wigner_d` convention so that
    `Y(R @ r) = D(R) @ Y(r)` and `H_{g(i), g(j)} = D_i(R) @ H_{i, j} @ D_j(R)^T`.
    """
    return build_nao_wigner_d_batch_per_species(
        np.asarray(rot_cart, dtype=np.float64)[None, :, :],
        species_table,
        d_max,
        basis_map=basis_map,
    )[0]


def compute_edge_permutation(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    op: SpaceGroupOperation,
    *,
    tol_angstrom: float = 1.0e-3,
) -> np.ndarray | None:
    """Return `edge_perm` (`(E_pad,) int32`) mapping each active edge `e` to `g(e)`, or `None` if broken."""
    lat = np.asarray(structure.lattice, dtype=np.float64)
    lat_inv = np.linalg.inv(lat)
    coords = np.asarray(structure.cart_coords, dtype=np.float64)
    src = np.asarray(graph.edge_src, dtype=np.int32)
    dst = np.asarray(graph.edge_dst, dtype=np.int32)
    shifts = np.asarray(graph.cell_shifts, dtype=np.int32)
    em = np.asarray(graph.edge_mask, dtype=bool)
    n_edges_pad = len(src)

    edge_lookup: dict[tuple[int, int, int, int, int], int] = {}
    for e in range(n_edges_pad):
        if em[e]:
            edge_lookup[(int(src[e]), int(dst[e]), int(shifts[e, 0]), int(shifts[e, 1]), int(shifts[e, 2]))] = e

    perm = op.atom_perm
    r_cart = op.rot_cart
    edge_perm = np.arange(n_edges_pad, dtype=np.int32)

    for e in range(n_edges_pad):
        if not em[e]:
            continue
        i = int(src[e])
        j = int(dst[e])
        gi = int(perm[i])
        gj = int(perm[j])
        vec_ij = coords[j] + shifts[e].astype(np.float64) @ lat - coords[i]
        vec_rot = vec_ij @ r_cart.T
        # Solve: coords[gj] + S' @ lat - coords[gi] = vec_rot  =>  S' = (vec_rot + coords[gi] - coords[gj]) @ lat_inv
        s_float = (vec_rot + coords[gi] - coords[gj]) @ lat_inv
        s_int = np.round(s_float).astype(np.int32)
        err = float(np.linalg.norm((s_float - s_int) @ lat))
        if err > tol_angstrom:
            return None
        e_new = edge_lookup.get((gi, gj, int(s_int[0]), int(s_int[1]), int(s_int[2])))
        if e_new is None:
            return None
        edge_perm[e] = int(e_new)
    return edge_perm


def filter_ops_by_hamiltonian_invariance(
    ops: Sequence[SpaceGroupOperation],
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    h_onsite_ev: np.ndarray,
    h_offsite_ev: np.ndarray,
    basis_map: Mapping[int, NumericalOrbitalBasis] | None,
    species_table: Sequence[int],
    *,
    shell_ls_by_sp: Sequence[Sequence[int]] | None = None,
    tol_ev: float = 1.0e-3,
) -> tuple[list[SpaceGroupOperation], list[np.ndarray], list[np.ndarray]]:
    """Keep only space-group ops that leave the converged SCF Hamiltonian `(H_on, H_off)` invariant.

    This self-verification guard guarantees that symmetry reduction NEVER introduces error even
    if a user supplies a non-symmetric k-mesh, slightly distorted coordinates, or coarse FFT grid.
    Returns `(valid_ops, valid_edge_perms, valid_d_per_species)`.
    """
    n_real = len(structure.atomic_numbers)
    d_max = int(h_onsite_ev.shape[-1])
    z_to_sp = {int(z): idx for idx, z in enumerate(species_table)}
    atom_sp = np.array([z_to_sp[int(z)] for z in structure.atomic_numbers], dtype=np.int32)
    em = np.asarray(graph.edge_mask, dtype=bool)
    src = np.asarray(graph.edge_src, dtype=np.int32)[em]
    dst = np.asarray(graph.edge_dst, dtype=np.int32)[em]
    active_idx = np.where(em)[0]

    valid_ops: list[SpaceGroupOperation] = []
    valid_eperms: list[np.ndarray] = []
    valid_dmats: list[np.ndarray] = []

    h_on_real = np.asarray(h_onsite_ev[:n_real], dtype=np.float64)
    h_off_all = np.asarray(h_offsite_ev, dtype=np.float64)

    cand_ops: list[SpaceGroupOperation] = []
    cand_eperms: list[np.ndarray] = []
    for op in ops:
        ep = compute_edge_permutation(structure, graph, op)
        if ep is None:
            continue
        cand_ops.append(op)
        cand_eperms.append(ep)

    if not cand_ops:
        return [], [], []

    # Deduplicate unique point-group rotations so batched Wigner-D runs at most 48 matrices once
    uniq_rots: list[np.ndarray] = []
    op_rot_idx: list[int] = []
    rot_key_map: dict[tuple[int, ...], int] = {}
    for op in cand_ops:
        rk = tuple(int(x) for x in op.rot_frac.ravel())
        ri = rot_key_map.get(rk)
        if ri is None:
            ri = len(uniq_rots)
            rot_key_map[rk] = ri
            uniq_rots.append(op.rot_cart)
        op_rot_idx.append(ri)

    d_batch = build_nao_wigner_d_batch_per_species(
        np.stack(uniq_rots, axis=0),
        species_table,
        d_max,
        basis_map=basis_map,
        shell_ls_by_sp=shell_ls_by_sp,
    )

    for idx_c, (op, ep) in enumerate(zip(cand_ops, cand_eperms, strict=True)):
        d_sp = d_batch[op_rot_idx[idx_c]]
        # Check onsite invariance: H_on[g(i)] == D_i H_on[i] D_i^T
        d_atoms = d_sp[atom_sp]  # (N_real, D, D)
        rot_on = np.einsum("iab,ibc,idc->iad", d_atoms, h_on_real, d_atoms)
        err_on = float(np.max(np.abs(h_on_real[op.atom_perm] - rot_on)))
        if err_on > tol_ev:
            continue
        # Check offsite invariance: H_off[g(e)] == D_src H_off[e] D_dst^T
        if len(active_idx) > 0:
            d_src = d_atoms[src]
            d_dst = d_atoms[dst]
            rot_off = np.einsum("eab,ebc,edc->ead", d_src, h_off_all[active_idx], d_dst)
            err_off = float(np.max(np.abs(h_off_all[ep[active_idx]] - rot_off)))
            if err_off > tol_ev:
                continue
        valid_ops.append(op)
        valid_eperms.append(ep)
        valid_dmats.append(d_sp)

    return valid_ops, valid_eperms, valid_dmats


def prepare_verified_symmetry_plan(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    selected_atom_indices: Sequence[int],
    h_onsite_ev: np.ndarray,
    h_offsite_ev: np.ndarray,
    basis_map: Mapping[int, NumericalOrbitalBasis] | None,
    species_table: Sequence[int],
    *,
    shell_ls_by_sp: Sequence[Sequence[int]] | None = None,
    symprec: float = 1.0e-4,
    ham_tol_ev: float = 1.0e-3,
) -> tuple[PerturbationSymmetryPlan, list[np.ndarray], list[np.ndarray]]:
    """Detect crystal space group, verify Hamiltonian invariance, and return `(plan, edge_perms, d_mats)`."""
    sg_ops = find_crystal_space_group(
        structure,
        symprec=symprec,
        selected_atom_indices=selected_atom_indices,
        restrict_to_selected=True,
    )
    v_ops, v_ep, v_d = filter_ops_by_hamiltonian_invariance(
        sg_ops,
        structure,
        graph,
        h_onsite_ev,
        h_offsite_ev,
        basis_map,
        species_table,
        shell_ls_by_sp=shell_ls_by_sp,
        tol_ev=ham_tol_ev,
    )
    plan = build_perturbation_symmetry_plan(
        structure, selected_atom_indices, ops=v_ops, symprec=symprec
    )
    id_to_i = {id(op): i for i, op in enumerate(v_ops)}
    sel_ep = [v_ep[id_to_i[id(op)]] for op in plan.ops]
    sel_d = [v_d[id_to_i[id(op)]] for op in plan.ops]
    return plan, sel_ep, sel_d


def build_perturbation_symmetry_plan(
    structure: CrystalStructure,
    selected_atom_indices: Sequence[int],
    *,
    ops: Sequence[SpaceGroupOperation] | None = None,
    symprec: float = 1.0e-4,
    span_tol: float = 1.0e-8,
) -> PerturbationSymmetryPlan:
    """Compute the minimal irreducible displacement perturbation basis and exact reconstruction table."""
    sel_arr = np.asarray(selected_atom_indices, dtype=np.int32)
    n_sel = len(sel_arr)
    atom_to_sel = {int(a): pos for pos, a in enumerate(sel_arr)}

    sg_ops = (
        find_crystal_space_group(
            structure,
            symprec=symprec,
            selected_atom_indices=sel_arr,
            restrict_to_selected=True,
        )
        if ops is None
        else list(ops)
    )

    irred_perts: list[tuple[int, int]] = []
    # For each target s_j in [0, n_sel), track list of (irred_idx, op_idx, vec_3d) already spanned
    spanned: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(n_sel)]

    def _solve_target(
        s_j: int, beta: int
    ) -> tuple[PerturbationReconstructionTerm, ...] | None:
        cands = spanned[s_j]
        if not cands:
            return None
        e_beta = np.zeros((3,), dtype=np.float64)
        e_beta[beta] = 1.0

        # Prefer a single exact match (coeff = +/-1) when available for minimal arithmetic noise
        for ir_i, op_i, vec in cands:
            if float(np.linalg.norm(vec - e_beta)) < span_tol:
                return (PerturbationReconstructionTerm(ir_i, op_i, 1.0),)
            if float(np.linalg.norm(vec + e_beta)) < span_tol:
                return (PerturbationReconstructionTerm(ir_i, op_i, -1.0),)

        # Otherwise find a minimal-size subset (<= 3 linearly independent vectors) spanning e_beta
        basis_vecs: list[np.ndarray] = []
        basis_meta: list[tuple[int, int]] = []
        for ir_i, op_i, vec in cands:
            if not basis_vecs:
                if float(np.linalg.norm(vec)) > span_tol:
                    basis_vecs.append(vec)
                    basis_meta.append((ir_i, op_i))
            else:
                mat = np.column_stack(basis_vecs)
                coeffs, _, _, _ = np.linalg.lstsq(mat, vec, rcond=None)
                if float(np.linalg.norm(vec - mat @ coeffs)) > 1.0e-3:
                    basis_vecs.append(vec)
                    basis_meta.append((ir_i, op_i))
            if len(basis_vecs) == 3:
                break

        mat = np.column_stack(basis_vecs)
        coeffs, _, _, _ = np.linalg.lstsq(mat, e_beta, rcond=None)
        if float(np.linalg.norm(e_beta - mat @ coeffs)) > span_tol:
            return None
        terms = tuple(
            PerturbationReconstructionTerm(ir_i, op_i, float(c))
            for (ir_i, op_i), c in zip(basis_meta, coeffs, strict=True)
            if abs(float(c)) > 1.0e-12
        )
        return terms

    # Greedily select minimal irreducible (sel_pos, alpha) until all 3 * N_sel targets are spanned
    for s_i in range(n_sel):
        for alpha in range(3):
            if _solve_target(s_i, alpha) is not None:
                continue
            ir_idx = len(irred_perts)
            irred_perts.append((s_i, alpha))
            src_atom = int(sel_arr[s_i])
            for op_idx, op in enumerate(sg_ops):
                dst_atom = int(op.atom_perm[src_atom])
                s_dst = atom_to_sel.get(dst_atom)
                if s_dst is None:
                    continue
                vec_rot = op.rot_cart[:, alpha].copy()
                spanned[s_dst].append((ir_idx, op_idx, vec_rot))

    # Build final reconstruction table and prune unused operations
    raw_recon: list[list[tuple[PerturbationReconstructionTerm, ...]]] = []
    used_op_ids: set[int] = set()
    for s_j in range(n_sel):
        row_j: list[tuple[PerturbationReconstructionTerm, ...]] = []
        for beta in range(3):
            terms = _solve_target(s_j, beta)
            if terms is None:
                raise RuntimeError(
                    f"Internal symmetry reconstruction failure for target (sel_pos={s_j}, beta={beta})."
                )
            for t in terms:
                used_op_ids.add(t.op_index)
            row_j.append(terms)
        raw_recon.append(row_j)

    sorted_used = sorted(used_op_ids)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(sorted_used)}
    pruned_ops = tuple(sg_ops[old_i] for old_i in sorted_used)
    pruned_recon = tuple(
        tuple(
            tuple(
                PerturbationReconstructionTerm(t.irred_index, old_to_new[t.op_index], t.coeff)
                for t in row_j[beta]
            )
            for beta in range(3)
        )
        for row_j in raw_recon
    )

    return PerturbationSymmetryPlan(
        selected_atom_indices=sel_arr,
        irreducible_perturbations=tuple(irred_perts),
        ops=pruned_ops,
        reconstructions=pruned_recon,
        total_space_group_ops=len(sg_ops),
    )


def unfold_ifc_and_dh_by_symmetry(
    plan: PerturbationSymmetryPlan,
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    ifc_irred: np.ndarray,  # (N_irred, N_atoms, 3)
    dh_on_irred: np.ndarray,  # (N_irred, N_nodes_pad, D, D)
    dh_off_irred: np.ndarray,  # (N_irred, N_edges_pad, D, D)
    *,
    edge_perms: Sequence[np.ndarray],
    d_per_species: Sequence[np.ndarray],
    species_table: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct full `(ifc_sel, dh_on_all, dh_off_all)` from irreducible DFPT responses."""
    n_sel = len(plan.selected_atom_indices)
    n_real = len(structure.atomic_numbers)
    n_nodes_pad, d_orb, _ = dh_on_irred.shape[1:]
    n_edges_pad = dh_off_irred.shape[1]

    z_to_sp = {int(z): idx for idx, z in enumerate(species_table)}
    atom_sp = np.array([z_to_sp[int(z)] for z in structure.atomic_numbers], dtype=np.int32)
    em = np.asarray(graph.edge_mask, dtype=bool)
    active_idx = np.where(em)[0]
    src_act = np.asarray(graph.edge_src, dtype=np.int32)[active_idx]
    dst_act = np.asarray(graph.edge_dst, dtype=np.int32)[active_idx]

    ifc_full = np.zeros((n_sel, 3, n_real, 3), dtype=np.float64)
    dh_on_full = np.zeros((n_sel, 3, n_nodes_pad, d_orb, d_orb), dtype=np.float64)
    dh_off_full = np.zeros((n_sel, 3, n_edges_pad, d_orb, d_orb), dtype=np.float64)

    # Cache rotated responses per (irred_idx, op_idx) to avoid redundant work
    rot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_rotated(ir_idx: int, op_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (ir_idx, op_idx)
        if key in rot_cache:
            return rot_cache[key]
        op = plan.ops[op_idx]
        ep = edge_perms[op_idx]
        d_sp = d_per_species[op_idx]
        d_atoms = d_sp[atom_sp]  # (N_real, D, D)

        # Force constants: grad_J' = R_cart @ grad_J -> row vector grad_J @ R_cart.T
        ifc_r = np.zeros((n_real, 3), dtype=np.float64)
        ifc_r[op.atom_perm] = ifc_irred[ir_idx] @ op.rot_cart.T

        # Onsite dH: dH_on'[g(i)] = D_i dH_on[i] D_i^T
        dh_on_r = np.zeros((n_nodes_pad, d_orb, d_orb), dtype=np.float64)
        dh_on_r[op.atom_perm] = np.einsum(
            "iab,ibc,idc->iad", d_atoms, dh_on_irred[ir_idx, :n_real], d_atoms
        )

        # Offsite dH: dH_off'[g(e)] = D_src dH_off[e] D_dst^T
        dh_off_r = np.zeros((n_edges_pad, d_orb, d_orb), dtype=np.float64)
        if len(active_idx) > 0:
            d_src = d_atoms[src_act]
            d_dst = d_atoms[dst_act]
            dh_off_r[ep[active_idx]] = np.einsum(
                "eab,ebc,edc->ead", d_src, dh_off_irred[ir_idx, active_idx], d_dst
            )

        rot_cache[key] = (ifc_r, dh_on_r, dh_off_r)
        return ifc_r, dh_on_r, dh_off_r

    for s_j in range(n_sel):
        for beta in range(3):
            for term in plan.reconstructions[s_j][beta]:
                ifc_r, dh_on_r, dh_off_r = _get_rotated(term.irred_index, term.op_index)
                ifc_full[s_j, beta] += term.coeff * ifc_r
                dh_on_full[s_j, beta] += term.coeff * dh_on_r
                dh_off_full[s_j, beta] += term.coeff * dh_off_r

    return ifc_full, dh_on_full, dh_off_full
