"""Supercell Lattice Dynamics, Wigner-Seitz Fourier Interpolation, Polar 3D/2D LO-TO Non-Analytical
Corrections, Phonon Dispersion, Mode Chirality, DOS/PDOS, Quantum Thermodynamics, and Phonopy I/O.

Designed for universal periodic-table coverage (`Z = 1..118`) and seamless coupling with
`generative_h.dft.ad_forces` (JAX-DFPT & ML-Hamiltonian variational IFCs) as well as external
MLIP / Phonopy force constants.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import Array

from generative_h.dft.density_matrix import make_monkhorst_pack_kmesh
from generative_h.graph import CrystalStructure
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.physics.band import make_kpath
from generative_h.physics.elements import (
    AVOGADRO_MOL_INV,
    EV_TO_JOULE,
    IFC_TO_THZ,
    KB_EV_K,
    THZ_TO_CM1,
    THZ_TO_EV,
    THZ_TO_MEV,
    ZPD_PREFACTOR_EV_ANG2_AMU,
    atomic_symbol,
    resolve_atomic_masses_amu,
)

COULOMB_EV_ANG: float = HARTREE_TO_EV * BOHR_TO_ANGSTROM  # e^2 / (4*pi*eps_0) ~ 14.399645 eV*A


# ---------------------------------------------------------------------------
# 1. Supercell Builder, Translational IFC Unfolding & Wigner-Seitz Weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SupercellMapping:
    """Mapping between a primitive crystal cell and an `(N1, N2, N3)` diagonal supercell."""

    primitive: CrystalStructure
    supercell: CrystalStructure
    dims: tuple[int, int, int]
    cell_grid: np.ndarray  # (N_cells, 3) int32 lattice shifts, cell_grid[0] == (0, 0, 0)
    sc_to_prim_atom: np.ndarray  # (N_sc,) int32 in [0, N_prim)
    sc_to_cell_idx: np.ndarray  # (N_sc,) int32 in [0, N_cells)
    sc_cell_shifts: np.ndarray  # (N_sc, 3) int32 primitive lattice shift of each supercell atom
    central_atom_indices: np.ndarray  # (N_prim,) int32 indices [0..N_prim-1] in cell (0, 0, 0)

    @property
    def n_prim(self) -> int:
        return self.primitive.num_atoms

    @property
    def n_cells(self) -> int:
        return int(self.cell_grid.shape[0])

    @property
    def n_sc(self) -> int:
        return self.supercell.num_atoms


def build_supercell(
    primitive: CrystalStructure,
    dims: tuple[int, int, int] = (2, 2, 1),
) -> SupercellMapping:
    """Construct an `(N1, N2, N3)` periodic supercell with cell `(0, 0, 0)` placed first."""
    n1, n2, n3 = (int(dims[0]), int(dims[1]), int(dims[2]))
    if n1 < 1 or n2 < 1 or n3 < 1:
        raise ValueError(f"Supercell dimensions must be >= 1, got {dims}.")

    cells = [
        (i1, i2, i3)
        for i1 in range(n1)
        for i2 in range(n2)
        for i3 in range(n3)
    ]
    # Guarantee (0, 0, 0) is index 0
    assert cells[0] == (0, 0, 0)
    cell_grid = np.array(cells, dtype=np.int32)
    n_cells = len(cells)
    n_prim = primitive.num_atoms

    sc_lattice = np.diag([float(n1), float(n2), float(n3)]) @ primitive.lattice
    sc_z = np.tile(primitive.atomic_numbers, n_cells)
    sc_to_prim = np.tile(np.arange(n_prim, dtype=np.int32), n_cells)
    sc_to_cell = np.repeat(np.arange(n_cells, dtype=np.int32), n_prim)
    sc_shifts = cell_grid[sc_to_cell]
    sc_coords = primitive.cart_coords[sc_to_prim] + sc_shifts @ primitive.lattice

    sc_mag = None
    if primitive.magnetic_moments is not None:
        mag_p = np.asarray(primitive.magnetic_moments, dtype=np.float64)
        if mag_p.ndim == 1:
            sc_mag = np.tile(mag_p, n_cells)
        else:
            sc_mag = np.tile(mag_p, (n_cells, 1))

    sc_struct = CrystalStructure(
        lattice=sc_lattice,
        atomic_numbers=sc_z,
        cart_coords=sc_coords,
        fermi_energy_ev=primitive.fermi_energy_ev,
        magnetic_moments=sc_mag,
    )
    return SupercellMapping(
        primitive=primitive,
        supercell=sc_struct,
        dims=(n1, n2, n3),
        cell_grid=cell_grid,
        sc_to_prim_atom=sc_to_prim,
        sc_to_cell_idx=sc_to_cell,
        sc_cell_shifts=sc_shifts,
        central_atom_indices=np.arange(n_prim, dtype=np.int32),
    )


def enforce_acoustic_sum_rule(
    ifc_full: np.ndarray,
    *,
    iterations: int = 8,
) -> np.ndarray:
    """Enforce exact matrix symmetry `Phi = Phi^T` and translational Acoustic Sum Rule `sum_J Phi_{Ia, Jb} = 0`.

    Alternates symmetric projection and on-site ASR compensation (`Phi_{II} -= sum_J Phi_{IJ}`) so
    both permutation symmetry and exact zero-frequency acoustic modes at Gamma hold to `< 1e-14`.
    """
    phi = np.asarray(ifc_full, dtype=np.float64).copy()
    if phi.ndim != 4 or phi.shape[0] != phi.shape[2] or phi.shape[1] != 3 or phi.shape[3] != 3:
        raise ValueError(f"Expected IFC shape (N, 3, N, 3), got {phi.shape}.")
    n_at = phi.shape[0]
    for _ in range(max(1, int(iterations))):
        phi = 0.5 * (phi + np.transpose(phi, (2, 3, 0, 1)))
        row_sum = np.sum(phi, axis=2)  # (N, 3, 3)
        for ia in range(n_at):
            phi[ia, :, ia, :] -= row_sum[ia]
    phi = 0.5 * (phi + np.transpose(phi, (2, 3, 0, 1)))
    return phi


def unfold_central_ifc_to_supercell(
    ifc_central_ev_ang2: np.ndarray,
    mapping: SupercellMapping,
    *,
    apply_asr: bool = True,
) -> np.ndarray:
    """Unfold `(N_prim, 3, N_sc, 3)` central-cell IFCs into full `(N_sc, 3, N_sc, 3)` supercell IFCs."""
    raw = np.asarray(ifc_central_ev_ang2, dtype=np.float64)
    n_prim = mapping.n_prim
    n_sc = mapping.n_sc
    if raw.shape == (n_sc, 3, n_sc, 3):
        return enforce_acoustic_sum_rule(raw) if apply_asr else raw.copy()
    if raw.shape != (n_prim, 3, n_sc, 3):
        raise ValueError(
            f"Expected central IFC shape ({n_prim}, 3, {n_sc}, 3) or full ({n_sc}, 3, {n_sc}, 3), got {raw.shape}."
        )

    n1, n2, n3 = mapping.dims
    cell_lookup = {
        (int(c[0]), int(c[1]), int(c[2])): idx for idx, c in enumerate(mapping.cell_grid)
    }
    full = np.zeros((n_sc, 3, n_sc, 3), dtype=np.float64)

    for c_i, sh_i in enumerate(mapping.cell_grid):
        for c_j, sh_j in enumerate(mapping.cell_grid):
            dq = (
                (int(sh_j[0]) - int(sh_i[0])) % n1,
                (int(sh_j[1]) - int(sh_i[1])) % n2,
                (int(sh_j[2]) - int(sh_i[2])) % n3,
            )
            c_rel = cell_lookup[dq]
            for kp_i in range(n_prim):
                sc_i = c_i * n_prim + kp_i
                for kp_j in range(n_prim):
                    sc_j = c_j * n_prim + kp_j
                    sc_rel_j = c_rel * n_prim + kp_j
                    full[sc_i, :, sc_j, :] = raw[kp_i, :, sc_rel_j, :]

    return enforce_acoustic_sum_rule(full) if apply_asr else full


def compute_potential_ad_ifc_jax(
    energy_fn: Callable[[Array], Array],
    mapping: SupercellMapping,
    *,
    apply_asr: bool = True,
    jvp_batch_size: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(forces_ev_ang, full_ifc_ev_ang2)` for any JAX potential `energy_fn(coords_ang)` via `3*N_prim` JVPs."""
    r0 = jnp.asarray(mapping.supercell.cart_coords, dtype=jnp.float64)
    grad_fn = jax.grad(energy_fn)

    @jax.jit
    def _batch_jvp(t_batch: Array) -> tuple[Array, Array]:
        g0 = grad_fn(r0)
        _, dgs = jax.vmap(lambda dr: jax.jvp(grad_fn, (r0,), (dr,)))(t_batch)
        return g0, dgs

    tang_list = []
    for kp in mapping.central_atom_indices:
        for alpha in range(3):
            t = np.zeros((mapping.n_sc, 3), dtype=np.float64)
            t[int(kp), alpha] = 1.0
            tang_list.append(t)
    n_tot = len(tang_list)
    bsize = max(1, min(int(jvp_batch_size), n_tot))

    g0_np = None
    rows = []
    for start in range(0, n_tot, bsize):
        chunk = tang_list[start : start + bsize]
        valid = len(chunk)
        while len(chunk) < bsize:
            chunk.append(np.zeros((mapping.n_sc, 3), dtype=np.float64))
        g0_j, dgs_j = _batch_jvp(jnp.asarray(np.stack(chunk, axis=0)))
        if g0_np is None:
            g0_np = np.asarray(g0_j)
        rows.append(np.asarray(dgs_j)[:valid])

    assert g0_np is not None
    ifc_central = np.concatenate(rows, axis=0).reshape(mapping.n_prim, 3, mapping.n_sc, 3)
    ifc_full = unfold_central_ifc_to_supercell(ifc_central, mapping, apply_asr=apply_asr)
    return -g0_np, ifc_full


@dataclass(frozen=True)
class ForceConstantModel:
    """Wigner-Seitz compressed real-space Interatomic Force Constant (IFC) representation."""

    mapping: SupercellMapping
    ifc_supercell_ev_ang2: np.ndarray  # (N_sc, 3, N_sc, 3)
    masses_amu: np.ndarray  # (N_prim,)
    # Wigner-Seitz minimum-image expansion: sum_w phi_ws[w] * exp(+i 2*pi q_frac . ws_shifts[w])
    ws_shifts_prim: np.ndarray  # (N_ws, 3) int32 primitive lattice shifts R
    ws_weights: np.ndarray  # (N_ws, N_prim, N_prim) float64 multiplicity weights (1/m)
    ws_cell_index: np.ndarray  # (N_ws,) int32 supercell cell index c in [0, N_cells)
    polar_nac: PolarNACConfig | None = None


@dataclass(frozen=True)
class PolarNACConfig:
    """Born-effective-charge & dielectric configuration for 3D Gonze-Charlier or 2D Sohier LO-TO NAC."""

    born_charges_e: np.ndarray  # (N_prim, 3, 3) Z^*_{kappa, gamma, alpha} in |e|
    dielectric_inf: np.ndarray  # (3, 3) high-frequency dielectric tensor eps^infty
    dimensionality: Literal["3d", "2d"] = "3d"
    ewald_lambda_ang_inv: float = 1.0
    screening_length_2d_ang: float | None = None  # r_eff in Angstrom for 2D Sohier formula
    q_direction_gamma: tuple[float, float, float] = (1.0, 0.0, 0.0)


def enforce_born_huang_invariance(
    fc_model: ForceConstantModel,
    *,
    rcond: float = 1.0e-10,
) -> ForceConstantModel:
    """Minimum-Frobenius projection onto exact permutation, translational ASR, Born-Huang rotational,
    and Huang 2nd-order invariance conditions in Wigner-Seitz coordinates.

    Eliminates artificial negative `O(q^2)` flexural ZA imaginary pockets in stress-free 2D
    materials caused by finite supercell Wigner-Seitz boundary folding or FFT grid egg-box noise,
    while preserving exact crystal symmetries and optical frequencies with tiny IFC perturbation.
    """
    mapping = fc_model.mapping
    n_prim = mapping.n_prim
    n_cells = mapping.n_cells
    n1, n2, n3 = mapping.dims

    phi_c = (
        fc_model.ifc_supercell_ev_ang2[:n_prim]
        .reshape(n_prim, 3, n_cells, n_prim, 3)
        .transpose(2, 0, 3, 1, 4)
        .copy()
    )
    cell_lookup = {
        (int(c[0]), int(c[1]), int(c[2])): k for k, c in enumerate(mapping.cell_grid)
    }
    neg_cell = np.array(
        [
            cell_lookup[((-int(c[0])) % n1, (-int(c[1])) % n2, (-int(c[2])) % n3)]
            for c in mapping.cell_grid
        ],
        dtype=np.int32,
    )

    # Parameterize the permutation-symmetric subspace Phi(c,i,j,a,b) == Phi(-c,j,i,b,a) directly,
    # keeping the constraint matrix size O(18 * N_prim + 15) independent of supercell size!
    flat_to_sym = np.full((n_cells, n_prim, n_prim, 3, 3), -1, dtype=np.int32)
    sym_vals: list[float] = []
    sym_mult: list[float] = []
    for c in range(n_cells):
        nc = int(neg_cell[c])
        for i in range(n_prim):
            for j in range(n_prim):
                for a in range(3):
                    for b in range(3):
                        if flat_to_sym[c, i, j, a, b] >= 0:
                            continue
                        k_id = len(sym_vals)
                        flat_to_sym[c, i, j, a, b] = k_id
                        if nc == c and j == i and b == a:
                            sym_vals.append(float(phi_c[c, i, j, a, b]))
                            sym_mult.append(1.0)
                        else:
                            flat_to_sym[nc, j, i, b, a] = k_id
                            sym_vals.append(0.5 * float(phi_c[c, i, j, a, b] + phi_c[nc, j, i, b, a]))
                            sym_mult.append(2.0)

    n_sym = len(sym_vals)
    u0 = np.asarray(sym_vals, dtype=np.float64)
    # Weight by sqrt(multiplicity) so Euclidean norm in w-space == Frobenius norm of full phi_c
    sqrt_m = np.sqrt(np.asarray(sym_mult, dtype=np.float64))
    inv_sqrt_m = 1.0 / sqrt_m

    rows: list[np.ndarray] = []

    # 1. Translational ASR: sum_{c,j} phi(c,i,j,a,b) = 0
    for i in range(n_prim):
        for a in range(3):
            for b in range(3):
                r = np.zeros(n_sym, dtype=np.float64)
                for c in range(n_cells):
                    for j in range(n_prim):
                        r[flat_to_sym[c, i, j, a, b]] += 1.0
                if np.linalg.norm(r) > 1.0e-12:
                    rows.append(r)

    r_ws = fc_model.ws_shifts_prim @ mapping.primitive.lattice
    tau = mapping.primitive.cart_coords
    n_ws = len(fc_model.ws_shifts_prim)

    # 2. Born-Huang 1st-order rotational invariance
    for i in range(n_prim):
        for a in range(3):
            for b in range(3):
                for g in range(b + 1, 3):
                    r = np.zeros(n_sym, dtype=np.float64)
                    for w in range(n_ws):
                        c = int(fc_model.ws_cell_index[w])
                        for j in range(n_prim):
                            wt = float(fc_model.ws_weights[w, i, j])
                            if wt == 0.0:
                                continue
                            dr = r_ws[w] + tau[j] - tau[i]
                            r[flat_to_sym[c, i, j, a, b]] += wt * dr[g]
                            r[flat_to_sym[c, i, j, a, g]] -= wt * dr[b]
                    if np.linalg.norm(r) > 1.0e-12:
                        rows.append(r)

    # 3. Huang 2nd-order invariance (enforces exact zero O(q^2) flexural term in stress-free 2D crystals)
    pairs = [(a, b) for a in range(3) for b in range(a, 3)]
    for p_idx, (a, b) in enumerate(pairs):
        for g, d in pairs[p_idx + 1 :]:
            r = np.zeros(n_sym, dtype=np.float64)
            for w in range(n_ws):
                c = int(fc_model.ws_cell_index[w])
                for i in range(n_prim):
                    for j in range(n_prim):
                        wt = float(fc_model.ws_weights[w, i, j])
                        if wt == 0.0:
                            continue
                        dr = r_ws[w] + tau[j] - tau[i]
                        r[flat_to_sym[c, i, j, a, b]] += wt * dr[g] * dr[d]
                        r[flat_to_sym[c, i, j, g, d]] -= wt * dr[a] * dr[b]
            if np.linalg.norm(r) > 1.0e-12:
                rows.append(r)

    if not rows:
        return fc_model

    a_mat = np.stack(rows, axis=0)  # (N_cons, N_sym), N_cons <= 18*N_prim + 15
    a_w = a_mat * inv_sqrt_m[None, :]
    res = a_mat @ u0
    # Solve min ||du_w||^2 s.t. a_w @ du_w = res via compact Gram matrix (N_cons x N_cons)
    gram = a_w @ a_w.T
    y_lam = np.linalg.pinv(gram, rcond=rcond) @ res
    du = (a_w.T @ y_lam) * inv_sqrt_m
    u_proj = u0 - du

    phi_proj = u_proj[flat_to_sym]
    ifc_central = phi_proj.transpose(1, 3, 0, 2, 4).reshape(n_prim, 3, n_cells * n_prim, 3)
    ifc_full = unfold_central_ifc_to_supercell(ifc_central, mapping, apply_asr=False)
    return ForceConstantModel(
        mapping=mapping,
        ifc_supercell_ev_ang2=ifc_full,
        masses_amu=fc_model.masses_amu,
        ws_shifts_prim=fc_model.ws_shifts_prim,
        ws_weights=fc_model.ws_weights,
        ws_cell_index=fc_model.ws_cell_index,
        polar_nac=fc_model.polar_nac,
    )


def build_force_constant_model(
    mapping: SupercellMapping,
    ifc_ev_ang2: np.ndarray,
    *,
    custom_masses: Mapping[int | str, float] | Sequence[float] | np.ndarray | None = None,
    apply_asr: bool = True,
    apply_rotational_asr: bool = False,
    polar_nac: PolarNACConfig | None = None,
    ws_symprec: float = 1.0e-5,
) -> ForceConstantModel:
    """Build a Wigner-Seitz symmetric `ForceConstantModel` from central or full supercell IFCs."""
    ifc_full = unfold_central_ifc_to_supercell(ifc_ev_ang2, mapping, apply_asr=apply_asr)
    masses = resolve_atomic_masses_amu(mapping.primitive.atomic_numbers, custom_masses=custom_masses)

    n_prim = mapping.n_prim
    n1, n2, n3 = mapping.dims
    prim_lat = mapping.primitive.lattice
    prim_coords = mapping.primitive.cart_coords

    # Search supercell image shifts S in [-2..2]^3 to find all tied minimum-distance Wigner-Seitz images
    sc_search = np.array(
        [(s1, s2, s3) for s1 in range(-2, 3) for s2 in range(-2, 3) for s3 in range(-2, 3)],
        dtype=np.int32,
    )
    sc_dims_arr = np.array([n1, n2, n3], dtype=np.int32)

    shift_to_slot: dict[tuple[int, int, int], int] = {}
    ws_shifts_list: list[tuple[int, int, int]] = []
    ws_cell_list: list[int] = []
    # Temporary dict: (r1, r2, r3) -> (N_prim, N_prim) weight matrix
    weight_by_shift: dict[tuple[int, int, int], np.ndarray] = {}

    for c_idx, cell_sh in enumerate(mapping.cell_grid):
        cand_prim_shifts = cell_sh[None, :] + sc_search * sc_dims_arr[None, :]  # (125, 3)
        cand_cart = cand_prim_shifts @ prim_lat  # (125, 3)
        for kp_i in range(n_prim):
            for kp_j in range(n_prim):
                d_vecs = cand_cart + (prim_coords[kp_j] - prim_coords[kp_i])[None, :]
                dists = np.linalg.norm(d_vecs, axis=-1)
                d_min = float(np.min(dists))
                winners = np.where(dists <= d_min + ws_symprec)[0]
                w_val = 1.0 / float(len(winners))
                for w_i in winners:
                    r_key = (
                        int(cand_prim_shifts[w_i, 0]),
                        int(cand_prim_shifts[w_i, 1]),
                        int(cand_prim_shifts[w_i, 2]),
                    )
                    if r_key not in shift_to_slot:
                        shift_to_slot[r_key] = len(ws_shifts_list)
                        ws_shifts_list.append(r_key)
                        ws_cell_list.append(c_idx)
                        weight_by_shift[r_key] = np.zeros((n_prim, n_prim), dtype=np.float64)
                    weight_by_shift[r_key][kp_i, kp_j] += w_val

    ws_shifts_arr = np.array(ws_shifts_list, dtype=np.int32)
    ws_weights_arr = np.stack([weight_by_shift[k] for k in ws_shifts_list], axis=0)
    ws_cell_arr = np.array(ws_cell_list, dtype=np.int32)

    fc_out = ForceConstantModel(
        mapping=mapping,
        ifc_supercell_ev_ang2=ifc_full,
        masses_amu=masses,
        ws_shifts_prim=ws_shifts_arr,
        ws_weights=ws_weights_arr,
        ws_cell_index=ws_cell_arr,
        polar_nac=polar_nac,
    )
    if apply_rotational_asr:
        fc_out = enforce_born_huang_invariance(fc_out)
    return fc_out


# ---------------------------------------------------------------------------
# 2. Dynamical Matrix Assembly (with 3D / 2D Polar LO-TO NAC), Modes & Chirality
# ---------------------------------------------------------------------------


def _compute_polar_nac_ifc_q(
    fc_model: ForceConstantModel,
    q_frac: np.ndarray,
) -> np.ndarray:
    """Evaluate `(N_q, N_prim, 3, N_prim, 3)` long-range dipole-dipole force-constant correction."""
    nac = fc_model.polar_nac
    n_q = q_frac.shape[0]
    n_prim = fc_model.mapping.n_prim
    out = np.zeros((n_q, n_prim, 3, n_prim, 3), dtype=np.complex128)
    if nac is None:
        return out

    prim = fc_model.mapping.primitive
    rlv = prim.reciprocal_lattice  # 2*pi * inv(L).T in A^-1
    born = np.asarray(nac.born_charges_e, dtype=np.float64)
    eps_inf = np.asarray(nac.dielectric_inf, dtype=np.float64)
    lam = float(nac.ewald_lambda_ang_inv)

    # Fold fractional q into first Brillouin zone [-0.5, 0.5) so q -> 0 behavior is periodic
    q_folded = ((q_frac + 0.5) % 1.0) - 0.5
    q_cart_all = q_folded @ rlv  # (N_q, 3) in A^-1

    omega = abs(float(np.linalg.det(prim.lattice)))
    area_2d = float(np.linalg.norm(np.cross(prim.lattice[0], prim.lattice[1])))
    r_eff_2d = (
        float(nac.screening_length_2d_ang)
        if nac.screening_length_2d_ang is not None
        else 0.5 * (0.5 * (eps_inf[0, 0] + eps_inf[1, 1]) - 1.0) * (omega / max(area_2d, 1e-12))
    )
    q_dir_gamma = np.asarray(nac.q_direction_gamma, dtype=np.float64)
    q_dir_gamma = q_dir_gamma / max(float(np.linalg.norm(q_dir_gamma)), 1e-30)

    # Spatial phase exp(+i q . (tau_j - tau_i)) required because our dynamical matrix is in cell gauge!
    tau = prim.cart_coords  # (N_prim, 3)

    for iq in range(n_q):
        qc = q_cart_all[iq]
        if nac.dimensionality == "2d":
            qc_2d = np.array([qc[0], qc[1], 0.0], dtype=np.float64)
            q_norm = float(np.linalg.norm(qc_2d))
            if q_norm < 1.0e-10:
                # In 2D, LO-TO splitting vanishes strictly at q=0 (Sohier PRB 94, 085415)
                continue
            eff_q = np.einsum("g,kga->ka", qc_2d, born)  # (N_prim, 3)
            pref = (
                (2.0 * math.pi * COULOMB_EV_ANG / max(area_2d, 1e-12))
                * math.exp(-(q_norm * q_norm) / (4.0 * lam * lam))
                / (q_norm * (1.0 + r_eff_2d * q_norm))
            )
            tau_phase = np.exp(1.0j * ((tau[None, :, :] - tau[:, None, :]) @ qc_2d))
            out[iq] = pref * np.einsum("ia,jb,ij->iajb", eff_q, eff_q, tau_phase)
        else:
            q_norm = float(np.linalg.norm(qc))
            q_vec = q_dir_gamma if q_norm < 1.0e-10 else qc
            eps_q = float(q_vec @ eps_inf @ q_vec)
            if abs(eps_q) < 1.0e-15:
                continue
            eff_q = np.einsum("g,kga->ka", q_vec, born)  # (N_prim, 3)
            damp = 1.0 if q_norm < 1.0e-10 else math.exp(-(q_norm * q_norm) / (4.0 * lam * lam))
            pref = (4.0 * math.pi * COULOMB_EV_ANG / omega) * (damp / eps_q)
            tau_phase = (
                np.ones((n_prim, n_prim), dtype=np.complex128)
                if q_norm < 1.0e-10
                else np.exp(1.0j * ((tau[None, :, :] - tau[:, None, :]) @ qc))
            )
            out[iq] = pref * np.einsum("ia,jb,ij->iajb", eff_q, eff_q, tau_phase)

    return out


def assemble_dynamical_matrix(
    fc_model: ForceConstantModel,
    q_frac: np.ndarray,
    *,
    gauge: Literal["cell", "atomic"] = "cell",
    return_dq_cart: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Assemble Hermitian dynamical matrices `D(q)` `(N_q, 3*N_prim, 3*N_prim)` in `eV / (A^2 * amu)`.

    Parameters
    ----------
    fc_model:
        Wigner-Seitz force-constant model.
    q_frac:
        `(N_q, 3)` fractional phonon wavevectors.
    gauge:
        `"cell"` uses `exp(+i q . R)` (aligned with `GenerativeH` Bloch `H(k)` for EPC!);
        `"atomic"` uses `exp(+i q . (R + tau_j - tau_i))`. Both yield identical `omega_{q,nu}`.
    return_dq_cart:
        If `True`, also return `dD(q) / dq_cart` `(N_q, 3, 3*N_prim, 3*N_prim)` for group velocities.
    """
    q_arr = np.atleast_2d(np.asarray(q_frac, dtype=np.float64))
    n_q = q_arr.shape[0]
    n_prim = fc_model.mapping.n_prim
    prim_lat = fc_model.mapping.primitive.lattice
    tau = fc_model.mapping.primitive.cart_coords

    # Extract central-cell blocks Phi_{(0, kp_i), (c, kp_j)} of shape (N_cells, N_prim, 3, N_prim, 3)
    ifc_sc = fc_model.ifc_supercell_ev_ang2
    n_cells = fc_model.mapping.n_cells
    phi_cells = ifc_sc[:n_prim].reshape(n_prim, 3, n_cells, n_prim, 3).transpose(2, 0, 3, 1, 4)

    # Wigner-Seitz weighted blocks: (N_ws, N_prim, N_prim, 3, 3)
    phi_ws = phi_cells[fc_model.ws_cell_index] * fc_model.ws_weights[:, :, :, None, None]
    phases_ws = np.exp(2.0j * np.pi * (q_arr @ fc_model.ws_shifts_prim.T))  # (N_q, N_ws)

    # Sum over Wigner-Seitz vectors -> (N_q, N_prim, N_prim, 3, 3) -> (N_q, N_prim, 3, N_prim, 3)
    phi_q = np.einsum("qw,wijab->qiajb", phases_ws, phi_ws)
    if fc_model.polar_nac is not None:
        phi_q = phi_q + _compute_polar_nac_ifc_q(fc_model, q_arr)

    inv_sqrt_m = 1.0 / np.sqrt(fc_model.masses_amu)
    mass_fac = inv_sqrt_m[:, None, None, None] * inv_sqrt_m[None, None, :, None]
    dyn_blk = phi_q * mass_fac[None, :, :, :, :]

    if gauge == "atomic":
        q_cart = q_arr @ fc_model.mapping.primitive.reciprocal_lattice
        dtau = tau[None, :, :] - tau[:, None, :]  # (N_prim, N_prim, 3)
        at_phase = np.exp(1.0j * np.einsum("qd,ijd->qij", q_cart, dtau))
        dyn_blk = dyn_blk * at_phase[:, :, None, :, None]

    n_modes = 3 * n_prim
    dyn = dyn_blk.reshape(n_q, n_modes, n_modes)
    dyn = 0.5 * (dyn + np.conj(np.swapaxes(dyn, -1, -2)))

    if not return_dq_cart:
        return dyn

    r_cart_ws = fc_model.ws_shifts_prim @ prim_lat  # (N_ws, 3) in Angstrom
    if gauge == "atomic":
        r_vec_full = r_cart_ws[:, None, None, :] + (tau[None, None, :, :] - tau[None, :, None, :])
        q_cart = q_arr @ fc_model.mapping.primitive.reciprocal_lattice
        ph_at = phases_ws[:, :, None, None] * np.exp(
            1.0j * np.einsum("qd,ijd->qij", q_cart, tau[None, :, :] - tau[:, None, :])
        )[:, None, :, :]
        dphi_dq = 1.0j * np.einsum("qwij,wijd,wijab->qdiajb", ph_at, r_vec_full, phi_ws)
    else:
        dphi_dq = 1.0j * np.einsum("qw,wd,wijab->qdiajb", phases_ws, r_cart_ws, phi_ws)

    ddyn_blk = dphi_dq * mass_fac[None, None, :, :, :, :]
    ddyn = ddyn_blk.reshape(n_q, 3, n_modes, n_modes)
    ddyn = 0.5 * (ddyn + np.conj(np.swapaxes(ddyn, -1, -2)))
    return dyn, ddyn


def solve_phonon_modes(
    fc_model: ForceConstantModel,
    q_frac: np.ndarray,
    *,
    gauge: Literal["cell", "atomic"] = "cell",
    compute_velocities: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Solve `D(q) e_{q,nu} = omega_{q,nu}^2 e_{q,nu}` returning `(freqs_thz, eigenvectors, v_group_km_s)`.

    Imaginary (dynamically unstable) branches `omega^2 < 0` are represented using the standard
    signed-frequency convention `-sqrt(|omega^2|) * IFC_TO_THZ`.
    """
    if compute_velocities:
        dyn, ddyn = assemble_dynamical_matrix(fc_model, q_frac, gauge=gauge, return_dq_cart=True)
    else:
        dyn = assemble_dynamical_matrix(fc_model, q_frac, gauge=gauge, return_dq_cart=False)
        ddyn = None
    assert isinstance(dyn, np.ndarray)

    n_q, n_modes, _ = dyn.shape
    freqs_thz = np.zeros((n_q, n_modes), dtype=np.float64)
    eigvecs = np.zeros((n_q, n_modes, n_modes), dtype=np.complex128)  # (N_q, 3*N_prim, N_modes)

    for iq in range(n_q):
        w2, vecs = np.linalg.eigh(dyn[iq])
        freqs_thz[iq] = np.sign(w2) * np.sqrt(np.abs(w2)) * IFC_TO_THZ
        eigvecs[iq] = vecs

    if not compute_velocities or ddyn is None:
        return freqs_thz, eigvecs, None

    # Group velocity: d(omega)/dq_cart = (e^dagger (dD/dq_cart) e) / (2 * omega)
    # Unit check: [w2] = eV / (A^2 * amu), omega [rad/ps] = 2*pi * f_THz
    # dD/dq_cart has units eV / (A * amu). In rad/ps and A^-1:
    # d(omega_rad_ps)/dq_A_inv = (e^dag dD e) * (IFC_EIG_TO_RAD_S2 / 1e24) / (2 * 2*pi * f_THz)
    # Since IFC_TO_THZ^2 = IFC_EIG_TO_RAD_S2 / (4*pi^2 * 1e24):
    # d(omega_rad_ps)/dq_A_inv = 2*pi * (IFC_TO_THZ^2) * (e^dag dD e) / (2 * f_THz)
    # And 1 (rad/ps) / (A^-1) = 10^12 / 10^10 m/s = 100 m/s = 0.1 km/s!
    exp_ddyn = np.real(
        np.einsum("qmn,qdmr,qrn->qnd", np.conj(eigvecs), ddyn, eigvecs)
    )  # (N_q, N_modes, 3)
    safe_f = np.where(np.abs(freqs_thz) > 1.0e-4, freqs_thz, 1.0)
    v_rad_ps_ang = np.where(
        np.abs(freqs_thz)[:, :, None] > 1.0e-4,
        math.pi * (IFC_TO_THZ * IFC_TO_THZ) * exp_ddyn / safe_f[:, :, None],
        0.0,
    )
    v_km_s = 0.1 * v_rad_ps_ang
    return freqs_thz, eigvecs, v_km_s


def compute_mode_chirality_and_participation(
    eigvecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute phonon angular momentum / chirality `s_{q,nu} in [-1, 1]^3` (units of `hbar`) and APR.

    Parameters
    ----------
    eigvecs:
        `(N_q, 3*N_prim, N_modes)` complex phonon polarization eigenvectors `e_{kappa*3+alpha, nu}(q)`.

    Returns
    -------
    chirality_hbar:
        `(N_q, N_modes, 3)` Cartesian phonon spin/angular momentum `sum_k 2 Re(e_k) x Im(e_k)`.
    participation_ratio:
        `(N_q, N_modes)` atomic participation ratio `1 / (N_prim * sum_k |e_k|^4) in [1/N_prim, 1]`.
    """
    n_q, n_dof, n_modes = eigvecs.shape
    n_prim = n_dof // 3
    e_ka_nu = eigvecs.reshape(n_q, n_prim, 3, n_modes).transpose(0, 3, 1, 2)  # (N_q, N_modes, N_prim, 3)

    re_e = np.real(e_ka_nu)
    im_e = np.imag(e_ka_nu)
    chirality = 2.0 * np.sum(np.cross(re_e, im_e, axis=-1), axis=2)  # (N_q, N_modes, 3)

    atom_w = np.sum(np.abs(e_ka_nu) ** 2, axis=-1)  # (N_q, N_modes, N_prim)
    ipr = np.sum(atom_w * atom_w, axis=-1)
    apr = 1.0 / np.maximum(float(n_prim) * ipr, 1.0e-30)
    return chirality, apr


# ---------------------------------------------------------------------------
# 3. High-Symmetry Phonon Dispersion, DOS/PDOS & Quantum Thermodynamics
# ---------------------------------------------------------------------------


@dataclass
class PhononBandResult:
    """Computed periodic crystal phonon dispersion, group velocities, chirality & participation."""

    q_frac: np.ndarray  # (N_q, 3)
    q_dist: np.ndarray  # (N_q,)
    tick_positions: np.ndarray
    tick_labels: list[str]
    frequencies_thz: np.ndarray  # (N_q, 3*N_prim)
    frequencies_mev: np.ndarray  # (N_q, 3*N_prim)
    frequencies_cm1: np.ndarray  # (N_q, 3*N_prim)
    eigenvectors: np.ndarray  # (N_q, 3*N_prim, 3*N_prim)
    group_velocities_km_s: np.ndarray  # (N_q, 3*N_prim, 3)
    chirality_hbar: np.ndarray  # (N_q, 3*N_prim, 3)
    participation_ratio: np.ndarray  # (N_q, 3*N_prim)


def compute_phonon_band_structure(
    fc_model: ForceConstantModel,
    *,
    high_sym_points: Sequence[tuple[str, Sequence[float]]] = (
        ("Γ", (0.0, 0.0, 0.0)),
        ("M", (0.5, 0.0, 0.0)),
        ("K", (1.0 / 3.0, 1.0 / 3.0, 0.0)),
        ("Γ", (0.0, 0.0, 0.0)),
    ),
    points_per_segment: int = 60,
    gauge: Literal["cell", "atomic"] = "cell",
) -> PhononBandResult:
    """Compute phonon dispersion, group velocities, chirality & participation along a q-path."""
    q_frac, q_dist, tick_pos, tick_lbls = make_kpath(
        fc_model.mapping.primitive, high_sym_points, points_per_segment=points_per_segment
    )
    f_thz, evecs, v_grp = solve_phonon_modes(
        fc_model, q_frac, gauge=gauge, compute_velocities=True
    )
    assert v_grp is not None
    chirality, apr = compute_mode_chirality_and_participation(evecs)

    return PhononBandResult(
        q_frac=q_frac,
        q_dist=q_dist,
        tick_positions=tick_pos,
        tick_labels=tick_lbls,
        frequencies_thz=f_thz,
        frequencies_mev=f_thz * THZ_TO_MEV,
        frequencies_cm1=f_thz * THZ_TO_CM1,
        eigenvectors=evecs,
        group_velocities_km_s=v_grp,
        chirality_hbar=chirality,
        participation_ratio=apr,
    )


@dataclass
class PhononThermodynamicsResult:
    """Phonon DOS, element/atom-projected PDOS, harmonic thermodynamics & Debye-Waller tensors."""

    freq_grid_thz: np.ndarray  # (N_w,)
    freq_grid_mev: np.ndarray  # (N_w,)
    total_dos_per_thz: np.ndarray  # (N_w,) normalized to 3 * N_prim
    atom_pdos_per_thz: np.ndarray  # (N_prim, N_w)
    element_pdos_per_thz: dict[str, np.ndarray]  # symbol -> (N_w,)
    temperatures_k: np.ndarray  # (N_T,)
    zpe_ev_per_cell: float
    free_energy_ev_per_cell: np.ndarray  # (N_T,) F_vib(T)
    internal_energy_ev_per_cell: np.ndarray  # (N_T,) U_vib(T)
    entropy_j_mol_k: np.ndarray  # (N_T,) S_vib(T) in J/(mol-cell * K)
    heat_capacity_cv_j_mol_k: np.ndarray  # (N_T,) C_V(T) in J/(mol-cell * K)
    heat_capacity_cv_kb_per_cell: np.ndarray  # (N_T,) C_V(T) / k_B -> 3*N_prim Dulong-Petit limit
    thermal_displacement_ang2: np.ndarray  # (N_T, N_prim, 3, 3) anisotropic <u_a u_b>_T


def compute_phonon_dos_and_thermodynamics(
    fc_model: ForceConstantModel,
    *,
    qmesh: tuple[int, int, int] = (24, 24, 1),
    temperatures_k: Sequence[float] | np.ndarray = (0.0, 100.0, 300.0, 600.0, 1000.0),
    sigma_thz: float = 0.25,
    num_freq_points: int = 400,
    acoustic_cutoff_thz: float = 0.03,
) -> PhononThermodynamicsResult:
    """Evaluate Brillouin-zone phonon DOS, element PDOS, quantum thermodynamics & Debye-Waller tensors."""
    q_frac, q_weights = make_monkhorst_pack_kmesh(
        qmesh[0], qmesh[1], qmesh[2], time_reversal_reduce=False
    )
    f_thz, evecs, _ = solve_phonon_modes(
        fc_model, q_frac, gauge="cell", compute_velocities=False
    )
    n_q, n_dof, n_modes = evecs.shape
    n_prim = n_dof // 3
    e_ka = evecs.reshape(n_q, n_prim, 3, n_modes)
    atom_weights = np.sum(np.abs(e_ka) ** 2, axis=2)  # (N_q, N_prim, N_modes)

    f_min = min(0.0, float(np.min(f_thz)) - 3.0 * sigma_thz)
    f_max = max(1.0, float(np.max(f_thz)) + 4.0 * sigma_thz)
    w_grid = np.linspace(f_min, f_max, int(num_freq_points), dtype=np.float64)

    # Gaussian smearing kernel: (N_q, N_modes, N_w)
    diff = (w_grid[None, None, :] - f_thz[:, :, None]) / float(sigma_thz)
    gauss = np.exp(-0.5 * diff * diff) / (math.sqrt(2.0 * math.pi) * float(sigma_thz))

    tot_dos = np.einsum("q,qnw->w", q_weights, gauss)
    atom_pdos = np.einsum("q,qkn,qnw->kw", q_weights, atom_weights, gauss)

    elem_pdos: dict[str, np.ndarray] = {}
    for kp, z_val in enumerate(fc_model.mapping.primitive.atomic_numbers):
        sym = atomic_symbol(int(z_val))
        elem_pdos[sym] = elem_pdos.get(sym, np.zeros_like(tot_dos)) + atom_pdos[kp]

    # Harmonic quantum thermodynamics over dynamically stable modes above acoustic zero-cutoff
    valid = f_thz > float(acoustic_cutoff_thz)
    hw_ev = np.where(valid, f_thz * THZ_TO_EV, 0.0)  # (N_q, N_modes)
    w_qv = q_weights[:, None] * valid.astype(np.float64)
    zpe_ev = float(0.5 * np.sum(w_qv * hw_ev))

    temps = np.asarray(temperatures_k, dtype=np.float64)
    n_t = len(temps)
    f_vib = np.zeros((n_t,), dtype=np.float64)
    u_vib = np.zeros((n_t,), dtype=np.float64)
    s_j_mol_k = np.zeros((n_t,), dtype=np.float64)
    cv_kb = np.zeros((n_t,), dtype=np.float64)
    u_disp = np.zeros((n_t, n_prim, 3, 3), dtype=np.float64)

    ev_per_k_to_j_mol_k = EV_TO_JOULE * AVOGADRO_MOL_INV
    safe_hw = np.where(valid, hw_ev, 1.0)
    # e^*_{k,a} e_{k,b}: (N_q, N_modes, N_prim, 3, 3)
    pol_outer = np.real(
        np.einsum("qkan,qkbn->qnkab", np.conj(e_ka), e_ka)
    )
    inv_m = 1.0 / fc_model.masses_amu  # (N_prim,)

    for it, temp in enumerate(temps):
        if temp <= 1.0e-6:
            f_vib[it] = zpe_ev
            u_vib[it] = zpe_ev
            s_j_mol_k[it] = 0.0
            cv_kb[it] = 0.0
            n_bose = np.zeros_like(hw_ev)
        else:
            kt = KB_EV_K * float(temp)
            x = np.clip(safe_hw / kt, 1.0e-12, 500.0)
            exp_mx = np.exp(-x)
            one_m_exp = np.maximum(1.0 - exp_mx, 1.0e-300)
            n_bose = np.where(valid, exp_mx / one_m_exp, 0.0)

            f_vib[it] = zpe_ev + float(kt * np.sum(w_qv * np.log(one_m_exp)))
            u_vib[it] = zpe_ev + float(np.sum(w_qv * hw_ev * n_bose))
            s_ev_k = (u_vib[it] - f_vib[it]) / float(temp)
            s_j_mol_k[it] = s_ev_k * ev_per_k_to_j_mol_k

            cv_mode = np.where(valid, (x * x) * exp_mx / (one_m_exp * one_m_exp), 0.0)
            cv_kb[it] = float(np.sum(w_qv * cv_mode))

        # Debye-Waller <u_a u_b>_T = sum_{q,nu} w_q * (hbar^2 / (2*M*hw)) * (1 + 2*n_B) * Re(e_a^* e_b)
        amp_qn = np.where(valid, ZPD_PREFACTOR_EV_ANG2_AMU * (1.0 + 2.0 * n_bose) / safe_hw, 0.0)
        u_disp[it] = (
            np.einsum("q,qn,qnkab->kab", q_weights, amp_qn, pol_outer)
            * inv_m[:, None, None]
        )

    cv_j_mol_k = cv_kb * KB_EV_K * ev_per_k_to_j_mol_k

    return PhononThermodynamicsResult(
        freq_grid_thz=w_grid,
        freq_grid_mev=w_grid * THZ_TO_MEV,
        total_dos_per_thz=tot_dos,
        atom_pdos_per_thz=atom_pdos,
        element_pdos_per_thz=elem_pdos,
        temperatures_k=temps,
        zpe_ev_per_cell=zpe_ev,
        free_energy_ev_per_cell=f_vib,
        internal_energy_ev_per_cell=u_vib,
        entropy_j_mol_k=s_j_mol_k,
        heat_capacity_cv_j_mol_k=cv_j_mol_k,
        heat_capacity_cv_kb_per_cell=cv_kb,
        thermal_displacement_ang2=u_disp,
    )


# ---------------------------------------------------------------------------
# 4. Phonopy `FORCE_CONSTANTS` I/O & Publication-Grade Dispersion+DOS Plotter
# ---------------------------------------------------------------------------


def export_phonopy_force_constants(
    ifc_supercell_ev_ang2: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Export `(N_sc, 3, N_sc, 3)` force constants in `eV/A^2` to standard Phonopy `FORCE_CONSTANTS` format."""
    phi = np.asarray(ifc_supercell_ev_ang2, dtype=np.float64)
    n_sc = phi.shape[0]
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [f"{n_sc:4d} {n_sc:4d}"]
    for i in range(n_sc):
        for j in range(n_sc):
            lines.append(f"{i + 1:4d} {j + 1:4d}")
            blk = phi[i, :, j, :]
            for alpha in range(3):
                lines.append(
                    f"  {blk[alpha, 0]:21.15f} {blk[alpha, 1]:21.15f} {blk[alpha, 2]:21.15f}"
                )
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def import_phonopy_force_constants(path: str | Path) -> np.ndarray:
    """Parse a standard Phonopy `FORCE_CONSTANTS` file into `(N_sc, 3, N_sc, 3)` `eV/A^2`."""
    raw_lines = [
        ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    hdr = raw_lines[0].split()
    n1 = int(hdr[0])
    n2 = int(hdr[1]) if len(hdr) > 1 else n1
    if n1 != n2:
        raise ValueError(
            f"Compact rectangular FORCE_CONSTANTS ({n1} x {n2}) requires explicit p2s_map; export full ({n2} x {n2})."
        )

    phi = np.zeros((n1, 3, n1, 3), dtype=np.float64)
    cursor = 1
    while cursor < len(raw_lines):
        ij = raw_lines[cursor].split()
        ia, jb = int(ij[0]) - 1, int(ij[1]) - 1
        for alpha in range(3):
            vals = [float(x) for x in raw_lines[cursor + 1 + alpha].split()]
            phi[ia, alpha, jb, :] = vals
        cursor += 4
    return phi


def plot_phonon_dispersion_and_dos(
    band: PhononBandResult,
    thermo: PhononThermodynamicsResult | None,
    output_path: str | Path,
    *,
    unit: Literal["THz", "meV", "cm-1"] = "THz",
    color_by_chirality_z: bool = False,
    title: str = "GenerativeH Phonon Dispersion & Density of States",
) -> Path:
    """Render publication-grade phonon dispersion (+ optional chirality & side-panel element PDOS)."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if unit == "meV":
        y_vals = band.frequencies_mev
        y_label = "Phonon Energy (meV)"
        dos_grid = None if thermo is None else thermo.freq_grid_mev
        dos_scale = 1.0 / THZ_TO_MEV
    elif unit == "cm-1":
        y_vals = band.frequencies_cm1
        y_label = r"Frequency ($\mathrm{cm}^{-1}$)"
        dos_grid = None if thermo is None else thermo.freq_grid_thz * THZ_TO_CM1
        dos_scale = 1.0 / THZ_TO_CM1
    else:
        y_vals = band.frequencies_thz
        y_label = "Frequency (THz)"
        dos_grid = None if thermo is None else thermo.freq_grid_thz
        dos_scale = 1.0

    if thermo is not None:
        fig, (ax_b, ax_d) = plt.subplots(
            1, 2, figsize=(10.8, 5.2), dpi=240, sharey=True, gridspec_kw={"width_ratios": [2.4, 1.0]}
        )
    else:
        fig, ax_b = plt.subplots(1, 1, figsize=(7.6, 5.2), dpi=240)
        ax_d = None

    fig.patch.set_facecolor("#FFFFFF")
    ax_b.set_facecolor("#FAFBFD")
    ax_b.axhline(0.0, color="#7A869A", linestyle=":", linewidth=0.9)
    for xpos in band.tick_positions[1:-1]:
        ax_b.axvline(xpos, color="#D5DCE6", linewidth=0.9)

    n_modes = y_vals.shape[1]
    sc_plot = None
    for nu in range(n_modes):
        ax_b.plot(
            band.q_dist,
            y_vals[:, nu],
            color="#1B365D" if not color_by_chirality_z else "#9AA5B1",
            linewidth=1.7 if not color_by_chirality_z else 1.0,
            alpha=0.92 if not color_by_chirality_z else 0.55,
            zorder=2,
        )
        if color_by_chirality_z:
            sc_plot = ax_b.scatter(
                band.q_dist,
                y_vals[:, nu],
                c=band.chirality_hbar[:, nu, 2],
                cmap="coolwarm",
                vmin=-1.0,
                vmax=1.0,
                s=10.0,
                zorder=3,
            )

    if color_by_chirality_z and sc_plot is not None:
        cbar = fig.colorbar(sc_plot, ax=ax_b, pad=0.02, fraction=0.045)
        cbar.set_label(r"Mode Chirality $s^z_{\mathbf{q}\nu} / \hbar$", fontsize=9.5)

    ax_b.set_xlim(band.q_dist[0], band.q_dist[-1])
    ax_b.set_xticks(band.tick_positions)
    ax_b.set_xticklabels(band.tick_labels, fontsize=11, fontweight="bold")
    ax_b.set_ylabel(y_label, fontsize=11, fontweight="bold")
    ax_b.set_title("Phonon Dispersion", fontsize=11.5, fontweight="bold")

    if ax_d is not None and thermo is not None and dos_grid is not None:
        ax_d.set_facecolor("#FAFBFD")
        ax_d.axhline(0.0, color="#7A869A", linestyle=":", linewidth=0.9)
        ax_d.plot(
            thermo.total_dos_per_thz * dos_scale,
            dos_grid,
            color="#1B365D",
            linewidth=1.8,
            label="Total DOS",
        )
        ax_d.fill_betweenx(
            dos_grid, 0.0, thermo.total_dos_per_thz * dos_scale, color="#1B365D", alpha=0.10
        )
        palette = ["#E05A47", "#2A9D8F", "#E9C46A", "#6D597A", "#457B9D"]
        for idx, (sym, pdos) in enumerate(thermo.element_pdos_per_thz.items()):
            ax_d.plot(
                pdos * dos_scale,
                dos_grid,
                color=palette[idx % len(palette)],
                linestyle="--",
                linewidth=1.4,
                label=f"{sym} PDOS",
            )
        ax_d.set_xlim(left=0.0)
        ax_d.set_xlabel("DOS", fontsize=11, fontweight="bold")
        ax_d.set_title("Phonon DOS / PDOS", fontsize=11.5, fontweight="bold")
        ax_d.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="#FFFFFF")

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_file, dpi=240)
    plt.close(fig)
    return out_file
