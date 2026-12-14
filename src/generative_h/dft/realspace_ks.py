"""Pure-JAX Basis-Free Real-Space Finite-Difference Periodic Kohn-Sham DFT Engine.

Eliminates all Numerical Atomic Orbital (`.orb`) basis-set dependencies and overlap-matrix
ill-conditioning (`S = I`), evaluating the periodic Kohn-Sham problem directly on an
`O(3)`-invariant active vacuum-cropped real-space grid across the periodic table (`Z = 1..118`)
using only norm-conserving `.upf` pseudopotentials (including UPF Nonlinear Core Correction, NLCC):
  1. `O(3)`-invariant Selling obtuse-superbase 8th-order Peierls-Bloch finite-difference
     kinetic energy `T_FD(k)` supporting arbitrary strained, hexagonal, and 3D-rotated cells;
  2. Band-limited reciprocal-to-real-space Kleinman-Bylander nonlocal projectors `V_NL(k)`
     eliminating sublattice Egg-box symmetry breaking at arbitrary off-grid atomic positions;
  3. Pure-JAX matrix-free preconditioned Block LOBPCG solver (`solve_realspace_lobpcg_jax`);
  4. 3D-FFT Hartree + PBE/LDA (+ NLCC `rho_core`) variational potential evaluator
     (`jax.value_and_grad`) and Kerker/Pulay-DIIS real-space SCF (`run_realspace_scf`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.special import spherical_jn

from generative_h.dft.density_matrix import (
    _find_fermi_level_bisection,
    make_monkhorst_pack_kmesh,
)
from generative_h.dft.integrals import (
    compute_ewald_ion_energy_ev,
    real_ylm_quantum,
)
from generative_h.dft.ks_engine import (
    _choose_fft_grid_shape,
    _compute_local_pseudopotential_and_nlcc_grid_ha,
    _pad_periodic_graph_fast_np,
    ks_hartree_and_xc_ev,
)
from generative_h.dft.orb_upf import NormConservingUPF
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.physics.band import BandPathResult, make_kpath

MAX_SELLING_DIRS: int = 6
FD_ORDER_HALF: int = 4
FD_C2_ORDER8: tuple[float, ...] = (
    -205.0 / 72.0,
    8.0 / 5.0,
    -1.0 / 5.0,
    8.0 / 315.0,
    -1.0 / 560.0,
)
DUMMY_GRID_PENALTY_HA: float = 1.0e4


class RealSpaceKSContext(eqx.Module):
    """Precomputed `.orb`-free real-space Kohn-Sham PyTree enabling single-JIT XLA execution."""

    name: str = eqx.field(static=True)
    atomic_numbers_tuple: tuple[int, ...] = eqx.field(static=True)
    fermi_energy_ref_ev: float = eqx.field(static=True)
    lattice_angstrom: Array
    cart_coords_angstrom: Array
    graph: PeriodicCrystalGraph
    n_real_atoms: int = eqx.field(static=True)
    n_electrons: float = eqx.field(static=True)
    n_bands: int = eqx.field(static=True)
    grid_shape: tuple[int, int, int] = eqx.field(static=True)
    n_act_real: int = eqx.field(static=True)
    n_img_den_pad: int = eqx.field(static=True)
    lmax_den: int = eqx.field(static=True)
    n_rad_den: int = eqx.field(static=True)
    e_ewald_ev: Array
    omega_bohr3: Array
    dv_bohr3: Array
    weights_fd: Array
    nb_plus: Array
    nb_minus: Array
    dir_frac_step: Array
    vloc_active_ha: Array
    rho_core_full_bohr3: Array | None
    active_grid_idx: Array
    active_point_mask: Array
    g_cart_masked: Array
    coulomb_kernel: Array
    g2_masked: Array
    k_frac: Array
    k_cart_bohr_inv: Array
    k_weights: Array
    p_kb_act: Array
    d_kb_ha: Array
    chi_den_grid: Array
    img_den_atom_idx: Array
    img_den_mask: Array
    n_atomic_init: Array

    @property
    def structure(self) -> CrystalStructure:
        return CrystalStructure(
            lattice=np.asarray(self.lattice_angstrom, dtype=np.float64),
            atomic_numbers=np.asarray(self.atomic_numbers_tuple, dtype=np.int32),
            cart_coords=np.asarray(self.cart_coords_angstrom, dtype=np.float64),
            fermi_energy_ev=self.fermi_energy_ref_ev,
        )


@dataclass
class RealSpaceSCFResult:
    """Result of a standalone `.orb`-free pure-JAX real-space Kohn-Sham SCF calculation."""

    converged: bool
    iterations: int
    total_energy_ev: float
    electronic_energy_ev: float
    ewald_energy_ev: float
    fermi_energy_ev: float
    max_potential_residual_ev: float
    eigenvalues_ev: np.ndarray
    density_active_bohr3: np.ndarray
    veff_active_ha: np.ndarray


def selling_superbase_directions(voxel_step_bohr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`O(3)`-invariant Selling obtuse-superbase decomposition of voxel metric `G = A_vox^{-1} A_vox^{-T}`."""
    inv_t = np.linalg.inv(np.asarray(voxel_step_bohr, dtype=np.float64)).T
    v = np.vstack([-np.sum(inv_t, axis=0, keepdims=True), inv_t])
    b_op = np.vstack([np.zeros((1, 3), dtype=np.int32), np.eye(3, dtype=np.int32)])

    for _ in range(128):
        gram = v @ v.T
        swapped = False
        for mu in range(4):
            for nu in range(mu + 1, 4):
                if gram[mu, nu] > 1e-12:
                    others = [idx for idx in range(4) if idx not in (mu, nu)]
                    ka, la = others[0], others[1]
                    old_v_mu = v[mu].copy()
                    v[mu] = -old_v_mu
                    v[ka] = v[ka] + old_v_mu
                    v[la] = v[la] + old_v_mu
                    b_op[mu] = b_op[ka] + b_op[la] - b_op[mu]
                    swapped = True
                    break
            if swapped:
                break
        if not swapped:
            break

    dirs_pad = np.zeros((MAX_SELLING_DIRS, 3), dtype=np.int32)
    weights_pad = np.zeros((MAX_SELLING_DIRS,), dtype=np.float64)
    slot = 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            w = max(0.0, -float(np.dot(v[mu], v[nu])))
            m_vec = b_op[mu] - b_op[nu]
            if (
                m_vec[0] < 0
                or (m_vec[0] == 0 and m_vec[1] < 0)
                or (m_vec[0] == 0 and m_vec[1] == 0 and m_vec[2] < 0)
            ):
                m_vec = -m_vec
            if w > 1e-13:
                dirs_pad[slot] = m_vec
                weights_pad[slot] = w
            slot += 1

    return dirs_pad, weights_pad


def build_bandlimited_kb_projectors_act(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    grid_shape: tuple[int, int, int],
    act_idx: np.ndarray,
    max_act_pad: int,
    k_cart_bohr_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct band-limited reciprocal-to-real-space KB projectors `P_{k, p, g}` on active grid."""
    n1, n2, n3 = grid_shape
    n_grid = n1 * n2 * n3
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    omega = abs(float(np.linalg.det(lat_bohr)))
    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T

    gg1, gg2, gg3 = np.meshgrid(
        np.fft.fftfreq(n1) * n1,
        np.fft.fftfreq(n2) * n2,
        np.fft.fftfreq(n3) * n3,
        indexing="ij",
    )
    g_cart = (np.stack([gg1, gg2, gg3], axis=-1) @ b_vecs).reshape(-1, 3)
    g2 = np.sum(g_cart**2, axis=-1)
    g_inscribed = min(
        ((n1 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[0])),
        ((n2 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[1])),
        ((n3 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[2])),
    )
    sph_idx = np.where(g2 < (g_inscribed**2))[0]
    g_sph = g_cart[sph_idx]

    d_blocks: list[np.ndarray] = []
    atom_specs: list[tuple[int, int, tuple[int, ...], np.ndarray]] = []
    for ia, z_raw in enumerate(structure.atomic_numbers):
        z = int(z_raw)
        upf = upf_map[z]
        b_ls = tuple(p.l for p in upf.projectors)
        off_b = np.cumsum([0] + [2 * l + 1 for l in b_ls])
        d_at = np.zeros((off_b[-1], off_b[-1]), dtype=np.float64)
        for p_i, lp in enumerate(b_ls):
            for q_i, lq in enumerate(b_ls):
                if lp == lq and abs(upf.dij_ha[p_i, q_i]) > 1e-15:
                    d_at[off_b[p_i] : off_b[p_i + 1], off_b[q_i] : off_b[q_i + 1]] = (
                        upf.dij_ha[p_i, q_i] * np.eye(2 * lp + 1)
                    )
        d_blocks.append(d_at)
        atom_specs.append((ia, z, b_ls, off_b))

    n_proj_tot = sum(b.shape[0] for b in d_blocks)
    d_tot_ha = np.zeros((n_proj_tot, n_proj_tot), dtype=np.float64)
    cur = 0
    for blk in d_blocks:
        m = blk.shape[0]
        d_tot_ha[cur : cur + m, cur : cur + m] = blk
        cur += m

    n_k = len(k_cart_bohr_inv)
    n_act = len(act_idx)
    p_kb_pad = np.zeros((n_k, n_proj_tot, max_act_pad), dtype=np.complex128)
    if n_proj_tot == 0:
        return p_kb_pad, d_tot_ha

    lmax_all = max((upf_map[int(z)].l_max for z in structure.atomic_numbers), default=0)
    sf_atoms = np.exp(-1.0j * (coords_bohr @ g_sph.T))

    for ik in range(n_k):
        q_vec = g_sph + k_cart_bohr_inv[ik][None, :]
        q_norm = np.linalg.norm(q_vec, axis=-1)
        ylm_q = real_ylm_quantum(lmax_all, q_vec)

        fk_by_z: dict[int, list[np.ndarray]] = {}
        for z in {int(z) for z in structure.atomic_numbers}:
            upf = upf_map[z]
            r_u = upf.r_grid_bohr
            rab_u = upf.rab_bohr
            fk_list = []
            for proj in upf.projectors:
                rc = min(proj.cutoff_index, len(r_u))
                jl = spherical_jn(proj.l, q_norm[:, None] * r_u[None, :rc])
                fk = np.sum(
                    r_u[None, :rc] * proj.r_beta[None, :rc] * jl * rab_u[None, :rc],
                    axis=-1,
                )
                fk_list.append(fk)
            fk_by_z[z] = fk_list

        p_g_full = np.zeros((n_proj_tot, n_grid), dtype=np.complex128)
        p_offset = 0
        for ia, z, b_ls, off_b in atom_specs:
            sf_a = sf_atoms[ia]
            for p_i, lp in enumerate(b_ls):
                phase_l = ((-1.0j) ** lp) * (4.0 * math.pi / omega)
                rad_sf = phase_l * sf_a * fk_by_z[z][p_i]
                y_blk = ylm_q[:, lp * lp : (lp + 1) * (lp + 1)]
                s0 = p_offset + int(off_b[p_i])
                s1 = p_offset + int(off_b[p_i + 1])
                p_g_full[s0:s1, sph_idx] = (rad_sf[:, None] * y_blk).T
            p_offset += int(off_b[-1])

        p_r = (
            np.fft.ifftn(p_g_full.reshape(n_proj_tot, n1, n2, n3), axes=(1, 2, 3)).reshape(
                n_proj_tot, n_grid
            )
            * n_grid
        )
        p_kb_pad[ik, :, :n_act] = p_r[:, act_idx]

    return p_kb_pad, d_tot_ha


def _evaluate_universal_solid_harmonic_basis(
    disp_bohr: np.ndarray,
    dists_bohr: np.ndarray,
    rcut_bohr: float,
    n_rad: int,
    lmax_den: int,
) -> np.ndarray:
    """Smooth `C^2` regular-solid-harmonic multipole basis `g_{n,l}(r) Y_{lm}(r_hat)` on `[0, rcut]`."""
    u = np.clip(dists_bohr / rcut_bohr, 0.0, 1.0)
    env = (1.0 - u) ** 3
    alphas = np.geomspace(0.6, 5.5, n_rad) if n_rad > 1 else np.array([1.5])
    base_rad = env[:, None] * np.exp(-alphas[None, :] * (u[:, None] ** 2))
    ylm = real_ylm_quantum(lmax_den, disp_bohr)
    inside = (dists_bohr < rcut_bohr)[:, None, None]

    r_quad = np.linspace(0.0, rcut_bohr, 256)
    uq = r_quad / rcut_bohr
    base_q = ((1.0 - uq)[:, None] ** 3) * np.exp(-alphas[None, :] * (uq[:, None] ** 2))

    blocks_by_l: list[np.ndarray] = []
    for l in range(lmax_den + 1):
        ul = (u**l)[:, None] if l > 0 else np.ones((len(u), 1), dtype=np.float64)
        uql = (uq**l)[:, None] if l > 0 else np.ones((len(uq), 1), dtype=np.float64)
        gq_l = uql * base_q
        norms_l = np.sqrt(np.trapezoid((gq_l**2) * (r_quad[:, None] ** 2), r_quad, axis=0))
        rad_l = (ul * base_rad) / norms_l[None, :]
        ylm_l = ylm[:, l * l : (l + 1) * (l + 1)]
        if l > 0:
            ylm_l = np.where((dists_bohr > 1e-12)[:, None], ylm_l, 0.0)
        blocks_by_l.append(np.where(inside, rad_l[:, :, None] * ylm_l[:, None, :], 0.0))

    full = np.concatenate(blocks_by_l, axis=-1)
    return full.reshape(len(dists_bohr), n_rad * ((lmax_den + 1) ** 2))


def _build_upf_atomic_superposition_density(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    act_pts_bohr: np.ndarray,
    lat_bohr: np.ndarray,
    dv_bohr3: float,
    n_electrons: float,
) -> np.ndarray:
    """Construct `O(3)`-invariant initial atomic valence density from UPF `PP_RHOATOM` or Gaussians."""
    inv_lat = np.linalg.inv(lat_bohr)
    n_raw = np.zeros((len(act_pts_bohr),), dtype=np.float64)

    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    for ia, z_raw in enumerate(structure.atomic_numbers):
        zv = float(upf_map[int(z_raw)].z_valence)
        df_a = ((act_pts_bohr - coords_bohr[ia][None, :]) @ inv_lat + 0.5) % 1.0 - 0.5
        dc_a = df_a @ lat_bohr
        n_raw += zv * np.exp(-0.9 * np.sum(dc_a**2, axis=-1))

    tot_q = dv_bohr3 * float(np.sum(n_raw))
    if tot_q <= 1e-20:
        return np.full((len(act_pts_bohr),), n_electrons / max(dv_bohr3 * len(act_pts_bohr), 1e-30))
    return n_electrons * n_raw / tot_q


def build_realspace_ks_contexts(
    items: Sequence[tuple[str, CrystalStructure, PeriodicCrystalGraph]],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    cutoff_angstrom: float = 8.7,
    ecut_grid_ry: float = 95.0,
    slab_vacuum_cut_bohr: float = 5.5,
    base_kmesh: tuple[int, int, int] = (6, 6, 1),
    extra_conduction_bands: int = 4,
    lmax_den: int = 2,
    n_rad_den: int = 4,
    rcut_den_bohr: float = 4.6,
    reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
) -> list[RealSpaceKSContext]:
    """Precompute bucket-aligned `.orb`-free `RealSpaceKSContext`s across arbitrary elements."""
    if not items:
        return []

    if reference_lattice_norms_angstrom is None:
        min_norms = [
            min(float(np.linalg.norm(st.lattice[ax])) for _, st, _ in items) for ax in range(3)
        ]
        ref_norms = (min_norms[0], min_norms[1], min_norms[2])
    else:
        ref_norms = reference_lattice_norms_angstrom

    by_bucket: dict[tuple[int, int, int], list[int]] = {}
    for idx, (_, st, _) in enumerate(items):
        n_proj_st = sum(
            sum(2 * p.l + 1 for p in upf_map[int(z)].projectors) for z in st.atomic_numbers
        )
        n_elec_int = int(round(sum(float(upf_map[int(z)].z_valence) for z in st.atomic_numbers)))
        by_bucket.setdefault((len(st.atomic_numbers), n_proj_st, n_elec_int), []).append(idx)

    d_den = n_rad_den * ((lmax_den + 1) ** 2)
    results: list[RealSpaceKSContext | None] = [None] * len(items)

    for (n_real, _, _), group_indices in sorted(by_bucket.items()):
        max_nodes_pad = n_real + 1
        max_edges_pad = (
            max(int(np.sum(np.asarray(items[i][2].edge_mask))) for i in group_indices) + 1
        )

        max_lat_bohr = np.zeros((3, 3), dtype=np.float64)
        for ax in range(3):
            max_len = max(float(np.linalg.norm(items[i][1].lattice[ax])) for i in group_indices)
            max_lat_bohr[ax, ax] = max_len / BOHR_TO_ANGSTROM
        grid_shape = _choose_fft_grid_shape(max_lat_bohr, ecut_grid_ry)
        n1, n2, n3 = grid_shape
        n_grid_tot = n1 * n2 * n3

        rep_lat = items[group_indices[0]][1].lattice
        scale_1 = max(1, int(round(float(np.linalg.norm(rep_lat[0])) / ref_norms[0])))
        scale_2 = max(1, int(round(float(np.linalg.norm(rep_lat[1])) / ref_norms[1])))
        scale_3 = max(1, int(round(float(np.linalg.norm(rep_lat[2])) / ref_norms[2])))
        nk1 = max(1, int(math.ceil(base_kmesh[0] / scale_1)))
        nk2 = max(1, int(math.ceil(base_kmesh[1] / scale_2)))
        nk3 = max(1, int(math.ceil(base_kmesh[2] / scale_3)))
        k_frac_np, k_weights_np = make_monkhorst_pack_kmesh(
            nk1, nk2, nk3, time_reversal_reduce=True
        )

        ii1, ii2, ii3 = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij")
        idx_grid = np.stack([ii1, ii2, ii3], axis=-1).reshape(-1, 3)
        dims_arr = np.array([n1, n2, n3], dtype=np.int32)
        frac_grid = idx_grid / dims_arr.astype(np.float64)[None, :]

        raw_entries = []
        for idx in group_indices:
            name, st, raw_graph = items[idx]
            p_graph = _pad_periodic_graph_fast_np(
                raw_graph, max_nodes_pad, max_edges_pad, cutoff_angstrom
            )
            e_ewald = compute_ewald_ion_energy_ev(st, upf_map)

            lat_bohr = st.lattice / BOHR_TO_ANGSTROM
            coords_bohr = st.cart_coords / BOHR_TO_ANGSTROM
            omega = abs(float(np.linalg.det(lat_bohr)))
            dv = omega / n_grid_tot
            cart_grid = frac_grid @ lat_bohr

            inv_lat_bohr = np.linalg.inv(lat_bohr)
            atom_frac = (coords_bohr @ inv_lat_bohr) % 1.0
            perp_heights = 1.0 / np.linalg.norm(inv_lat_bohr, axis=0)
            active_bool = np.ones((n_grid_tot,), dtype=bool)
            for ax_i in range(3):
                if perp_heights[ax_i] > 2.0 * slab_vacuum_cut_bohr + 0.5:
                    df = np.abs(
                        ((frac_grid[:, ax_i : ax_i + 1] - atom_frac[None, :, ax_i] + 0.5) % 1.0)
                        - 0.5
                    )
                    min_perp_d = np.min(df, axis=1) * perp_heights[ax_i]
                    active_bool &= min_perp_d <= slab_vacuum_cut_bohr
            act_idx = np.where(active_bool)[0].astype(np.int32)
            act_pts = cart_grid[act_idx]

            vox_step = lat_bohr / dims_arr.astype(np.float64)[:, None]
            dirs_fd, weights_fd = selling_superbase_directions(vox_step)
            dir_frac_step = dirs_fd.astype(np.float64) / dims_arr.astype(np.float64)[None, :]

            vloc_r, rho_core_r, g_cart_m, coul_k, _ = (
                _compute_local_pseudopotential_and_nlcc_grid_ha(st, upf_map, grid_shape)
            )
            g2_m = np.sum(g_cart_m**2, axis=-1)

            b_vecs = 2.0 * math.pi * inv_lat_bohr.T
            k_cart_np = k_frac_np @ b_vecs

            max_cell_span = float(
                np.linalg.norm(lat_bohr[0])
                + np.linalg.norm(lat_bohr[1])
                + np.linalg.norm(lat_bohr[2])
            )
            img_shifts = enumerate_lattice_translations(
                lat_bohr, rcut_den_bohr + max_cell_span + 0.5
            )
            chi_blocks: list[np.ndarray] = []
            img_atoms: list[int] = []
            for sh in img_shifts:
                sh_cart = sh @ lat_bohr
                for ia in range(n_real):
                    center = coords_bohr[ia] + sh_cart
                    disp = act_pts - center[None, :]
                    dists = np.linalg.norm(disp, axis=-1)
                    if float(np.min(dists)) >= rcut_den_bohr:
                        continue
                    inside = dists < rcut_den_bohr
                    chi_img = np.zeros((d_den, len(act_pts)), dtype=np.float64)
                    chi_in = _evaluate_universal_solid_harmonic_basis(
                        disp[inside], dists[inside], rcut_den_bohr, n_rad_den, lmax_den
                    ).T
                    chi_img[:, inside] = chi_in
                    chi_blocks.append(chi_img)
                    img_atoms.append(ia)

            n_elec = sum(float(upf_map[int(z)].z_valence) for z in st.atomic_numbers)
            n_init_act = _build_upf_atomic_superposition_density(
                st, upf_map, act_pts, lat_bohr, dv, n_elec
            )

            raw_entries.append(
                (
                    idx,
                    name,
                    st,
                    p_graph,
                    e_ewald,
                    omega,
                    dv,
                    act_idx,
                    dirs_fd,
                    weights_fd,
                    dir_frac_step,
                    vloc_r,
                    rho_core_r,
                    g_cart_m,
                    coul_k,
                    g2_m,
                    k_cart_np,
                    chi_blocks,
                    img_atoms,
                    n_elec,
                    n_init_act,
                )
            )

        max_act_pad = max(len(x[7]) for x in raw_entries)
        max_img_pad = max(len(x[17]) for x in raw_entries) + 1
        sentinel_img = max_nodes_pad - 1

        while raw_entries:
            (
                idx,
                name,
                st,
                p_graph,
                e_ewald,
                omega,
                dv,
                act_idx,
                dirs_fd,
                weights_fd,
                dir_frac_step,
                vloc_r,
                rho_core_r,
                g_cart_m,
                coul_k,
                g2_m,
                k_cart_np,
                chi_blocks,
                img_atoms,
                n_elec,
                n_init_act,
            ) = raw_entries.pop(0)

            n_act = len(act_idx)
            full_to_act = np.full((n_grid_tot,), max_act_pad, dtype=np.int32)
            full_to_act[act_idx] = np.arange(n_act, dtype=np.int32)

            nb_plus = np.full(
                (MAX_SELLING_DIRS, FD_ORDER_HALF, max_act_pad), max_act_pad, dtype=np.int32
            )
            nb_minus = np.full(
                (MAX_SELLING_DIRS, FD_ORDER_HALF, max_act_pad), max_act_pad, dtype=np.int32
            )
            act_ijk = idx_grid[act_idx]
            for d_i in range(MAX_SELLING_DIRS):
                if weights_fd[d_i] <= 1e-13:
                    continue
                m_vec = dirs_fd[d_i]
                for s in range(1, FD_ORDER_HALF + 1):
                    p_ijk = (act_ijk + s * m_vec[None, :]) % dims_arr[None, :]
                    m_ijk = (act_ijk - s * m_vec[None, :]) % dims_arr[None, :]
                    p_flat = p_ijk[:, 0] * (n2 * n3) + p_ijk[:, 1] * n3 + p_ijk[:, 2]
                    m_flat = m_ijk[:, 0] * (n2 * n3) + m_ijk[:, 1] * n3 + m_ijk[:, 2]
                    nb_plus[d_i, s - 1, :n_act] = full_to_act[p_flat]
                    nb_minus[d_i, s - 1, :n_act] = full_to_act[m_flat]

            if n_act < n_grid_tot:
                unused = np.ones((n_grid_tot,), dtype=bool)
                unused[act_idx] = False
                dummy_g = int(np.argmax(unused))
            else:
                dummy_g = 0
            act_idx_pad = np.full((max_act_pad,), dummy_g, dtype=np.int32)
            act_idx_pad[:n_act] = act_idx

            pt_mask = np.zeros((max_act_pad,), dtype=np.float64)
            pt_mask[:n_act] = 1.0

            vloc_act_pad = np.zeros((max_act_pad,), dtype=np.float64)
            vloc_act_pad[:n_act] = vloc_r.ravel()[act_idx]

            n_init_pad = np.zeros((max_act_pad,), dtype=np.float64)
            n_init_pad[:n_act] = n_init_act

            p_kb_pad, d_kb_ha = build_bandlimited_kb_projectors_act(
                st, upf_map, grid_shape, act_idx, max_act_pad, k_cart_np
            )

            chi_pad = np.zeros((max_img_pad, d_den, max_act_pad), dtype=np.float64)
            img_atom_pad = np.full((max_img_pad,), sentinel_img, dtype=np.int32)
            img_mask_pad = np.zeros((max_img_pad,), dtype=np.float64)
            for im_i, blk in enumerate(chi_blocks):
                chi_pad[im_i, :, :n_act] = blk
                img_atom_pad[im_i] = img_atoms[im_i]
                img_mask_pad[im_i] = 1.0
            chi_flat = chi_pad.reshape(max_img_pad * d_den, max_act_pad)

            n_occ = int(math.ceil(n_elec / 2.0))
            n_bands = n_occ + max(2, int(extra_conduction_bands))

            results[idx] = RealSpaceKSContext(
                name=name,
                atomic_numbers_tuple=tuple(int(z) for z in st.atomic_numbers),
                fermi_energy_ref_ev=float(st.fermi_energy_ev),
                lattice_angstrom=jnp.asarray(st.lattice, dtype=jnp.float64),
                cart_coords_angstrom=jnp.asarray(st.cart_coords, dtype=jnp.float64),
                graph=p_graph,
                n_real_atoms=n_real,
                n_electrons=n_elec,
                n_bands=n_bands,
                grid_shape=grid_shape,
                n_act_real=n_act,
                n_img_den_pad=max_img_pad,
                lmax_den=lmax_den,
                n_rad_den=n_rad_den,
                e_ewald_ev=jnp.asarray(e_ewald, dtype=jnp.float64),
                omega_bohr3=jnp.asarray(omega, dtype=jnp.float64),
                dv_bohr3=jnp.asarray(dv, dtype=jnp.float64),
                weights_fd=jnp.asarray(weights_fd, dtype=jnp.float64),
                nb_plus=jnp.asarray(nb_plus, dtype=jnp.int32),
                nb_minus=jnp.asarray(nb_minus, dtype=jnp.int32),
                dir_frac_step=jnp.asarray(dir_frac_step, dtype=jnp.float64),
                vloc_active_ha=jnp.asarray(vloc_act_pad, dtype=jnp.float64),
                rho_core_full_bohr3=(
                    jnp.asarray(rho_core_r, dtype=jnp.float64) if rho_core_r is not None else None
                ),
                active_grid_idx=jnp.asarray(act_idx_pad, dtype=jnp.int32),
                active_point_mask=jnp.asarray(pt_mask, dtype=jnp.float64),
                g_cart_masked=jnp.asarray(g_cart_m, dtype=jnp.float64),
                coulomb_kernel=jnp.asarray(coul_k, dtype=jnp.float64),
                g2_masked=jnp.asarray(g2_m, dtype=jnp.float64),
                k_frac=jnp.asarray(k_frac_np, dtype=jnp.float64),
                k_cart_bohr_inv=jnp.asarray(k_cart_np, dtype=jnp.float64),
                k_weights=jnp.asarray(k_weights_np, dtype=jnp.float64),
                p_kb_act=jnp.asarray(p_kb_pad, dtype=jnp.complex128),
                d_kb_ha=jnp.asarray(d_kb_ha, dtype=jnp.float64),
                chi_den_grid=jnp.asarray(chi_flat, dtype=jnp.float64),
                img_den_atom_idx=jnp.asarray(img_atom_pad, dtype=jnp.int32),
                img_den_mask=jnp.asarray(img_mask_pad, dtype=jnp.float64),
                n_atomic_init=jnp.asarray(n_init_pad, dtype=jnp.float64),
            )

    return [r for r in results if r is not None]


def apply_realspace_ks_hamiltonian(
    u_k: Array,
    veff_active_ha: Array,
    active_point_mask: Array,
    k_frac_1: Array,
    weights_fd: Array,
    nb_plus: Array,
    nb_minus: Array,
    dir_frac_step: Array,
    p_kb_k: Array,
    d_kb_ha: Array,
    dv_bohr3: Array,
) -> Array:
    """Apply matrix-free real-space Kohn-Sham operator `(T_FD(k) + V_NL(k) + V_eff) U_k` in Hartree."""
    c2 = jnp.asarray(FD_C2_ORDER8, dtype=jnp.float64)
    mask_col = active_point_mask[:, None]
    u_masked = u_k * mask_col
    u_pad = jnp.pad(u_masked, ((0, 1), (0, 0)))

    t_diag_ha = -0.5 * c2[0] * jnp.sum(weights_fd)
    diag_pot = active_point_mask * (t_diag_ha + veff_active_ha) + (
        1.0 - active_point_mask
    ) * DUMMY_GRID_PENALTY_HA
    hu = diag_pot[:, None] * u_k

    s_steps = jnp.arange(1, FD_ORDER_HALF + 1, dtype=jnp.float64)[None, :]
    theta_ds = 2.0 * jnp.pi * (dir_frac_step @ k_frac_1)[:, None] * s_steps
    ph_plus = jnp.exp(1.0j * theta_ds)
    ph_minus = jnp.conj(ph_plus)

    for d_i in range(MAX_SELLING_DIRS):
        lap_d = jnp.zeros_like(hu)
        for s_i in range(FD_ORDER_HALF):
            lap_d = lap_d + c2[s_i + 1] * (
                ph_plus[d_i, s_i] * u_pad[nb_plus[d_i, s_i]]
                + ph_minus[d_i, s_i] * u_pad[nb_minus[d_i, s_i]]
            )
        hu = hu - 0.5 * weights_fd[d_i] * (lap_d * mask_col)

    if p_kb_k.shape[0] > 0:
        proj = jnp.conj(p_kb_k) @ u_masked
        d_proj = d_kb_ha.astype(u_k.dtype) @ proj
        hu = hu + dv_bohr3 * ((p_kb_k.T @ d_proj) * mask_col)

    return hu


def _lobpcg_single_k(
    u_init: Array,
    veff_active_ha: Array,
    active_point_mask: Array,
    k_frac_1: Array,
    weights_fd: Array,
    nb_plus: Array,
    nb_minus: Array,
    dir_frac_step: Array,
    p_kb_k: Array,
    d_kb_ha: Array,
    dv_bohr3: Array,
    n_iter: int,
) -> tuple[Array, Array]:
    """Pure-JAX matrix-free preconditioned Block LOBPCG for a single Bloch wavevector `k`."""
    n_b = u_init.shape[1]
    mask_col = active_point_mask[:, None]
    c2_0 = float(FD_C2_ORDER8[0])
    t_diag_ha = -0.5 * c2_0 * jnp.sum(weights_fd)
    diag_approx = active_point_mask * (t_diag_ha + veff_active_ha) + (
        1.0 - active_point_mask
    ) * DUMMY_GRID_PENALTY_HA

    def _h_fn(x: Array) -> Array:
        return apply_realspace_ks_hamiltonian(
            x,
            veff_active_ha,
            active_point_mask,
            k_frac_1,
            weights_fd,
            nb_plus,
            nb_minus,
            dir_frac_step,
            p_kb_k,
            d_kb_ha,
            dv_bohr3,
        )

    q0, _ = jnp.linalg.qr(u_init * mask_col)
    hq0 = _h_fn(q0)
    sub0 = 0.5 * (q0.conj().T @ hq0 + hq0.conj().T @ q0)
    evals0, rot0 = jnp.linalg.eigh(sub0)
    u0 = (q0 @ rot0) * mask_col
    hu0 = hq0 @ rot0
    p0 = jnp.zeros_like(u0)
    hp0 = jnp.zeros_like(u0)

    def _step(it: int, state: tuple[Array, Array, Array, Array, Array]):
        u_c, hu_c, p_c, hp_c, ev_c = state
        res = (hu_c - u_c * ev_c[None, :]) * mask_col

        denom = jnp.maximum(diag_approx[:, None] - ev_c[None, :], 1.5)
        w = (res / denom) * mask_col
        w = w - u_c @ (u_c.conj().T @ w)
        w_norm = jnp.sqrt(jnp.sum(jnp.abs(w) ** 2, axis=0, keepdims=True) + 1e-30)
        w = (w / w_norm) * mask_col
        hw = _h_fn(w)

        p_raw_norm = jnp.sqrt(jnp.sum(jnp.abs(p_c) ** 2, axis=0, keepdims=True))
        use_p = (it > 0) & (p_raw_norm > 1e-11)
        p_scaled = jnp.where(use_p, p_c / jnp.maximum(p_raw_norm, 1e-30), 0.0)
        hp_scaled = jnp.where(use_p, hp_c / jnp.maximum(p_raw_norm, 1e-30), 0.0)

        v_sub = jnp.concatenate([u_c, w, p_scaled], axis=1)
        hv_sub = jnp.concatenate([hu_c, hw, hp_scaled], axis=1)

        s_sub = 0.5 * (v_sub.conj().T @ v_sub + (v_sub.conj().T @ v_sub).conj().T)
        h_sub = 0.5 * (v_sub.conj().T @ hv_sub + hv_sub.conj().T @ v_sub)

        s_evals, s_vecs = jnp.linalg.eigh(s_sub)
        keep_mask = s_evals > 1e-9
        inv_sqrt_s = jnp.where(keep_mask, 1.0 / jnp.sqrt(jnp.maximum(s_evals, 1e-9)), 0.0)
        basis_s = s_vecs * inv_sqrt_s[None, :]
        penalty = jnp.where(keep_mask, 0.0, 1.0e6)
        h_ortho = basis_s.conj().T @ h_sub @ basis_s + jnp.diag(penalty.astype(h_sub.dtype))
        h_ortho = 0.5 * (h_ortho + h_ortho.conj().T)

        r_evals, r_vecs = jnp.linalg.eigh(h_ortho)
        ev_next = r_evals[:n_b]
        coeff = basis_s @ r_vecs[:, :n_b]

        u_next = (v_sub @ coeff) * mask_col
        hu_next = hv_sub @ coeff
        coeff_wp = coeff[n_b:, :]
        p_next = (v_sub[:, n_b:] @ coeff_wp) * mask_col
        hp_next = hv_sub[:, n_b:] @ coeff_wp
        return (u_next, hu_next, p_next, hp_next, ev_next)

    u_f, _, _, _, ev_f = jax.lax.fori_loop(0, n_iter, _step, (u0, hu0, p0, hp0, evals0))
    return ev_f, u_f


@partial(jax.jit, static_argnames=("n_iter",))
def solve_realspace_lobpcg_jax(
    u_init_k: Array,
    veff_active_ha: Array,
    active_point_mask: Array,
    k_frac: Array,
    weights_fd: Array,
    nb_plus: Array,
    nb_minus: Array,
    dir_frac_step: Array,
    p_kb_act: Array,
    d_kb_ha: Array,
    dv_bohr3: Array,
    *,
    n_iter: int = 16,
) -> tuple[Array, Array]:
    """Solve real-space Bloch eigenstates `(eigvals_ha, u_k)` across all `k`-points via `jax.vmap`."""
    return jax.vmap(
        lambda u0, kf, p_kb: _lobpcg_single_k(
            u0,
            veff_active_ha,
            active_point_mask,
            kf,
            weights_fd,
            nb_plus,
            nb_minus,
            dir_frac_step,
            p_kb,
            d_kb_ha,
            dv_bohr3,
            n_iter,
        )
    )(u_init_k, k_frac, p_kb_act)


def realspace_pot_energy_ha_core(
    n_active: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full_bohr3: Array | None = None,
) -> Array:
    """Evaluate `E_loc[n] + E_Hartree[n] + E_xc[n + rho_core]` in Hartree on the 3D FFT grid."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3
    n_masked = n_active * active_point_mask
    n_full = (
        jnp.zeros((n_grid_tot,), dtype=n_active.dtype)
        .at[active_grid_idx]
        .add(n_masked)
        .reshape(n1, n2, n3)
    )
    e_loc_ha = dv_bohr3 * jnp.sum(n_masked * vloc_active_ha)
    e_hartree_ev, e_xc_ev = ks_hartree_and_xc_ev(
        n_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full_bohr3,
    )
    return e_loc_ha + (e_hartree_ev + e_xc_ev) / HARTREE_TO_EV


_RS_POT_VAL_AND_GRAD = jax.value_and_grad(realspace_pot_energy_ha_core, argnums=0)


@partial(jax.jit, static_argnames=("grid_shape", "xc_functional"))
def evaluate_realspace_hartree_xc_jit(
    n_active: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full_bohr3: Array | None = None,
) -> tuple[Array, Array]:
    """Return `(e_loc_hartree_xc_ha, veff_active_ha)` (including UPF NLCC) via `jax.value_and_grad`."""
    e_ha, grad_n = _RS_POT_VAL_AND_GRAD(
        n_active,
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
    veff_ha = (grad_n / dv_bohr3) * active_point_mask
    return e_ha, veff_ha


@partial(jax.jit, static_argnames=("grid_shape",))
def evaluate_coulomb_metric_energy_ev_jit(
    dn_active: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    grid_shape: tuple[int, int, int],
) -> Array:
    """Evaluate electrostatic Coulomb norm `E_Hartree[n_1 - n_2]` in eV (`>= 0`, `= 0` iff `n_1 = n_2`)."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3
    dn_full = (
        jnp.zeros((n_grid_tot,), dtype=dn_active.dtype)
        .at[active_grid_idx]
        .add(dn_active * active_point_mask)
        .reshape(n1, n2, n3)
    )
    dn_g = jnp.fft.fftn(dn_full) / n_grid_tot
    e_ha = 0.5 * omega_bohr3 * jnp.sum(coulomb_kernel * (jnp.abs(dn_g) ** 2))
    return e_ha * HARTREE_TO_EV


@partial(jax.jit, static_argnames=("grid_shape",))
def kerker_mix_density_jax(
    n_old_active: Array,
    n_ks_active: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g2_masked: Array,
    dv_bohr3: Array,
    n_electrons: float,
    mix_beta: float,
    q0_bohr_inv: float,
    grid_shape: tuple[int, int, int],
) -> Array:
    """Apply 3D-FFT Kerker dielectric preconditioned mixing to suppress long-wave charge sloshing."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3
    dn_act = (n_ks_active - n_old_active) * active_point_mask
    dn_full = (
        jnp.zeros((n_grid_tot,), dtype=n_old_active.dtype)
        .at[active_grid_idx]
        .add(dn_act)
        .reshape(n1, n2, n3)
    )
    dn_fft = jnp.fft.fftn(dn_full)
    q0_sq = q0_bohr_inv * q0_bohr_inv
    kerker_filter = jnp.where(g2_masked > 1e-12, g2_masked / (g2_masked + q0_sq), 0.0)
    dn_precond_full = jnp.real(jnp.fft.ifftn(dn_fft * kerker_filter)).ravel()
    n_mixed = jnp.maximum(
        (n_old_active + mix_beta * dn_precond_full[active_grid_idx]) * active_point_mask,
        0.0,
    )
    norm_e = dv_bohr3 * jnp.sum(n_mixed)
    return n_mixed * (n_electrons / jnp.maximum(norm_e, 1e-30))


def compute_realspace_ks_step(
    ctx: RealSpaceKSContext,
    u_in_k: Array,
    veff_in_ha: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    lobpcg_iters: int = 8,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Run one real-space LOBPCG + Fermi-Dirac + 3D-FFT Kohn-Sham evaluation step."""
    evals_ha, u_out_k = solve_realspace_lobpcg_jax(
        u_in_k,
        veff_in_ha,
        ctx.active_point_mask,
        ctx.k_frac,
        ctx.weights_fd,
        ctx.nb_plus,
        ctx.nb_minus,
        ctx.dir_frac_step,
        ctx.p_kb_act,
        ctx.d_kb_ha,
        ctx.dv_bohr3,
        n_iter=lobpcg_iters,
    )
    evals_ev = evals_ha * HARTREE_TO_EV
    mu_ev = _find_fermi_level_bisection(
        evals_ev, ctx.k_weights, ctx.n_electrons, smearing_ev, 2.0
    )
    kt = jnp.asarray(smearing_ev, dtype=evals_ev.dtype)
    p_occ = jax.nn.sigmoid((mu_ev - evals_ev) / kt)
    f_occ = 2.0 * p_occ

    n_out_raw = (
        jnp.einsum("k,kb,kgb->g", ctx.k_weights, f_occ, jnp.abs(u_out_k) ** 2) / ctx.dv_bohr3
    ) * ctx.active_point_mask
    norm_e = ctx.dv_bohr3 * jnp.sum(n_out_raw)
    n_out = n_out_raw * (ctx.n_electrons / jnp.maximum(norm_e, 1e-30))

    e_pot_out_ha, veff_out_ha = evaluate_realspace_hartree_xc_jit(
        n_out,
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
    e_band_ha = jnp.sum(ctx.k_weights[:, None] * f_occ * evals_ha)
    e_kin_vnl_ha = e_band_ha - ctx.dv_bohr3 * jnp.sum(veff_in_ha * n_out_raw)
    e_total_ev = (e_kin_vnl_ha + e_pot_out_ha) * HARTREE_TO_EV + ctx.e_ewald_ev
    return u_out_k, evals_ev, mu_ev, n_out, veff_out_ha, e_total_ev


def init_random_bloch_wavefunctions(
    ctx: RealSpaceKSContext,
    *,
    seed: int = 42,
) -> Array:
    """Initialize complex masked random trial Bloch wavefunctions `(N_k, max_act_pad, N_bands)`."""
    rng = np.random.default_rng(seed)
    n_k = int(ctx.k_frac.shape[0])
    n_act_pad = int(ctx.active_point_mask.shape[0])
    raw = rng.standard_normal((n_k, n_act_pad, ctx.n_bands)) + 1.0j * rng.standard_normal(
        (n_k, n_act_pad, ctx.n_bands)
    )
    return jnp.asarray(raw, dtype=jnp.complex128) * ctx.active_point_mask[None, :, None]


def run_realspace_scf(
    ctx: RealSpaceKSContext,
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    max_iter: int = 30,
    mix_beta: float = 0.35,
    diis_history: int = 6,
    cold_lobpcg_iters: int = 24,
    warm_lobpcg_iters: int = 7,
    tol_pot_ev: float = 2e-3,
    seed: int = 42,
) -> RealSpaceSCFResult:
    """Standalone Pulay-DIIS periodic real-space Kohn-Sham SCF solver (zero `.orb` dependency)."""
    _, veff_curr = evaluate_realspace_hartree_xc_jit(
        ctx.n_atomic_init,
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
    u_curr = init_random_bloch_wavefunctions(ctx, seed=seed)

    v_hist: list[np.ndarray] = []
    r_hist: list[np.ndarray] = []
    converged = False
    max_res_ev = float("inf")
    e_tot_val = 0.0
    mu_val = 0.0
    evals_np = np.zeros((int(ctx.k_frac.shape[0]), ctx.n_bands), dtype=np.float64)
    n_out = ctx.n_atomic_init
    mask_np = np.asarray(ctx.active_point_mask, dtype=bool)

    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        n_lob = cold_lobpcg_iters if it == 1 else warm_lobpcg_iters
        u_curr, evals_ev, mu_ev, n_out, veff_new, e_tot_ev = compute_realspace_ks_step(
            ctx,
            u_curr,
            veff_curr,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            lobpcg_iters=n_lob,
        )
        e_tot_val = float(e_tot_ev)
        mu_val = float(mu_ev)
        evals_np = np.asarray(evals_ev)

        v_in_np = np.asarray(veff_curr)
        v_out_np = np.asarray(veff_new)
        res_np = (v_out_np - v_in_np) * mask_np
        max_res_ev = float(np.max(np.abs(res_np)) * HARTREE_TO_EV)

        if max_res_ev < tol_pot_ev:
            veff_curr = veff_new
            converged = True
            break

        v_hist.append(v_out_np)
        r_hist.append(res_np)
        if len(v_hist) > diis_history:
            v_hist.pop(0)
            r_hist.pop(0)

        if len(v_hist) >= 2:
            m = len(r_hist)
            b_mat = np.full((m + 1, m + 1), -1.0, dtype=np.float64)
            b_mat[-1, -1] = 0.0
            for i in range(m):
                for j in range(i, m):
                    val = float(np.dot(r_hist[i], r_hist[j]))
                    b_mat[i, j] = val
                    b_mat[j, i] = val
            rhs = np.zeros((m + 1,), dtype=np.float64)
            rhs[-1] = -1.0
            try:
                coeffs = np.linalg.solve(b_mat + 1e-14 * np.eye(m + 1), rhs)[:m]
                v_diis = sum(c * vv for c, vv in zip(coeffs, v_hist, strict=True))
                r_diis = sum(c * rr for c, rr in zip(coeffs, r_hist, strict=True))
                v_next = (v_diis - (1.0 - mix_beta) * r_diis) * mask_np
            except np.linalg.LinAlgError:
                v_next = ((1.0 - mix_beta) * v_in_np + mix_beta * v_out_np) * mask_np
        else:
            v_next = ((1.0 - mix_beta) * v_in_np + mix_beta * v_out_np) * mask_np

        veff_curr = jnp.asarray(v_next, dtype=jnp.float64)

    return RealSpaceSCFResult(
        converged=converged,
        iterations=it_done,
        total_energy_ev=e_tot_val,
        electronic_energy_ev=e_tot_val - float(ctx.e_ewald_ev),
        ewald_energy_ev=float(ctx.e_ewald_ev),
        fermi_energy_ev=mu_val,
        max_potential_residual_ev=max_res_ev,
        eigenvalues_ev=evals_np,
        density_active_bohr3=np.asarray(n_out)[: ctx.n_act_real],
        veff_active_ha=np.asarray(veff_curr)[: ctx.n_act_real],
    )


def compute_realspace_band_structure(
    ctx: RealSpaceKSContext,
    upf_map: Mapping[int, NormConservingUPF],
    veff_active_ha: Array,
    *,
    high_sym_points: Sequence[tuple[str, Sequence[float]]] = (
        ("Γ", (0.0, 0.0, 0.0)),
        ("M", (0.5, 0.0, 0.0)),
        ("K", (1.0 / 3.0, 1.0 / 3.0, 0.0)),
        ("Γ", (0.0, 0.0, 0.0)),
    ),
    points_per_segment: int = 30,
    fermi_energy_ev: float | None = None,
    lobpcg_iters: int = 28,
    seed: int = 7,
) -> BandPathResult:
    """Compute real-space Kohn-Sham band structure `E_n(k) - E_F` along a high-symmetry k-path."""
    structure = ctx.structure
    k_frac_path, k_dist, tick_pos, tick_lbls = make_kpath(
        structure, high_sym_points, points_per_segment=points_per_segment
    )

    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    b_vecs_bohr = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    k_cart_bohr = k_frac_path @ b_vecs_bohr
    act_idx_np = np.asarray(ctx.active_grid_idx)[: ctx.n_act_real]
    max_act_pad = int(ctx.active_point_mask.shape[0])

    p_kb_path, d_kb_ha = build_bandlimited_kb_projectors_act(
        structure, upf_map, ctx.grid_shape, act_idx_np, max_act_pad, k_cart_bohr
    )

    rng = np.random.default_rng(seed)
    n_kp = len(k_frac_path)
    u0 = (
        jnp.asarray(
            rng.standard_normal((n_kp, max_act_pad, ctx.n_bands))
            + 1.0j * rng.standard_normal((n_kp, max_act_pad, ctx.n_bands)),
            dtype=jnp.complex128,
        )
        * ctx.active_point_mask[None, :, None]
    )

    veff_pad = (
        jnp.zeros((max_act_pad,), dtype=jnp.float64)
        .at[: len(veff_active_ha)]
        .set(jnp.asarray(veff_active_ha, dtype=jnp.float64))
    )
    evals_ha, _ = solve_realspace_lobpcg_jax(
        u0,
        veff_pad * ctx.active_point_mask,
        ctx.active_point_mask,
        jnp.asarray(k_frac_path, dtype=jnp.float64),
        ctx.weights_fd,
        ctx.nb_plus,
        ctx.nb_minus,
        ctx.dir_frac_step,
        jnp.asarray(p_kb_path, dtype=jnp.complex128),
        jnp.asarray(d_kb_ha, dtype=jnp.float64),
        ctx.dv_bohr3,
        n_iter=lobpcg_iters,
    )
    evals_ev = np.asarray(evals_ha) * HARTREE_TO_EV
    ef = ctx.fermi_energy_ref_ev if fermi_energy_ev is None else float(fermi_energy_ev)

    return BandPathResult(
        k_frac=k_frac_path,
        k_dist=k_dist,
        tick_positions=tick_pos,
        tick_labels=tick_lbls,
        eigenvalues_ev=evals_ev - ef,
        fermi_energy_ev=ef,
    )
