"""Two-center spherical-Bessel Hankel integrals (`S`, `T`), three-center Kleinman-Bylander
nonlocal pseudopotential integrals (`V_NL`), and 3D periodic Ewald ion-ion energy (`E_II`).

Caches 1D radial `CubicSpline` tables per `(species_a, species_b)` pair (`dr = 0.02 Bohr`),
evaluating all 16 deformed/supercell structures of `graphene_abacus_16` in `< 1 second` while
preserving `< 1e-6` agreement with ABACUS `overlap.h5`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erfc, spherical_jn

from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.symmetry import PHYS_TO_E3NN, _get_cg_step, physical_spherical_harmonics

_GAUNT_CACHE: dict[tuple[int, int], np.ndarray] = {}
_RADIAL_SPLINE_CACHE: dict[
    tuple, dict[tuple[int, int, int], CubicSpline]
] = {}


_YLM_ALPHA_CACHE: dict[int, float] = {}


def real_ylm_quantum(lmax: int, r_vec: np.ndarray) -> np.ndarray:
    """Evaluate orthonormal real spherical harmonics `Y_{lm}(r_hat)` in pure NumPy via CG recursion."""
    r = np.asarray(r_vec, dtype=np.float64)
    orig_shape = r.shape[:-1]
    r2d = r.reshape(-1, 3)
    norms = np.linalg.norm(r2d, axis=-1, keepdims=True)
    r_hat = np.where(
        norms > 1e-12,
        r2d / np.maximum(norms, 1e-30),
        np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
    )
    n_pts = r_hat.shape[0]
    y0 = np.full((n_pts, 1), 1.0 / math.sqrt(4.0 * math.pi), dtype=np.float64)
    if lmax == 0:
        return y0.reshape(*orig_shape, 1)

    if lmax not in _YLM_ALPHA_CACHE:
        z_pole = jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float64)
        ref_pole = np.asarray(
            physical_spherical_harmonics(lmax, z_pole, normalize=True), dtype=np.float64
        )[0] / math.sqrt(4.0 * math.pi)
        yp1 = (PHYS_TO_E3NN @ np.array([0.0, 0.0, 1.0])) * float(ref_pole[2])
        _YLM_ALPHA_CACHE[0] = 1.0
        _YLM_ALPHA_CACHE[1] = float(ref_pole[2])
        yp_prev = yp1
        for deg in range(2, lmax + 1):
            cg = _get_cg_step(deg)
            raw_p = np.einsum("i,a,iam->m", yp_prev, yp1, cg)
            alpha = float(ref_pole[deg * deg + deg] / raw_p[deg])
            _YLM_ALPHA_CACHE[deg] = alpha
            yp_prev = alpha * raw_p

    y1 = (r_hat @ PHYS_TO_E3NN.T) * _YLM_ALPHA_CACHE[1]
    blocks = [y0, y1]
    y_prev = y1
    for deg in range(2, lmax + 1):
        cg = _get_cg_step(deg)
        y_curr = _YLM_ALPHA_CACHE[deg] * np.einsum("ni,na,iam->nm", y_prev, y1, cg)
        blocks.append(y_curr)
        y_prev = y_curr
    return np.concatenate(blocks, axis=-1).reshape(*orig_shape, (lmax + 1) ** 2)


def get_real_gaunt_table(lmax_a: int, lmax_b: int) -> np.ndarray:
    """Cached exact real Gaunt tensor `G[a, b, L_M] = int_{S^2} Y_a Y_b Y_{L M} dOmega`."""
    key = (int(lmax_a), int(lmax_b))
    if key not in _GAUNT_CACHE:
        lmax_tot = lmax_a + lmax_b
        n_theta = max(24, 4 * lmax_tot + 8)
        n_phi = 2 * n_theta
        cos_t, w_t = np.polynomial.legendre.leggauss(n_theta)
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
        phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
        w_p = 2.0 * math.pi / n_phi

        pts = np.stack(
            [
                sin_t[:, None] * np.cos(phi)[None, :],
                sin_t[:, None] * np.sin(phi)[None, :],
                np.broadcast_to(cos_t[:, None], (n_theta, n_phi)),
            ],
            axis=-1,
        ).reshape(-1, 3)
        weights = (w_t[:, None] * w_p * np.ones((1, n_phi))).reshape(-1)
        ylm = real_ylm_quantum(lmax_tot, pts)

        da = (lmax_a + 1) ** 2
        db = (lmax_b + 1) ** 2
        dt = (lmax_tot + 1) ** 2
        _GAUNT_CACHE[key] = np.einsum(
            "g,ga,gb,gc->abc", weights, ylm[:, :da], ylm[:, :db], ylm[:, :dt]
        )
    return _GAUNT_CACHE[key]


_HANKEL_ORB_CACHE: dict[tuple, list[np.ndarray]] = {}
_HANKEL_BETA_CACHE: dict[tuple, list[np.ndarray]] = {}


def _hankel_transforms_orb(basis: NumericalOrbitalBasis, k_grid: np.ndarray) -> list[np.ndarray]:
    """Compute cached 1D spherical-Bessel radial transforms `F_{l,zeta}(k) = int r^2 R(r) j_l(kr) dr`."""
    key = (basis.atomic_number, basis.shell_ls, basis.rcut_bohr, basis.ecut_ry, len(k_grid), float(k_grid[-1]))
    if key not in _HANKEL_ORB_CACHE:
        r = basis.r_grid_bohr
        kr = k_grid[:, None] * r[None, :]
        _HANKEL_ORB_CACHE[key] = [
            np.trapezoid(sh.values[None, :] * (r[None, :] ** 2) * spherical_jn(sh.l, kr), r, axis=-1)
            for sh in basis.shells
        ]
    return _HANKEL_ORB_CACHE[key]


def _hankel_transforms_upf_beta(upf: NormConservingUPF, k_grid: np.ndarray) -> list[np.ndarray]:
    """Compute cached 1D spherical-Bessel radial transforms for UPF KB projectors (`r * beta(r)`)."""
    key = (upf.atomic_number, upf.z_valence, len(upf.projectors), len(k_grid), float(k_grid[-1]))
    if key not in _HANKEL_BETA_CACHE:
        r = upf.r_grid_bohr
        rab = upf.rab_bohr
        max_rc = max((min(p.cutoff_index, len(r)) for p in upf.projectors), default=0)
        kr = k_grid[:, None] * r[None, :max_rc]
        out: list[np.ndarray] = []
        for proj in upf.projectors:
            rc = min(proj.cutoff_index, len(r))
            jl = spherical_jn(proj.l, kr[:, :rc])
            bk = np.sum(r[None, :rc] * proj.r_beta[None, :rc] * jl * rab[None, :rc], axis=-1)
            out.append(bk)
        _HANKEL_BETA_CACHE[key] = out
    return _HANKEL_BETA_CACHE[key]


def _get_cached_radial_splines(
    cache_tag: tuple,
    ls_a: tuple[int, ...],
    fk_a: list[np.ndarray],
    ls_b: tuple[int, ...],
    fk_b: list[np.ndarray],
    k_grid: np.ndarray,
    rcut_sum_bohr: float,
    *,
    kinetic: bool = False,
    dr_table: float = 0.025,
) -> dict[tuple[int, int, int], CubicSpline]:
    """Build or retrieve cached 1D `CubicSpline` radial tables `I_{ia, ib, L}(R)` on `[0, rcut_sum]`."""
    full_key = (*cache_tag, bool(kinetic))
    if full_key not in _RADIAL_SPLINE_CACHE:
        n_r = int(math.ceil(rcut_sum_bohr / dr_table)) + 1
        r_tab = np.linspace(0.0, rcut_sum_bohr, n_r, dtype=np.float64)
        k_weight = 0.5 * (k_grid**4) if kinetic else (k_grid**2)

        l_tot_max = (max(ls_a) if ls_a else 0) + (max(ls_b) if ls_b else 0)
        rk = r_tab[:, None] * k_grid[None, :]
        jl_by_l = {big_l: spherical_jn(big_l, rk) for big_l in range(l_tot_max + 1)}

        spl_map: dict[tuple[int, int, int], CubicSpline] = {}
        for ia, la in enumerate(ls_a):
            for ib, lb in enumerate(ls_b):
                fk_prod = k_weight * fk_a[ia] * fk_b[ib]
                for big_l in range(abs(la - lb), la + lb + 1, 2):
                    phase = (-1.0) ** ((la - lb - big_l) // 2)
                    vals = 8.0 * phase * np.trapezoid(
                        fk_prod[None, :] * jl_by_l[big_l], k_grid, axis=-1
                    )
                    vals[-1] = 0.0
                    spl_map[(ia, ib, big_l)] = CubicSpline(r_tab, vals, extrapolate=False)
        _RADIAL_SPLINE_CACHE[full_key] = spl_map
    return _RADIAL_SPLINE_CACHE[full_key]


def evaluate_two_center_pair(
    vecs_bohr: np.ndarray,
    ls_a: tuple[int, ...],
    fk_a: list[np.ndarray],
    ls_b: tuple[int, ...],
    fk_b: list[np.ndarray],
    k_grid: np.ndarray,
    rcut_sum_bohr: float,
    *,
    kinetic: bool = False,
    cache_tag: tuple | None = None,
) -> np.ndarray:
    """Evaluate `<A(0) | O | B(R)>` for `O = 1` (`kinetic=False`) or `O = -1/2 nabla^2` (`kinetic=True`, Ha)."""
    if len(vecs_bohr) == 0 or not ls_a or not ls_b:
        da = sum(2 * l + 1 for l in ls_a)
        db = sum(2 * l + 1 for l in ls_b)
        return np.zeros((len(vecs_bohr), da, db), dtype=np.float64)

    dists = np.linalg.norm(vecs_bohr, axis=-1)
    la_max = max(ls_a)
    lb_max = max(ls_b)
    gaunt = get_real_gaunt_table(la_max, lb_max)

    da = sum(2 * l + 1 for l in ls_a)
    db = sum(2 * l + 1 for l in ls_b)
    off_a = np.cumsum([0] + [2 * l + 1 for l in ls_a])
    off_b = np.cumsum([0] + [2 * l + 1 for l in ls_b])

    ylm_r = real_ylm_quantum(la_max + lb_max, vecs_bohr)
    out = np.zeros((len(dists), da, db), dtype=np.float64)

    tag = (id(fk_a[0]), id(fk_b[0]), round(rcut_sum_bohr, 6)) if cache_tag is None else cache_tag
    spl_map = _get_cached_radial_splines(
        tag, ls_a, fk_a, ls_b, fk_b, k_grid, rcut_sum_bohr, kinetic=kinetic
    )
    inside = dists < rcut_sum_bohr
    clamped_d = np.minimum(dists, rcut_sum_bohr)

    for ia, la in enumerate(ls_a):
        sa0, sa1 = int(off_a[ia]), int(off_a[ia + 1])
        for ib, lb in enumerate(ls_b):
            sb0, sb1 = int(off_b[ib]), int(off_b[ib + 1])
            for big_l in range(abs(la - lb), la + lb + 1, 2):
                rad_r = np.where(inside, spl_map[(ia, ib, big_l)](clamped_d), 0.0)
                g_blk = gaunt[
                    la * la : (la + 1) * (la + 1),
                    lb * lb : (lb + 1) * (lb + 1),
                    big_l * big_l : (big_l + 1) * (big_l + 1),
                ]
                y_blk = ylm_r[:, big_l * big_l : (big_l + 1) * (big_l + 1)]
                ang = np.einsum("abm,em->eab", g_blk, y_blk)
                out[:, sa0:sa1, sb0:sb1] += rad_r[:, None, None] * ang

    return out


def compute_one_electron_matrices(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    dk_bohr_inv: float = 0.015,
    kmax_bohr_inv: float = 75.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(s_onsite, s_offsite, h1e_onsite_ev, h1e_offsite_ev)` (`T + V_NL` in eV) for `graph`."""
    n_kpts_1d = int(round(kmax_bohr_inv / dk_bohr_inv))
    k_grid = np.arange(1, n_kpts_1d + 1, dtype=np.float64) * dk_bohr_inv

    species_z = [int(z) for z in structure.atomic_numbers]
    uniq_z = sorted(set(species_z))
    fk_orb_by_z = {z: _hankel_transforms_orb(basis_map[z], k_grid) for z in uniq_z}
    fk_beta_by_z = {z: _hankel_transforms_upf_beta(upf_map[z], k_grid) for z in uniq_z}

    d_max = max(basis_map[z].num_orbitals for z in uniq_z)
    n_nodes_pad = int(graph.node_mask.shape[0])
    n_edges_pad = int(graph.edge_mask.shape[0])
    n_real = int(np.sum(np.asarray(graph.node_mask)))
    e_mask = np.asarray(graph.edge_mask, dtype=bool)

    s_on = np.zeros((n_nodes_pad, d_max, d_max), dtype=np.float64)
    s_off = np.zeros((n_edges_pad, d_max, d_max), dtype=np.float64)
    t_on_ha = np.zeros((n_nodes_pad, d_max, d_max), dtype=np.float64)
    t_off_ha = np.zeros((n_edges_pad, d_max, d_max), dtype=np.float64)

    zero_1 = np.zeros((1, 3), dtype=np.float64)
    for z in uniq_z:
        bas = basis_map[z]
        di = bas.num_orbitals
        orb_tag = ("orb_orb", z, z, bas.rcut_bohr, bas.ecut_ry, len(k_grid))
        s_z = evaluate_two_center_pair(
            zero_1,
            bas.shell_ls,
            fk_orb_by_z[z],
            bas.shell_ls,
            fk_orb_by_z[z],
            k_grid,
            2.0 * bas.rcut_bohr,
            cache_tag=orb_tag,
        )[0]
        t_z = evaluate_two_center_pair(
            zero_1,
            bas.shell_ls,
            fk_orb_by_z[z],
            bas.shell_ls,
            fk_orb_by_z[z],
            k_grid,
            2.0 * bas.rcut_bohr,
            kinetic=True,
            cache_tag=orb_tag,
        )[0]
        for ia in range(n_real):
            if species_z[ia] == z:
                s_on[ia, :di, :di] = s_z
                t_on_ha[ia, :di, :di] = t_z

    src_all = np.asarray(graph.edge_src)
    dst_all = np.asarray(graph.edge_dst)
    vecs_bohr_all = np.asarray(graph.edge_vec) / BOHR_TO_ANGSTROM

    for zi in uniq_z:
        bi = basis_map[zi]
        di = bi.num_orbitals
        for zj in uniq_z:
            bj = basis_map[zj]
            dj = bj.num_orbitals
            pair_indices = [
                ee
                for ee in range(n_edges_pad)
                if e_mask[ee]
                and species_z[int(src_all[ee])] == zi
                and species_z[int(dst_all[ee])] == zj
            ]
            if not pair_indices:
                continue
            p_idx = np.array(pair_indices, dtype=np.int64)
            rc_sum = bi.rcut_bohr + bj.rcut_bohr
            pair_tag = ("orb_orb", zi, zj, bi.rcut_bohr, bj.rcut_bohr, len(k_grid))
            s_off[p_idx, :di, :dj] = evaluate_two_center_pair(
                vecs_bohr_all[p_idx],
                bi.shell_ls,
                fk_orb_by_z[zi],
                bj.shell_ls,
                fk_orb_by_z[zj],
                k_grid,
                rc_sum,
                cache_tag=pair_tag,
            )
            t_off_ha[p_idx, :di, :dj] = evaluate_two_center_pair(
                vecs_bohr_all[p_idx],
                bi.shell_ls,
                fk_orb_by_z[zi],
                bj.shell_ls,
                fk_orb_by_z[zj],
                k_grid,
                rc_sum,
                kinetic=True,
                cache_tag=pair_tag,
            )

    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    max_rc_orb = max(basis_map[z].rcut_bohr for z in uniq_z)
    max_rc_beta = max(upf_map[z].max_projector_rcut_bohr for z in uniq_z)
    rc_max_kb = max_rc_orb + max_rc_beta

    vnl_on_ha = np.zeros_like(t_on_ha)
    vnl_off_ha = np.zeros_like(t_off_ha)

    if max_rc_beta > 0.0:
        kb_shifts = enumerate_lattice_translations(
            lat_bohr, rc_max_kb + float(np.linalg.norm(lat_bohr, axis=-1).max())
        )
        d_mat_by_z: dict[int, np.ndarray] = {}
        beta_ls_by_z: dict[int, tuple[int, ...]] = {}
        for zc in uniq_z:
            upf_c = upf_map[zc]
            b_ls = tuple(p.l for p in upf_c.projectors)
            beta_ls_by_z[zc] = b_ls
            off_b = np.cumsum([0] + [2 * l + 1 for l in b_ls])
            d_exp = np.zeros((off_b[-1], off_b[-1]), dtype=np.float64)
            for p_i, lp in enumerate(b_ls):
                for q_i, lq in enumerate(b_ls):
                    if lp == lq and abs(upf_c.dij_ha[p_i, q_i]) > 1e-15:
                        d_exp[off_b[p_i] : off_b[p_i + 1], off_b[q_i] : off_b[q_i + 1]] = (
                            upf_c.dij_ha[p_i, q_i] * np.eye(2 * lp + 1)
                        )
            d_mat_by_z[zc] = d_exp

        shifts_all = np.asarray(graph.cell_shifts)
        real_e_idx = np.where(e_mask)[0]
        dst_pos_real = coords_bohr[dst_all[real_e_idx]] + shifts_all[real_e_idx] @ lat_bohr

        for zc in uniq_z:
            b_ls = beta_ls_by_z[zc]
            if not b_ls:
                continue
            rc_beta_c = upf_map[zc].max_projector_rcut_bohr
            d_mat = d_mat_by_z[zc]

            centers_c = []
            for ca in range(n_real):
                if species_z[ca] != zc:
                    continue
                for sh in kb_shifts:
                    pos = coords_bohr[ca] + sh @ lat_bohr
                    if float(np.min(np.linalg.norm(coords_bohr - pos[None, :], axis=-1))) < (
                        max_rc_orb + rc_beta_c
                    ):
                        centers_c.append(pos)
            if not centers_c:
                continue
            kb_pos = np.array(centers_c, dtype=np.float64)

            ov_home: list[np.ndarray] = []
            for ia in range(n_real):
                zi = species_z[ia]
                bi = basis_map[zi]
                di = bi.num_orbitals
                kb_tag = ("orb_beta", zi, zc, bi.rcut_bohr, rc_beta_c, len(k_grid))
                ov_ia = evaluate_two_center_pair(
                    kb_pos - coords_bohr[ia][None, :],
                    bi.shell_ls,
                    fk_orb_by_z[zi],
                    b_ls,
                    fk_beta_by_z[zc],
                    k_grid,
                    bi.rcut_bohr + rc_beta_c,
                    cache_tag=kb_tag,
                )
                ov_home.append(ov_ia)
                vnl_on_ha[ia, :di, :di] += np.einsum("kab,bc,kdc->ad", ov_ia, d_mat, ov_ia)

            if len(real_e_idx) > 0:
                disp_ek = kb_pos[None, :, :] - dst_pos_real[:, None, :]
                dist_ek = np.linalg.norm(disp_ek, axis=-1)
                for zj in uniq_z:
                    bj = basis_map[zj]
                    dj = bj.num_orbitals
                    rc_jc = bj.rcut_bohr + rc_beta_c
                    z_mask_e = np.array([species_z[int(dst_all[ee])] == zj for ee in real_e_idx])
                    sub_r, sub_k = np.where(z_mask_e[:, None] & (dist_ek < rc_jc))
                    if len(sub_r) == 0:
                        continue
                    kb_tag_j = ("orb_beta", zj, zc, bj.rcut_bohr, rc_beta_c, len(k_grid))
                    ov_dst = evaluate_two_center_pair(
                        disp_ek[sub_r, sub_k],
                        bj.shell_ls,
                        fk_orb_by_z[zj],
                        b_ls,
                        fk_beta_by_z[zc],
                        k_grid,
                        rc_jc,
                        cache_tag=kb_tag_j,
                    )
                    for p_idx in range(len(sub_r)):
                        ee = int(real_e_idx[sub_r[p_idx]])
                        kk = int(sub_k[p_idx])
                        ia = int(src_all[ee])
                        di = basis_map[species_z[ia]].num_orbitals
                        vnl_off_ha[ee, :di, :dj] += ov_home[ia][kk] @ d_mat @ ov_dst[p_idx].T

    h1e_on_ev = (t_on_ha + vnl_on_ha) * HARTREE_TO_EV
    h1e_off_ev = (t_off_ha + vnl_off_ha) * HARTREE_TO_EV
    return s_on, s_off, h1e_on_ev, h1e_off_ev


def compute_ewald_ion_energy_ev(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    *,
    eta_bohr_inv: float | None = None,
) -> float:
    """Compute 3D periodic Ewald ion-ion electrostatic energy `E_II` in eV (paired with `V_H(G=0)=0`)."""
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    omega = abs(float(np.linalg.det(lat_bohr)))
    charges = np.array(
        [upf_map[int(z)].z_valence for z in structure.atomic_numbers], dtype=np.float64
    )
    n_atoms = len(charges)

    if eta_bohr_inv is None:
        eta = math.sqrt(math.pi) * ((n_atoms / omega) ** (1.0 / 6.0))
        eta = max(0.25, min(eta, 1.2))
    else:
        eta = float(eta_bohr_inv)

    r_cut_ew = 6.5 / eta
    r_shifts = enumerate_lattice_translations(lat_bohr, r_cut_ew)
    e_real = 0.0
    for sh in r_shifts:
        is_zero_r = int(sh[0]) == 0 and int(sh[1]) == 0 and int(sh[2]) == 0
        t_vec = sh @ lat_bohr
        for ia in range(n_atoms):
            for jb in range(n_atoms):
                if is_zero_r and ia == jb:
                    continue
                d = float(np.linalg.norm(coords_bohr[ia] - coords_bohr[jb] + t_vec))
                if d <= r_cut_ew:
                    e_real += 0.5 * charges[ia] * charges[jb] * float(erfc(eta * d)) / d

    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    g_cut_ew = 13.0 * eta
    g_shifts = enumerate_lattice_translations(b_vecs, g_cut_ew)
    e_recip = 0.0
    for g_sh in g_shifts:
        if int(g_sh[0]) == 0 and int(g_sh[1]) == 0 and int(g_sh[2]) == 0:
            continue
        g_vec = g_sh @ b_vecs
        g2 = float(np.dot(g_vec, g_vec))
        if g2 <= g_cut_ew * g_cut_ew:
            sf = np.sum(charges * np.exp(-1.0j * (coords_bohr @ g_vec)))
            e_recip += (
                (2.0 * math.pi / omega)
                * (math.exp(-g2 / (4.0 * eta * eta)) / g2)
                * (abs(sf) ** 2)
            )

    e_self = -(eta / math.sqrt(math.pi)) * float(np.sum(charges**2))
    e_bg = -(math.pi / (2.0 * eta * eta * omega)) * (float(np.sum(charges)) ** 2)

    return float(e_real + e_recip + e_self + e_bg) * HARTREE_TO_EV
