"""Analytical Pure-JAX Stress Tensor & VASP-Style `ISIF=2/3/4` Crystal Structure Optimizer.

Provides exact Hellmann-Feynman + Pulay + orbital-grid + Ewald + GGA analytical Cauchy stress
tensors via reverse-mode JAX automatic differentiation on fixed-FFT-grid `DifferentiableKSContext`,
and a damped-BFGS geometry/cell optimizer supporting:
  - `isif = 2`: atomic positions only (fixed cell),
  - `isif = 3`: atomic positions + cell shape + cell volume (full relaxation),
  - `isif = 4`: atomic positions + cell shape at fixed cell volume,
  - `relax_axes = (True, True, False)`: 2D monolayer / slab relaxation keeping vacuum fixed,
  - both pure Kohn-Sham DFT (`mode="dft"`) and SCF-free `GenerativeHModel` (`mode="ml"`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline
from scipy.special import erf

from generative_h.dft.ad_forces import (
    DifferentiableKSContext,
    _eval_dynamic_otf_grid_density_jax,
    _eval_s_off_from_edge_vecs_bohr_jax,
    _ml_predict_h_sliced,
    build_differentiable_ks_context,
    compute_ewald_ion_energy_jax,
    compute_one_electron_matrices_jax,
    solve_realspace_rho_and_ew_jax,
)
from generative_h.dft.density_matrix import (
    SmearingType,
    assemble_bloch_jax,
    normalize_smearing_type,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.ks_engine import (
    SCFResult,
    build_label_free_atomic_density,
    ks_hartree_and_xc_ev,
)
from generative_h.dft.orb_upf import (
    NormConservingUPF,
    NumericalOrbitalBasis,
    recommended_cutoff_angstrom,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.model import GenerativeHModel

# 1 eV / Angstrom^3 in GPa (exact SI definition: e * 1e30 / 1e9)
EV_ANG3_TO_GPA: float = 160.2176634


class ReciprocalFormFactorTable(eqx.Module):
    """Smooth `C^2` 1D cubic-spline reciprocal form factors for analytical strain/stress AD."""

    alpha_ew: float = eqx.field(static=True)
    dg: float = eqx.field(static=True)
    n_intervals: int = eqx.field(static=True)
    g_max: float = eqx.field(static=True)
    gg_grid: Array  # (N1, N2, N3, 3) integer FFT Miller indices
    z_val_by_sp: Array  # (N_uniq,)
    f_vloc_g0_by_sp: Array  # (N_uniq,) 4*pi * int r^2 (V_loc + Z/r) dr (no 1/Omega)
    c_vsr_by_sp: Array  # (N_uniq, 4, N_int) cubic spline coeffs for 4*pi * int r^2 V_sr sinc(gr) dr
    f_core_g0_by_sp: Array  # (N_uniq,) 4*pi * int r^2 rho_core dr
    c_core_by_sp: Array  # (N_uniq, 4, N_int) cubic spline coeffs for NLCC form factor


def compile_reciprocal_form_factor_table(
    dctx: DifferentiableKSContext,
    upf_map: Mapping[int, NormConservingUPF],
    *,
    alpha_ew: float = 1.0,
    n_knots: int = 1024,
) -> ReciprocalFormFactorTable:
    """Compile smooth 1D `|G|` splines for local pseudopotential and NLCC form factors."""
    n1, n2, n3 = dctx.grid_shape
    f1 = np.asarray(dctx.fft_freq_1, dtype=np.float64)
    f2 = np.asarray(dctx.fft_freq_2, dtype=np.float64)
    f3 = np.asarray(dctx.fft_freq_3, dtype=np.float64)
    gg1, gg2, gg3 = np.meshgrid(f1, f2, f3, indexing="ij")
    gg_grid = np.stack([gg1, gg2, gg3], axis=-1)

    lat_bohr = np.asarray(dctx.lattice_angstrom, dtype=np.float64) / BOHR_TO_ANGSTROM
    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    g_cart = gg_grid @ b_vecs
    g_max_cur = float(np.max(np.linalg.norm(g_cart, axis=-1)))
    g_max = max(g_max_cur * 1.5, 4.0)
    g_knots = np.linspace(0.0, g_max, int(n_knots), dtype=np.float64)
    dg = float(g_knots[1] - g_knots[0])
    n_int = int(n_knots) - 1

    n_sp = len(dctx.uniq_z)
    z_val_arr = np.zeros((n_sp,), dtype=np.float64)
    f_vloc_g0 = np.zeros((n_sp,), dtype=np.float64)
    c_vsr = np.zeros((n_sp, 4, n_int), dtype=np.float64)
    f_core_g0 = np.zeros((n_sp,), dtype=np.float64)
    c_core = np.zeros((n_sp, 4, n_int), dtype=np.float64)

    for pos, z in enumerate(dctx.uniq_z):
        upf = upf_map[int(z)]
        r_u = upf.r_grid_bohr
        rab_u = upf.rab_bohr
        v_ha = upf.v_local_ha
        zv = float(upf.z_valence)
        z_val_arr[pos] = zv

        v_diff = v_ha + zv / np.maximum(r_u, 1.0e-30)
        if r_u[0] < 1.0e-15:
            v_diff[0] = v_ha[0]
        f_vloc_g0[pos] = 4.0 * math.pi * float(np.sum((r_u**2) * v_diff * rab_u))

        v_sr = v_ha + zv * erf(alpha_ew * r_u) / np.maximum(r_u, 1.0e-30)
        if r_u[0] < 1.0e-15:
            v_sr[0] = v_ha[0] + zv * (2.0 * alpha_ew / math.sqrt(math.pi))
        sr_cut = int(np.searchsorted(r_u, 12.0)) + 1
        r_sr = r_u[:sr_cut]
        w_sr = (r_sr**2) * v_sr[:sr_cut] * rab_u[:sr_cut]
        gr = g_knots[:, None] * r_sr[None, :]
        sinc = np.where(gr > 1.0e-30, np.sin(gr) / np.maximum(gr, 1.0e-30), 1.0)
        vals_sr = 4.0 * math.pi * (sinc @ w_sr)
        spl_sr = CubicSpline(g_knots, vals_sr, bc_type=((1, 0.0), "natural"))
        c_vsr[pos] = spl_sr.c

        if upf.has_nlcc and upf.rho_core_bohr3 is not None:
            rc_vals = upf.rho_core_bohr3
            nz_core = np.where(rc_vals > 1.0e-16)[0]
            core_cut = int(nz_core[-1]) + 1 if len(nz_core) > 0 else 0
            if core_cut > 0:
                r_c = r_u[:core_cut]
                w_c = (r_c**2) * rc_vals[:core_cut] * rab_u[:core_cut]
                f_core_g0[pos] = 4.0 * math.pi * float(np.sum(w_c))
                gr_c = g_knots[:, None] * r_c[None, :]
                sinc_c = np.where(gr_c > 1.0e-30, np.sin(gr_c) / np.maximum(gr_c, 1.0e-30), 1.0)
                vals_c = 4.0 * math.pi * (sinc_c @ w_c)
                spl_c = CubicSpline(g_knots, vals_c, bc_type=((1, 0.0), "natural"))
                c_core[pos] = spl_c.c

    return ReciprocalFormFactorTable(
        alpha_ew=float(alpha_ew),
        dg=dg,
        n_intervals=n_int,
        g_max=g_max,
        gg_grid=jnp.asarray(gg_grid, dtype=jnp.float64),
        z_val_by_sp=jnp.asarray(z_val_arr, dtype=jnp.float64),
        f_vloc_g0_by_sp=jnp.asarray(f_vloc_g0, dtype=jnp.float64),
        c_vsr_by_sp=jnp.asarray(c_vsr, dtype=jnp.float64),
        f_core_g0_by_sp=jnp.asarray(f_core_g0, dtype=jnp.float64),
        c_core_by_sp=jnp.asarray(c_core, dtype=jnp.float64),
    )


def _eval_uniform_cubic_spline_jax(
    x: Array,
    c: Array,
    dg: float,
    n_intervals: int,
) -> Array:
    """Evaluate a uniform-grid `scipy.interpolate.CubicSpline` at arbitrary `x >= 0`."""
    x_clamped = jnp.clip(x, 0.0, float(n_intervals) * dg)
    idx = jnp.clip(jnp.floor(x_clamped / dg).astype(jnp.int32), 0, n_intervals - 1)
    t = x_clamped - idx.astype(x.dtype) * dg
    return ((c[0][idx] * t + c[1][idx]) * t + c[2][idx]) * t + c[3][idx]


def _eval_dynamic_recip_tensors_and_vloc_jax(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> tuple[Array, Array, Array, Array | None]:
    """Evaluate `(g_cart_masked, coulomb_kernel, vloc_r, rho_core_r)` smoothly in `(coords, lattice)`."""
    n1, n2, n3 = dctx.grid_shape
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    omega_bohr = jnp.abs(jnp.linalg.det(lat_bohr))
    b_vecs = 2.0 * math.pi * jnp.linalg.inv(lat_bohr).T
    g_cart = rf_tbl.gg_grid @ b_vecs
    g2 = jnp.sum(g_cart * g_cart, axis=-1)

    sph_bool = dctx.sph_mask > 0.5
    is_zero = g2 < 1.0e-12
    nz = (~is_zero) & sph_bool
    g2_safe = jnp.where(nz, g2, 1.0)
    g_safe = jnp.sqrt(g2_safe)

    g_cart_masked = g_cart * dctx.sph_mask[..., None]
    coulomb_kernel = jnp.where(nz, 4.0 * math.pi / g2_safe, 0.0)

    inv_lat = jnp.linalg.inv(lattice_angstrom)
    frac = coords_angstrom[: dctx.n_real_atoms] @ inv_lat
    e1 = jnp.exp(-2.0j * math.pi * (frac[:, 0:1] * dctx.fft_freq_1[None, :]))
    e2 = jnp.exp(-2.0j * math.pi * (frac[:, 1:2] * dctx.fft_freq_2[None, :]))
    e3 = jnp.exp(-2.0j * math.pi * (frac[:, 2:3] * dctx.fft_freq_3[None, :]))

    vloc_g = jnp.zeros((n1, n2, n3), dtype=jnp.complex128)
    core_g = jnp.zeros((n1, n2, n3), dtype=jnp.complex128) if dctx.has_nlcc else None
    inv_omega = 1.0 / omega_bohr
    a_ew = rf_tbl.alpha_ew

    for pos in range(len(dctx.uniq_z)):
        a_idx = dctx.atom_indices_per_z[pos]
        sf_z = jnp.einsum("ai,aj,ak->ijk", e1[a_idx], e2[a_idx], e3[a_idx])

        zv = rf_tbl.z_val_by_sp[pos]
        f_sr = _eval_uniform_cubic_spline_jax(
            g_safe, rf_tbl.c_vsr_by_sp[pos], rf_tbl.dg, rf_tbl.n_intervals
        )
        f_lr = -(4.0 * math.pi * zv / g2_safe) * jnp.exp(-g2_safe / (4.0 * a_ew * a_ew))
        form_v = jnp.where(
            nz,
            (f_sr + f_lr) * inv_omega,
            jnp.where(is_zero & sph_bool, rf_tbl.f_vloc_g0_by_sp[pos] * inv_omega, 0.0),
        )
        vloc_g = vloc_g + form_v * sf_z

        if core_g is not None and dctx.nlcc_z_flags[pos]:
            f_c = _eval_uniform_cubic_spline_jax(
                g_safe, rf_tbl.c_core_by_sp[pos], rf_tbl.dg, rf_tbl.n_intervals
            )
            form_c = jnp.where(
                nz,
                f_c * inv_omega,
                jnp.where(is_zero & sph_bool, rf_tbl.f_core_g0_by_sp[pos] * inv_omega, 0.0),
            )
            core_g = core_g + form_c * sf_z

    n_tot = float(n1 * n2 * n3)
    vloc_r = jnp.real(jnp.fft.ifftn(vloc_g) * n_tot)
    if core_g is None:
        return g_cart_masked, coulomb_kernel, vloc_r, None
    core_raw = jnp.real(jnp.fft.ifftn(core_g) * n_tot)
    core_r = 0.5 * (core_raw + jnp.sqrt(core_raw * core_raw + 1.0e-12))
    return g_cart_masked, coulomb_kernel, vloc_r, core_r


def evaluate_cell_ks_total_energy_jax(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    rho_onsite: Array,
    rho_offsite: Array,
    coords_angstrom: Array,
    lattice_angstrom: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    h1e_override: tuple[Array, Array] | None = None,
) -> Array:
    """Evaluate total Kohn-Sham energy `E_KS(rho, R, L)` in eV, `C^2`-differentiable in `(R, L)`."""
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    omega = jnp.abs(jnp.linalg.det(lat_bohr))
    n1, n2, n3 = dctx.grid_shape
    dv = omega / float(n1 * n2 * n3)

    if h1e_override is None:
        _, _, h1e_on, h1e_off = compute_one_electron_matrices_jax(
            dctx.one_e_ctx, coords_angstrom, lattice_angstrom
        )
    else:
        h1e_on, h1e_off = h1e_override

    e_1e = jnp.sum(rho_onsite * h1e_on) + jnp.sum(rho_offsite * h1e_off)
    n_full = _eval_dynamic_otf_grid_density_jax(
        dctx, rho_onsite, rho_offsite, coords_angstrom, lattice_angstrom
    )
    g_cart_m, coul_k, vloc_r, rho_core_r = _eval_dynamic_recip_tensors_and_vloc_jax(
        dctx, rf_tbl, coords_angstrom, lattice_angstrom
    )
    e_loc = dv * jnp.sum(n_full * vloc_r) * HARTREE_TO_EV
    e_h, e_xc = ks_hartree_and_xc_ev(
        n_full,
        g_cart_m,
        coul_k,
        omega,
        dv,
        xc_functional,
        rho_core_full=rho_core_r,
    )
    e_ii = compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords_angstrom, lattice_angstrom)
    return e_1e + e_loc + e_h + e_xc + e_ii


@eqx.filter_jit
def _jit_cell_fock_from_rho(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    r_on: Array,
    r_off: Array,
    coords: Array,
    lattice: Array,
    h1_on: Array,
    h1_off: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    def _e_fn(rp: tuple[Array, Array]) -> Array:
        return evaluate_cell_ks_total_energy_jax(
            dctx,
            rf_tbl,
            rp[0],
            rp[1],
            coords,
            lattice,
            xc_functional=xc_functional,
            h1e_override=(h1_on, h1_off),
        )

    e_val, (hon_r, hoff_r) = jax.value_and_grad(_e_fn)((r_on, r_off))
    nm = dctx.graph.node_mask[:, None, None].astype(hon_r.dtype)
    em = dctx.graph.edge_mask[:, None, None].astype(hoff_r.dtype)
    hon = 0.5 * (hon_r + jnp.swapaxes(hon_r, -1, -2)) * nm
    hoff = 0.5 * (hoff_r + jnp.swapaxes(hoff_r[dctx.graph.conj_edge_index], -1, -2)) * em
    return e_val, hon, hoff


@eqx.filter_jit
def _jit_cell_forces_and_stress(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    coords_angstrom: Array,
    lattice_angstrom: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array]:
    """Compute `(total_energy_ev, free_energy_ev, forces_ev_ang, stress_ev_ang3)` in one AD pass."""
    s_on0 = dctx.one_e_ctx.s_on_const
    coords_bohr0 = coords_angstrom[: dctx.n_real_atoms] / BOHR_TO_ANGSTROM
    lat_bohr0 = lattice_angstrom / BOHR_TO_ANGSTROM
    safe_src = jnp.minimum(dctx.one_e_ctx.edge_src, dctx.n_real_atoms - 1)
    safe_dst = jnp.minimum(dctx.one_e_ctx.edge_dst, dctx.n_real_atoms - 1)
    vecs_bohr0 = (
        coords_bohr0[safe_dst]
        + dctx.one_e_ctx.cell_shifts.astype(coords_bohr0.dtype) @ lat_bohr0
        - coords_bohr0[safe_src]
    )
    s_off0 = _eval_s_off_from_edge_vecs_bohr_jax(dctx.one_e_ctx, vecs_bohr0)

    rho_on, rho_off, _, ew_off, _ = solve_realspace_rho_and_ew_jax(
        h_onsite_ev,
        h_offsite_ev,
        s_on0,
        s_off0,
        dctx.phases_fwd,
        dctx.k_weights,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.graph.edge_mask,
        dctx.n_real_atoms,
        dctx.n_nodes_pad,
        dctx.d_orb,
        dctx.valid_orb_indices,
        n_electrons=dctx.n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )

    # Exact electronic entropy -T*S_el for Mermin free energy F = E_KS - T*S_el
    hk = assemble_bloch_jax(
        h_onsite_ev,
        h_offsite_ev,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        edge_mask=dctx.graph.edge_mask,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    sk = assemble_bloch_jax(
        s_on0,
        s_off0,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        edge_mask=dctx.graph.edge_mask,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    chol = jax.vmap(jnp.linalg.cholesky)(sk)
    eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=sk.dtype), sk.shape)
    wk = jax.vmap(lambda lm, em: jax.scipy.linalg.solve_triangular(lm, em, lower=True))(
        chol, eye_m
    )
    _, minus_ts_ev, _ = solve_bloch_density_matrix_jax(
        hk,
        wk,
        dctx.k_weights,
        n_electrons=dctx.n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )

    def _geom_strain_proxy(u_disp: Array, strain: Array) -> tuple[Array, Array]:
        eps_sym = 0.5 * (strain + strain.T)
        def_mat = jnp.eye(3, dtype=lattice_angstrom.dtype) + eps_sym
        lat_s = lattice_angstrom @ def_mat
        coords_s = (coords_angstrom + u_disp) @ def_mat
        _, s_off_s, h1e_on_s, h1e_off_s = compute_one_electron_matrices_jax(
            dctx.one_e_ctx, coords_s, lat_s
        )
        e_ks = evaluate_cell_ks_total_energy_jax(
            dctx,
            rf_tbl,
            rho_on,
            rho_off,
            coords_s,
            lat_s,
            xc_functional=xc_functional,
            h1e_override=(h1e_on_s, h1e_off_s),
        )
        pulay = -jnp.sum(ew_off * s_off_s)
        return e_ks + pulay, e_ks

    u0 = jnp.zeros_like(coords_angstrom)
    eps0 = jnp.zeros((3, 3), dtype=lattice_angstrom.dtype)
    (grad_u, grad_eps), e_tot = jax.grad(_geom_strain_proxy, argnums=(0, 1), has_aux=True)(u0, eps0)
    omega_ang3 = jnp.abs(jnp.linalg.det(lattice_angstrom))
    stress_ev_ang3 = 0.5 * (grad_eps + grad_eps.T) / omega_ang3
    return e_tot, e_tot + minus_ts_ev, -grad_u, stress_ev_ang3


def compute_ks_forces_and_stress_jax(
    dctx: DifferentiableKSContext,
    upf_map: Mapping[int, NormConservingUPF],
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    *,
    coords_angstrom: Array | None = None,
    lattice_angstrom: Array | None = None,
    rf_table: ReciprocalFormFactorTable | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute `(E_tot, F_free, forces_ev_ang, stress_ev_ang3)` analytically via pure-JAX AD.

    Stress sign convention (Cauchy / ASE): `sigma_{ab} = (1 / Omega) * dF_free / d(eps_{ab})`,
    so compressive stress (`a < a_eq`) is negative and hydrostatic pressure is `P = -Tr(sigma) / 3`.
    """
    sm_type = normalize_smearing_type(smearing_type)
    tbl = compile_reciprocal_form_factor_table(dctx, upf_map) if rf_table is None else rf_table
    coords = dctx.cart_coords_angstrom if coords_angstrom is None else coords_angstrom
    lat = dctx.lattice_angstrom if lattice_angstrom is None else lattice_angstrom
    e_tot, f_free, forces, stress = _jit_cell_forces_and_stress(
        dctx,
        tbl,
        jnp.asarray(h_onsite_ev),
        jnp.asarray(h_offsite_ev),
        jnp.asarray(coords, dtype=jnp.float64),
        jnp.asarray(lat, dtype=jnp.float64),
        xc_functional,
        float(smearing_ev),
        sm_type,
    )
    return float(e_tot), float(f_free), np.asarray(forces), np.asarray(stress)


@eqx.filter_jit
def _jit_ml_predict_h_cell(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> tuple[Array, Array]:
    """Fused JIT prediction of `(h_on, h_off)` sliced to `dctx.d_orb` at `(coords, lattice)`."""
    dctx_lat = eqx.tree_at(lambda c: c.lattice_angstrom, dctx, lattice_angstrom)
    return _ml_predict_h_sliced(dctx_lat, model, coords_angstrom)


@eqx.filter_jit
def _jit_cell_ml_variational_forces_and_stress(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    model: GenerativeHModel,
    coords_angstrom: Array,
    lattice_angstrom: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
    include_fock_residual_correction: bool = True,
) -> tuple[Array, Array, Array, Array, Array]:
    """Exact zero-SCF variational `(E_tot, F_free, forces, stress, max_fock_res)` for `model`.

    When `include_fock_residual_correction=True`, adds the exact chain-rule non-self-consistency
    correction `Tr[(H_KS[rho] - H_ML) * d(rho(H_ML, S))/d(u, eps)]` to both atomic forces and
    the Cauchy stress tensor so `(forces, stress)` equals `-dF_var / d(R, eps)` to machine
    precision even for zero-shot universal models with non-zero Fock residuals.
    """
    dctx_lat = eqx.tree_at(lambda c: c.lattice_angstrom, dctx, lattice_angstrom)
    hon_0, hoff_0 = _ml_predict_h_sliced(dctx_lat, model, coords_angstrom)

    e_tot, f_free, forces_hf, stress_hf = _jit_cell_forces_and_stress(
        dctx,
        rf_tbl,
        hon_0,
        hoff_0,
        coords_angstrom,
        lattice_angstrom,
        xc_functional,
        smearing_ev,
        smearing_type,
    )
    if not include_fock_residual_correction:
        return e_tot, f_free, forces_hf, stress_hf, jnp.asarray(0.0, dtype=jnp.float64)

    s_on0, s_off0, h1_on0, h1_off0 = compute_one_electron_matrices_jax(
        dctx.one_e_ctx, coords_angstrom, lattice_angstrom
    )
    r_on0, r_off0, _, _, _ = solve_realspace_rho_and_ew_jax(
        hon_0,
        hoff_0,
        s_on0,
        s_off0,
        dctx.phases_fwd,
        dctx.k_weights,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.graph.edge_mask,
        dctx.n_real_atoms,
        dctx.n_nodes_pad,
        dctx.d_orb,
        dctx.valid_orb_indices,
        n_electrons=dctx.n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )
    _, hks_on, hks_off = _jit_cell_fock_from_rho(
        dctx,
        rf_tbl,
        r_on0,
        r_off0,
        coords_angstrom,
        lattice_angstrom,
        h1_on0,
        h1_off0,
        xc_functional,
    )
    nm = dctx.graph.node_mask[:, None, None].astype(hon_0.dtype)
    em = dctx.graph.edge_mask[:, None, None].astype(hoff_0.dtype)
    res_on = jax.lax.stop_gradient((hks_on - hon_0) * nm)
    res_off = jax.lax.stop_gradient((hks_off - hoff_0) * em)
    max_fock_res = jnp.maximum(jnp.max(jnp.abs(res_on)), jnp.max(jnp.abs(res_off)))

    def _res_proxy(u_disp: Array, strain: Array) -> Array:
        eps_sym = 0.5 * (strain + strain.T)
        def_mat = jnp.eye(3, dtype=lattice_angstrom.dtype) + eps_sym
        lat_s = lattice_angstrom @ def_mat
        coords_s = (coords_angstrom + u_disp) @ def_mat
        dctx_s = eqx.tree_at(lambda c: c.lattice_angstrom, dctx, lat_s)
        hon_s, hoff_s = _ml_predict_h_sliced(dctx_s, model, coords_s)
        s_on_s, s_off_s, _, _ = compute_one_electron_matrices_jax(dctx.one_e_ctx, coords_s, lat_s)
        r_on_s, r_off_s, _, _, _ = solve_realspace_rho_and_ew_jax(
            hon_s,
            hoff_s,
            s_on_s,
            s_off_s,
            dctx.phases_fwd,
            dctx.k_weights,
            dctx.graph.edge_src,
            dctx.graph.edge_dst,
            dctx.graph.edge_mask,
            dctx.n_real_atoms,
            dctx.n_nodes_pad,
            dctx.d_orb,
            dctx.valid_orb_indices,
            n_electrons=dctx.n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=smearing_type,
        )
        return jnp.sum(res_on * r_on_s) + jnp.sum(res_off * r_off_s)

    u0 = jnp.zeros_like(coords_angstrom)
    eps0 = jnp.zeros((3, 3), dtype=lattice_angstrom.dtype)
    g_res_u, g_res_eps = jax.grad(_res_proxy, argnums=(0, 1))(u0, eps0)
    omega_ang3 = jnp.abs(jnp.linalg.det(lattice_angstrom))
    stress_res = 0.5 * (g_res_eps + g_res_eps.T) / omega_ang3
    return e_tot, f_free, forces_hf - g_res_u, stress_hf + stress_res, max_fock_res


def compute_ml_variational_forces_and_stress_jax(
    dctx: DifferentiableKSContext,
    upf_map: Mapping[int, NormConservingUPF],
    model: GenerativeHModel,
    *,
    coords_angstrom: Array | None = None,
    lattice_angstrom: Array | None = None,
    rf_table: ReciprocalFormFactorTable | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
    include_fock_residual_correction: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    """Compute zero-SCF variational `(E_tot, F_free, forces, stress, max_fock_res)` for `model`."""
    sm_type = normalize_smearing_type(smearing_type)
    tbl = compile_reciprocal_form_factor_table(dctx, upf_map) if rf_table is None else rf_table
    coords = dctx.cart_coords_angstrom if coords_angstrom is None else coords_angstrom
    lat = dctx.lattice_angstrom if lattice_angstrom is None else lattice_angstrom
    e_tot, f_free, forces, stress, max_res = _jit_cell_ml_variational_forces_and_stress(
        dctx,
        tbl,
        model,
        jnp.asarray(coords, dtype=jnp.float64),
        jnp.asarray(lat, dtype=jnp.float64),
        xc_functional,
        float(smearing_ev),
        sm_type,
        bool(include_fock_residual_correction),
    )
    return float(e_tot), float(f_free), np.asarray(forces), np.asarray(stress), float(max_res)


@eqx.filter_jit
def _run_cell_scf_while_loop(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    chol_inv_sk: Array,
    coords: Array,
    lattice: Array,
    h1_on: Array,
    h1_off: Array,
    h_on0: Array,
    h_off0: Array,
    r_on0: Array,
    r_off0: Array,
    e0: Array,
    phi_blocks: Array | None,
    g_cart_m: Array,
    coul_k: Array,
    vloc_r: Array,
    rho_core_r: Array | None,
    e_ii_ev: Array,
    max_iter_j: Array,
    mix_beta_j: Array,
    tol_fock_j: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
    diis_history: int = 6,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Single-compiled on-device Pulay-DIIS SCF loop for variable-cell relaxation."""
    from generative_h.dft.ad_forces import (
        _fock_from_rho_cached_phi_core,
        _solve_rho_from_precomputed_chol_jax,
    )
    from generative_h.dft.gpu_eigensolver import _gpu_diis_update

    on_shape = h_on0.shape
    off_shape = h_off0.shape
    n_on_flat = int(np.prod(on_shape))
    n_tot_vec = n_on_flat + int(np.prod(off_shape))
    h_cap = max(2, int(diis_history))
    use_diis = int(diis_history) >= 2

    def _pack(a_on: Array, a_off: Array) -> Array:
        return jnp.concatenate([a_on.reshape(-1), a_off.reshape(-1)], axis=0)

    def _unpack(vec: Array) -> tuple[Array, Array]:
        return vec[:n_on_flat].reshape(on_shape), vec[n_on_flat:].reshape(off_shape)

    def _eval_fock(rn: Array, rf: Array) -> tuple[Array, Array, Array]:
        if phi_blocks is not None:
            return _fock_from_rho_cached_phi_core(
                dctx,
                phi_blocks,
                vloc_r,
                rho_core_r,
                g_cart_m,
                coul_k,
                lattice,
                rn,
                rf,
                h1_on,
                h1_off,
                e_ii_ev,
                xc_functional,
            )
        return _jit_cell_fock_from_rho(
            dctx, rf_tbl, rn, rf, coords, lattice, h1_on, h1_off, xc_functional
        )

    h_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)
    r_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)

    def _cond(state):
        it, is_conv, *_ = state
        return (it < max_iter_j) & (~is_conv)

    def _body(state):
        it, _conv, h_on, h_off, _r_on, _r_off, _e_tot, _mu, _max_r, h_hist, r_hist, cnt = state
        r_on_out, r_off_out, mu_j = _solve_rho_from_precomputed_chol_jax(
            dctx, h_on, h_off, chol_inv_sk, smearing_ev, smearing_type
        )
        e_new, h_on_new, h_off_new = _eval_fock(r_on_out, r_off_out)
        v_in = _pack(h_on, h_off)
        v_out = _pack(h_on_new, h_off_new)
        max_r_new = jnp.max(jnp.abs(v_out - v_in))
        is_conv = max_r_new < tol_fock_j

        v_next, h_hist_n, r_hist_n, cnt_n = _gpu_diis_update(
            v_in, v_out, h_hist, r_hist, cnt, mix_beta_j, use_diis=use_diis
        )
        h_on_mix, h_off_mix = _unpack(v_next)
        h_on_next = jnp.where(is_conv, h_on_new, h_on_mix)
        h_off_next = jnp.where(is_conv, h_off_new, h_off_mix)
        return (
            it + 1,
            is_conv,
            h_on_next,
            h_off_next,
            r_on_out,
            r_off_out,
            e_new,
            mu_j,
            max_r_new,
            h_hist_n,
            r_hist_n,
            cnt_n,
        )

    init_state = (
        jnp.int32(0),
        jnp.bool_(False),
        h_on0,
        h_off0,
        r_on0,
        r_off0,
        e0,
        jnp.float64(0.0),
        jnp.float64(jnp.inf),
        h_hist0,
        r_hist0,
        jnp.int32(0),
    )
    final_state = jax.lax.while_loop(_cond, _body, init_state)
    it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f, *_ = final_state
    return it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f


def _run_cell_scf(
    dctx: DifferentiableKSContext,
    rf_tbl: ReciprocalFormFactorTable,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    coords: Array,
    lattice: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
    max_iter: int = 55,
    mix_beta: float = 0.35,
    diis_history: int = 6,
    tol_fock_ev: float = 1.0e-7,
    init_h: tuple[Array, Array] | None = None,
    device_loop: bool = True,
) -> SCFResult:
    """Pulay-DIIS SCF at arbitrary `(coords, lattice)` reusing a single compiled context."""
    from generative_h.dft.ad_forces import (
        _can_cache_phi_blocks,
        _compute_chol_inv_sk_jax,
        _fock_from_rho_cached_phi_core,
        _precompute_block_phi_jax,
    )

    sm_type = normalize_smearing_type(smearing_type)
    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices_jax(dctx.one_e_ctx, coords, lattice)
    e_ii_j = compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords, lattice)
    g_cart_m, coul_k, vloc_r, rho_core_r = _eval_dynamic_recip_tensors_and_vloc_jax(
        dctx, rf_tbl, coords, lattice
    )
    phi_blocks: Array | None = (
        _precompute_block_phi_jax(dctx, coords, lattice) if _can_cache_phi_blocks(dctx) else None
    )

    if init_h is None:

        @dataclass
        class _Stub:
            s_onsite: Array
            s_offsite: Array
            d_orb: int
            n_real_atoms: int
            atomic_numbers_tuple: tuple[int, ...]
            n_electrons: float

        rho_on, rho_off = build_label_free_atomic_density(
            _Stub(
                s_on,
                s_off,
                dctx.d_orb,
                dctx.n_real_atoms,
                dctx.atomic_numbers_tuple,
                dctx.n_electrons,
            ),  # type: ignore[arg-type]
            basis_map,
            upf_map,
        )
        if phi_blocks is not None:
            e_tot, h_on, h_off = _fock_from_rho_cached_phi_core(
                dctx,
                phi_blocks,
                vloc_r,
                rho_core_r,
                g_cart_m,
                coul_k,
                lattice,
                rho_on,
                rho_off,
                h1_on,
                h1_off,
                e_ii_j,
                xc_functional,
            )
        else:
            e_tot, h_on, h_off = _jit_cell_fock_from_rho(
                dctx, rf_tbl, rho_on, rho_off, coords, lattice, h1_on, h1_off, xc_functional
            )
    else:
        h_on, h_off = init_h
        rho_on, rho_off = jnp.zeros_like(h_on), jnp.zeros_like(h_off)
        e_tot = jnp.asarray(0.0, dtype=jnp.float64)

    if device_loop:
        chol_inv_sk = _compute_chol_inv_sk_jax(dctx, s_on, s_off)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = (
            _run_cell_scf_while_loop(
                dctx,
                rf_tbl,
                chol_inv_sk,
                coords,
                lattice,
                h1_on,
                h1_off,
                h_on,
                h_off,
                rho_on,
                rho_off,
                e_tot,
                phi_blocks,
                g_cart_m,
                coul_k,
                vloc_r,
                rho_core_r,
                e_ii_j,
                jnp.int32(max_iter),
                jnp.float64(mix_beta),
                jnp.float64(tol_fock_ev),
                xc_functional=xc_functional,
                smearing_ev=float(smearing_ev),
                smearing_type=sm_type,
                diis_history=int(diis_history),
            )
        )
        e_ew_f = float(e_ii_j)
        return SCFResult(
            converged=bool(conv_f),
            iterations=int(it_f),
            total_energy_ev=float(e_f),
            electronic_energy_ev=float(e_f) - e_ew_f,
            ewald_energy_ev=e_ew_f,
            fermi_energy_ev=float(mu_f),
            max_fock_residual_ev=float(max_r_f),
            h_onsite_ev=np.asarray(h_on_f),
            h_offsite_ev=np.asarray(h_off_f),
            rho_onsite=np.asarray(r_on_f),
            rho_offsite=np.asarray(r_off_f),
        )

    @eqx.filter_jit
    def _solve_rho(hon_in: Array, hoff_in: Array) -> tuple[Array, Array, Array]:
        r_on_o, r_off_o, _, _, mu_o = solve_realspace_rho_and_ew_jax(
            hon_in,
            hoff_in,
            s_on,
            s_off,
            dctx.phases_fwd,
            dctx.k_weights,
            dctx.graph.edge_src,
            dctx.graph.edge_dst,
            dctx.graph.edge_mask,
            dctx.n_real_atoms,
            dctx.n_nodes_pad,
            dctx.d_orb,
            dctx.valid_orb_indices,
            n_electrons=dctx.n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
        )
        return r_on_o, r_off_o, mu_o

    def _pack(a_on: Array, a_off: Array) -> np.ndarray:
        return np.concatenate([np.asarray(a_on).ravel(), np.asarray(a_off).ravel()])

    def _unpack(vec: np.ndarray) -> tuple[Array, Array]:
        n_on = int(np.prod(h_on.shape))
        return (
            jnp.asarray(vec[:n_on].reshape(h_on.shape)),
            jnp.asarray(vec[n_on:].reshape(h_off.shape)),
        )

    h_hist: list[np.ndarray] = []
    res_hist: list[np.ndarray] = []
    converged = False
    max_res = float("inf")
    mu_val = 0.0
    it_done = 0

    for it in range(1, max_iter + 1):
        it_done = it
        rho_on_out, rho_off_out, mu_j = _solve_rho(h_on, h_off)
        mu_val = float(mu_j)
        e_tot, h_on_new, h_off_new = _jit_cell_fock_from_rho(
            dctx, rf_tbl, rho_on_out, rho_off_out, coords, lattice, h1_on, h1_off, xc_functional
        )
        v_in = _pack(h_on, h_off)
        v_out = _pack(h_on_new, h_off_new)
        res = v_out - v_in
        max_res = float(np.max(np.abs(res)))
        rho_on, rho_off = rho_on_out, rho_off_out
        if max_res < tol_fock_ev:
            h_on, h_off = h_on_new, h_off_new
            converged = True
            break

        h_hist.append(v_out)
        res_hist.append(res)
        if len(h_hist) > diis_history:
            h_hist.pop(0)
            res_hist.pop(0)

        if len(h_hist) >= 2:
            m = len(res_hist)
            b_mat = np.full((m + 1, m + 1), -1.0, dtype=np.float64)
            b_mat[-1, -1] = 0.0
            for i in range(m):
                for j in range(i, m):
                    val = float(np.dot(res_hist[i], res_hist[j]))
                    b_mat[i, j] = val
                    b_mat[j, i] = val
            rhs = np.zeros((m + 1,), dtype=np.float64)
            rhs[-1] = -1.0
            try:
                coeffs = np.linalg.solve(b_mat + 1.0e-14 * np.eye(m + 1), rhs)[:m]
                v_diis = sum(c * hv for c, hv in zip(coeffs, h_hist, strict=True))
                r_diis = sum(c * rv for c, rv in zip(coeffs, res_hist, strict=True))
                v_next = v_diis - (1.0 - mix_beta) * r_diis
            except np.linalg.LinAlgError:
                v_next = (1.0 - mix_beta) * v_in + mix_beta * v_out
        else:
            v_next = (1.0 - mix_beta) * v_in + mix_beta * v_out
        h_on, h_off = _unpack(v_next)

    e_ew = float(compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords, lattice))
    return SCFResult(
        converged=converged,
        iterations=it_done,
        total_energy_ev=float(e_tot),
        electronic_energy_ev=float(e_tot) - e_ew,
        ewald_energy_ev=e_ew,
        fermi_energy_ev=mu_val,
        max_fock_residual_ev=max_res,
        h_onsite_ev=np.asarray(h_on),
        h_offsite_ev=np.asarray(h_off),
        rho_onsite=np.asarray(rho_on),
        rho_offsite=np.asarray(rho_off),
    )


@dataclass
class RelaxationStep:
    """Per-step diagnostic log entry for VASP-style crystal structure relaxation."""

    step: int
    free_energy_ev: float
    total_energy_ev: float
    max_force_ev_ang: float
    max_active_stress_gpa: float
    pressure_gpa: float
    volume_ang3: float
    lattice_angstrom: np.ndarray
    scf_iterations: int = 0
    fock_residual_ev: float = 0.0


@dataclass
class RelaxationResult:
    """Output of `relax_structure_jax` (`ISIF=2/3/4`)."""

    converged: bool
    isif: int
    mode: str
    steps: int
    structure: CrystalStructure
    free_energy_ev: float
    total_energy_ev: float
    forces_ev_angstrom: np.ndarray
    stress_ev_ang3: np.ndarray
    stress_gpa: np.ndarray
    pressure_gpa: float
    history: list[RelaxationStep]
    total_scf_iterations: int = 0


def _build_voigt_mask(
    isif: Literal[2, 3, 4],
    relax_axes: tuple[bool, bool, bool],
    relax_shear: bool,
) -> np.ndarray:
    """Return 6-component Voigt mask `(xx, yy, zz, yz, xz, xy)` for active cell degrees of freedom."""
    if isif == 2:
        return np.zeros((6,), dtype=np.float64)
    ax, ay, az = (bool(relax_axes[0]), bool(relax_axes[1]), bool(relax_axes[2]))
    mask = np.array(
        [
            1.0 if ax else 0.0,
            1.0 if ay else 0.0,
            1.0 if az else 0.0,
            1.0 if (relax_shear and ay and az) else 0.0,
            1.0 if (relax_shear and ax and az) else 0.0,
            1.0 if (relax_shear and ax and ay) else 0.0,
        ],
        dtype=np.float64,
    )
    return mask


def _voigt_to_tensor(v: np.ndarray) -> np.ndarray:
    """Map 6-vector `[xx, yy, zz, yz, xz, xy]` to symmetric `3x3` strain tensor."""
    return np.array(
        [
            [v[0], v[5], v[4]],
            [v[5], v[1], v[3]],
            [v[4], v[3], v[2]],
        ],
        dtype=np.float64,
    )


def _tensor_to_voigt_grad(mat_sym: np.ndarray) -> np.ndarray:
    """Gradient w.r.t. Voigt strain `[xx, yy, zz, yz, xz, xy]` (off-diagonals appear twice)."""
    return np.array(
        [
            mat_sym[0, 0],
            mat_sym[1, 1],
            mat_sym[2, 2],
            2.0 * mat_sym[1, 2],
            2.0 * mat_sym[0, 2],
            2.0 * mat_sym[0, 1],
        ],
        dtype=np.float64,
    )


def relax_structure_jax(
    structure: CrystalStructure,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    mode: Literal["dft", "ml", "ml_warmstart"] = "dft",
    model: GenerativeHModel | None = None,
    isif: Literal[2, 3, 4] = 3,
    relax_axes: tuple[bool, bool, bool] = (True, True, True),
    relax_shear: bool = True,
    cutoff_angstrom: float | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    ecut_rho_ry: float = 80.0,
    kmesh: tuple[int, int, int] = (6, 6, 1),
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
    fmax_ev_ang: float = 1.0e-3,
    smax_gpa: float = 0.05,
    max_steps: int = 40,
    scf_tol_fock_ev: float = 1.0e-7,
    max_disp_ang: float = 0.08,
    max_strain_step: float = 0.025,
    include_fock_residual_correction: bool = True,
    verbose: bool = True,
    verify_pp_orb_match: bool = True,
    net_charge: float | None = None,
) -> RelaxationResult:
    """VASP-style `ISIF=2/3/4` structure & cell optimizer using analytical pure-JAX forces & stress.

    Parameters
    ----------
    isif:
        - `2`: relax atomic positions only (fixed cell).
        - `3`: relax atomic positions, cell shape, and cell volume (full relaxation).
        - `4`: relax atomic positions and cell shape at fixed volume.
    relax_axes:
        Boolean 3-tuple `(rx, ry, rz)` selecting active Cartesian axes for cell relaxation.
        For 2D monolayers/slabs with vacuum along `z`, use `(True, True, False)`.
    mode:
        - `"dft"`: solves self-consistent Kohn-Sham DFT at every geometry (cold-start + previous-step reuse).
        - `"ml"`: zero-SCF `GenerativeHModel` relaxation using exact variational forces & stress
          (when `include_fock_residual_correction=True`, includes the full Fock-residual chain-rule
          term so zero-shot universal models remain strictly variational).
        - `"ml_warmstart"`: predicts `(H_on, H_off)` with `model` at each geometry and polishes to
          exact DFT convergence via on-device Pulay-DIIS SCF.
    """
    if mode in ("ml", "ml_warmstart") and model is None:
        raise ValueError(f"`model` is required when `mode={mode!r}`.")
    if mode not in ("dft", "ml", "ml_warmstart"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'dft', 'ml', or 'ml_warmstart'.")
    if isif not in (2, 3, 4):
        raise ValueError(f"Unsupported isif={isif}; expected 2, 3, or 4.")
    sm_type = normalize_smearing_type(smearing_type)

    uniq_z = tuple(sorted({int(z) for z in structure.atomic_numbers}))
    resolved_sp_cutoffs: dict[int, float] | None = None
    if species_cutoffs is not None:
        resolved_sp_cutoffs = {int(z): float(c) for z, c in species_cutoffs.items()}
    elif model is not None and bool(getattr(model.config, "universal_basis", False)):
        # Match HamiltonianPredictor per-species orbital cutoffs for universal multi-element models
        resolved_sp_cutoffs = {
            int(z): float(basis_map[int(z)].rcut_bohr * BOHR_TO_ANGSTROM + 0.05)
            for z in uniq_z
        }

    if cutoff_angstrom is not None:
        rcut = float(cutoff_angstrom)
    elif model is not None:
        rcut = float(model.config.cutoff)
        if resolved_sp_cutoffs is not None:
            rcut = max(rcut, 2.0 * max(resolved_sp_cutoffs.values()) + 0.1)
    else:
        rcut = float(recommended_cutoff_angstrom(basis_map, upf_map, species=uniq_z))

    voigt_mask = _build_voigt_mask(isif, relax_axes, relax_shear)
    active_voigt_idx = np.where(voigt_mask > 0.5)[0]
    n_atoms = structure.num_atoms
    n_cell_dof = len(active_voigt_idx)
    n_tot_dof = 3 * n_atoms + n_cell_dof

    # Scale strain coordinates by L_scale so atomic Å and strain have comparable curvature in BFGS
    omega0 = abs(float(np.linalg.det(structure.lattice)))
    cell_scale = max(float(np.cbrt(omega0)) * math.sqrt(max(n_atoms, 1)), 2.5)

    def _build_ctx(
        cur_struct: CrystalStructure,
        *,
        fixed_grid_shape: tuple[int, int, int] | None = None,
    ):
        raw_g = build_periodic_graph(
            cur_struct,
            cutoff=rcut,
            species_table=uniq_z,
            species_cutoffs=resolved_sp_cutoffs,
        )
        dctx = build_differentiable_ks_context(
            "relax_ctx",
            cur_struct,
            raw_g,
            basis_map,
            upf_map,
            species_table=uniq_z,
            cutoff_angstrom=rcut,
            ecut_rho_ry=ecut_rho_ry,
            kmesh=kmesh,
            disp_margin_bohr=0.65,
            grid_shape=fixed_grid_shape,
            verify_pp_orb_match=verify_pp_orb_match,
            net_charge=net_charge,
        )
        rf_tbl = compile_reciprocal_form_factor_table(dctx, upf_map)
        return dctx, rf_tbl

    cur_lat = structure.lattice.astype(np.float64).copy()
    cur_frac = structure.cart_coords.astype(np.float64) @ np.linalg.inv(cur_lat)
    ref_lat = cur_lat.copy()
    ref_coords = cur_frac @ cur_lat
    dctx, rf_tbl = _build_ctx(structure)
    fixed_grid_shape = dctx.grid_shape

    last_h: tuple[Array, Array] | None = None
    history: list[RelaxationStep] = []
    total_scf_iters = 0

    def _eval_at(lat_np: np.ndarray, frac_np: np.ndarray, *, use_ml_guess: bool = True):
        nonlocal dctx, rf_tbl, ref_lat, ref_coords, last_h, total_scf_iters
        coords_np = frac_np @ lat_np
        # Rebuild context if geometry drifted far from the compiled pair/block margin;
        # lock FFT grid_shape so variable-cell steps never suffer discrete grid jumps.
        lat_drift = float(np.max(np.abs(lat_np - ref_lat)) / max(np.max(np.abs(ref_lat)), 1.0))
        pos_drift = float(np.max(np.abs(coords_np - ref_coords)))
        rebuilt = False
        if lat_drift > 0.035 or pos_drift > 0.18:
            tmp_st = CrystalStructure(
                lattice=lat_np.copy(),
                atomic_numbers=structure.atomic_numbers.copy(),
                cart_coords=coords_np.copy(),
                fermi_energy_ev=structure.fermi_energy_ev,
                magnetic_moments=structure.magnetic_moments,
            )
            dctx, rf_tbl = _build_ctx(tmp_st, fixed_grid_shape=fixed_grid_shape)
            ref_lat = lat_np.copy()
            ref_coords = coords_np.copy()
            last_h = None
            rebuilt = True

        lat_j = jnp.asarray(lat_np, dtype=jnp.float64)
        coords_j = jnp.asarray(coords_np, dtype=jnp.float64)
        if mode == "dft":
            scf = _run_cell_scf(
                dctx,
                rf_tbl,
                basis_map,
                upf_map,
                coords_j,
                lat_j,
                xc_functional=xc_functional,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
                tol_fock_ev=scf_tol_fock_ev,
                init_h=last_h,
            )
            hon_j, hoff_j = jnp.asarray(scf.h_onsite_ev), jnp.asarray(scf.h_offsite_ev)
            last_h = (hon_j, hoff_j)
            total_scf_iters += int(scf.iterations)
            e_tot, f_free, forces, stress = compute_ks_forces_and_stress_jax(
                dctx,
                upf_map,
                hon_j,
                hoff_j,
                coords_angstrom=coords_j,
                lattice_angstrom=lat_j,
                rf_table=rf_tbl,
                xc_functional=xc_functional,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
            )
            return e_tot, f_free, forces, stress, int(scf.iterations), float(scf.max_fock_residual_ev), rebuilt

        if mode == "ml_warmstart":
            assert model is not None
            if last_h is None or use_ml_guess:
                h_ml_on, h_ml_off = _jit_ml_predict_h_cell(dctx, model, coords_j, lat_j)
                # Gauge-invariant density-matrix warm-start: H_ML -> rho_ML -> H_KS[rho_ML].
                # Eliminates any constant potential-zero gauge offset (c * S) between the neural
                # model and the KS engine on iteration 0 so Pulay-DIIS starts at ~meV residual.
                s_on_w, s_off_w, h1_on_w, h1_off_w = compute_one_electron_matrices_jax(
                    dctx.one_e_ctx, coords_j, lat_j
                )
                r_on_w, r_off_w, _, _, _ = solve_realspace_rho_and_ew_jax(
                    h_ml_on,
                    h_ml_off,
                    s_on_w,
                    s_off_w,
                    dctx.phases_fwd,
                    dctx.k_weights,
                    dctx.graph.edge_src,
                    dctx.graph.edge_dst,
                    dctx.graph.edge_mask,
                    dctx.n_real_atoms,
                    dctx.n_nodes_pad,
                    dctx.d_orb,
                    dctx.valid_orb_indices,
                    n_electrons=dctx.n_electrons,
                    smearing_ev=smearing_ev,
                    smearing_type=sm_type,
                )
                _, h_init_on, h_init_off = _jit_cell_fock_from_rho(
                    dctx, rf_tbl, r_on_w, r_off_w, coords_j, lat_j, h1_on_w, h1_off_w, xc_functional
                )
                init_guess: tuple[Array, Array] = (h_init_on, h_init_off)
            else:
                init_guess = last_h
            scf = _run_cell_scf(
                dctx,
                rf_tbl,
                basis_map,
                upf_map,
                coords_j,
                lat_j,
                xc_functional=xc_functional,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
                tol_fock_ev=scf_tol_fock_ev,
                init_h=init_guess,
            )
            hon_j, hoff_j = jnp.asarray(scf.h_onsite_ev), jnp.asarray(scf.h_offsite_ev)
            last_h = (hon_j, hoff_j)
            total_scf_iters += int(scf.iterations)
            e_tot, f_free, forces, stress = compute_ks_forces_and_stress_jax(
                dctx,
                upf_map,
                hon_j,
                hoff_j,
                coords_angstrom=coords_j,
                lattice_angstrom=lat_j,
                rf_table=rf_tbl,
                xc_functional=xc_functional,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
            )
            return e_tot, f_free, forces, stress, int(scf.iterations), float(scf.max_fock_residual_ev), rebuilt

        assert model is not None
        e_tot, f_free, forces, stress, fock_res = compute_ml_variational_forces_and_stress_jax(
            dctx,
            upf_map,
            model,
            coords_angstrom=coords_j,
            lattice_angstrom=lat_j,
            rf_table=rf_tbl,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
            include_fock_residual_correction=include_fock_residual_correction,
        )
        return e_tot, f_free, forces, stress, 0, fock_res, rebuilt

    def _active_stress_grad_and_max(stress_ev_ang3: np.ndarray, vol_ang3: float):
        # Project deviatoric part for ISIF=4 (fixed volume)
        s_eff = stress_ev_ang3.copy()
        if isif == 4 and np.sum(voigt_mask[:3]) > 0:
            active_diag = np.where(voigt_mask[:3] > 0.5)[0]
            mean_diag = float(np.mean([s_eff[i, i] for i in active_diag]))
            for i in active_diag:
                s_eff[i, i] -= mean_diag
        # Max active stress component in GPa (respecting mask)
        s_voigt_gpa = np.array(
            [s_eff[0, 0], s_eff[1, 1], s_eff[2, 2], s_eff[1, 2], s_eff[0, 2], s_eff[0, 1]],
            dtype=np.float64,
        ) * EV_ANG3_TO_GPA
        max_s_gpa = float(np.max(np.abs(s_voigt_gpa[active_voigt_idx]))) if n_cell_dof > 0 else 0.0
        # Virial gradient dF / d(voigt_strain) = vol * d(stress_voigt)
        g_voigt = vol_ang3 * _tensor_to_voigt_grad(s_eff)
        return g_voigt[active_voigt_idx], max_s_gpa

    # Damped BFGS state in decoupled generalized coordinates:
    #   x_atoms = (frac_coords @ lat0).ravel()  (invariant under pure cell strain!)
    #   x_cell  = cell_scale * cum_strain_voigt[active_voigt_idx]
    lat0 = structure.lattice.astype(np.float64).copy()
    inv_lat0 = np.linalg.inv(lat0)
    h_inv = np.eye(n_tot_dof, dtype=np.float64) / 40.0
    prev_x: np.ndarray | None = None
    prev_g: np.ndarray | None = None
    cum_strain_voigt = np.zeros((6,), dtype=np.float64)

    e_tot, f_free, forces, stress, scf_it, fock_res, _ = _eval_at(cur_lat, cur_frac, use_ml_guess=True)
    converged = False
    use_backtracking = (mode in ("dft", "ml_warmstart")) or (
        mode == "ml" and bool(include_fock_residual_correction)
    )

    def _apply_step(
        base_lat: np.ndarray,
        base_frac: np.ndarray,
        base_cum_strain: np.ndarray,
        step_dx_atoms: np.ndarray,
        step_d_strain_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cand_frac = base_frac + step_dx_atoms @ inv_lat0
        cand_lat = base_lat.copy()
        cand_cum = base_cum_strain.copy()
        if n_cell_dof > 0:
            d_eps = _voigt_to_tensor(step_d_strain_v)
            cand_lat = base_lat @ (np.eye(3, dtype=np.float64) + d_eps)
            if isif == 4:
                # Exact volume preservation for ISIF=4
                vol_ratio = abs(float(np.linalg.det(base_lat))) / max(
                    abs(float(np.linalg.det(cand_lat))), 1.0e-12
                )
                active_diag = np.where(voigt_mask[:3] > 0.5)[0]
                if len(active_diag) > 0:
                    s_fac = vol_ratio ** (1.0 / float(len(active_diag)))
                    for i in active_diag:
                        cand_lat[:, i] *= s_fac
            cand_cum = base_cum_strain + step_d_strain_v
        return cand_lat, cand_frac, cand_cum

    for step in range(max_steps + 1):
        vol = abs(float(np.linalg.det(cur_lat)))
        # Remove net translational force (pure floating-point / egg-box residual)
        f_net = forces - np.mean(forces, axis=0, keepdims=True)
        max_f = float(np.max(np.abs(f_net)))
        g_cell_active, max_s_gpa = _active_stress_grad_and_max(stress, vol)
        stress_gpa = stress * EV_ANG3_TO_GPA
        pressure_gpa = -float(np.trace(stress_gpa)) / 3.0

        history.append(
            RelaxationStep(
                step=step,
                free_energy_ev=f_free,
                total_energy_ev=e_tot,
                max_force_ev_ang=max_f,
                max_active_stress_gpa=max_s_gpa,
                pressure_gpa=pressure_gpa,
                volume_ang3=vol,
                lattice_angstrom=cur_lat.copy(),
                scf_iterations=scf_it,
                fock_residual_ev=fock_res,
            )
        )
        if verbose:
            a_len = float(np.linalg.norm(cur_lat[0]))
            b_len = float(np.linalg.norm(cur_lat[1]))
            c_len = float(np.linalg.norm(cur_lat[2]))
            print(
                f"[relax ISIF={isif} {mode}] step={step:2d} | F_free={f_free:.6f} eV | "
                f"max|F|={max_f:.2e} eV/A | max|sigma|={max_s_gpa:.4f} GPa | "
                f"scf_it={scf_it:2d} | a,b,c=({a_len:.5f}, {b_len:.5f}, {c_len:.5f}) A"
            )

        if max_f <= fmax_ev_ang and max_s_gpa <= smax_gpa:
            converged = True
            break
        if step == max_steps:
            break

        # Assemble current generalized coordinate x and gradient g (decoupled fractional metric)
        f_def = inv_lat0 @ cur_lat
        x_atoms = (cur_frac @ lat0).ravel()
        x_cell = cell_scale * cum_strain_voigt[active_voigt_idx]
        x_vec = np.concatenate([x_atoms, x_cell]) if n_cell_dof > 0 else x_atoms

        g_atoms = (-f_net @ f_def.T).ravel()
        g_cell = g_cell_active / cell_scale
        g_vec = np.concatenate([g_atoms, g_cell]) if n_cell_dof > 0 else g_atoms

        if prev_x is not None and prev_g is not None:
            s_vec = x_vec - prev_x
            y_vec = g_vec - prev_g
            sy = float(np.dot(s_vec, y_vec))
            if sy > 1.0e-12 * float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)):
                rho_b = 1.0 / sy
                eye_n = np.eye(n_tot_dof, dtype=np.float64)
                v_mat = eye_n - rho_b * np.outer(s_vec, y_vec)
                h_inv = v_mat @ h_inv @ v_mat.T + rho_b * np.outer(s_vec, s_vec)
            else:
                # Reset curvature if non-positive curvature encountered
                h_inv = np.eye(n_tot_dof, dtype=np.float64) / 40.0

        dx = -(h_inv @ g_vec)
        # Enforce descent direction
        if float(np.dot(dx, g_vec)) >= 0.0:
            h_inv = np.eye(n_tot_dof, dtype=np.float64) / 40.0
            dx = -(h_inv @ g_vec)

        dx_atoms = dx[: 3 * n_atoms].reshape(n_atoms, 3)
        dx_atoms = dx_atoms - np.mean(dx_atoms, axis=0, keepdims=True)
        d_strain_v = np.zeros((6,), dtype=np.float64)
        if n_cell_dof > 0:
            d_strain_v[active_voigt_idx] = dx[3 * n_atoms :] / cell_scale
            if isif == 4 and np.sum(voigt_mask[:3]) > 0:
                active_diag = np.where(voigt_mask[:3] > 0.5)[0]
                d_strain_v[active_diag] -= float(np.mean(d_strain_v[active_diag]))

        # Trust-radius step scaling
        scale_a = 1.0
        max_da = float(np.max(np.linalg.norm(dx_atoms, axis=-1))) if n_atoms > 0 else 0.0
        if max_da > max_disp_ang:
            scale_a = min(scale_a, max_disp_ang / max_da)
        max_ds = float(np.max(np.abs(d_strain_v))) if n_cell_dof > 0 else 0.0
        if max_ds > max_strain_step:
            scale_a = min(scale_a, max_strain_step / max_ds)

        dx_atoms *= scale_a
        d_strain_v *= scale_a

        # Save state for next BFGS update
        prev_x = x_vec.copy()
        prev_g = g_vec.copy()
        f_free_prev = f_free

        # Evaluate proposed step with backtracking safeguard on variational PES
        alpha = 1.0
        max_bt = 3 if use_backtracking else 0
        best_trial = None
        any_rebuilt = False
        for bt in range(max_bt + 1):
            trial_da = alpha * dx_atoms
            trial_ds = alpha * d_strain_v
            cand_lat, cand_frac, cand_cum = _apply_step(
                cur_lat, cur_frac, cum_strain_voigt, trial_da, trial_ds
            )
            step_da = float(np.max(np.linalg.norm(trial_da, axis=-1))) if n_atoms > 0 else 0.0
            step_ds = float(np.max(np.abs(trial_ds))) if n_cell_dof > 0 else 0.0
            use_ml = (step_da > 0.015) or (step_ds > 0.005)
            et_c, ff_c, f_c, s_c, scf_c, res_c, reb_c = _eval_at(
                cand_lat, cand_frac, use_ml_guess=use_ml
            )
            any_rebuilt = any_rebuilt or reb_c
            if best_trial is None or ff_c < best_trial[1]:
                best_trial = (et_c, ff_c, f_c, s_c, scf_c, res_c, cand_lat, cand_frac, cand_cum)
            if (not use_backtracking) or (ff_c <= f_free_prev + 1.0e-4):
                break
            alpha *= 0.5

        assert best_trial is not None
        e_tot, f_free, forces, stress, scf_it, fock_res, cur_lat, cur_frac, cum_strain_voigt = (
            best_trial
        )
        if any_rebuilt or (use_backtracking and f_free > f_free_prev + 1.0e-4):
            # Reset BFGS curvature across compiled-context rebuilds or rejected steps
            prev_x = None
            prev_g = None
            h_inv = np.eye(n_tot_dof, dtype=np.float64) / 40.0

    final_coords = cur_frac @ cur_lat
    final_struct = CrystalStructure(
        lattice=cur_lat,
        atomic_numbers=structure.atomic_numbers.copy(),
        cart_coords=final_coords,
        fermi_energy_ev=structure.fermi_energy_ev,
        magnetic_moments=structure.magnetic_moments,
    )
    stress_gpa_final = stress * EV_ANG3_TO_GPA
    return RelaxationResult(
        converged=converged,
        isif=int(isif),
        mode=mode,
        steps=len(history) - 1,
        structure=final_struct,
        free_energy_ev=f_free,
        total_energy_ev=e_tot,
        forces_ev_angstrom=forces,
        stress_ev_ang3=stress,
        stress_gpa=stress_gpa_final,
        pressure_gpa=-float(np.trace(stress_gpa_final)) / 3.0,
        history=history,
        total_scf_iterations=total_scf_iters,
    )
