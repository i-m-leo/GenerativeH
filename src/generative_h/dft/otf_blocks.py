"""Spatial block partitioning (`R2`) and pure-JAX On-The-Fly (OTF) orbital & Kohn-Sham
energy/Fock evaluator (`R3`).

Eliminates the dense `(N_img * D, N_act)` orbital grid tensor (`~11.98 GB` on 64-atom bilayer
graphene at 140 Ry) in preparation, forward, and reverse-mode autodiff by evaluating radial
cubic splines and real spherical harmonics per spatial grid block inside
`jax.lax.scan` + `jax.checkpoint(policy=nothing_saveable)`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular
from scipy.special import erf

from generative_h.dft.density_matrix import (
    build_valid_orbital_indices,
    make_monkhorst_pack_kmesh,
)
from generative_h.dft.geometry_io import hash_basis_and_upf_maps, validate_dft_backend_options
from generative_h.dft.integrals import (
    _YLM_ALPHA_CACHE,
    compute_ewald_ion_energy_ev,
    compute_one_electron_matrices,
    real_ylm_quantum,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.dft.xc import XCFunctionalName, lda_pw92_exc_density, pbe_exc_density
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    build_periodic_graph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.symmetry import PHYS_TO_E3NN, _get_cg_step


class OTFCapacityOverflowError(ValueError):
    """Raised when local intersecting atom images exceed the configured ceiling without neighbor truncation."""


@dataclass(frozen=True)
class OTFBlockConfig:
    """Configuration for spatial active-grid block partitioning and static bucket capacities."""

    target_block_points: int = 2048
    point_bucket_caps: tuple[int, ...] = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    image_bucket_caps: tuple[int, ...] = (8, 16, 32, 48, 64, 96, 128, 192, 256, 384)
    block_count_buckets: tuple[int, ...] | None = None
    max_image_cap: int | None = None
    block_pad_multiple: int = 1
    include_empty_padding_block: bool = False
    shuffle_blocks_seed: int | None = None


@dataclass(frozen=True)
class OTFBucketStats:
    """Telemetry for spatial block partitioning, bucket occupancy, and overflow/sub-splitting (`R2.4`)."""

    num_buckets_configured: int
    selected_bucket: tuple[int, int]  # (pts_cap, img_cap)
    num_active_points: int
    num_blocks_raw: int
    num_blocks_padded: int
    pts_cap: int
    img_cap: int
    max_points_in_block: int
    max_images_in_block: int
    max_pairs_in_block: int
    point_fill_ratio: float
    image_fill_ratio: float
    pair_fill_ratio: float
    subsplit_count: int
    bucket_promotion_count: int
    overflow_count: int


@dataclass(frozen=True)
class EnergyBreakdown:
    """Component-wise Kohn-Sham energy breakdown in eV for diagnostic verification (`T2`)."""

    e_1e_ev: float
    e_loc_ev: float
    e_hartree_ev: float
    e_xc_ev: float
    e_ewald_ev: float
    e_electronic_ev: float
    e_total_ev: float


class _NonTriggeringContextMeta:
    """Holds per-structure diagnostic metadata without entering JAX PyTree static compilation keys (`R2.4`)."""

    __slots__ = ("bucket_stats", "name")

    def __init__(self, name: str, bucket_stats: OTFBucketStats) -> None:
        self.name = name
        self.bucket_stats = bucket_stats

    def __hash__(self) -> int:
        return 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NonTriggeringContextMeta)


class CompiledOrbitalBasisTable(eqx.Module):
    """Device-compatible JAX piecewise cubic-spline and real-Ylm tables for multi-species NAO bases."""

    species_table: tuple[int, ...] = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    rcut_by_sp: Array  # (N_sp,) float64
    knots_by_sp: Array  # (N_sp, MaxKnots) float64
    n_intervals_by_sp: Array  # (N_sp,) int32
    spline_c_by_sp: Array  # (N_sp, MaxShells, 4, MaxIntervals) float64
    r0_val_by_sp: Array  # (N_sp, MaxShells) float64
    orb_shell_idx: Array  # (N_sp, D_orb) int32
    orb_ylm_idx: Array  # (N_sp, D_orb) int32
    orb_valid_mask: Array  # (N_sp, D_orb) float64
    is_uniform_grid: bool = eqx.field(static=True, default=False)
    uniform_dr_by_sp: Array | None = None  # (N_sp,) float64 when is_uniform_grid=True


class PeriodicOTFContext(eqx.Module):
    """Block-wise On-The-Fly periodic Kohn-Sham context (never allocates full `psi_grid`).

    Structure names, coordinates, and occupancy diagnostics are kept out of static PyTree keys
    so structures sharing bucketed array shapes reuse a single XLA compilation (`R2.4`).
    """

    _meta: _NonTriggeringContextMeta = eqx.field(static=True)
    species_table: tuple[int, ...] = eqx.field(static=True)
    n_real_atoms: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    n_electrons: float = eqx.field(static=True)
    grid_shape: tuple[int, int, int] = eqx.field(static=True)
    n_blocks_pad: int = eqx.field(static=True)
    pts_cap: int = eqx.field(static=True)
    img_cap: int = eqx.field(static=True)
    atomic_numbers_real: Array  # (n_real_atoms,) int32
    fermi_energy_ref_arr: Array  # () float64
    lattice_angstrom: Array
    cart_coords_angstrom: Array
    lattice_bohr: Array
    graph: PeriodicCrystalGraph
    e_ewald_ev: Array
    omega_bohr3: Array
    dv_bohr3: Array
    s_onsite: Array
    s_offsite: Array
    h1e_onsite_ev: Array
    h1e_offsite_ev: Array
    k_frac: Array
    k_weights: Array
    phases_fwd: Array
    chol_inv_sk: Array
    valid_orb_indices: Array  # (M_valid,) int32 physical orbital indices in [0, n_real_atoms * d_orb)
    basis_table: CompiledOrbitalBasisTable
    vloc_full_ha: Array  # (N1, N2, N3) float64 scalar potential
    g_cart_masked: Array  # (N1, N2, N3, 3) float64
    coulomb_kernel: Array  # (N1, N2, N3) float64
    blk_grid_idx: Array  # (B, K_pad) int32
    blk_point_mask: Array  # (B, K_pad) float64
    blk_img_centers_bohr: Array  # (B, M_pad, 3) float64
    blk_img_sp_idx: Array  # (B, M_pad) int32
    blk_img_valid: Array  # (B, M_pad) bool
    blk_pair_is_onsite: Array  # (B, M_pad, M_pad) bool
    blk_pair_is_offsite: Array  # (B, M_pad, M_pad) bool
    blk_pair_idx: Array  # (B, M_pad, M_pad) int32
    rho_core_full_bohr3: Array | None = None  # optional (N1, N2, N3) NLCC core density in Bohr^{-3}

    @property
    def name(self) -> str:
        return self._meta.name

    @property
    def bucket_stats(self) -> OTFBucketStats:
        return self._meta.bucket_stats

    @property
    def atomic_numbers_tuple(self) -> tuple[int, ...]:
        return tuple(int(z) for z in np.asarray(self.atomic_numbers_real).tolist())

    @property
    def fermi_energy_ref_ev(self) -> float:
        return float(np.asarray(self.fermi_energy_ref_arr))

    @property
    def structure(self) -> CrystalStructure:
        return CrystalStructure(
            lattice=np.asarray(self.lattice_angstrom, dtype=np.float64),
            atomic_numbers=np.asarray(self.atomic_numbers_real, dtype=np.int32),
            cart_coords=np.asarray(self.cart_coords_angstrom, dtype=np.float64),
            fermi_energy_ev=self.fermi_energy_ref_ev,
        )


class RunSharedCache:
    """Run-level content-verified cache for compiled radial splines and iso-lattice FFT constants (`R4`)."""

    def __init__(self) -> None:
        self._basis_tables: dict[str, CompiledOrbitalBasisTable] = {}
        self._fft_constants: dict[
            str,
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                dict[int, np.ndarray],
                dict[int, np.ndarray],
            ],
        ] = {}
        self.basis_hits: int = 0
        self.basis_misses: int = 0
        self.fft_hits: int = 0
        self.fft_misses: int = 0

    def get_compiled_basis_table(
        self,
        basis_map: Mapping[int, NumericalOrbitalBasis],
        upf_map: Mapping[int, NormConservingUPF],
        species_table: Sequence[int],
    ) -> CompiledOrbitalBasisTable:
        sp_tuple = tuple(int(z) for z in species_table)
        content_hash = hash_basis_and_upf_maps(basis_map, upf_map, sp_tuple)
        key = f"sp={sp_tuple};h={content_hash}"
        if key in self._basis_tables:
            self.basis_hits += 1
            return self._basis_tables[key]
        self.basis_misses += 1
        tbl = compile_orbital_basis_table(basis_map, sp_tuple)
        self._basis_tables[key] = tbl
        return tbl

    def _get_iso_lattice_fft_constants_with_nlcc(
        self,
        lat_bohr: np.ndarray,
        grid_shape: tuple[int, int, int],
        upf_map: Mapping[int, NormConservingUPF],
        uniq_z: Sequence[int],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[int, np.ndarray],
        dict[int, np.ndarray],
    ]:
        """Return content-verified `(g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z, form_core_3d_by_z)`."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(np.round(lat_bohr, 13), dtype=np.float64).tobytes())
        h.update(f"grid={grid_shape};".encode())
        for z in sorted(int(x) for x in uniq_z):
            upf = upf_map[z]
            h.update(f"Z={z};zv={upf.z_valence:.12g};nlcc={int(upf.has_nlcc)};".encode())
            h.update(np.ascontiguousarray(upf.r_grid_bohr, dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(upf.rab_bohr, dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(upf.v_local_ha, dtype=np.float64).tobytes())
            if upf.has_nlcc and upf.rho_core_bohr3 is not None:
                h.update(np.ascontiguousarray(upf.rho_core_bohr3, dtype=np.float64).tobytes())
        digest = h.hexdigest()

        if digest in self._fft_constants:
            self.fft_hits += 1
            return self._fft_constants[digest]

        self.fft_misses += 1
        n1, n2, n3 = grid_shape
        omega = abs(float(np.linalg.det(lat_bohr)))
        b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
        gg1, gg2, gg3 = np.meshgrid(
            np.fft.fftfreq(n1) * n1,
            np.fft.fftfreq(n2) * n2,
            np.fft.fftfreq(n3) * n3,
            indexing="ij",
        )
        g_cart = np.stack([gg1, gg2, gg3], axis=-1) @ b_vecs
        g2_norm = np.sum(g_cart**2, axis=-1)
        g_inscribed = min(
            ((n1 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[0])),
            ((n2 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[1])),
            ((n3 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[2])),
        )
        sph_mask = g2_norm < (g_inscribed**2)
        uniq_g, g_inv = np.unique(np.round(np.sqrt(g2_norm).ravel(), 10), return_inverse=True)

        alpha_ew = 1.0
        form_3d_by_z: dict[int, np.ndarray] = {}
        form_core_3d_by_z: dict[int, np.ndarray] = {}
        for z in sorted(int(x) for x in uniq_z):
            upf = upf_map[z]
            r_u = upf.r_grid_bohr
            rab_u = upf.rab_bohr
            v_ha = upf.v_local_ha
            zv = upf.z_valence

            v_sr = v_ha + zv * erf(alpha_ew * r_u) / np.maximum(r_u, 1e-30)
            if r_u[0] < 1e-15:
                v_sr[0] = v_ha[0] + zv * (2.0 * alpha_ew / math.sqrt(math.pi))

            form_u = np.zeros_like(uniq_g)
            zero_m = uniq_g < 1e-12
            if np.any(zero_m):
                v_diff = v_ha + zv / np.maximum(r_u, 1e-30)
                if r_u[0] < 1e-15:
                    v_diff[0] = v_ha[0]
                form_u[zero_m] = (4.0 * math.pi / omega) * float(np.sum((r_u**2) * v_diff * rab_u))
            nz_idx = np.where((~zero_m) & (uniq_g < g_inscribed + 1e-9))[0]
            if len(nz_idx) > 0:
                sr_cut = int(np.searchsorted(r_u, 12.0)) + 1
                r_sr = r_u[:sr_cut]
                w_sr = (r_sr**2) * v_sr[:sr_cut] * rab_u[:sr_cut]
                gv_nz = uniq_g[nz_idx]
                gr = gv_nz[:, None] * r_sr[None, :]
                sinc = np.where(gr > 1e-30, np.sin(gr) / np.maximum(gr, 1e-30), 1.0)
                sr_part = (4.0 * math.pi / omega) * (sinc @ w_sr)
                lr_part = -(4.0 * math.pi * zv / (omega * gv_nz * gv_nz)) * np.exp(
                    -(gv_nz * gv_nz) / (4.0 * alpha_ew * alpha_ew)
                )
                form_u[nz_idx] = sr_part + lr_part
            form_3d_by_z[z] = form_u[g_inv].reshape(n1, n2, n3)

            if upf.has_nlcc and upf.rho_core_bohr3 is not None:
                rc_vals = upf.rho_core_bohr3
                nz_core = np.where(rc_vals > 1e-16)[0]
                core_cut = int(nz_core[-1]) + 1 if len(nz_core) > 0 else 0
                form_c = np.zeros_like(uniq_g)
                if core_cut > 0:
                    r_c = r_u[:core_cut]
                    w_c = (r_c**2) * rc_vals[:core_cut] * rab_u[:core_cut]
                    if np.any(zero_m):
                        form_c[zero_m] = (4.0 * math.pi / omega) * float(np.sum(w_c))
                    if len(nz_idx) > 0:
                        gv_nz = uniq_g[nz_idx]
                        gr_c = gv_nz[:, None] * r_c[None, :]
                        sinc_c = np.where(gr_c > 1e-30, np.sin(gr_c) / np.maximum(gr_c, 1e-30), 1.0)
                        form_c[nz_idx] = (4.0 * math.pi / omega) * (sinc_c @ w_c)
                form_core_3d_by_z[z] = form_c[g_inv].reshape(n1, n2, n3)

        g_cart_masked = g_cart * sph_mask[..., None]
        coulomb_kernel = np.where(
            (g2_norm > 1e-12) & sph_mask, 4.0 * math.pi / np.maximum(g2_norm, 1e-30), 0.0
        )
        entry = (g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z, form_core_3d_by_z)
        self._fft_constants[digest] = entry
        return entry

    def get_iso_lattice_fft_constants(
        self,
        lat_bohr: np.ndarray,
        grid_shape: tuple[int, int, int],
        upf_map: Mapping[int, NormConservingUPF],
        uniq_z: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        """Return content-verified `(g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z)`."""
        g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z, _ = (
            self._get_iso_lattice_fft_constants_with_nlcc(lat_bohr, grid_shape, upf_map, uniq_z)
        )
        return g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z


_DEFAULT_SHARED_CACHE = RunSharedCache()


def get_default_shared_cache() -> RunSharedCache:
    return _DEFAULT_SHARED_CACHE


def compile_orbital_basis_table(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    species_table: Sequence[int],
) -> CompiledOrbitalBasisTable:
    """Compile `.orb` radial basis sets into padded JAX piecewise cubic-spline & Ylm selector arrays."""
    sp_tuple = tuple(int(z) for z in species_table)
    n_sp = len(sp_tuple)
    lmax = max(basis_map[z].lmax for z in sp_tuple)
    d_orb = max(basis_map[z].num_orbitals for z in sp_tuple)
    max_shells = max(len(basis_map[z].shells) for z in sp_tuple)
    max_knots = max(len(basis_map[z].r_grid_bohr) for z in sp_tuple)
    max_int = max_knots - 1

    # Prime _YLM_ALPHA_CACHE up to lmax so pure-JAX Ylm uses identical float64 constants
    _ = real_ylm_quantum(lmax, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))

    rcut_arr = np.zeros((n_sp,), dtype=np.float64)
    knots_arr = np.zeros((n_sp, max_knots), dtype=np.float64)
    n_int_arr = np.zeros((n_sp,), dtype=np.int32)
    uniform_dr_arr = np.zeros((n_sp,), dtype=np.float64)
    all_uniform = True
    c_arr = np.zeros((n_sp, max_shells, 4, max_int), dtype=np.float64)
    r0_arr = np.zeros((n_sp, max_shells), dtype=np.float64)
    sh_idx_arr = np.zeros((n_sp, d_orb), dtype=np.int32)
    ylm_idx_arr = np.zeros((n_sp, d_orb), dtype=np.int32)
    valid_arr = np.zeros((n_sp, d_orb), dtype=np.float64)

    for sp_i, z in enumerate(sp_tuple):
        bas = basis_map[z]
        rcut_arr[sp_i] = bas.rcut_bohr
        n_k = len(bas.r_grid_bohr)
        knots_arr[sp_i, :n_k] = bas.r_grid_bohr
        if n_k < max_knots:
            knots_arr[sp_i, n_k:] = bas.r_grid_bohr[-1]
        n_int_arr[sp_i] = n_k - 1
        if n_k >= 2 and abs(float(bas.r_grid_bohr[0])) < 1e-12:
            dr = float(bas.r_grid_bohr[1] - bas.r_grid_bohr[0])
            expected = np.arange(n_k, dtype=np.float64) * dr
            if dr > 0.0 and float(np.max(np.abs(bas.r_grid_bohr - expected))) < 1e-11:
                uniform_dr_arr[sp_i] = dr
            else:
                all_uniform = False
        else:
            all_uniform = False

        orb_cursor = 0
        for ish, sh in enumerate(bas.shells):
            spl = CubicSpline(bas.r_grid_bohr, sh.values, extrapolate=False)
            c_arr[sp_i, ish, :, : n_k - 1] = spl.c
            r0_arr[sp_i, ish] = float(sh.values[0]) if sh.l == 0 else 0.0
            deg = 2 * sh.l + 1
            for m_off in range(deg):
                sh_idx_arr[sp_i, orb_cursor] = ish
                ylm_idx_arr[sp_i, orb_cursor] = sh.l * sh.l + m_off
                valid_arr[sp_i, orb_cursor] = 1.0
                orb_cursor += 1

    return CompiledOrbitalBasisTable(
        species_table=sp_tuple,
        lmax=lmax,
        d_orb=d_orb,
        rcut_by_sp=jnp.asarray(rcut_arr),
        knots_by_sp=jnp.asarray(knots_arr),
        n_intervals_by_sp=jnp.asarray(n_int_arr),
        spline_c_by_sp=jnp.asarray(c_arr),
        r0_val_by_sp=jnp.asarray(r0_arr),
        orb_shell_idx=jnp.asarray(sh_idx_arr),
        orb_ylm_idx=jnp.asarray(ylm_idx_arr),
        orb_valid_mask=jnp.asarray(valid_arr),
        is_uniform_grid=all_uniform,
        uniform_dr_by_sp=jnp.asarray(uniform_dr_arr) if all_uniform else None,
    )


def real_ylm_quantum_jax(lmax: int, r_vec: Array) -> Array:
    """Pure-JAX orthonormal real spherical harmonics matching `real_ylm_quantum` to `< 1e-15`."""
    if lmax not in _YLM_ALPHA_CACHE:
        _ = real_ylm_quantum(lmax, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))

    r2 = jnp.sum(r_vec * r_vec, axis=-1, keepdims=True)
    z_hat = jnp.array([0.0, 0.0, 1.0], dtype=r_vec.dtype)
    safe_r = jnp.where(r2 > 1e-24, r_vec, z_hat)
    r_hat = safe_r / jnp.sqrt(jnp.sum(safe_r * safe_r, axis=-1, keepdims=True))

    y0 = jnp.full((*r_vec.shape[:-1], 1), 1.0 / math.sqrt(4.0 * math.pi), dtype=r_vec.dtype)
    if lmax == 0:
        return y0

    c_mat = jnp.asarray(PHYS_TO_E3NN, dtype=r_vec.dtype)
    y1 = (r_hat @ c_mat.T) * _YLM_ALPHA_CACHE[1]
    blocks = [y0, y1]
    y_prev = y1
    for deg in range(2, lmax + 1):
        cg = jnp.asarray(_get_cg_step(deg), dtype=r_vec.dtype)
        y_curr = _YLM_ALPHA_CACHE[deg] * jnp.einsum("...i,...a,iam->...m", y_prev, y1, cg)
        blocks.append(y_curr)
        y_prev = y_curr
    return jnp.concatenate(blocks, axis=-1)


def evaluate_nao_orbitals_otf_jax(
    disp_bohr: Array,
    sp_idx: Array,
    img_valid: Array,
    point_mask: Array,
    basis_table: CompiledOrbitalBasisTable,
) -> Array:
    """Evaluate local NAO block matrix `Phi_b` of shape `(M_pad * D_orb, K_pad)` on device."""
    r2 = jnp.sum(disp_bohr * disp_bohr, axis=-1)  # (M_pad, K_pad)
    pos_r2 = jnp.where(r2 > 1e-30, r2, 1.0)
    r = jnp.where(r2 > 1e-30, jnp.sqrt(pos_r2), 0.0)

    rcut = basis_table.rcut_by_sp[sp_idx][:, None]
    inside = (r < rcut) & img_valid[:, None] & (point_mask[None, :] > 0.5)
    ylm_all = real_ylm_quantum_jax(basis_table.lmax, disp_bohr)  # (M_pad, K_pad, (L+1)^2)

    def _eval_single_image(
        r_k: Array,
        in_k: Array,
        ylm_k: Array,
        sp: Array,
    ) -> Array:
        knots = basis_table.knots_by_sp[sp]
        n_int = basis_table.n_intervals_by_sp[sp]
        if basis_table.is_uniform_grid and basis_table.uniform_dr_by_sp is not None:
            dr = basis_table.uniform_dr_by_sp[sp]
            idx = jnp.clip(jnp.floor(r_k / dr).astype(jnp.int32), 0, n_int - 1)
        else:
            idx = jnp.clip(jnp.searchsorted(knots, r_k, side="right") - 1, 0, n_int - 1)
        dx = r_k - knots[idx]
        c_sp = jnp.take(basis_table.spline_c_by_sp[sp], idx, axis=-1)  # (MaxShells, 4, K_pad)
        poly = (
            (c_sp[:, 0, :] * dx[None, :] + c_sp[:, 1, :]) * dx[None, :] + c_sp[:, 2, :]
        ) * dx[None, :] + c_sp[:, 3, :]
        r0_sp = basis_table.r0_val_by_sp[sp][:, None]
        rad_sh = jnp.where(r_k[None, :] < 1e-12, r0_sp, poly)  # (MaxShells, K_pad)

        sh_sel = basis_table.orb_shell_idx[sp]
        ylm_sel = basis_table.orb_ylm_idx[sp]
        v_mask = basis_table.orb_valid_mask[sp]

        rad_orb = jnp.take(rad_sh, sh_sel, axis=0)  # (D_orb, K_pad)
        ylm_orb = jnp.take(ylm_k, ylm_sel, axis=-1).T  # (D_orb, K_pad)
        return jnp.where(in_k[None, :], rad_orb * ylm_orb * v_mask[:, None], 0.0)

    phi_mk = jax.vmap(_eval_single_image)(r, inside, ylm_all, sp_idx)  # (M_pad, D_orb, K_pad)
    m_pad = disp_bohr.shape[0]
    k_pad = disp_bohr.shape[1]
    return phi_mk.reshape(m_pad * basis_table.d_orb, k_pad)


def compute_active_grid_indices(
    lat_bohr: np.ndarray,
    coords_bohr: np.ndarray,
    max_rcut_bohr: float,
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify active 3D FFT grid indices `(act_flat_idx, act_i1, act_i2, act_i3)` without full 3D mesh allocation."""
    n1, n2, n3 = grid_shape
    inv_lat_bohr = np.linalg.inv(lat_bohr)
    atom_frac = (coords_bohr @ inv_lat_bohr) % 1.0
    perp_heights = 1.0 / np.linalg.norm(inv_lat_bohr, axis=0)

    valid_1d: list[np.ndarray] = []
    for ax_i, n_ax in enumerate((n1, n2, n3)):
        f_1d = np.arange(n_ax, dtype=np.float64) / float(n_ax)
        if perp_heights[ax_i] > 2.0 * max_rcut_bohr + 0.5:
            df = np.abs(((f_1d[:, None] - atom_frac[None, :, ax_i] + 0.5) % 1.0) - 0.5)
            min_perp_d = np.min(df, axis=1) * perp_heights[ax_i]
            keep = np.where(min_perp_d <= (max_rcut_bohr + 0.05))[0].astype(np.int32)
        else:
            keep = np.arange(n_ax, dtype=np.int32)
        valid_1d.append(keep)

    g1, g2, g3 = np.meshgrid(valid_1d[0], valid_1d[1], valid_1d[2], indexing="ij")
    i1 = g1.ravel()
    i2 = g2.ravel()
    i3 = g3.ravel()
    flat_idx = (i1.astype(np.int64) * n2 + i2.astype(np.int64)) * n3 + i3.astype(np.int64)
    return flat_idx, i1, i2, i3


def partition_active_grid_blocks(
    structure: CrystalStructure,
    padded_graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    species_table: Sequence[int],
    grid_shape: tuple[int, int, int],
    block_cfg: OTFBlockConfig | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    OTFBucketStats,
]:
    """Partition active FFT grid points into spatial support blocks with conservative Cartesian filtering (`R2`)."""
    cfg = OTFBlockConfig() if block_cfg is None else block_cfg
    if cfg.target_block_points <= 0:
        raise ValueError(f"target_block_points must be positive, got {cfg.target_block_points}.")

    n1, n2, n3 = grid_shape
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    n_real = len(structure.atomic_numbers)
    z_to_sp = {int(z): i for i, z in enumerate(species_table)}
    atom_sp = np.array([z_to_sp[int(z)] for z in structure.atomic_numbers], dtype=np.int32)
    atom_rcuts = np.array(
        [basis_map[int(z)].rcut_bohr for z in structure.atomic_numbers], dtype=np.float64
    )
    max_rc = float(np.max(atom_rcuts))

    act_flat, act_i1, act_i2, act_i3 = compute_active_grid_indices(
        lat_bohr, coords_bohr, max_rc, grid_shape
    )
    n_act = len(act_flat)

    act_frac = np.stack([act_i1 / n1, act_i2 / n2, act_i3 / n3], axis=-1)
    act_cart = act_frac @ lat_bohr
    if n_act > 0:
        glob_min = act_cart.min(axis=0)
        glob_max = act_cart.max(axis=0)
    else:
        glob_min = np.zeros((3,), dtype=np.float64)
        glob_max = np.zeros((3,), dtype=np.float64)

    cell_diag = float(np.linalg.norm(np.abs(lat_bohr).sum(axis=0)))
    all_shifts = enumerate_lattice_translations(lat_bohr, max_rc + cell_diag + 0.5)

    cand_centers_list: list[np.ndarray] = []
    cand_atom_list: list[int] = []
    cand_sp_list: list[int] = []
    cand_rcut_list: list[float] = []
    cand_shift_list: list[tuple[int, int, int]] = []

    for sh in all_shifts:
        sh_cart = sh @ lat_bohr
        sh_t = (int(sh[0]), int(sh[1]), int(sh[2]))
        for ia in range(n_real):
            rc = float(atom_rcuts[ia])
            c_pos = coords_bohr[ia] + sh_cart
            if np.any(c_pos < glob_min - rc) or np.any(c_pos > glob_max + rc):
                continue
            cand_centers_list.append(c_pos)
            cand_atom_list.append(ia)
            cand_sp_list.append(int(atom_sp[ia]))
            cand_rcut_list.append(rc)
            cand_shift_list.append(sh_t)

    if cand_centers_list:
        cand_centers = np.stack(cand_centers_list, axis=0)
        cand_atoms = np.array(cand_atom_list, dtype=np.int32)
        cand_sps = np.array(cand_sp_list, dtype=np.int32)
        cand_rcuts = np.array(cand_rcut_list, dtype=np.float64)
        cand_shifts = np.array(cand_shift_list, dtype=np.int32)
    else:
        cand_centers = np.zeros((0, 3), dtype=np.float64)
        cand_atoms = np.zeros((0,), dtype=np.int32)
        cand_sps = np.zeros((0,), dtype=np.int32)
        cand_rcuts = np.zeros((0,), dtype=np.float64)
        cand_shifts = np.zeros((0, 3), dtype=np.int32)

    pt_buckets = tuple(sorted(set(cfg.point_bucket_caps)))
    img_buckets = tuple(sorted(set(cfg.image_bucket_caps)))
    if cfg.max_image_cap is not None:
        img_buckets = tuple(c for c in img_buckets if c <= cfg.max_image_cap)
        if not img_buckets:
            img_buckets = (int(cfg.max_image_cap),)

    max_allowed_pts = max(pt_buckets[-1], cfg.target_block_points)
    target_pts = min(cfg.target_block_points, max_allowed_pts)
    max_allowed_img = cfg.max_image_cap if cfg.max_image_cap is not None else img_buckets[-1]
    base_img_target = next((c for c in img_buckets if c >= 32), img_buckets[0])

    src_np = np.asarray(padded_graph.edge_src, dtype=np.int32)
    dst_np = np.asarray(padded_graph.edge_dst, dtype=np.int32)
    sh_np = np.asarray(padded_graph.cell_shifts, dtype=np.int32)
    em_np = np.asarray(padded_graph.edge_mask, dtype=bool)
    edge_lookup: dict[tuple[int, int, int, int, int], int] = {
        (int(src_np[e]), int(dst_np[e]), int(sh_np[e, 0]), int(sh_np[e, 1]), int(sh_np[e, 2])): e
        for e in range(len(src_np))
        if em_np[e]
    }

    if n_act > 0:
        ext1 = max(1, int(act_i1.max() - act_i1.min() + 1))
        ext2 = max(1, int(act_i2.max() - act_i2.min() + 1))
        ext3 = max(1, int(act_i3.max() - act_i3.min() + 1))
        vol_est = max(1.0, float(ext1 * ext2 * ext3))
        scale = (float(target_pts) / vol_est) ** (1.0 / 3.0)
        st1 = max(1, int(round(ext1 * scale)))
        st2 = max(1, int(round(ext2 * scale)))
        st3 = max(1, int(round(ext3 * scale)))

        t1 = (act_i1 - act_i1.min()) // st1
        t2 = (act_i2 - act_i2.min()) // st2
        t3 = (act_i3 - act_i3.min()) // st3
        nt2 = int(t2.max()) + 1
        nt3 = int(t3.max()) + 1
        tile_keys = (t1.astype(np.int64) * nt2 + t2.astype(np.int64)) * nt3 + t3.astype(np.int64)
        order = np.argsort(tile_keys, kind="stable")
        sorted_keys = tile_keys[order]
        split_pos = np.where(np.diff(sorted_keys) != 0)[0] + 1
        initial_groups = np.split(order, split_pos)
    else:
        initial_groups = []

    def _find_intersecting_images(pt_indices: np.ndarray) -> np.ndarray:
        if len(pt_indices) == 0 or len(cand_centers) == 0:
            return np.zeros((0,), dtype=np.int32)
        pts_b = act_cart[pt_indices]
        b_min = pts_b.min(axis=0)
        b_max = pts_b.max(axis=0)
        b_mid = 0.5 * (b_min + b_max)
        b_half = 0.5 * (b_max - b_min)
        excess = np.maximum(0.0, np.abs(cand_centers - b_mid[None, :]) - b_half[None, :])
        d2_aabb = np.sum(excess * excess, axis=-1)
        cand_mask = d2_aabb < (cand_rcuts * cand_rcuts)
        surv = np.where(cand_mask)[0]
        if len(surv) == 0:
            return np.zeros((0,), dtype=np.int32)
        diff = pts_b[None, :, :] - cand_centers[surv, None, :]
        min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
        exact_keep = min_d2 < (cand_rcuts[surv] ** 2)
        return surv[exact_keep].astype(np.int32)

    subsplit_count = 0
    overflow_count = 0
    final_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    work_queue: list[np.ndarray] = [g for g in initial_groups if len(g) > 0]

    while work_queue:
        grp = work_queue.pop(0)
        if len(grp) > target_pts:
            subsplit_count += 1
            pts_g = act_cart[grp]
            ax_split = int(np.argmax(pts_g.max(axis=0) - pts_g.min(axis=0)))
            ord_ax = np.argsort(pts_g[:, ax_split], kind="stable")
            mid = len(grp) // 2
            work_queue = [grp[ord_ax[:mid]], grp[ord_ax[mid:]], *work_queue]
            continue

        imgs = _find_intersecting_images(grp)
        if len(imgs) > max_allowed_img:
            if len(grp) > 1:
                subsplit_count += 1
                pts_g = act_cart[grp]
                ax_split = int(np.argmax(pts_g.max(axis=0) - pts_g.min(axis=0)))
                ord_ax = np.argsort(pts_g[:, ax_split], kind="stable")
                mid = len(grp) // 2
                work_queue = [grp[ord_ax[:mid]], grp[ord_ax[mid:]], *work_queue]
                continue
            overflow_count += 1
            raise OTFCapacityOverflowError(
                f"Block image capacity overflow on structure: single grid point intersects "
                f"{len(imgs)} atom images, exceeding max_image_cap={max_allowed_img} "
                f"(neighbor truncation is strictly forbidden)."
            )

        final_blocks.append((grp, imgs))

    if cfg.shuffle_blocks_seed is not None and len(final_blocks) > 1:
        perm = np.random.default_rng(cfg.shuffle_blocks_seed).permutation(len(final_blocks))
        final_blocks = [final_blocks[int(i)] for i in perm]

    num_blocks_raw = len(final_blocks)
    if num_blocks_raw == 0 or cfg.include_empty_padding_block:
        final_blocks.append((np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)))

    target_n_blocks = len(final_blocks)
    if cfg.block_count_buckets:
        b_buckets = tuple(sorted(set(int(b) for b in cfg.block_count_buckets if b > 0)))
        target_n_blocks = next((b for b in b_buckets if b >= target_n_blocks), target_n_blocks)
    pad_mult = max(1, int(cfg.block_pad_multiple))
    if target_n_blocks % pad_mult != 0:
        target_n_blocks += pad_mult - (target_n_blocks % pad_mult)
    while len(final_blocks) < target_n_blocks:
        final_blocks.append((np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)))
    n_blocks_pad = len(final_blocks)

    max_pts_obs = max((len(g) for g, _ in final_blocks), default=0)
    max_img_obs = max((len(im) for _, im in final_blocks), default=0)

    pts_cap = next((c for c in pt_buckets if c >= max(1, max_pts_obs)), max(1, max_pts_obs))
    img_cap = next((c for c in img_buckets if c >= max(1, max_img_obs)), max(1, max_img_obs))
    if img_cap > max_allowed_img:
        overflow_count += 1
        raise OTFCapacityOverflowError(
            f"Required image bucket {img_cap} exceeds max_image_cap={max_allowed_img}."
        )
    bucket_promotion_count = int(img_cap > base_img_target)

    if n_act < n1 * n2 * n3:
        used_mask = np.zeros((n1 * n2 * n3,), dtype=bool)
        used_mask[act_flat] = True
        dummy_grid_idx = int(np.argmin(used_mask))
    else:
        dummy_grid_idx = 0

    blk_grid_idx = np.full((n_blocks_pad, pts_cap), dummy_grid_idx, dtype=np.int32)
    blk_point_mask = np.zeros((n_blocks_pad, pts_cap), dtype=np.float64)
    blk_img_centers = np.zeros((n_blocks_pad, img_cap, 3), dtype=np.float64)
    blk_img_sp = np.zeros((n_blocks_pad, img_cap), dtype=np.int32)
    blk_img_valid = np.zeros((n_blocks_pad, img_cap), dtype=bool)
    blk_pair_on = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=bool)
    blk_pair_off = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=bool)
    blk_pair_idx = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=np.int32)

    total_img_used = 0
    total_pairs_used = 0
    max_pairs_obs = 0
    covered_points = 0

    for bi, (grp, imgs) in enumerate(final_blocks):
        k_b = len(grp)
        m_b = len(imgs)
        covered_points += k_b
        total_img_used += m_b

        if k_b > 0:
            blk_grid_idx[bi, :k_b] = act_flat[grp].astype(np.int32)
            blk_point_mask[bi, :k_b] = 1.0

        if m_b > 0:
            blk_img_centers[bi, :m_b] = cand_centers[imgs]
            blk_img_sp[bi, :m_b] = cand_sps[imgs]
            blk_img_valid[bi, :m_b] = True

            ia_b = cand_atoms[imgs]
            sh_b = cand_shifts[imgs]
            pairs_here = 0
            for m1 in range(m_b):
                i_at = int(ia_b[m1])
                r1, r2, r3 = int(sh_b[m1, 0]), int(sh_b[m1, 1]), int(sh_b[m1, 2])
                for m2 in range(m_b):
                    j_at = int(ia_b[m2])
                    dq1 = int(sh_b[m2, 0]) - r1
                    dq2 = int(sh_b[m2, 1]) - r2
                    dq3 = int(sh_b[m2, 2]) - r3
                    # R2.3: Same atom in DIFFERENT unit cells (dq != 0) must NEVER map to onsite!
                    if i_at == j_at and dq1 == 0 and dq2 == 0 and dq3 == 0:
                        blk_pair_on[bi, m1, m2] = True
                        blk_pair_idx[bi, m1, m2] = i_at
                        pairs_here += 1
                    else:
                        ee = edge_lookup.get((i_at, j_at, dq1, dq2, dq3), -1)
                        if ee >= 0:
                            blk_pair_off[bi, m1, m2] = True
                            blk_pair_idx[bi, m1, m2] = ee
                            pairs_here += 1
            total_pairs_used += pairs_here
            max_pairs_obs = max(max_pairs_obs, pairs_here)

    if covered_points != n_act:
        raise AssertionError(
            f"Active point partition mismatch: covered {covered_points} vs expected {n_act}."
        )

    stats = OTFBucketStats(
        num_buckets_configured=len(pt_buckets) * len(img_buckets),
        selected_bucket=(pts_cap, img_cap),
        num_active_points=n_act,
        num_blocks_raw=num_blocks_raw,
        num_blocks_padded=n_blocks_pad,
        pts_cap=pts_cap,
        img_cap=img_cap,
        max_points_in_block=max_pts_obs,
        max_images_in_block=max_img_obs,
        max_pairs_in_block=max_pairs_obs,
        point_fill_ratio=float(n_act) / float(max(1, n_blocks_pad * pts_cap)),
        image_fill_ratio=float(total_img_used) / float(max(1, n_blocks_pad * img_cap)),
        pair_fill_ratio=float(total_pairs_used) / float(max(1, n_blocks_pad * img_cap * img_cap)),
        subsplit_count=subsplit_count,
        bucket_promotion_count=bucket_promotion_count,
        overflow_count=overflow_count,
    )
    return (
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers,
        blk_img_sp,
        blk_img_valid,
        blk_pair_on,
        blk_pair_off,
        blk_pair_idx,
        stats,
    )


def compute_vloc_and_nlcc_from_shared_fft(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    grid_shape: tuple[int, int, int],
    shared_cache: RunSharedCache | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Compute `(vloc_full_ha, rho_core_full_bohr3_or_None, g_cart_masked, coulomb_kernel)`."""
    cache = get_default_shared_cache() if shared_cache is None else shared_cache
    n1, n2, n3 = grid_shape
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    species_z = [int(z) for z in structure.atomic_numbers]
    uniq_z = sorted(set(species_z))

    g_cart, sph_mask, g_cart_masked, coulomb_kernel, form_3d_by_z, form_core_3d_by_z = (
        cache._get_iso_lattice_fft_constants_with_nlcc(lat_bohr, grid_shape, upf_map, uniq_z)
    )
    vloc_g_tot = np.zeros((n1, n2, n3), dtype=np.complex128)
    has_any_nlcc = len(form_core_3d_by_z) > 0
    rho_core_g_tot = np.zeros((n1, n2, n3), dtype=np.complex128) if has_any_nlcc else None
    for z in uniq_z:
        sf_z = np.zeros((n1, n2, n3), dtype=np.complex128)
        for ia, za in enumerate(species_z):
            if za == z:
                sf_z += np.exp(-1.0j * (g_cart @ coords_bohr[ia]))
        vloc_g_tot += form_3d_by_z[z] * sf_z
        if rho_core_g_tot is not None and z in form_core_3d_by_z:
            rho_core_g_tot += form_core_3d_by_z[z] * sf_z

    vloc_r = np.real(np.fft.ifftn(vloc_g_tot * sph_mask) * (n1 * n2 * n3))
    if rho_core_g_tot is not None:
        rho_core_r = np.maximum(
            0.0, np.real(np.fft.ifftn(rho_core_g_tot * sph_mask) * (n1 * n2 * n3))
        )
    else:
        rho_core_r = None
    return vloc_r, rho_core_r, g_cart_masked, coulomb_kernel


def compute_vloc_full_from_shared_fft(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    grid_shape: tuple[int, int, int],
    shared_cache: RunSharedCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(vloc_full_ha, g_cart_masked, coulomb_kernel)` reusing iso-lattice shared FFT constants."""
    vloc_r, _, g_cart_masked, coulomb_kernel = compute_vloc_and_nlcc_from_shared_fft(
        structure, upf_map, grid_shape, shared_cache=shared_cache
    )
    return vloc_r, g_cart_masked, coulomb_kernel


def evaluate_otf_grid_density_jax(
    rho_onsite: Array,
    rho_offsite: Array,
    lattice_bohr: Array,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    blk_pair_is_onsite: Array,
    blk_pair_is_offsite: Array,
    blk_pair_idx: Array,
    basis_table: CompiledOrbitalBasisTable,
    grid_shape: tuple[int, int, int],
) -> Array:
    """Compute 3D scalar electron density `n_full(r)` (`(N1, N2, N3)`) via checkpointed block `lax.scan`."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3
    d_orb = basis_table.d_orb

    @partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
    def _block_density(
        r_on: Array,
        r_off: Array,
        lat_b: Array,
        g_idx_b: Array,
        pt_mask_b: Array,
        centers_b: Array,
        sp_b: Array,
        valid_b: Array,
        is_on_b: Array,
        is_off_b: Array,
        p_idx_b: Array,
    ) -> Array:
        i1 = g_idx_b // (n2 * n3)
        rem = g_idx_b % (n2 * n3)
        i2 = rem // n3
        i3 = rem % n3
        frac_b = jnp.stack(
            [
                i1.astype(lat_b.dtype) / float(n1),
                i2.astype(lat_b.dtype) / float(n2),
                i3.astype(lat_b.dtype) / float(n3),
            ],
            axis=-1,
        )
        pts_bohr = frac_b @ lat_b
        disp_b = pts_bohr[None, :, :] - centers_b[:, None, :]

        phi_b = evaluate_nao_orbitals_otf_jax(disp_b, sp_b, valid_b, pt_mask_b, basis_table)

        n_on_pad = r_on.shape[0]
        n_off_pad = r_off.shape[0]
        safe_on_idx = jnp.where(is_on_b, p_idx_b, n_on_pad)
        safe_off_idx = jnp.where(is_off_b, p_idx_b, n_off_pad)
        on_blk = r_on.at[safe_on_idx].get(mode="fill", fill_value=0.0)
        off_blk = r_off.at[safe_off_idx].get(mode="fill", fill_value=0.0)
        m_pad = centers_b.shape[0]
        p_mat = (on_blk + off_blk).transpose(0, 2, 1, 3).reshape(m_pad * d_orb, m_pad * d_orb)

        return jnp.sum(phi_b * (p_mat @ phi_b), axis=0) * pt_mask_b

    def _scan_body(carry: None, xs: tuple[Array, ...]) -> tuple[None, Array]:
        n_b = _block_density(rho_onsite, rho_offsite, lattice_bohr, *xs)
        return carry, n_b

    _, n_blocks = jax.lax.scan(
        _scan_body,
        None,
        (
            blk_grid_idx,
            blk_point_mask,
            blk_img_centers_bohr,
            blk_img_sp_idx,
            blk_img_valid,
            blk_pair_is_onsite,
            blk_pair_is_offsite,
            blk_pair_idx,
        ),
    )

    n_full = (
        jnp.zeros((n_grid_tot,), dtype=rho_onsite.dtype)
        .at[blk_grid_idx.reshape(-1)]
        .add(n_blocks.reshape(-1))
        .reshape(n1, n2, n3)
    )
    return n_full


def ks_hartree_and_xc_ev(
    n_full: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array]:
    """Shared periodic 3D-FFT Hartree and exchange-correlation energies `(e_hartree_ev, e_xc_ev)`.

    When `rho_core_full` is provided (UPF NLCC), Hartree uses valence density `n_full` strictly
    while exchange-correlation (and its gradient `sigma`) uses `n_xc = n_full + rho_core_full`.
    """
    n1, n2, n3 = n_full.shape
    n_grid_tot = n1 * n2 * n3

    fft_n = jnp.fft.fftn(n_full)
    n_g = fft_n / float(n_grid_tot)
    e_hartree_ha = 0.5 * omega_bohr3 * jnp.sum(coulomb_kernel * (jnp.abs(n_g) ** 2))

    if rho_core_full is None:
        n_xc = n_full
        fft_n_xc = fft_n
    else:
        n_xc = n_full + rho_core_full
        fft_n_xc = jnp.fft.fftn(n_xc)

    if xc_functional == "PBE":
        gnx = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 0] * fft_n_xc))
        gny = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 1] * fft_n_xc))
        gnz = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 2] * fft_n_xc))
        sigma = (gnx**2) + (gny**2) + (gnz**2)
        e_xc_ha = dv_bohr3 * jnp.sum(pbe_exc_density(n_xc, sigma))
    else:
        e_xc_ha = dv_bohr3 * jnp.sum(lda_pw92_exc_density(n_xc))

    return e_hartree_ha * HARTREE_TO_EV, e_xc_ha * HARTREE_TO_EV


def ks_grid_potential_terms_ev(
    n_full: Array,
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Shared periodic 3D-FFT potential energies `(e_loc_ev, e_hartree_ev, e_xc_ev)` from `n_full(r)`."""
    e_loc_ev = dv_bohr3 * jnp.sum(n_full * vloc_full_ha) * HARTREE_TO_EV
    e_hartree_ev, e_xc_ev = ks_hartree_and_xc_ev(
        n_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_loc_ev, e_hartree_ev, e_xc_ev


def ks_electronic_energy_otf_core(
    rho_pair: tuple[Array, Array],
    lattice_bohr: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    blk_pair_is_onsite: Array,
    blk_pair_is_offsite: Array,
    blk_pair_idx: Array,
    basis_table: CompiledOrbitalBasisTable,
    omega_bohr3: Array,
    dv_bohr3: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> Array:
    """Pure-JAX OTF electronic Kohn-Sham energy `E_elec[rho]` in eV (excluding ion-ion `E_II`)."""
    rho_on, rho_off = rho_pair
    e_1e_ev = jnp.sum(rho_on * h1e_onsite_ev) + jnp.sum(rho_off * h1e_offsite_ev)
    n_full = evaluate_otf_grid_density_jax(
        rho_on,
        rho_off,
        lattice_bohr,
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
        basis_table,
        grid_shape,
    )
    e_loc_ev, e_h_ev, e_xc_ev = ks_grid_potential_terms_ev(
        n_full,
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_1e_ev + e_loc_ev + e_h_ev + e_xc_ev


_OTF_VAL_AND_GRAD = jax.value_and_grad(ks_electronic_energy_otf_core, argnums=0)


def evaluate_otf_energy_and_fock_tensors(
    rho_onsite: Array,
    rho_offsite: Array,
    lattice_bohr: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    blk_pair_is_onsite: Array,
    blk_pair_is_offsite: Array,
    blk_pair_idx: Array,
    basis_table: CompiledOrbitalBasisTable,
    node_mask: Array,
    edge_mask: Array,
    conj_edge_index: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    e_ewald_ev: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Evaluate `(e_total_ev, h_ks_onsite_ev, h_ks_offsite_ev)` via block-wise OTF autodiff."""
    validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite.dtype)
    e_elec_ev, (h_on_raw, h_off_raw) = _OTF_VAL_AND_GRAD(
        (rho_onsite, rho_offsite),
        lattice_bohr,
        h1e_onsite_ev,
        h1e_offsite_ev,
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
        basis_table,
        omega_bohr3,
        dv_bohr3,
        grid_shape,
        xc_functional,
        rho_core_full,
    )
    node_m = node_mask[:, None, None].astype(h_on_raw.dtype)
    edge_m = edge_mask[:, None, None].astype(h_off_raw.dtype)
    h_on = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2)) * node_m
    h_off_conj = jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2)
    h_off = 0.5 * (h_off_raw + h_off_conj) * edge_m
    return e_elec_ev + e_ewald_ev, h_on, h_off


_JIT_OTF_FOCK_TENSORS = jax.jit(
    evaluate_otf_energy_and_fock_tensors,
    static_argnames=("grid_shape", "xc_functional"),
)


def build_single_otf_ks_context(
    name: str,
    structure: CrystalStructure,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    raw_graph: PeriodicCrystalGraph | None = None,
    species_table: Sequence[int] | None = None,
    cutoff_angstrom: float = 8.7,
    ecut_rho_ry: float = 140.0,
    kmesh: tuple[int, int, int] = (3, 3, 1),
    time_reversal_reduce_kmesh: bool = True,
    max_nodes_pad: int | None = None,
    max_edges_pad: int | None = None,
    grid_shape_override: tuple[int, int, int] | None = None,
    block_cfg: OTFBlockConfig | None = None,
    shared_cache: RunSharedCache | None = None,
) -> PeriodicOTFContext:
    """Prepare a single `PeriodicOTFContext` directly from geometry without ever building dense `psi_grid`."""
    from generative_h.dft.ks_engine import _choose_fft_grid_shape, _pad_periodic_graph_fast_np

    validate_dft_backend_options("otf", xc_functional="PBE", dtype=jnp.float64)

    sp_tuple = (
        tuple(sorted({int(z) for z in basis_map.keys()}))
        if species_table is None
        else tuple(int(z) for z in species_table)
    )
    graph_unpadded = (
        build_periodic_graph(structure, cutoff=cutoff_angstrom, species_table=sp_tuple)
        if raw_graph is None
        else raw_graph
    )
    n_real = len(structure.atomic_numbers)
    e_real = int(np.sum(np.asarray(graph_unpadded.edge_mask)))
    nodes_pad = max(n_real + 1, n_real + 1 if max_nodes_pad is None else int(max_nodes_pad))
    edges_pad = max(e_real + 1, e_real + 1 if max_edges_pad is None else int(max_edges_pad))

    p_graph = _pad_periodic_graph_fast_np(graph_unpadded, nodes_pad, edges_pad, cutoff_angstrom)
    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices(structure, p_graph, basis_map, upf_map)
    e_ewald = compute_ewald_ion_energy_ev(structure, upf_map)

    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    grid_shape = (
        _choose_fft_grid_shape(lat_bohr, ecut_rho_ry)
        if grid_shape_override is None
        else grid_shape_override
    )
    n1, n2, n3 = grid_shape
    omega = abs(float(np.linalg.det(lat_bohr)))
    dv = omega / float(n1 * n2 * n3)

    cache = get_default_shared_cache() if shared_cache is None else shared_cache
    struct_species = tuple(sorted({int(z) for z in structure.atomic_numbers}))
    basis_table = cache.get_compiled_basis_table(basis_map, upf_map, struct_species)
    vloc_r, rho_core_r, g_cart_m, coul_k = compute_vloc_and_nlcc_from_shared_fft(
        structure, upf_map, grid_shape, shared_cache=cache
    )

    (
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers,
        blk_img_sp,
        blk_img_valid,
        blk_pair_on,
        blk_pair_off,
        blk_pair_idx,
        bucket_stats,
    ) = partition_active_grid_blocks(
        structure, p_graph, basis_map, struct_species, grid_shape, block_cfg=block_cfg
    )

    k_frac_np, k_weights_np = make_monkhorst_pack_kmesh(
        int(kmesh[0]),
        int(kmesh[1]),
        int(kmesh[2]),
        time_reversal_reduce=time_reversal_reduce_kmesh,
    )
    src_e = np.asarray(p_graph.edge_src)
    dst_e = np.asarray(p_graph.edge_dst)
    emask_e = np.asarray(p_graph.edge_mask, dtype=bool)
    shifts_np = np.asarray(p_graph.cell_shifts, dtype=np.float64)
    phases_fwd_np = np.exp(2.0j * np.pi * (k_frac_np @ shifts_np.T))

    d_max = basis_table.d_orb
    n_k = len(k_frac_np)
    m_tot = n_real * d_max
    sk_np = np.zeros((n_k, m_tot, m_tot), dtype=np.complex128)
    for ia in range(n_real):
        r0, r1 = ia * d_max, (ia + 1) * d_max
        sk_np[:, r0:r1, r0:r1] = s_on[ia][None, :, :]
    for ia in range(n_real):
        r0, r1 = ia * d_max, (ia + 1) * d_max
        for ja in range(n_real):
            c0, c1 = ja * d_max, (ja + 1) * d_max
            sel = emask_e & (src_e == ia) & (dst_e == ja)
            if np.any(sel):
                sk_np[:, r0:r1, c0:c1] += np.einsum("ke,eab->kab", phases_fwd_np[:, sel], s_off[sel])
    sk_np = 0.5 * (sk_np + np.conj(np.swapaxes(sk_np, -1, -2)))
    valid_orb_idx_np = build_valid_orbital_indices(structure.atomic_numbers, basis_map, d_max)
    if len(valid_orb_idx_np) != m_tot:
        sk_packed = sk_np[:, valid_orb_idx_np, :][:, :, valid_orb_idx_np]
    else:
        sk_packed = sk_np
    m_valid = int(sk_packed.shape[-1])
    eye_1 = np.eye(m_valid, dtype=np.complex128)
    chol_inv_np = np.stack(
        [solve_triangular(np.linalg.cholesky(sk_packed[ik]), eye_1, lower=True) for ik in range(n_k)],
        axis=0,
    )
    n_elec = sum(float(upf_map[int(z)].z_valence) for z in structure.atomic_numbers)

    return PeriodicOTFContext(
        _meta=_NonTriggeringContextMeta(name=name, bucket_stats=bucket_stats),
        species_table=sp_tuple,
        n_real_atoms=n_real,
        d_orb=d_max,
        n_electrons=n_elec,
        grid_shape=grid_shape,
        n_blocks_pad=bucket_stats.num_blocks_padded,
        pts_cap=bucket_stats.pts_cap,
        img_cap=bucket_stats.img_cap,
        atomic_numbers_real=jnp.asarray(structure.atomic_numbers, dtype=jnp.int32),
        fermi_energy_ref_arr=jnp.asarray(float(structure.fermi_energy_ev), dtype=jnp.float64),
        lattice_angstrom=jnp.asarray(structure.lattice, dtype=jnp.float64),
        cart_coords_angstrom=jnp.asarray(structure.cart_coords, dtype=jnp.float64),
        lattice_bohr=jnp.asarray(lat_bohr, dtype=jnp.float64),
        graph=p_graph,
        e_ewald_ev=jnp.asarray(e_ewald, dtype=jnp.float64),
        omega_bohr3=jnp.asarray(omega, dtype=jnp.float64),
        dv_bohr3=jnp.asarray(dv, dtype=jnp.float64),
        s_onsite=jnp.asarray(s_on, dtype=jnp.float64),
        s_offsite=jnp.asarray(s_off, dtype=jnp.float64),
        h1e_onsite_ev=jnp.asarray(h1_on, dtype=jnp.float64),
        h1e_offsite_ev=jnp.asarray(h1_off, dtype=jnp.float64),
        k_frac=jnp.asarray(k_frac_np, dtype=jnp.float64),
        k_weights=jnp.asarray(k_weights_np, dtype=jnp.float64),
        phases_fwd=jnp.asarray(phases_fwd_np, dtype=jnp.complex128),
        chol_inv_sk=jnp.asarray(chol_inv_np, dtype=jnp.complex128),
        valid_orb_indices=jnp.asarray(valid_orb_idx_np, dtype=jnp.int32),
        basis_table=basis_table,
        vloc_full_ha=jnp.asarray(vloc_r, dtype=jnp.float64),
        g_cart_masked=jnp.asarray(g_cart_m, dtype=jnp.float64),
        coulomb_kernel=jnp.asarray(coul_k, dtype=jnp.float64),
        blk_grid_idx=jnp.asarray(blk_grid_idx, dtype=jnp.int32),
        blk_point_mask=jnp.asarray(blk_point_mask, dtype=jnp.float64),
        blk_img_centers_bohr=jnp.asarray(blk_img_centers, dtype=jnp.float64),
        blk_img_sp_idx=jnp.asarray(blk_img_sp, dtype=jnp.int32),
        blk_img_valid=jnp.asarray(blk_img_valid, dtype=bool),
        blk_pair_is_onsite=jnp.asarray(blk_pair_on, dtype=bool),
        blk_pair_is_offsite=jnp.asarray(blk_pair_off, dtype=bool),
        blk_pair_idx=jnp.asarray(blk_pair_idx, dtype=np.int32),
        rho_core_full_bohr3=(
            None if rho_core_r is None else jnp.asarray(rho_core_r, dtype=jnp.float64)
        ),
    )
