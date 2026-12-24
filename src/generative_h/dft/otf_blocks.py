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
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline
from scipy.special import erf

from generative_h.dft.density_matrix import (
    build_valid_orbital_indices,
    make_monkhorst_pack_kmesh,
)
from generative_h.dft.geometry_io import hash_basis_and_upf_maps, validate_dft_backend_options
from generative_h.dft.integrals import (
    _YLM_ALPHA_CACHE,
    compute_ewald_ion_energy_ev,
    real_ylm_quantum,
)
from generative_h.dft.orb_upf import (
    NormConservingUPF,
    NumericalOrbitalBasis,
    validate_pp_orb_maps,
)
from generative_h.dft.xc import (
    XCFunctionalName,
    lda_pw92_exc_density,
    lda_pw92_spin_exc_density,
    pbe_exc_density,
    pbe_spin_exc_density,
)
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    build_periodic_graph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.symmetry import _get_cg_step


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
    dr_by_sp: Array | None = None  # (N_sp,) float64 uniform radial step when available
    is_uniform_grid: bool = eqx.field(static=True, default=False)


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
                # Chunked GPU-accelerated spherical Bessel j0 transform
                gv_j = jnp.asarray(gv_nz, dtype=jnp.float64)
                r_j = jnp.asarray(r_sr, dtype=jnp.float64)
                w_j = jnp.asarray(w_sr, dtype=jnp.float64)
                chunk_g = 4096
                sr_chunks = []
                for g0 in range(0, len(gv_nz), chunk_g):
                    gr_c = gv_j[g0 : g0 + chunk_g, None] * r_j[None, :]
                    sinc_c = jnp.where(gr_c > 1e-30, jnp.sin(gr_c) / jnp.maximum(gr_c, 1e-30), 1.0)
                    sr_chunks.append(np.asarray((4.0 * math.pi / omega) * (sinc_c @ w_j)))
                sr_part = np.concatenate(sr_chunks, axis=0)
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
    c_arr = np.zeros((n_sp, max_shells, 4, max_int), dtype=np.float64)
    r0_arr = np.zeros((n_sp, max_shells), dtype=np.float64)
    sh_idx_arr = np.zeros((n_sp, d_orb), dtype=np.int32)
    ylm_idx_arr = np.zeros((n_sp, d_orb), dtype=np.int32)
    valid_arr = np.zeros((n_sp, d_orb), dtype=np.float64)

    dr_arr = np.zeros((n_sp,), dtype=np.float64)
    all_uniform = True
    for sp_i, z in enumerate(sp_tuple):
        bas = basis_map[z]
        rcut_arr[sp_i] = bas.rcut_bohr
        n_k = len(bas.r_grid_bohr)
        knots_arr[sp_i, :n_k] = bas.r_grid_bohr
        if n_k >= 2 and abs(float(bas.r_grid_bohr[0])) < 1e-12:
            diffs = np.diff(bas.r_grid_bohr)
            dr0 = float(diffs[0])
            if dr0 > 0.0 and float(np.max(np.abs(diffs - dr0))) < 1e-9 * dr0:
                dr_arr[sp_i] = dr0
            else:
                all_uniform = False
        else:
            all_uniform = False
        if n_k < max_knots:
            knots_arr[sp_i, n_k:] = bas.r_grid_bohr[-1]
        n_int_arr[sp_i] = n_k - 1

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
        dr_by_sp=jnp.asarray(dr_arr) if all_uniform else None,
        is_uniform_grid=all_uniform,
    )


def real_ylm_quantum_jax(lmax: int, r_vec: Array) -> Array:
    """Pure-JAX orthonormal real spherical harmonics matching `real_ylm_quantum` to `< 1e-15`.

    Uses register-resident closed-form polynomials for `l <= 3` (`s, p, d, f`) and falls back to
    CG recursion for higher angular momenta `l >= 4`.
    """
    r2 = jnp.sum(r_vec * r_vec, axis=-1, keepdims=True)
    z_hat = jnp.array([0.0, 0.0, 1.0], dtype=r_vec.dtype)
    safe_r = jnp.where(r2 > 1e-24, r_vec, z_hat)
    r_hat = safe_r / jnp.sqrt(jnp.sum(safe_r * safe_r, axis=-1, keepdims=True))
    x, y, z = r_hat[..., 0], r_hat[..., 1], r_hat[..., 2]

    c0 = 0.5 / math.sqrt(math.pi)
    y0 = jnp.full((*r_vec.shape[:-1], 1), c0, dtype=r_vec.dtype)
    if lmax == 0:
        return y0

    c1 = 0.5 * math.sqrt(3.0 / math.pi)
    y1 = jnp.stack([c1 * y, c1 * z, c1 * x], axis=-1)
    if lmax == 1:
        return jnp.concatenate([y0, y1], axis=-1)

    x2 = x * x
    y2_sq = y * y
    z2 = z * z
    c2_0 = 0.25 * math.sqrt(5.0 / math.pi)
    c2_1 = 0.5 * math.sqrt(15.0 / math.pi)
    c2_2 = 0.25 * math.sqrt(15.0 / math.pi)
    y2 = jnp.stack(
        [
            c2_1 * x * y,
            c2_1 * y * z,
            c2_0 * (2.0 * z2 - x2 - y2_sq),
            c2_1 * x * z,
            c2_2 * (x2 - y2_sq),
        ],
        axis=-1,
    )
    if lmax == 2:
        return jnp.concatenate([y0, y1, y2], axis=-1)

    c3_m3 = 0.25 * math.sqrt(35.0 / (2.0 * math.pi))
    c3_m2 = 0.5 * math.sqrt(105.0 / math.pi)
    c3_m1 = 0.25 * math.sqrt(21.0 / (2.0 * math.pi))
    c3_0 = 0.25 * math.sqrt(7.0 / math.pi)
    c3_p2 = 0.25 * math.sqrt(105.0 / math.pi)
    z4_xy = 4.0 * z2 - x2 - y2_sq
    y3 = jnp.stack(
        [
            c3_m3 * y * (3.0 * x2 - y2_sq),
            c3_m2 * x * y * z,
            c3_m1 * y * z4_xy,
            c3_0 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2_sq),
            c3_m1 * x * z4_xy,
            c3_p2 * z * (x2 - y2_sq),
            c3_m3 * x * (x2 - 3.0 * y2_sq),
        ],
        axis=-1,
    )
    if lmax == 3:
        return jnp.concatenate([y0, y1, y2, y3], axis=-1)

    if lmax not in _YLM_ALPHA_CACHE:
        _ = real_ylm_quantum(lmax, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))
    blocks = [y0, y1, y2, y3]
    y_prev = y3
    for deg in range(4, lmax + 1):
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
    use_uniform = bool(basis_table.is_uniform_grid and basis_table.dr_by_sp is not None)

    def _eval_single_image(
        r_k: Array,
        in_k: Array,
        ylm_k: Array,
        sp: Array,
    ) -> Array:
        n_int = basis_table.n_intervals_by_sp[sp]
        if use_uniform:
            assert basis_table.dr_by_sp is not None
            dr = basis_table.dr_by_sp[sp]
            idx = jnp.clip(jnp.floor(r_k / dr).astype(jnp.int32), 0, n_int - 1)
            dx = r_k - idx.astype(r_k.dtype) * dr
        else:
            knots = basis_table.knots_by_sp[sp]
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


def _enumerate_candidate_atom_images_np(
    all_shifts: np.ndarray,
    lat_bohr: np.ndarray,
    coords_bohr: np.ndarray,
    atom_sp: np.ndarray,
    atom_rcuts: np.ndarray,
    glob_min: np.ndarray,
    glob_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized periodic candidate atom-image filter matching `(shift, atom)` C-order."""
    n_sh = int(len(all_shifts))
    n_real = int(len(coords_bohr))
    if n_sh == 0 or n_real == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
        )
    sh_int = np.asarray(all_shifts, dtype=np.int32)
    sh_cart = sh_int.astype(np.float64) @ lat_bohr
    all_pos = (coords_bohr[None, :, :] + sh_cart[:, None, :]).reshape(-1, 3)
    all_rc = np.broadcast_to(atom_rcuts[None, :], (n_sh, n_real)).reshape(-1)
    keep = ~np.any(
        (all_pos < (glob_min[None, :] - all_rc[:, None]))
        | (all_pos > (glob_max[None, :] + all_rc[:, None])),
        axis=-1,
    )
    if not np.any(keep):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
        )
    all_ia = np.broadcast_to(np.arange(n_real, dtype=np.int32)[None, :], (n_sh, n_real)).reshape(-1)
    all_sp = np.broadcast_to(atom_sp[None, :], (n_sh, n_real)).reshape(-1)
    all_sh = np.broadcast_to(sh_int[:, None, :], (n_sh, n_real, 3)).reshape(-1, 3)
    return (
        np.ascontiguousarray(all_pos[keep], dtype=np.float64),
        np.ascontiguousarray(all_ia[keep], dtype=np.int32),
        np.ascontiguousarray(all_sp[keep], dtype=np.int32),
        np.ascontiguousarray(all_rc[keep], dtype=np.float64),
        np.ascontiguousarray(all_sh[keep], dtype=np.int32),
    )


def _lookup_periodic_graph_edges_np(
    padded_graph: PeriodicCrystalGraph,
    query_src: np.ndarray,
    query_dst: np.ndarray,
    query_shifts: np.ndarray,
) -> np.ndarray:
    """Vectorized sorted-key edge lookup `(src, dst, dq0, dq1, dq2) -> edge_idx` (`-1` if absent)."""
    n_q = int(query_src.shape[0])
    out = np.full((n_q,), -1, dtype=np.int32)
    if n_q == 0:
        return out

    em_np = np.asarray(padded_graph.edge_mask, dtype=bool)
    valid_e = np.nonzero(em_np)[0].astype(np.int32)
    if len(valid_e) == 0:
        return out

    src_v = np.asarray(padded_graph.edge_src, dtype=np.int64)[valid_e]
    dst_v = np.asarray(padded_graph.edge_dst, dtype=np.int64)[valid_e]
    sh_v = np.asarray(padded_graph.cell_shifts, dtype=np.int64)[valid_e]

    n_at = int(max(int(src_v.max()), int(dst_v.max()))) + 1
    s_min = sh_v.min(axis=0)
    s_max = sh_v.max(axis=0)
    r0 = int(s_max[0] - s_min[0]) + 1
    r1 = int(s_max[1] - s_min[1]) + 1
    r2 = int(s_max[2] - s_min[2]) + 1

    q_src = np.asarray(query_src, dtype=np.int64)
    q_dst = np.asarray(query_dst, dtype=np.int64)
    q_sh = np.asarray(query_shifts, dtype=np.int64)
    in_box = (
        (q_src >= 0)
        & (q_src < n_at)
        & (q_dst >= 0)
        & (q_dst < n_at)
        & (q_sh[:, 0] >= s_min[0])
        & (q_sh[:, 0] <= s_max[0])
        & (q_sh[:, 1] >= s_min[1])
        & (q_sh[:, 1] <= s_max[1])
        & (q_sh[:, 2] >= s_min[2])
        & (q_sh[:, 2] <= s_max[2])
    )
    q_sel = np.nonzero(in_box)[0]
    if len(q_sel) == 0:
        return out

    if n_at * n_at * r0 * r1 * r2 <= (1 << 62):
        e_keys = (
            (((src_v * n_at + dst_v) * r0 + (sh_v[:, 0] - s_min[0])) * r1 + (sh_v[:, 1] - s_min[1]))
            * r2
            + (sh_v[:, 2] - s_min[2])
        )
        q_keys = (
            (
                ((q_src[q_sel] * n_at + q_dst[q_sel]) * r0 + (q_sh[q_sel, 0] - s_min[0])) * r1
                + (q_sh[q_sel, 1] - s_min[1])
            )
            * r2
            + (q_sh[q_sel, 2] - s_min[2])
        )
    else:
        key_dt = np.dtype(
            [("i", "<i4"), ("j", "<i4"), ("x", "<i4"), ("y", "<i4"), ("z", "<i4")]
        )
        e_keys = np.empty(len(valid_e), dtype=key_dt)
        e_keys["i"], e_keys["j"] = src_v, dst_v
        e_keys["x"], e_keys["y"], e_keys["z"] = sh_v[:, 0], sh_v[:, 1], sh_v[:, 2]
        q_keys = np.empty(len(q_sel), dtype=key_dt)
        q_keys["i"], q_keys["j"] = q_src[q_sel], q_dst[q_sel]
        q_keys["x"], q_keys["y"], q_keys["z"] = q_sh[q_sel, 0], q_sh[q_sel, 1], q_sh[q_sel, 2]

    order = np.argsort(e_keys, kind="stable")
    sorted_keys = e_keys[order]
    sorted_e = valid_e[order]
    pos = np.searchsorted(sorted_keys, q_keys, side="right") - 1
    safe_pos = np.maximum(pos, 0)
    matched = (pos >= 0) & (sorted_keys[safe_pos] == q_keys)
    if np.any(matched):
        out[q_sel[matched]] = sorted_e[safe_pos[matched]]
    return out


def _fill_block_pair_tables_np(
    padded_graph: PeriodicCrystalGraph,
    blk_img_atom: np.ndarray,
    blk_img_shift: np.ndarray,
    blk_img_valid: np.ndarray,
    max_img_obs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Vectorized `(B, img_cap, img_cap)` onsite/offsite pair table construction."""
    n_blocks_pad, img_cap = blk_img_valid.shape
    blk_pair_on = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=bool)
    blk_pair_off = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=bool)
    blk_pair_idx = np.zeros((n_blocks_pad, img_cap, img_cap), dtype=np.int32)
    if n_blocks_pad == 0 or max_img_obs == 0:
        return blk_pair_on, blk_pair_off, blk_pair_idx, 0, 0

    m_trim = min(img_cap, int(max_img_obs))
    val_trim = blk_img_valid[:, :m_trim]
    b_idx, m1_idx, m2_idx = np.nonzero(val_trim[:, :, None] & val_trim[:, None, :])
    if len(b_idx) == 0:
        return blk_pair_on, blk_pair_off, blk_pair_idx, 0, 0

    i_at = blk_img_atom[b_idx, m1_idx]
    j_at = blk_img_atom[b_idx, m2_idx]
    dq = blk_img_shift[b_idx, m2_idx] - blk_img_shift[b_idx, m1_idx]

    # R2.3: Same atom in DIFFERENT unit cells (dq != 0) must NEVER map to onsite!
    is_on = (i_at == j_at) & (dq[:, 0] == 0) & (dq[:, 1] == 0) & (dq[:, 2] == 0)
    if np.any(is_on):
        on_b, on_m1, on_m2 = b_idx[is_on], m1_idx[is_on], m2_idx[is_on]
        blk_pair_on[on_b, on_m1, on_m2] = True
        blk_pair_idx[on_b, on_m1, on_m2] = i_at[is_on]

    off_cand = np.nonzero(~is_on)[0]
    matched_mask = is_on.copy()
    if len(off_cand) > 0:
        ee = _lookup_periodic_graph_edges_np(
            padded_graph, i_at[off_cand], j_at[off_cand], dq[off_cand]
        )
        hit = ee >= 0
        if np.any(hit):
            hit_sel = off_cand[hit]
            off_b, off_m1, off_m2 = b_idx[hit_sel], m1_idx[hit_sel], m2_idx[hit_sel]
            blk_pair_off[off_b, off_m1, off_m2] = True
            blk_pair_idx[off_b, off_m1, off_m2] = ee[hit]
            matched_mask[hit_sel] = True

    if np.any(matched_mask):
        per_blk = np.bincount(b_idx[matched_mask], minlength=n_blocks_pad)
        total_pairs_used = int(per_blk.sum())
        max_pairs_obs = int(per_blk.max())
    else:
        total_pairs_used = 0
        max_pairs_obs = 0
    return blk_pair_on, blk_pair_off, blk_pair_idx, total_pairs_used, max_pairs_obs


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
    cand_centers, cand_atoms, cand_sps, cand_rcuts, cand_shifts = (
        _enumerate_candidate_atom_images_np(
            all_shifts, lat_bohr, coords_bohr, atom_sp, atom_rcuts, glob_min, glob_max
        )
    )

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
    work_queue: deque[np.ndarray] = deque(g for g in initial_groups if len(g) > 0)

    while work_queue:
        grp = work_queue.popleft()
        if len(grp) > target_pts:
            subsplit_count += 1
            pts_g = act_cart[grp]
            ax_split = int(np.argmax(pts_g.max(axis=0) - pts_g.min(axis=0)))
            ord_ax = np.argsort(pts_g[:, ax_split], kind="stable")
            mid = len(grp) // 2
            work_queue.appendleft(grp[ord_ax[mid:]])
            work_queue.appendleft(grp[ord_ax[:mid]])
            continue

        imgs = _find_intersecting_images(grp)
        if len(imgs) > max_allowed_img:
            if len(grp) > 1:
                subsplit_count += 1
                pts_g = act_cart[grp]
                ax_split = int(np.argmax(pts_g.max(axis=0) - pts_g.min(axis=0)))
                ord_ax = np.argsort(pts_g[:, ax_split], kind="stable")
                mid = len(grp) // 2
                work_queue.appendleft(grp[ord_ax[mid:]])
                work_queue.appendleft(grp[ord_ax[:mid]])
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
    blk_img_atom = np.zeros((n_blocks_pad, img_cap), dtype=np.int32)
    blk_img_shift = np.zeros((n_blocks_pad, img_cap, 3), dtype=np.int32)

    total_img_used = 0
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
            blk_img_atom[bi, :m_b] = cand_atoms[imgs]
            blk_img_shift[bi, :m_b] = cand_shifts[imgs]

    (
        blk_pair_on,
        blk_pair_off,
        blk_pair_idx,
        total_pairs_used,
        max_pairs_obs,
    ) = _fill_block_pair_tables_np(
        padded_graph, blk_img_atom, blk_img_shift, blk_img_valid, max_img_obs
    )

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
    g_cart_j = jnp.asarray(g_cart, dtype=jnp.float64)
    sph_mask_j = jnp.asarray(sph_mask)
    vloc_g_tot = jnp.zeros((n1, n2, n3), dtype=jnp.complex128)
    has_any_nlcc = len(form_core_3d_by_z) > 0
    rho_core_g_tot = jnp.zeros((n1, n2, n3), dtype=jnp.complex128) if has_any_nlcc else None
    g_flat = g_cart_j.reshape(-1, 3)
    n_g_tot = int(g_flat.shape[0])
    for z in uniq_z:
        pos_z = jnp.asarray([coords_bohr[ia] for ia, za in enumerate(species_z) if za == z], dtype=jnp.float64)
        # Chunked structure factor on device: sum_a exp(-i G . R_a) with bounded VRAM
        n_at_z = int(pos_z.shape[0])
        at_chunk = max(1, min(n_at_z, 32))
        sf_flat = jnp.zeros((n_g_tot,), dtype=jnp.complex128)
        for a0 in range(0, n_at_z, at_chunk):
            sf_flat = sf_flat + jnp.sum(jnp.exp(-1.0j * (g_flat @ pos_z[a0 : a0 + at_chunk].T)), axis=-1)
        sf_z = sf_flat.reshape(n1, n2, n3)
        vloc_g_tot = vloc_g_tot + jnp.asarray(form_3d_by_z[z], dtype=jnp.float64) * sf_z
        if rho_core_g_tot is not None and z in form_core_3d_by_z:
            rho_core_g_tot = rho_core_g_tot + jnp.asarray(form_core_3d_by_z[z], dtype=jnp.float64) * sf_z

    vloc_r = np.asarray(jnp.real(jnp.fft.ifftn(vloc_g_tot * sph_mask_j) * float(n1 * n2 * n3)))
    if rho_core_g_tot is not None:
        rho_core_r = np.asarray(
            jnp.maximum(0.0, jnp.real(jnp.fft.ifftn(rho_core_g_tot * sph_mask_j) * float(n1 * n2 * n3)))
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


def _choose_otf_chunk_size(n_blocks: int, m_dim: int, max_chunk_bytes: int = 256 * 1024 * 1024) -> int:
    """Choose static block-vmap chunk size saturating GPU SMs within a bounded temporary VRAM budget."""
    bytes_per_blk = max(1, m_dim * m_dim * 8)
    target = max(1, min(32, max_chunk_bytes // bytes_per_blk))
    if n_blocks <= target:
        return max(1, n_blocks)
    # Prefer powers of 2 up to target for clean XLA vectorization
    c = 1
    while c * 2 <= target:
        c *= 2
    return c


def _pad_blocks_to_chunks(
    chunk_size: int,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    blk_pair_is_onsite: Array,
    blk_pair_is_offsite: Array,
    blk_pair_idx: Array,
    cached_phi_blocks: Array | None = None,
) -> tuple[int, tuple[Array, ...], Array | None]:
    """Pad leading block dimension to an exact multiple of `chunk_size` with zero-mask dummy blocks."""
    n_b = int(blk_grid_idx.shape[0])
    rem = (-n_b) % chunk_size
    arrays = (
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
    )
    if rem > 0:
        padded = []
        for arr in arrays:
            pad_w = [(0, rem)] + [(0, 0)] * (arr.ndim - 1)
            padded.append(jnp.pad(arr, pad_w, mode="constant", constant_values=0))
        arrays = tuple(padded)
        if cached_phi_blocks is not None:
            pad_w = [(0, rem)] + [(0, 0)] * (cached_phi_blocks.ndim - 1)
            cached_phi_blocks = jnp.pad(cached_phi_blocks, pad_w, mode="constant", constant_values=0.0)
    n_chunks = (n_b + rem) // chunk_size
    chunked = tuple(a.reshape((n_chunks, chunk_size, *a.shape[1:])) for a in arrays)
    if cached_phi_blocks is not None:
        cached_phi_blocks = cached_phi_blocks.reshape(
            (n_chunks, chunk_size, *cached_phi_blocks.shape[1:])
        )
    return n_chunks, chunked, cached_phi_blocks


def _eval_block_phi(
    lattice_bohr: Array,
    g_idx_b: Array,
    pt_mask_b: Array,
    centers_b: Array,
    sp_b: Array,
    valid_b: Array,
    basis_table: CompiledOrbitalBasisTable,
    grid_shape: tuple[int, int, int],
) -> Array:
    n1, n2, n3 = grid_shape
    i1 = g_idx_b // (n2 * n3)
    rem = g_idx_b % (n2 * n3)
    i2 = rem // n3
    i3 = rem % n3
    frac_b = jnp.stack(
        [
            i1.astype(lattice_bohr.dtype) / float(n1),
            i2.astype(lattice_bohr.dtype) / float(n2),
            i3.astype(lattice_bohr.dtype) / float(n3),
        ],
        axis=-1,
    )
    pts_bohr = frac_b @ lattice_bohr
    disp_b = pts_bohr[None, :, :] - centers_b[:, None, :]
    return evaluate_nao_orbitals_otf_jax(disp_b, sp_b, valid_b, pt_mask_b, basis_table)


@partial(jax.jit, static_argnames=("grid_shape",))
def precompute_otf_phi_blocks_jax(
    lattice_bohr: Array,
    blk_grid_idx: Array,
    blk_point_mask: Array,
    blk_img_centers_bohr: Array,
    blk_img_sp_idx: Array,
    blk_img_valid: Array,
    basis_table: CompiledOrbitalBasisTable,
    grid_shape: tuple[int, int, int],
) -> Array:
    """Precompute all block orbital matrices `Phi` of shape `(B, M_pad * D_orb, K_pad)` once on device."""
    n_b = int(blk_grid_idx.shape[0])
    m_dim = int(blk_img_centers_bohr.shape[1]) * basis_table.d_orb
    chunk_size = _choose_otf_chunk_size(n_b, m_dim)
    rem = (-n_b) % chunk_size

    def _pad_arr(a: Array) -> Array:
        if rem == 0:
            return a
        return jnp.pad(a, [(0, rem)] + [(0, 0)] * (a.ndim - 1), mode="constant", constant_values=0)

    n_chunks = (n_b + rem) // chunk_size
    xs = tuple(
        _pad_arr(a).reshape((n_chunks, chunk_size, *a.shape[1:]))
        for a in (blk_grid_idx, blk_point_mask, blk_img_centers_bohr, blk_img_sp_idx, blk_img_valid)
    )

    def _chunk_phi(carry: None, x_c: tuple[Array, ...]) -> tuple[None, Array]:
        g_c, pm_c, cen_c, sp_c, val_c = x_c
        phi_c = jax.vmap(
            lambda gi, pm, cn, sp, vl: _eval_block_phi(
                lattice_bohr, gi, pm, cn, sp, vl, basis_table, grid_shape
            )
        )(g_c, pm_c, cen_c, sp_c, val_c)
        return carry, phi_c

    _, phi_chunks = jax.lax.scan(_chunk_phi, None, xs)
    phi_all = phi_chunks.reshape((n_b + rem, *phi_chunks.shape[2:]))
    return phi_all[:n_b]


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
    *,
    cached_phi_blocks: Array | None = None,
) -> Array:
    """Compute 3D scalar electron density `n_full(r)` (`(N1, N2, N3)`) via batched block-vmap `lax.scan`."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3
    d_orb = basis_table.d_orb
    n_nodes_pad = int(rho_onsite.shape[0])
    n_edges_pad = int(rho_offsite.shape[0])
    n_b = int(blk_grid_idx.shape[0])
    m_pad = int(blk_img_centers_bohr.shape[1])
    chunk_size = _choose_otf_chunk_size(n_b, m_pad * d_orb)

    # Zero-padded tables eliminate index-0 aliasing during forward gather
    r_on_pad = jnp.concatenate([rho_onsite, jnp.zeros((1, d_orb, d_orb), dtype=rho_onsite.dtype)], axis=0)
    r_off_pad = jnp.concatenate([rho_offsite, jnp.zeros((1, d_orb, d_orb), dtype=rho_offsite.dtype)], axis=0)
    diag_idx = jnp.arange(m_pad, dtype=jnp.int32)

    _, chunked, phi_chunked = _pad_blocks_to_chunks(
        chunk_size,
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
        cached_phi_blocks=cached_phi_blocks,
    )

    def _single_block_density(
        g_idx_b: Array,
        pt_mask_b: Array,
        centers_b: Array,
        sp_b: Array,
        valid_b: Array,
        is_on_b: Array,
        is_off_b: Array,
        p_idx_b: Array,
        phi_override: Array | None,
    ) -> Array:
        if phi_override is None:
            phi_b = _eval_block_phi(
                lattice_bohr, g_idx_b, pt_mask_b, centers_b, sp_b, valid_b, basis_table, grid_shape
            )
        else:
            phi_b = phi_override

        # Gather off-site pairs from zero-padded table and inject on-site blocks strictly on diagonal m1==m2
        off_idx = jnp.where(is_off_b, p_idx_b, n_edges_pad)
        p_4d = r_off_pad[off_idx]  # (M_pad, M_pad, D, D)
        on_diag_mask = is_on_b[diag_idx, diag_idx]
        on_diag_idx = jnp.where(on_diag_mask, p_idx_b[diag_idx, diag_idx], n_nodes_pad)
        p_4d = p_4d.at[diag_idx, diag_idx].add(r_on_pad[on_diag_idx])
        p_mat = p_4d.transpose(0, 2, 1, 3).reshape(m_pad * d_orb, m_pad * d_orb)

        return jnp.sum(phi_b * (p_mat @ phi_b), axis=0) * pt_mask_b

    if phi_chunked is None:
        def _scan_body(carry: None, x_c: tuple[Array, ...]) -> tuple[None, Array]:
            n_c = jax.vmap(lambda *args: _single_block_density(*args, None))(*x_c)
            return carry, n_c

        _, n_chunks = jax.lax.scan(_scan_body, None, chunked)
    else:
        def _scan_body_cached(carry: None, x_c: tuple[tuple[Array, ...], Array]) -> tuple[None, Array]:
            blk_args, phi_c = x_c
            n_c = jax.vmap(_single_block_density)(*blk_args, phi_c)
            return carry, n_c

        _, n_chunks = jax.lax.scan(_scan_body_cached, None, (chunked, phi_chunked))

    n_blocks = n_chunks.reshape((-1, blk_grid_idx.shape[1]))[:n_b]
    n_full = (
        jnp.zeros((n_grid_tot,), dtype=rho_onsite.dtype)
        .at[blk_grid_idx.reshape(-1)]
        .add(n_blocks.reshape(-1))
        .reshape(n1, n2, n3)
    )
    return n_full


def _assemble_otf_fock_from_vks_jax(
    v_ks_full_ev: Array,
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
    n_nodes_pad: int,
    n_edges_pad: int,
    grid_shape: tuple[int, int, int],
    *,
    cached_phi_blocks: Array | None = None,
) -> tuple[Array, Array]:
    """Zero-contention analytical Fock projection `H_pot = sum_b Phi_b diag(V_KS) Phi_b^T`.

    Eliminates GPU FP64 `atomicAdd` serialization on index 0 by:
      1. Projecting on-site blocks strictly on the `m1 == m2` diagonal (`M_pad` entries vs `M_pad^2`),
      2. Spreading masked-out dummy writes across 64/1024 private trash bins (zero cache-line contention),
      3. Processing `chunk_size` blocks in parallel via `jax.vmap` inside `lax.scan`.
    """
    d_orb = basis_table.d_orb
    n_b = int(blk_grid_idx.shape[0])
    m_pad = int(blk_img_centers_bohr.shape[1])
    chunk_size = _choose_otf_chunk_size(n_b, m_pad * d_orb)
    v_flat = v_ks_full_ev.reshape(-1)
    diag_idx = jnp.arange(m_pad, dtype=jnp.int32)

    n_on_trash = 64
    n_off_trash = 1024
    on_trash_idx = n_nodes_pad + (jnp.arange(m_pad, dtype=jnp.int32) & (n_on_trash - 1))
    m1_g = jnp.arange(m_pad, dtype=jnp.int32)[:, None]
    m2_g = jnp.arange(m_pad, dtype=jnp.int32)[None, :]
    off_trash_idx = n_edges_pad + (((m1_g * 31) + (m2_g * 17)) & (n_off_trash - 1))

    _, chunked, phi_chunked = _pad_blocks_to_chunks(
        chunk_size,
        blk_grid_idx,
        blk_point_mask,
        blk_img_centers_bohr,
        blk_img_sp_idx,
        blk_img_valid,
        blk_pair_is_onsite,
        blk_pair_is_offsite,
        blk_pair_idx,
        cached_phi_blocks=cached_phi_blocks,
    )

    def _single_block_h(
        g_idx_b: Array,
        pt_mask_b: Array,
        centers_b: Array,
        sp_b: Array,
        valid_b: Array,
        is_on_b: Array,
        is_off_b: Array,
        p_idx_b: Array,
        phi_override: Array | None,
    ) -> tuple[Array, Array, Array, Array]:
        if phi_override is None:
            phi_b = _eval_block_phi(
                lattice_bohr, g_idx_b, pt_mask_b, centers_b, sp_b, valid_b, basis_table, grid_shape
            )
        else:
            phi_b = phi_override

        v_b = v_flat[g_idx_b] * pt_mask_b  # (K_pad,)
        wphi_b = phi_b * v_b[None, :]  # (M*D, K_pad)
        # Single batched FP64 GEMM per block: (M*D, K) @ (K, M*D) -> (M, D, M, D)
        h_mat = (wphi_b @ phi_b.T).reshape(m_pad, d_orb, m_pad, d_orb).transpose(0, 2, 1, 3)

        # On-site diagonal only (M_pad, D, D)
        on_mask_d = is_on_b[diag_idx, diag_idx]
        h_on_b = jnp.where(on_mask_d[:, None, None], h_mat[diag_idx, diag_idx], 0.0)
        idx_on_b = jnp.where(on_mask_d, p_idx_b[diag_idx, diag_idx], on_trash_idx)

        # Off-site valid pairs (M_pad, M_pad, D, D) with conflict-free trash bins
        h_off_b = jnp.where(is_off_b[:, :, None, None], h_mat, 0.0)
        idx_off_b = jnp.where(is_off_b, p_idx_b, off_trash_idx)
        return h_on_b, idx_on_b, h_off_b, idx_off_b

    init_on = jnp.zeros((n_nodes_pad + n_on_trash, d_orb, d_orb), dtype=v_ks_full_ev.dtype)
    init_off = jnp.zeros((n_edges_pad + n_off_trash, d_orb, d_orb), dtype=v_ks_full_ev.dtype)

    if phi_chunked is None:
        def _scan_fock(carry: tuple[Array, Array], x_c: tuple[Array, ...]) -> tuple[tuple[Array, Array], None]:
            acc_on, acc_off = carry
            h_on_c, idx_on_c, h_off_c, idx_off_c = jax.vmap(
                lambda *args: _single_block_h(*args, None)
            )(*x_c)
            acc_on = acc_on.at[idx_on_c.reshape(-1)].add(h_on_c.reshape(-1, d_orb, d_orb))
            acc_off = acc_off.at[idx_off_c.reshape(-1)].add(h_off_c.reshape(-1, d_orb, d_orb))
            return (acc_on, acc_off), None

        (tot_on, tot_off), _ = jax.lax.scan(_scan_fock, (init_on, init_off), chunked)
    else:
        def _scan_fock_cached(
            carry: tuple[Array, Array], x_c: tuple[tuple[Array, ...], Array]
        ) -> tuple[tuple[Array, Array], None]:
            acc_on, acc_off = carry
            blk_args, phi_c = x_c
            h_on_c, idx_on_c, h_off_c, idx_off_c = jax.vmap(_single_block_h)(*blk_args, phi_c)
            acc_on = acc_on.at[idx_on_c.reshape(-1)].add(h_on_c.reshape(-1, d_orb, d_orb))
            acc_off = acc_off.at[idx_off_c.reshape(-1)].add(h_off_c.reshape(-1, d_orb, d_orb))
            return (acc_on, acc_off), None

        (tot_on, tot_off), _ = jax.lax.scan(_scan_fock_cached, (init_on, init_off), (chunked, phi_chunked))

    return tot_on[:n_nodes_pad], tot_off[:n_edges_pad]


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


def ks_hartree_and_xc_spin_ev(
    n_up_full: Array,
    n_dn_full: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array]:
    """Collinear spin-polarized 3D-FFT Hartree and XC energies `(e_hartree_ev, e_xc_ev)`.

    Hartree uses total valence density `n_tot = n_up_full + n_dn_full`, while XC splits any
    unpolarized NLCC core density equally (`0.5 * rho_core_full`) between spin channels.
    """
    n1, n2, n3 = n_up_full.shape
    n_grid_tot = n1 * n2 * n3

    n_tot_val = n_up_full + n_dn_full
    fft_ntot = jnp.fft.fftn(n_tot_val)
    n_g = fft_ntot / float(n_grid_tot)
    e_hartree_ha = 0.5 * omega_bohr3 * jnp.sum(coulomb_kernel * (jnp.abs(n_g) ** 2))

    if rho_core_full is None:
        n_xc_up = n_up_full
        n_xc_dn = n_dn_full
    else:
        half_core = 0.5 * rho_core_full
        n_xc_up = n_up_full + half_core
        n_xc_dn = n_dn_full + half_core

    if xc_functional == "PBE":
        fft_up = jnp.fft.fftn(n_xc_up)
        fft_dn = jnp.fft.fftn(n_xc_dn)
        gu_x = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 0] * fft_up))
        gu_y = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 1] * fft_up))
        gu_z = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 2] * fft_up))
        gd_x = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 0] * fft_dn))
        gd_y = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 1] * fft_dn))
        gd_z = jnp.real(jnp.fft.ifftn(1.0j * g_cart_masked[..., 2] * fft_dn))
        sigma_uu = (gu_x**2) + (gu_y**2) + (gu_z**2)
        sigma_dd = (gd_x**2) + (gd_y**2) + (gd_z**2)
        sigma_tot = ((gu_x + gd_x) ** 2) + ((gu_y + gd_y) ** 2) + ((gu_z + gd_z) ** 2)
        e_xc_ha = dv_bohr3 * jnp.sum(
            pbe_spin_exc_density(n_xc_up, n_xc_dn, sigma_uu, sigma_dd, sigma_tot)
        )
    else:
        e_xc_ha = dv_bohr3 * jnp.sum(lda_pw92_spin_exc_density(n_xc_up, n_xc_dn))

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


def _pot_energy_total_ev(
    n_full: Array,
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    xc_functional: XCFunctionalName,
    rho_core_full: Array | None,
) -> Array:
    e_loc, e_h, e_xc = ks_grid_potential_terms_ev(
        n_full,
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_loc + e_h + e_xc


_POT_VAL_AND_GRAD = jax.value_and_grad(_pot_energy_total_ev, argnums=0)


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
    cached_phi_blocks: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Evaluate `(e_total_ev, h_ks_onsite_ev, h_ks_offsite_ev)` via zero-contention analytical Fock projection."""
    validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite.dtype)
    e_1e_ev = jnp.sum(rho_onsite * h1e_onsite_ev) + jnp.sum(rho_offsite * h1e_offsite_ev)
    n_full = evaluate_otf_grid_density_jax(
        rho_onsite,
        rho_offsite,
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
        cached_phi_blocks=cached_phi_blocks,
    )
    e_pot_ev, v_ks_full_ev = _POT_VAL_AND_GRAD(
        n_full,
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full,
    )
    h_pot_on, h_pot_off = _assemble_otf_fock_from_vks_jax(
        v_ks_full_ev,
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
        int(rho_onsite.shape[0]),
        int(rho_offsite.shape[0]),
        grid_shape,
        cached_phi_blocks=cached_phi_blocks,
    )
    h_on_raw = h1e_onsite_ev + h_pot_on
    h_off_raw = h1e_offsite_ev + h_pot_off
    node_m = node_mask[:, None, None].astype(h_on_raw.dtype)
    edge_m = edge_mask[:, None, None].astype(h_off_raw.dtype)
    h_on = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2)) * node_m
    h_off_conj = jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2)
    h_off = 0.5 * (h_off_raw + h_off_conj) * edge_m
    return e_1e_ev + e_pot_ev + e_ewald_ev, h_on, h_off


_JIT_OTF_FOCK_TENSORS = jax.jit(
    evaluate_otf_energy_and_fock_tensors,
    static_argnames=("grid_shape", "xc_functional"),
)


def _pot_energy_spin_total_ev(
    n_spin_pair: tuple[Array, Array],
    vloc_full_ha: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    xc_functional: XCFunctionalName,
    rho_core_full: Array | None,
) -> Array:
    n_up_full, n_dn_full = n_spin_pair
    e_loc = dv_bohr3 * jnp.sum((n_up_full + n_dn_full) * vloc_full_ha) * HARTREE_TO_EV
    e_h, e_xc = ks_hartree_and_xc_spin_ev(
        n_up_full,
        n_dn_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_loc + e_h + e_xc


_POT_SPIN_VAL_AND_GRAD = jax.value_and_grad(_pot_energy_spin_total_ev, argnums=0)


def evaluate_otf_energy_and_fock_spin_tensors(
    rho_onsite_spin: Array,  # (2, N_nodes_pad, D, D)
    rho_offsite_spin: Array,  # (2, N_edges_pad, D, D)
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
    cached_phi_blocks: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Collinear spin-polarized OTF `(e_total_ev, h_ks_onsite_spin_ev, h_ks_offsite_spin_ev)`."""
    validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite_spin.dtype)
    rho_on_tot = rho_onsite_spin[0] + rho_onsite_spin[1]
    rho_off_tot = rho_offsite_spin[0] + rho_offsite_spin[1]
    e_1e_ev = jnp.sum(rho_on_tot * h1e_onsite_ev) + jnp.sum(rho_off_tot * h1e_offsite_ev)

    def _grid_n(r_on: Array, r_off: Array) -> Array:
        return evaluate_otf_grid_density_jax(
            r_on,
            r_off,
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
            cached_phi_blocks=cached_phi_blocks,
        )

    n_up_full = _grid_n(rho_onsite_spin[0], rho_offsite_spin[0])
    n_dn_full = _grid_n(rho_onsite_spin[1], rho_offsite_spin[1])

    e_pot_ev, (v_up_ev, v_dn_ev) = _POT_SPIN_VAL_AND_GRAD(
        (n_up_full, n_dn_full),
        vloc_full_ha,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full,
    )

    n_nodes_pad = int(rho_onsite_spin.shape[1])
    n_edges_pad = int(rho_offsite_spin.shape[1])
    node_m = node_mask[:, None, None].astype(h1e_onsite_ev.dtype)
    edge_m = edge_mask[:, None, None].astype(h1e_offsite_ev.dtype)

    def _proj_spin(v_s: Array) -> tuple[Array, Array]:
        h_pot_on, h_pot_off = _assemble_otf_fock_from_vks_jax(
            v_s,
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
            n_nodes_pad,
            n_edges_pad,
            grid_shape,
            cached_phi_blocks=cached_phi_blocks,
        )
        h_on_raw = h1e_onsite_ev + h_pot_on
        h_off_raw = h1e_offsite_ev + h_pot_off
        h_on = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2)) * node_m
        h_off_conj = jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2)
        h_off = 0.5 * (h_off_raw + h_off_conj) * edge_m
        return h_on, h_off

    h_on_up, h_off_up = _proj_spin(v_up_ev)
    h_on_dn, h_off_dn = _proj_spin(v_dn_ev)
    return (
        e_1e_ev + e_pot_ev + e_ewald_ev,
        jnp.stack([h_on_up, h_on_dn], axis=0),
        jnp.stack([h_off_up, h_off_dn], axis=0),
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
    verify_pp_orb_match: bool = True,
    lr_k_cutoff: float | None = None,
    max_k_pad: int | None = None,
    net_charge: float | None = None,
) -> PeriodicOTFContext:
    """Prepare a single `PeriodicOTFContext` directly from geometry without ever building dense `psi_grid`."""
    from generative_h.dft.ks_engine import _choose_fft_grid_shape, _pad_periodic_graph_fast_np

    validate_dft_backend_options("otf", xc_functional="PBE", dtype=jnp.float64)
    if verify_pp_orb_match:
        uniq_z = sorted({int(z) for z in structure.atomic_numbers})
        validate_pp_orb_maps(basis_map, upf_map, species=uniq_z)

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

    p_graph = _pad_periodic_graph_fast_np(
        graph_unpadded,
        nodes_pad,
        edges_pad,
        cutoff_angstrom,
        lr_k_cutoff=lr_k_cutoff,
        max_k=max_k_pad,
    )
    from generative_h.dft.ad_forces import (
        assemble_bloch_overlap_chol_inv_np,
        compute_one_electron_matrices_cached_np,
    )

    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices_cached_np(
        structure, p_graph, basis_map, upf_map
    )
    if lr_k_cutoff is not None:
        p_graph = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            p_graph,
            (jnp.asarray(s_on, dtype=jnp.float64), jnp.asarray(s_off, dtype=jnp.float64)),
            is_leaf=lambda x: x is None,
        )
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
    valid_orb_idx_np = build_valid_orbital_indices(structure.atomic_numbers, basis_map, d_max)
    chol_inv_np = assemble_bloch_overlap_chol_inv_np(
        s_on, s_off, phases_fwd_np, src_e, dst_e, emask_e, valid_orb_idx_np, n_real, d_max
    )
    z_ion_tot = sum(float(upf_map[int(z)].z_valence) for z in structure.atomic_numbers)
    q_net = float(structure.net_charge if net_charge is None else net_charge)
    n_elec = z_ion_tot - q_net
    max_elec_cap = 2.0 * float(valid_orb_idx_np.shape[0])
    if not (0.0 < n_elec <= max_elec_cap):
        raise ValueError(
            f"Invalid net_charge={q_net} for {name}: yields n_electrons={n_elec} "
            f"(neutral Z_ion={z_ion_tot}, basis capacity={max_elec_cap})."
        )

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
