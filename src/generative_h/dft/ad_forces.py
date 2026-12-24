"""Pure-JAX Coordinate-Differentiable (`C^2`-Smooth) Periodic NAO Integrals, Hellmann-Feynman +
Pulay Nuclear Forces, Matrix-Free JAX-DFPT Force Constants, and ML-Hamiltonian Variational /
Jacobian AD Engine.

Designed for periodic-table-wide multi-element crystals (`Z = 1..118`) with arbitrary angular
momentum shells (`s, p, d, f, ...`), heterogeneous per-species orbital dimensions, optional
UPF nonlinear core corrections (`NLCC`), zero HLO constant-inlining (`eqx.Module` PyTrees with
top-level `eqx.filter_jit`), and `O(N_prim)` translational JVP reduction.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erf

from generative_h.dft.density_matrix import (
    SmearingType,
    _find_fermi_level_bisection,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    build_valid_orbital_indices,
    make_monkhorst_pack_kmesh,
    normalize_smearing_type,
    smearing_occ_deriv_entropy_jax,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.integrals import (
    _YLM_ALPHA_CACHE,
    _hankel_transforms_orb,
    _hankel_transforms_upf_beta,
    get_real_gaunt_table,
    real_ylm_quantum,
)
from generative_h.dft.ks_engine import (
    SCFResult,
    _choose_fft_grid_shape,
    _pad_periodic_graph_fast_np,
    build_label_free_atomic_density,
)
from generative_h.dft.orb_upf import (
    NormConservingUPF,
    NumericalOrbitalBasis,
    validate_pp_orb_maps,
)
from generative_h.dft.otf_blocks import (
    OTFBlockConfig,
    compute_active_grid_indices,
    ks_hartree_and_xc_ev,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from generative_h.model import GenerativeHModel
from generative_h.symmetry import PHYS_TO_E3NN, _get_cg_step

# ---------------------------------------------------------------------------
# 1. Singularity-Free Regular Solid Harmonics & Reduced C^2 Radial Splines
# ---------------------------------------------------------------------------


def regular_solid_harmonics_jax(lmax: int, r_vec: Array) -> Array:
    """Evaluate regular solid harmonics `R_{lm}(r) = r^l Y_{lm}(r_hat)` for `l = 0..lmax`.

    Uses pure homogeneous polynomial Clebsch-Gordan recursion directly on Cartesian `(x, y, z)`
    without `sqrt` or `1/r` normalization, guaranteeing `C^infty` differentiability to all orders
    everywhere in `R^3` including `r = (0, 0, 0)` across arbitrary angular momenta `l >= 0`.
    """
    if lmax not in _YLM_ALPHA_CACHE:
        _ = real_ylm_quantum(lmax, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))

    r0 = jnp.full((*r_vec.shape[:-1], 1), 1.0 / math.sqrt(4.0 * math.pi), dtype=r_vec.dtype)
    if lmax == 0:
        return r0

    c_mat = jnp.asarray(PHYS_TO_E3NN, dtype=r_vec.dtype)
    r1 = (r_vec @ c_mat.T) * _YLM_ALPHA_CACHE[1]
    blocks = [r0, r1]
    r_prev = r1
    for deg in range(2, lmax + 1):
        cg = jnp.asarray(_get_cg_step(deg), dtype=r_vec.dtype)
        r_curr = _YLM_ALPHA_CACHE[deg] * jnp.einsum("...i,...a,iam->...m", r_prev, r1, cg)
        blocks.append(r_curr)
        r_prev = r_curr
    return jnp.concatenate(blocks, axis=-1)


def _double_factorial_odd(two_l_plus_1: int) -> float:
    acc = 1.0
    for v in range(1, two_l_plus_1 + 1, 2):
        acc *= float(v)
    return acc


def _fit_reduced_radial_spline(
    r_grid: np.ndarray,
    values: np.ndarray,
    degree_l: int,
    *,
    exact_r0: float | None = None,
) -> CubicSpline:
    """Fit clamped (`u'(0) = 0`) cubic spline to reduced radial function `u(r) = values(r) / r^L`."""
    u = np.zeros_like(values, dtype=np.float64)
    if degree_l == 0:
        u[:] = values
        if exact_r0 is not None:
            u[0] = float(exact_r0)
    else:
        nz = r_grid > 0.0
        u[nz] = values[nz] / (r_grid[nz] ** degree_l)
        if exact_r0 is not None:
            u[0] = float(exact_r0)
        elif len(r_grid) >= 3 and r_grid[0] == 0.0:
            r1_sq = r_grid[1] * r_grid[1]
            r2_sq = r_grid[2] * r_grid[2]
            u[0] = (r2_sq * u[1] - r1_sq * u[2]) / max(r2_sq - r1_sq, 1e-30)
        elif len(r_grid) >= 2:
            u[0] = u[1]
    return CubicSpline(r_grid, u, bc_type=((1, 0.0), "not-a-knot"), extrapolate=False)


def eval_reduced_spline_c2_jax(
    r2: Array,
    knots: Array,
    n_intervals: int | Array,
    spline_c: Array,
    rcut: float | Array,
) -> Array:
    """Evaluate clamped (`u'(0) = 0`) cubic spline `u(sqrt(r2))` with `C^2` smoothness at `r2 = 0`."""
    near_zero = r2 < 1.0e-20
    safe_r2 = jnp.where(near_zero, jnp.ones_like(r2), r2)
    r = jnp.where(near_zero, jnp.zeros_like(r2), jnp.sqrt(safe_r2))
    inside = r2 < (rcut * rcut)

    flat_r = r.reshape(-1)
    flat_r2 = r2.reshape(-1)
    flat_nz = near_zero.reshape(-1)
    flat_in = inside.reshape(-1)

    idx = jnp.clip(jnp.searchsorted(knots, flat_r, side="right") - 1, 0, n_intervals - 1)
    dx = flat_r - knots[idx]
    c_sel = jnp.take(spline_c, idx, axis=-1)  # (N_chan, 4, N_pts)
    poly_gen = (
        ((c_sel[:, 0, :] * dx[None, :] + c_sel[:, 1, :]) * dx[None, :] + c_sel[:, 2, :])
        * dx[None, :]
        + c_sel[:, 3, :]
    )
    c3_0 = spline_c[:, 3, 0:1]
    c1_0 = spline_c[:, 1, 0:1]
    poly_origin = c3_0 + c1_0 * flat_r2[None, :]

    vals = jnp.where(flat_nz[None, :], poly_origin, poly_gen)
    vals = jnp.where(flat_in[None, :], vals, 0.0)
    return vals.T.reshape(*r2.shape, spline_c.shape[0])


# ---------------------------------------------------------------------------
# 2. Pure-JAX PyTree Two-Center (`S`, `T`) & Three-Center (`V_NL`) Engine
# ---------------------------------------------------------------------------


class _TwoCenterPairTable(eqx.Module):
    """PyTree compiled spline + Gaunt data for one `(species_a, species_b)` two-center integral."""

    la_max: int = eqx.field(static=True)
    lb_max: int = eqx.field(static=True)
    l_tot_max: int = eqx.field(static=True)
    da: int = eqx.field(static=True)
    db: int = eqx.field(static=True)
    rcut_sum_bohr: float = eqx.field(static=True)
    n_intervals: int = eqx.field(static=True)
    active_big_ls: tuple[int, ...] = eqx.field(static=True)
    knots_bohr: Array
    spline_c: Array
    chan_idx_active: tuple[Array, ...]
    chan_mask_active: tuple[Array, ...]
    orb_to_shell_a: Array
    orb_to_shell_b: Array
    gaunt_active: tuple[Array, ...]


_TWO_CENTER_TABLE_CACHE: dict[tuple, _TwoCenterPairTable] = {}


_JL_MATRIX_CACHE: dict[tuple, list[Array]] = {}
_SPLINE_DISK_CACHE_DIR: Path | None = None


def enable_two_center_spline_cache(cache_dir: str | Path) -> Path:
    """Enable content-hashed disk persistence for two-center Hankel spline tables."""
    global _SPLINE_DISK_CACHE_DIR
    cdir = Path(cache_dir).expanduser().resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    _SPLINE_DISK_CACHE_DIR = cdir
    os.environ["GENERATIVE_H_SPLINE_CACHE_DIR"] = str(cdir)
    return cdir


def _get_spline_disk_cache_dir() -> Path | None:
    global _SPLINE_DISK_CACHE_DIR
    if _SPLINE_DISK_CACHE_DIR is not None:
        return _SPLINE_DISK_CACHE_DIR
    env_dir = os.environ.get("GENERATIVE_H_SPLINE_CACHE_DIR")
    if env_dir:
        cdir = Path(env_dir).expanduser().resolve()
        cdir.mkdir(parents=True, exist_ok=True)
        _SPLINE_DISK_CACHE_DIR = cdir
        return cdir
    return None


def _spline_disk_cache_path(full_tag: tuple) -> Path | None:
    cdir = _get_spline_disk_cache_dir()
    if cdir is None:
        return None
    h = hashlib.sha256()
    for item in full_tag:
        if isinstance(item, bytes):
            h.update(item)
        else:
            h.update(repr(item).encode("utf-8"))
        h.update(b"|")
    return cdir / f"t2c_{h.hexdigest()[:24]}.npz"


def _load_two_center_table_npz(path: Path) -> _TwoCenterPairTable | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            meta = d["meta"]
            active_ls = tuple(int(x) for x in d["active_big_ls"].tolist())
            c_idx_act = tuple(jnp.asarray(d[f"c_idx_{i}"]) for i in range(len(active_ls)))
            c_mask_act = tuple(jnp.asarray(d[f"c_mask_{i}"]) for i in range(len(active_ls)))
            gaunt_act = tuple(jnp.asarray(d[f"gaunt_{i}"]) for i in range(len(active_ls)))
            return _TwoCenterPairTable(
                la_max=int(meta[0]),
                lb_max=int(meta[1]),
                l_tot_max=int(meta[2]),
                da=int(meta[3]),
                db=int(meta[4]),
                rcut_sum_bohr=float(d["rcut_sum_bohr"][0]),
                n_intervals=int(meta[5]),
                active_big_ls=active_ls,
                knots_bohr=jnp.asarray(d["knots_bohr"]),
                spline_c=jnp.asarray(d["spline_c"]),
                chan_idx_active=c_idx_act,
                chan_mask_active=c_mask_act,
                orb_to_shell_a=jnp.asarray(d["orb_to_shell_a"]),
                orb_to_shell_b=jnp.asarray(d["orb_to_shell_b"]),
                gaunt_active=gaunt_act,
            )
    except Exception:
        return None


def _save_two_center_table_npz(path: Path, tbl: _TwoCenterPairTable) -> None:
    try:
        payload: dict[str, np.ndarray] = {
            "meta": np.array(
                [tbl.la_max, tbl.lb_max, tbl.l_tot_max, tbl.da, tbl.db, tbl.n_intervals],
                dtype=np.int64,
            ),
            "rcut_sum_bohr": np.array([tbl.rcut_sum_bohr], dtype=np.float64),
            "active_big_ls": np.array(tbl.active_big_ls, dtype=np.int32),
            "knots_bohr": np.asarray(tbl.knots_bohr, dtype=np.float64),
            "spline_c": np.asarray(tbl.spline_c, dtype=np.float64),
            "orb_to_shell_a": np.asarray(tbl.orb_to_shell_a, dtype=np.int32),
            "orb_to_shell_b": np.asarray(tbl.orb_to_shell_b, dtype=np.int32),
        }
        for i in range(len(tbl.active_big_ls)):
            payload[f"c_idx_{i}"] = np.asarray(tbl.chan_idx_active[i], dtype=np.int32)
            payload[f"c_mask_{i}"] = np.asarray(tbl.chan_mask_active[i], dtype=np.float64)
            payload[f"gaunt_{i}"] = np.asarray(tbl.gaunt_active[i], dtype=np.float64)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, path)
    except Exception:
        pass


def _spherical_jn_jax_all(lmax: int, x: Array) -> list[Array]:
    """Exact GPU-vectorized `[j_0(x), ..., j_lmax(x)]` matching SciPy to `< 1e-13` for all `x >= 0`."""
    x_safe = jnp.where(x > 1e-8, x, 1.0)
    inv_x = 1.0 / x_safe
    sin_x = jnp.sin(x_safe)
    cos_x = jnp.cos(x_safe)

    j0_large = sin_x * inv_x
    j1_large = (sin_x * inv_x - cos_x) * inv_x
    x2 = x * x

    def _small_jl(l_val: int) -> Array:
        denom = 1.0
        for m in range(1, 2 * l_val + 2, 2):
            denom *= float(m)
        term = jnp.ones_like(x) / denom
        acc = term
        for k in range(1, 13):
            term = -term * (0.5 * x2) / (float(k) * float(2 * l_val + 2 * k + 1))
            acc = acc + term
        return (x**l_val) * acc

    out_large = [j0_large]
    if lmax >= 1:
        out_large.append(j1_large)
    for l_val in range(1, lmax):
        out_large.append((2.0 * l_val + 1.0) * inv_x * out_large[l_val] - out_large[l_val - 1])

    res: list[Array] = []
    for l_val in range(lmax + 1):
        thresh = max(0.5, 1.0 * float(l_val))
        res.append(jnp.where(x < thresh, _small_jl(l_val), out_large[l_val]))
    return res


@partial(jax.jit, static_argnames=("lmax",))
def _compute_jl_grid_jit(lmax: int, r_tab: Array, k_grid: Array) -> list[Array]:
    rk = r_tab[:, None] * k_grid[None, :]
    return _spherical_jn_jax_all(lmax, rk)


def _get_cached_jl_grid_jax(
    r_tab: np.ndarray,
    k_grid: np.ndarray,
    l_tot_max: int,
) -> list[Array]:
    key = (len(r_tab), round(float(r_tab[-1]), 8), len(k_grid), round(float(k_grid[-1]), 8))
    cached = _JL_MATRIX_CACHE.get(key)
    if cached is not None and len(cached) > l_tot_max:
        return cached[: l_tot_max + 1]
    jl_list = _compute_jl_grid_jit(
        l_tot_max,
        jnp.asarray(r_tab, dtype=jnp.float64),
        jnp.asarray(k_grid, dtype=jnp.float64),
    )
    _JL_MATRIX_CACHE[key] = jl_list
    return jl_list


def _compile_two_center_pair_table(
    ls_a: tuple[int, ...],
    fk_a: list[np.ndarray],
    ls_b: tuple[int, ...],
    fk_b: list[np.ndarray],
    k_grid: np.ndarray,
    rcut_sum_bohr: float,
    *,
    kinetic: bool = False,
    dr_table: float = 0.025,
    cache_tag: tuple | None = None,
) -> _TwoCenterPairTable:
    if cache_tag is not None:
        h_a = hashlib.blake2b(digest_size=12)
        for arr in fk_a:
            h_a.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        h_b = hashlib.blake2b(digest_size=12)
        for arr in fk_b:
            h_b.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        full_tag = (
            *cache_tag,
            ls_a,
            ls_b,
            bool(kinetic),
            round(float(rcut_sum_bohr), 8),
            round(float(dr_table), 6),
            h_a.digest(),
            h_b.digest(),
        )
        if full_tag in _TWO_CENTER_TABLE_CACHE:
            return _TWO_CENTER_TABLE_CACHE[full_tag]
        disk_path = _spline_disk_cache_path(full_tag)
        if disk_path is not None:
            disk_tbl = _load_two_center_table_npz(disk_path)
            if disk_tbl is not None:
                _TWO_CENTER_TABLE_CACHE[full_tag] = disk_tbl
                return disk_tbl
    else:
        disk_path = None
    da = sum(2 * l + 1 for l in ls_a)
    db = sum(2 * l + 1 for l in ls_b)
    la_max = max(ls_a) if ls_a else 0
    lb_max = max(ls_b) if ls_b else 0
    l_tot_max = la_max + lb_max

    n_r = int(math.ceil(rcut_sum_bohr / dr_table)) + 1
    r_tab = np.linspace(0.0, rcut_sum_bohr, n_r, dtype=np.float64)
    k_weight = 0.5 * (k_grid**4) if kinetic else (k_grid**2)

    # Compute exact trapezoidal integration weights once and evaluate all (ia, ib, L) via GPU GEMM
    w_trap = np.empty_like(k_grid)
    w_trap[0] = 0.5 * (k_grid[1] - k_grid[0])
    w_trap[-1] = 0.5 * (k_grid[-1] - k_grid[-2])
    if len(k_grid) > 2:
        w_trap[1:-1] = 0.5 * (k_grid[2:] - k_grid[:-2])

    jl_by_l = _get_cached_jl_grid_jax(r_tab, k_grid, l_tot_max)

    n_sha = len(ls_a)
    n_shb = len(ls_b)
    c_list: list[np.ndarray] = []
    idx_maps = [np.zeros((n_sha, n_shb), dtype=np.int32) for _ in range(l_tot_max + 1)]
    mask_maps = [np.zeros((n_sha, n_shb), dtype=np.float64) for _ in range(l_tot_max + 1)]

    # Group all (ia, ib) channels by big_l so each L does ONE batched GPU GEMM: (n_r, n_k) @ (n_k, n_chan)
    channels_by_l: dict[int, list[tuple[int, int, float, np.ndarray]]] = {}
    for ia, la in enumerate(ls_a):
        for ib, lb in enumerate(ls_b):
            fk_prod = k_weight * fk_a[ia] * fk_b[ib]
            for big_l in range(abs(la - lb), la + lb + 1, 2):
                phase = (-1.0) ** ((la - lb - big_l) // 2)
                channels_by_l.setdefault(big_l, []).append((ia, ib, phase, fk_prod))

    for big_l, ch_list in channels_by_l.items():
        w_mat = np.stack([8.0 * ph * fkp * w_trap for _, _, ph, fkp in ch_list], axis=0)  # (N_ch, N_k)
        vals_mat = np.asarray(jl_by_l[big_l] @ jnp.asarray(w_mat.T, dtype=jnp.float64))  # (N_r, N_ch)
        k_pow_l = (k_grid**big_l) / _double_factorial_odd(2 * big_l + 1)
        r0_vec = w_mat @ k_pow_l
        for ci, (ia, ib, _ph, _fkp) in enumerate(ch_list):
            vals = vals_mat[:, ci].copy()
            vals[-1] = 0.0
            spl = _fit_reduced_radial_spline(r_tab, vals, big_l, exact_r0=float(r0_vec[ci]))
            chan_id = len(c_list)
            c_list.append(spl.c)
            idx_maps[big_l][ia, ib] = chan_id
            mask_maps[big_l][ia, ib] = 1.0

    c_arr = (
        np.stack(c_list, axis=0)
        if c_list
        else np.zeros((1, 4, max(1, n_r - 1)), dtype=np.float64)
    )
    orb_sh_a = (
        np.concatenate([np.full((2 * l + 1,), i, dtype=np.int32) for i, l in enumerate(ls_a)])
        if ls_a
        else np.zeros((0,), dtype=np.int32)
    )
    orb_sh_b = (
        np.concatenate([np.full((2 * l + 1,), i, dtype=np.int32) for i, l in enumerate(ls_b)])
        if ls_b
        else np.zeros((0,), dtype=np.int32)
    )

    gaunt_raw = get_real_gaunt_table(la_max, lb_max)
    off_a = np.cumsum([0] + [2 * l + 1 for l in ls_a])
    off_b = np.cumsum([0] + [2 * l + 1 for l in ls_b])

    active_ls: list[int] = []
    c_idx_act: list[Array] = []
    c_mask_act: list[Array] = []
    gaunt_act: list[Array] = []

    for big_l in range(l_tot_max + 1):
        if not np.any(mask_maps[big_l] > 0.0):
            continue
        g_mab = np.zeros((2 * big_l + 1, da, db), dtype=np.float64)
        for ia, la in enumerate(ls_a):
            sa0, sa1 = int(off_a[ia]), int(off_a[ia + 1])
            for ib, lb in enumerate(ls_b):
                if not (abs(la - lb) <= big_l <= la + lb and (la + lb + big_l) % 2 == 0):
                    continue
                sb0, sb1 = int(off_b[ib]), int(off_b[ib + 1])
                blk = gaunt_raw[
                    la * la : (la + 1) * (la + 1),
                    lb * lb : (lb + 1) * (lb + 1),
                    big_l * big_l : (big_l + 1) * (big_l + 1),
                ]
                g_mab[:, sa0:sa1, sb0:sb1] = np.transpose(blk, (2, 0, 1))
        active_ls.append(big_l)
        c_idx_act.append(jnp.asarray(idx_maps[big_l]))
        c_mask_act.append(jnp.asarray(mask_maps[big_l]))
        gaunt_act.append(jnp.asarray(g_mab))

    res_tbl = _TwoCenterPairTable(
        la_max=la_max,
        lb_max=lb_max,
        l_tot_max=l_tot_max,
        da=da,
        db=db,
        rcut_sum_bohr=float(rcut_sum_bohr),
        n_intervals=n_r - 1,
        active_big_ls=tuple(active_ls),
        knots_bohr=jnp.asarray(r_tab),
        spline_c=jnp.asarray(c_arr),
        chan_idx_active=tuple(c_idx_act),
        chan_mask_active=tuple(c_mask_act),
        orb_to_shell_a=jnp.asarray(orb_sh_a),
        orb_to_shell_b=jnp.asarray(orb_sh_b),
        gaunt_active=tuple(gaunt_act),
    )
    if cache_tag is not None:
        _TWO_CENTER_TABLE_CACHE[full_tag] = res_tbl
        if disk_path is not None:
            _save_two_center_table_npz(disk_path, res_tbl)
    return res_tbl


def _eval_two_center_pair_jax(tbl: _TwoCenterPairTable, vecs_bohr: Array) -> Array:
    n_p = vecs_bohr.shape[0]
    if n_p == 0 or tbl.da == 0 or tbl.db == 0:
        return jnp.zeros((n_p, tbl.da, tbl.db), dtype=vecs_bohr.dtype)

    r2 = jnp.sum(vecs_bohr * vecs_bohr, axis=-1)
    u_all = eval_reduced_spline_c2_jax(
        r2, tbl.knots_bohr, tbl.n_intervals, tbl.spline_c, tbl.rcut_sum_bohr
    )
    rsh = regular_solid_harmonics_jax(tbl.l_tot_max, vecs_bohr)

    out = jnp.zeros((n_p, tbl.da, tbl.db), dtype=vecs_bohr.dtype)
    for pos, big_l in enumerate(tbl.active_big_ls):
        u_sh = u_all[:, tbl.chan_idx_active[pos]] * tbl.chan_mask_active[pos][None, :, :]
        u_orb = u_sh[:, tbl.orb_to_shell_a, :][:, :, tbl.orb_to_shell_b]
        y_blk = rsh[:, big_l * big_l : (big_l + 1) * (big_l + 1)]
        ang = jnp.einsum("em,mab->eab", y_blk, tbl.gaunt_active[pos])
        out = out + u_orb * ang
    return out


def _eval_two_center_pair_np(tbl: _TwoCenterPairTable, vecs_bohr: np.ndarray) -> np.ndarray:
    """Pure-NumPy zero-XLA-compile evaluator of `_TwoCenterPairTable` (exact parity with JAX)."""
    n_p = int(vecs_bohr.shape[0])
    if n_p == 0 or tbl.da == 0 or tbl.db == 0:
        return np.zeros((n_p, tbl.da, tbl.db), dtype=np.float64)

    r2 = np.sum(vecs_bohr * vecs_bohr, axis=-1)
    near_zero = r2 < 1.0e-20
    r = np.where(near_zero, 0.0, np.sqrt(np.where(near_zero, 1.0, r2)))
    inside = r2 < (tbl.rcut_sum_bohr * tbl.rcut_sum_bohr)

    knots = np.asarray(tbl.knots_bohr, dtype=np.float64)
    spline_c = np.asarray(tbl.spline_c, dtype=np.float64)  # (N_chan, 4, N_int)
    idx = np.clip(np.searchsorted(knots, r, side="right") - 1, 0, tbl.n_intervals - 1)
    dx = r - knots[idx]
    c_sel = spline_c[:, :, idx]  # (N_chan, 4, N_p)
    poly_gen = ((c_sel[:, 0, :] * dx + c_sel[:, 1, :]) * dx + c_sel[:, 2, :]) * dx + c_sel[:, 3, :]
    poly_origin = spline_c[:, 3, 0:1] + spline_c[:, 1, 0:1] * r2[None, :]
    u_all = np.where(near_zero[None, :], poly_origin, poly_gen)
    u_all = np.where(inside[None, :], u_all, 0.0).T  # (N_p, N_chan)

    # Regular solid harmonics R_{lm}(r) = r^l * Y_{lm}(r_hat)
    ylm_all = real_ylm_quantum(tbl.l_tot_max, vecs_bohr)  # (N_p, (l_tot+1)^2)
    orb_a = np.asarray(tbl.orb_to_shell_a, dtype=np.int32)
    orb_b = np.asarray(tbl.orb_to_shell_b, dtype=np.int32)

    out = np.zeros((n_p, tbl.da, tbl.db), dtype=np.float64)
    for pos, big_l in enumerate(tbl.active_big_ls):
        c_idx = np.asarray(tbl.chan_idx_active[pos], dtype=np.int32)
        c_mask = np.asarray(tbl.chan_mask_active[pos], dtype=np.float64)
        u_sh = u_all[:, c_idx] * c_mask[None, :, :]
        u_orb = u_sh[:, orb_a, :][:, :, orb_b]
        y_blk = ylm_all[:, big_l * big_l : (big_l + 1) * (big_l + 1)] * (r[:, None] ** big_l)
        if big_l > 0:
            y_blk = np.where(near_zero[:, None], 0.0, y_blk)
        gaunt = np.asarray(tbl.gaunt_active[pos], dtype=np.float64)
        ang = np.einsum("em,mab->eab", y_blk, gaunt, optimize=True)
        out += u_orb * ang
    return out


class CompiledOneElectronContext(eqx.Module):
    """PyTree pure-JAX one-electron (`S`, `T`, `V_NL`) context avoiding HLO constant baking."""

    n_real_atoms: int = eqx.field(static=True)
    n_nodes_pad: int = eqx.field(static=True)
    n_edges_pad: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    uniq_z: tuple[int, ...] = eqx.field(static=True)
    orb_dims_tuple: tuple[tuple[int, int], ...] = eqx.field(static=True)
    active_edge_pairs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    active_kb_zcs: tuple[int, ...] = eqx.field(static=True)
    kb_tot_slots_by_zc: tuple[int, ...] = eqx.field(static=True)
    kb_dbeta_by_zc: tuple[int, ...] = eqx.field(static=True)
    kb_zis_by_zc: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    kb_off_keys_by_zc: tuple[tuple[tuple[int, int], ...], ...] = eqx.field(static=True)

    edge_src: Array
    edge_dst: Array
    cell_shifts: Array
    edge_mask: Array
    s_on_const: Array
    t_on_ha_const: Array
    edge_indices_list: tuple[Array, ...]
    s_tables_list: tuple[_TwoCenterPairTable, ...]
    t_tables_list: tuple[_TwoCenterPairTable, ...]

    kb_d_mats: tuple[Array, ...]
    kb_tables_nested: tuple[tuple[_TwoCenterPairTable, ...], ...]
    kb_pair_ia_nested: tuple[tuple[Array, ...], ...]
    kb_pair_ca_nested: tuple[tuple[Array, ...], ...]
    kb_pair_sh_nested: tuple[tuple[Array, ...], ...]
    kb_pair_same_nested: tuple[tuple[Array, ...], ...]
    kb_on_ia_list: tuple[Array, ...]
    kb_on_slot_list: tuple[Array, ...]
    kb_off_e_nested: tuple[tuple[Array, ...], ...]
    kb_off_l_nested: tuple[tuple[Array, ...], ...]
    kb_off_r_nested: tuple[tuple[Array, ...], ...]

    @property
    def orb_dims_by_z(self) -> dict[int, int]:
        return dict(self.orb_dims_tuple)


def compile_one_electron_context(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    disp_margin_bohr: float = 0.45,
    dk_bohr_inv: float = 0.015,
    kmax_bohr_inv: float = 75.0,
    d_max: int | None = None,
) -> CompiledOneElectronContext:
    """Compile static PyTree tables for coordinate-differentiable `S(R)`, `T(R)`, and `V_NL(R)`."""
    n_kpts_1d = int(round(kmax_bohr_inv / dk_bohr_inv))
    k_grid = np.arange(0, n_kpts_1d + 1, dtype=np.float64) * dk_bohr_inv

    species_z = [int(z) for z in structure.atomic_numbers]
    uniq_z = tuple(sorted(set(species_z)))
    fk_orb_by_z = {z: _hankel_transforms_orb(basis_map[z], k_grid) for z in uniq_z}
    fk_beta_by_z = {z: _hankel_transforms_upf_beta(upf_map[z], k_grid) for z in uniq_z}
    orb_dims_by_z = {z: basis_map[z].num_orbitals for z in uniq_z}

    d_local_max = max(orb_dims_by_z.values())
    d_max = d_local_max if d_max is None else max(int(d_max), d_local_max)
    n_nodes_pad = int(graph.node_mask.shape[0])
    n_edges_pad = int(graph.edge_mask.shape[0])
    n_real = int(np.sum(np.asarray(graph.node_mask)))
    e_mask = np.asarray(graph.edge_mask, dtype=bool)
    src_all = np.asarray(graph.edge_src, dtype=np.int32)
    dst_all = np.asarray(graph.edge_dst, dtype=np.int32)
    shifts_all = np.asarray(graph.cell_shifts, dtype=np.int32)

    s_diag_tables: dict[int, _TwoCenterPairTable] = {}
    t_diag_tables: dict[int, _TwoCenterPairTable] = {}
    for z in uniq_z:
        bz = basis_map[z]
        s_diag_tables[z] = _compile_two_center_pair_table(
            bz.shell_ls, fk_orb_by_z[z], bz.shell_ls, fk_orb_by_z[z], k_grid, 2.0 * bz.rcut_bohr, kinetic=False, cache_tag=('oo', z, z, bz.rcut_bohr, bz.ecut_ry, len(k_grid))
        )
        t_diag_tables[z] = _compile_two_center_pair_table(
            bz.shell_ls, fk_orb_by_z[z], bz.shell_ls, fk_orb_by_z[z], k_grid, 2.0 * bz.rcut_bohr, kinetic=True, cache_tag=('oo', z, z, bz.rcut_bohr, bz.ecut_ry, len(k_grid))
        )

    s_on = np.zeros((n_nodes_pad, d_max, d_max), dtype=np.float64)
    t_on_ha = np.zeros((n_nodes_pad, d_max, d_max), dtype=np.float64)
    zero_1 = jnp.zeros((1, 3), dtype=jnp.float64)
    for z in uniq_z:
        di = orb_dims_by_z[z]
        sz0 = np.asarray(_eval_two_center_pair_jax(s_diag_tables[z], zero_1)[0])
        tz0 = np.asarray(_eval_two_center_pair_jax(t_diag_tables[z], zero_1)[0])
        for ia in range(n_real):
            if species_z[ia] == z:
                s_on[ia, :di, :di] = sz0
                t_on_ha[ia, :di, :di] = tz0

    active_edge_pairs: list[tuple[int, int]] = []
    edge_indices_list: list[Array] = []
    s_tables_list: list[_TwoCenterPairTable] = []
    t_tables_list: list[_TwoCenterPairTable] = []

    for zi in uniq_z:
        bi = basis_map[zi]
        for zj in uniq_z:
            bj = basis_map[zj]
            p_idx = [
                ee
                for ee in range(n_edges_pad)
                if e_mask[ee]
                and species_z[int(src_all[ee])] == zi
                and species_z[int(dst_all[ee])] == zj
            ]
            if not p_idx:
                continue
            rc_sum = bi.rcut_bohr + bj.rcut_bohr
            s_tbl = (
                s_diag_tables[zi]
                if zi == zj
                else _compile_two_center_pair_table(
                    bi.shell_ls, fk_orb_by_z[zi], bj.shell_ls, fk_orb_by_z[zj], k_grid, rc_sum, kinetic=False, cache_tag=('oo', zi, zj, bi.rcut_bohr, bj.rcut_bohr, len(k_grid))
                )
            )
            t_tbl = (
                t_diag_tables[zi]
                if zi == zj
                else _compile_two_center_pair_table(
                    bi.shell_ls, fk_orb_by_z[zi], bj.shell_ls, fk_orb_by_z[zj], k_grid, rc_sum, kinetic=True, cache_tag=('oo', zi, zj, bi.rcut_bohr, bj.rcut_bohr, len(k_grid))
                )
            )
            active_edge_pairs.append((zi, zj))
            edge_indices_list.append(jnp.asarray(p_idx, dtype=np.int32))
            s_tables_list.append(s_tbl)
            t_tables_list.append(t_tbl)

    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    max_rc_orb = max(basis_map[z].rcut_bohr for z in uniq_z)
    max_rc_beta = max(upf_map[z].max_projector_rcut_bohr for z in uniq_z)

    active_kb_zcs: list[int] = []
    kb_tot_slots: list[int] = []
    kb_dbetas: list[int] = []
    kb_zis_nested: list[tuple[int, ...]] = []
    kb_off_keys_nested: list[tuple[tuple[int, int], ...]] = []
    kb_d_mats: list[Array] = []
    kb_tables_nested: list[tuple[_TwoCenterPairTable, ...]] = []
    kb_pair_ia_nested: list[tuple[Array, ...]] = []
    kb_pair_ca_nested: list[tuple[Array, ...]] = []
    kb_pair_sh_nested: list[tuple[Array, ...]] = []
    kb_pair_same_nested: list[tuple[Array, ...]] = []
    kb_on_ia_list: list[Array] = []
    kb_on_slot_list: list[Array] = []
    kb_off_e_nested: list[tuple[Array, ...]] = []
    kb_off_l_nested: list[tuple[Array, ...]] = []
    kb_off_r_nested: list[tuple[Array, ...]] = []

    if max_rc_beta > 0.0:
        real_e_idx = np.where(e_mask)[0]
        max_intra_dist = float(np.sum(np.linalg.norm(lat_bohr, axis=-1)))
        kb_shifts = enumerate_lattice_translations(
            lat_bohr,
            max_rc_orb + max_rc_beta + disp_margin_bohr + max_intra_dist,
        )
        kb_shift_cart = kb_shifts @ lat_bohr  # (N_sh, 3)

        # Build ONE sorted int64 edge-key table for vectorized O(N_c * m^2 log E) KB triple matching
        sr_edge = int(np.max(np.abs(shifts_all[real_e_idx]))) if len(real_e_idx) > 0 else 0
        sr_kb = int(np.max(np.abs(kb_shifts))) if len(kb_shifts) > 0 else 0
        shift_rad = max(sr_edge, 2 * sr_kb) + 2
        shift_base = 2 * shift_rad + 1
        n_real_i64 = np.int64(max(n_real, 1))
        sb_i64 = np.int64(shift_base)
        sr_i64 = np.int64(shift_rad)

        def _pack_edge_keys(
            ia_a: np.ndarray, ja_a: np.ndarray, s0: np.ndarray, s1: np.ndarray, s2: np.ndarray
        ) -> np.ndarray:
            return (
                (
                    (
                        (ia_a.astype(np.int64) * n_real_i64 + ja_a.astype(np.int64)) * sb_i64
                        + (s0.astype(np.int64) + sr_i64)
                    )
                    * sb_i64
                    + (s1.astype(np.int64) + sr_i64)
                )
                * sb_i64
                + (s2.astype(np.int64) + sr_i64)
            )

        if len(real_e_idx) > 0:
            e_keys_raw = _pack_edge_keys(
                src_all[real_e_idx],
                dst_all[real_e_idx],
                shifts_all[real_e_idx, 0],
                shifts_all[real_e_idx, 1],
                shifts_all[real_e_idx, 2],
            )
            e_ord = np.argsort(e_keys_raw)
            e_keys_sorted = e_keys_raw[e_ord]
            e_ids_sorted = real_e_idx[e_ord].astype(np.int32)
        else:
            e_keys_sorted = np.zeros((0,), dtype=np.int64)
            e_ids_sorted = np.zeros((0,), dtype=np.int32)
        species_z_np = np.asarray(species_z, dtype=np.int32)

        for zc in uniq_z:
            upf_c = upf_map[zc]
            b_ls = tuple(p.l for p in upf_c.projectors)
            ca_atoms = [ca for ca in range(n_real) if species_z[ca] == zc]
            if not b_ls or not ca_atoms:
                continue
            rc_beta_c = upf_c.max_projector_rcut_bohr
            off_b = np.cumsum([0] + [2 * l + 1 for l in b_ls])
            d_exp = np.zeros((off_b[-1], off_b[-1]), dtype=np.float64)
            for p_i, lp in enumerate(b_ls):
                for q_i, lq in enumerate(b_ls):
                    if lp == lq and abs(upf_c.dij_ha[p_i, q_i]) > 1e-15:
                        d_exp[off_b[p_i] : off_b[p_i + 1], off_b[q_i] : off_b[q_i + 1]] = (
                            upf_c.dij_ha[p_i, q_i] * np.eye(2 * lp + 1)
                        )

            ca_arr_np = np.asarray(ca_atoms, dtype=np.int32)
            ca_coords = coords_bohr[ca_arr_np]  # (N_ca, 3)

            zis_here: list[int] = []
            tbls_here: list[_TwoCenterPairTable] = []
            ia_here_np: list[np.ndarray] = []
            ca_here_np: list[np.ndarray] = []
            sh_here_np: list[np.ndarray] = []
            ia_here, ca_here, sh_here, same_here = [], [], [], []
            running_slots = 0

            # Chunked vectorized distance filter across all (ia, ca, sh)
            ca_chunk = 64
            for zi in uniq_z:
                ia_list_z = [ia for ia in range(n_real) if species_z[ia] == zi]
                if not ia_list_z:
                    continue
                rc_lim2 = (basis_map[zi].rcut_bohr + rc_beta_c + disp_margin_bohr) ** 2
                ia_np = np.asarray(ia_list_z, dtype=np.int32)
                ia_coords_z = coords_bohr[ia_np]
                ia_parts, ca_parts, sh_parts = [], [], []
                for c0 in range(0, len(ca_arr_np), ca_chunk):
                    ca_sub = ca_arr_np[c0 : c0 + ca_chunk]
                    base_diff = ca_coords[c0 : c0 + ca_chunk][None, :, :] - ia_coords_z[:, None, :]
                    diff_all = base_diff[:, :, None, :] + kb_shift_cart[None, None, :, :]
                    d2 = np.sum(diff_all * diff_all, axis=-1)
                    ii_h, cc_h, ss_h = np.where(d2 < rc_lim2)
                    if len(ii_h) > 0:
                        ia_parts.append(ia_np[ii_h])
                        ca_parts.append(ca_sub[cc_h])
                        sh_parts.append(kb_shifts[ss_h].astype(np.int32))
                if not ia_parts:
                    continue
                ia_z = np.concatenate(ia_parts, axis=0)
                ca_z = np.concatenate(ca_parts, axis=0)
                sh_z = np.concatenate(sh_parts, axis=0)

                zis_here.append(zi)
                bi = basis_map[zi]
                tbls_here.append(
                    _compile_two_center_pair_table(
                        bi.shell_ls,
                        fk_orb_by_z[zi],
                        b_ls,
                        fk_beta_by_z[zc],
                        k_grid,
                        bi.rcut_bohr + rc_beta_c,
                        kinetic=False,
                        cache_tag=("ob", zi, zc, bi.rcut_bohr, rc_beta_c, len(b_ls), len(k_grid)),
                    )
                )
                ia_here_np.append(ia_z)
                ca_here_np.append(ca_z)
                sh_here_np.append(sh_z)
                ia_here.append(jnp.asarray(ia_z, dtype=jnp.int32))
                ca_here.append(jnp.asarray(ca_z, dtype=jnp.int32))
                sh_here.append(jnp.asarray(sh_z, dtype=jnp.int32))
                is_same = (ia_z == ca_z) & (sh_z[:, 0] == 0) & (sh_z[:, 1] == 0) & (sh_z[:, 2] == 0)
                same_here.append(jnp.asarray(is_same))
                running_slots += len(ia_z)

            if running_slots == 0:
                continue

            on_ia_l = np.concatenate(ia_here_np, axis=0)
            all_ca = np.concatenate(ca_here_np, axis=0)
            all_sh = np.concatenate(sh_here_np, axis=0)
            on_slot_l = np.arange(running_slots, dtype=np.int32)

            # Inverted center-atom join: match (ia, ja, s_l - s_r) against sorted edge keys
            t_ee_list, t_l_list, t_r_list = [], [], []
            if len(e_keys_sorted) > 0:
                ca_ord = np.argsort(all_ca, kind="stable")
                ca_s = all_ca[ca_ord]
                ia_s = on_ia_l[ca_ord]
                sh_s = all_sh[ca_ord]
                sl_s = on_slot_l[ca_ord]
                _, starts, counts = np.unique(ca_s, return_index=True, return_counts=True)
                n_ek = len(e_keys_sorted)
                for st_i, cnt_i in zip(starts, counts, strict=True):
                    en_i = st_i + cnt_i
                    ia_c = ia_s[st_i:en_i]
                    sh_c = sh_s[st_i:en_i]
                    sl_c = sl_s[st_i:en_i]
                    ds0 = sh_c[:, None, 0] - sh_c[None, :, 0]
                    ds1 = sh_c[:, None, 1] - sh_c[None, :, 1]
                    ds2 = sh_c[:, None, 2] - sh_c[None, :, 2]
                    q_keys = _pack_edge_keys(
                        np.broadcast_to(ia_c[:, None], (cnt_i, cnt_i)),
                        np.broadcast_to(ia_c[None, :], (cnt_i, cnt_i)),
                        ds0,
                        ds1,
                        ds2,
                    ).ravel()
                    pos_s = np.searchsorted(e_keys_sorted, q_keys)
                    valid_p = pos_s < n_ek
                    safe_p = np.where(valid_p, pos_s, 0)
                    hit = valid_p & (e_keys_sorted[safe_p] == q_keys)
                    if np.any(hit):
                        h_idx = np.nonzero(hit)[0]
                        li = h_idx // cnt_i
                        ri = h_idx % cnt_i
                        t_ee_list.append(e_ids_sorted[pos_s[h_idx]])
                        t_l_list.append(sl_c[li])
                        t_r_list.append(sl_c[ri])

            off_keys_here_list: list[tuple[int, int]] = []
            off_e_here, off_l_here, off_r_here = [], [], []
            if t_ee_list:
                ee_all = np.concatenate(t_ee_list, axis=0)
                ll_all = np.concatenate(t_l_list, axis=0)
                rr_all = np.concatenate(t_r_list, axis=0)
                zi_t = species_z_np[src_all[ee_all]]
                zj_t = species_z_np[dst_all[ee_all]]
                pk_code = zi_t.astype(np.int32) * 256 + zj_t.astype(np.int32)
                p_ord = np.argsort(pk_code, kind="stable")
                pk_s = pk_code[p_ord]
                ee_s = ee_all[p_ord]
                ll_s = ll_all[p_ord]
                rr_s = rr_all[p_ord]
                u_pk, p_starts, p_counts = np.unique(pk_s, return_index=True, return_counts=True)
                for code_v, ps_i, pc_i in zip(u_pk, p_starts, p_counts, strict=True):
                    off_keys_here_list.append((int(code_v // 256), int(code_v % 256)))
                    off_e_here.append(jnp.asarray(ee_s[ps_i : ps_i + pc_i], dtype=jnp.int32))
                    off_l_here.append(jnp.asarray(ll_s[ps_i : ps_i + pc_i], dtype=jnp.int32))
                    off_r_here.append(jnp.asarray(rr_s[ps_i : ps_i + pc_i], dtype=jnp.int32))

            off_keys_here = tuple(off_keys_here_list)

            active_kb_zcs.append(zc)
            kb_tot_slots.append(running_slots)
            kb_dbetas.append(int(d_exp.shape[0]))
            kb_zis_nested.append(tuple(zis_here))
            kb_off_keys_nested.append(off_keys_here)
            kb_d_mats.append(jnp.asarray(d_exp))
            kb_tables_nested.append(tuple(tbls_here))
            kb_pair_ia_nested.append(tuple(ia_here))
            kb_pair_ca_nested.append(tuple(ca_here))
            kb_pair_sh_nested.append(tuple(sh_here))
            kb_pair_same_nested.append(tuple(same_here))
            kb_on_ia_list.append(jnp.asarray(on_ia_l, dtype=jnp.int32))
            kb_on_slot_list.append(jnp.asarray(on_slot_l, dtype=jnp.int32))
            kb_off_e_nested.append(tuple(off_e_here))
            kb_off_l_nested.append(tuple(off_l_here))
            kb_off_r_nested.append(tuple(off_r_here))

    return CompiledOneElectronContext(
        n_real_atoms=n_real,
        n_nodes_pad=n_nodes_pad,
        n_edges_pad=n_edges_pad,
        d_orb=d_max,
        uniq_z=uniq_z,
        orb_dims_tuple=tuple(sorted(orb_dims_by_z.items())),
        active_edge_pairs=tuple(active_edge_pairs),
        active_kb_zcs=tuple(active_kb_zcs),
        kb_tot_slots_by_zc=tuple(kb_tot_slots),
        kb_dbeta_by_zc=tuple(kb_dbetas),
        kb_zis_by_zc=tuple(kb_zis_nested),
        kb_off_keys_by_zc=tuple(kb_off_keys_nested),
        edge_src=jnp.asarray(src_all, dtype=jnp.int32),
        edge_dst=jnp.asarray(dst_all, dtype=jnp.int32),
        cell_shifts=jnp.asarray(shifts_all, dtype=jnp.int32),
        edge_mask=jnp.asarray(e_mask),
        s_on_const=jnp.asarray(s_on, dtype=jnp.float64),
        t_on_ha_const=jnp.asarray(t_on_ha, dtype=jnp.float64),
        edge_indices_list=tuple(edge_indices_list),
        s_tables_list=tuple(s_tables_list),
        t_tables_list=tuple(t_tables_list),
        kb_d_mats=tuple(kb_d_mats),
        kb_tables_nested=tuple(kb_tables_nested),
        kb_pair_ia_nested=tuple(kb_pair_ia_nested),
        kb_pair_ca_nested=tuple(kb_pair_ca_nested),
        kb_pair_sh_nested=tuple(kb_pair_sh_nested),
        kb_pair_same_nested=tuple(kb_pair_same_nested),
        kb_on_ia_list=tuple(kb_on_ia_list),
        kb_on_slot_list=tuple(kb_on_slot_list),
        kb_off_e_nested=tuple(kb_off_e_nested),
        kb_off_l_nested=tuple(kb_off_l_nested),
        kb_off_r_nested=tuple(kb_off_r_nested),
    )


def _eval_s_off_from_edge_vecs_bohr_jax(
    one_e_ctx: CompiledOneElectronContext,
    edge_vecs_bohr: Array,
) -> Array:
    dims = one_e_ctx.orb_dims_by_z
    s_off = jnp.zeros(
        (one_e_ctx.n_edges_pad, one_e_ctx.d_orb, one_e_ctx.d_orb), dtype=edge_vecs_bohr.dtype
    )
    for pos, (zi, zj) in enumerate(one_e_ctx.active_edge_pairs):
        p_idx = one_e_ctx.edge_indices_list[pos]
        di, dj = dims[zi], dims[zj]
        blk = _eval_two_center_pair_jax(one_e_ctx.s_tables_list[pos], edge_vecs_bohr[p_idx])
        s_off = s_off.at[p_idx, :di, :dj].set(blk)
    return s_off


@eqx.filter_jit
def compute_overlap_and_pair_grad_jax(
    one_e_ctx: CompiledOneElectronContext,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> tuple[Array, Array, Array]:
    """Compute `(s_onsite, s_offsite, ds_dd_offsite_ang_inv)` in pure JAX using only 3 JVP calls."""
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    coords_bohr = coords_angstrom[: one_e_ctx.n_real_atoms] / BOHR_TO_ANGSTROM
    safe_src = jnp.minimum(one_e_ctx.edge_src, one_e_ctx.n_real_atoms - 1)
    safe_dst = jnp.minimum(one_e_ctx.edge_dst, one_e_ctx.n_real_atoms - 1)
    vecs_bohr = (
        coords_bohr[safe_dst]
        + one_e_ctx.cell_shifts.astype(coords_bohr.dtype) @ lat_bohr
        - coords_bohr[safe_src]
    )

    def _s_fn(v_bohr: Array) -> Array:
        return _eval_s_off_from_edge_vecs_bohr_jax(one_e_ctx, v_bohr)

    s_off = _s_fn(vecs_bohr)
    unit_dirs_bohr = jnp.eye(3, dtype=vecs_bohr.dtype) / BOHR_TO_ANGSTROM
    e_mask_f = one_e_ctx.edge_mask[:, None, None].astype(vecs_bohr.dtype)

    def _dir_jvp(dir_bohr: Array) -> Array:
        tang = jnp.broadcast_to(dir_bohr[None, :], vecs_bohr.shape)
        _, ds = jax.jvp(_s_fn, (vecs_bohr,), (tang,))
        return ds * e_mask_f

    ds_3 = jax.vmap(_dir_jvp)(unit_dirs_bohr)
    return one_e_ctx.s_on_const, s_off, jnp.transpose(ds_3, (1, 0, 2, 3))


@eqx.filter_jit
def compute_one_electron_matrices_jax(
    one_e_ctx: CompiledOneElectronContext,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> tuple[Array, Array, Array, Array]:
    """Pure-JAX `C^2`-differentiable `(s_on, s_off, h1e_on_ev, h1e_off_ev)`."""
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    coords_bohr = coords_angstrom[: one_e_ctx.n_real_atoms] / BOHR_TO_ANGSTROM
    dt = coords_bohr.dtype
    dims = one_e_ctx.orb_dims_by_z

    safe_src = jnp.minimum(one_e_ctx.edge_src, one_e_ctx.n_real_atoms - 1)
    safe_dst = jnp.minimum(one_e_ctx.edge_dst, one_e_ctx.n_real_atoms - 1)
    vecs_bohr = (
        coords_bohr[safe_dst]
        + one_e_ctx.cell_shifts.astype(dt) @ lat_bohr
        - coords_bohr[safe_src]
    )

    s_off = jnp.zeros((one_e_ctx.n_edges_pad, one_e_ctx.d_orb, one_e_ctx.d_orb), dtype=dt)
    t_off_ha = jnp.zeros((one_e_ctx.n_edges_pad, one_e_ctx.d_orb, one_e_ctx.d_orb), dtype=dt)
    for pos, (zi, zj) in enumerate(one_e_ctx.active_edge_pairs):
        p_idx = one_e_ctx.edge_indices_list[pos]
        di, dj = dims[zi], dims[zj]
        v_sub = vecs_bohr[p_idx]
        s_off = s_off.at[p_idx, :di, :dj].set(_eval_two_center_pair_jax(one_e_ctx.s_tables_list[pos], v_sub))
        t_off_ha = t_off_ha.at[p_idx, :di, :dj].set(
            _eval_two_center_pair_jax(one_e_ctx.t_tables_list[pos], v_sub)
        )

    vnl_on_ha = jnp.zeros((one_e_ctx.n_nodes_pad, one_e_ctx.d_orb, one_e_ctx.d_orb), dtype=dt)
    vnl_off_ha = jnp.zeros((one_e_ctx.n_edges_pad, one_e_ctx.d_orb, one_e_ctx.d_orb), dtype=dt)

    for c_pos in range(len(one_e_ctx.active_kb_zcs)):
        d_mat = one_e_ctx.kb_d_mats[c_pos]
        d_beta = one_e_ctx.kb_dbeta_by_zc[c_pos]
        ov_chunks: list[Array] = []
        for z_pos, zi in enumerate(one_e_ctx.kb_zis_by_zc[c_pos]):
            ia_arr = one_e_ctx.kb_pair_ia_nested[c_pos][z_pos]
            ca_arr = one_e_ctx.kb_pair_ca_nested[c_pos][z_pos]
            sh_arr = one_e_ctx.kb_pair_sh_nested[c_pos][z_pos]
            same_arr = one_e_ctx.kb_pair_same_nested[c_pos][z_pos]
            raw_disp = coords_bohr[ca_arr] + sh_arr.astype(dt) @ lat_bohr - coords_bohr[ia_arr]
            disp = jnp.where(same_arr[:, None], jnp.zeros_like(raw_disp), raw_disp)
            ov_sub = _eval_two_center_pair_jax(one_e_ctx.kb_tables_nested[c_pos][z_pos], disp)
            di = dims[zi]
            if di < one_e_ctx.d_orb:
                ov_pad = jnp.zeros((ov_sub.shape[0], one_e_ctx.d_orb, d_beta), dtype=dt)
                ov_pad = ov_pad.at[:, :di, :].set(ov_sub)
            else:
                ov_pad = ov_sub
            ov_chunks.append(ov_pad)

        ov_all = jnp.concatenate(ov_chunks, axis=0)
        ov_on = ov_all[one_e_ctx.kb_on_slot_list[c_pos]]
        vnl_on_ha = vnl_on_ha.at[one_e_ctx.kb_on_ia_list[c_pos]].add(
            jnp.einsum("tab,bc,tdc->tad", ov_on, d_mat, ov_on)
        )
        for k_pos in range(len(one_e_ctx.kb_off_keys_by_zc[c_pos])):
            e_arr = one_e_ctx.kb_off_e_nested[c_pos][k_pos]
            l_arr = one_e_ctx.kb_off_l_nested[c_pos][k_pos]
            r_arr = one_e_ctx.kb_off_r_nested[c_pos][k_pos]
            vnl_off_ha = vnl_off_ha.at[e_arr].add(
                jnp.einsum("tab,bc,tdc->tad", ov_all[l_arr], d_mat, ov_all[r_arr])
            )

    h1e_on_ev = (one_e_ctx.t_on_ha_const + vnl_on_ha) * HARTREE_TO_EV
    h1e_off_ev = (t_off_ha + vnl_off_ha) * HARTREE_TO_EV
    return one_e_ctx.s_on_const, s_off, h1e_on_ev, h1e_off_ev


def compute_one_electron_matrices_cached_np(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast zero-XLA-recompile `(s_on, s_off, h1e_on_ev, h1e_off_ev)` reusing content-hashed 2c splines.

    Produces machine-precision parity (`< 1e-11`) with `compute_one_electron_matrices` while avoiding
    both per-structure Hankel re-integration (>100x faster on heavy `d/f` elements like Pb) and
    per-topology XLA recompilation on varying edge counts.
    """
    oec = compile_one_electron_context(
        structure, graph, basis_map, upf_map, disp_margin_bohr=0.05
    )
    lat_bohr = np.asarray(structure.lattice, dtype=np.float64) / BOHR_TO_ANGSTROM
    coords_bohr = np.asarray(structure.cart_coords, dtype=np.float64)[: oec.n_real_atoms] / BOHR_TO_ANGSTROM
    dims = oec.orb_dims_by_z

    src = np.minimum(np.asarray(oec.edge_src, dtype=np.int32), oec.n_real_atoms - 1)
    dst = np.minimum(np.asarray(oec.edge_dst, dtype=np.int32), oec.n_real_atoms - 1)
    shifts = np.asarray(oec.cell_shifts, dtype=np.float64)
    vecs_bohr = coords_bohr[dst] + shifts @ lat_bohr - coords_bohr[src]

    s_off = np.zeros((oec.n_edges_pad, oec.d_orb, oec.d_orb), dtype=np.float64)
    t_off_ha = np.zeros((oec.n_edges_pad, oec.d_orb, oec.d_orb), dtype=np.float64)
    for pos, (zi, zj) in enumerate(oec.active_edge_pairs):
        p_idx = np.asarray(oec.edge_indices_list[pos], dtype=np.int32)
        di, dj = dims[zi], dims[zj]
        v_sub = vecs_bohr[p_idx]
        s_off[p_idx, :di, :dj] = _eval_two_center_pair_np(oec.s_tables_list[pos], v_sub)
        t_off_ha[p_idx, :di, :dj] = _eval_two_center_pair_np(oec.t_tables_list[pos], v_sub)

    vnl_on_ha = np.zeros((oec.n_nodes_pad, oec.d_orb, oec.d_orb), dtype=np.float64)
    vnl_off_ha = np.zeros((oec.n_edges_pad, oec.d_orb, oec.d_orb), dtype=np.float64)

    for c_pos in range(len(oec.active_kb_zcs)):
        d_mat = np.asarray(oec.kb_d_mats[c_pos], dtype=np.float64)
        d_beta = oec.kb_dbeta_by_zc[c_pos]
        ov_chunks: list[np.ndarray] = []
        for z_pos, zi in enumerate(oec.kb_zis_by_zc[c_pos]):
            ia_arr = np.asarray(oec.kb_pair_ia_nested[c_pos][z_pos], dtype=np.int32)
            ca_arr = np.asarray(oec.kb_pair_ca_nested[c_pos][z_pos], dtype=np.int32)
            sh_arr = np.asarray(oec.kb_pair_sh_nested[c_pos][z_pos], dtype=np.float64)
            same_arr = np.asarray(oec.kb_pair_same_nested[c_pos][z_pos], dtype=bool)
            disp = coords_bohr[ca_arr] + sh_arr @ lat_bohr - coords_bohr[ia_arr]
            disp[same_arr] = 0.0
            ov_sub = _eval_two_center_pair_np(oec.kb_tables_nested[c_pos][z_pos], disp)
            di = dims[zi]
            if di < oec.d_orb:
                ov_pad = np.zeros((ov_sub.shape[0], oec.d_orb, d_beta), dtype=np.float64)
                ov_pad[:, :di, :] = ov_sub
            else:
                ov_pad = ov_sub
            ov_chunks.append(ov_pad)

        ov_all = jnp.asarray(np.concatenate(ov_chunks, axis=0), dtype=jnp.float64)
        d_mat_j = jnp.asarray(d_mat, dtype=jnp.float64)
        ov_on = ov_all[jnp.asarray(oec.kb_on_slot_list[c_pos], dtype=jnp.int32)]
        vnl_on_j = jnp.zeros((oec.n_nodes_pad, oec.d_orb, oec.d_orb), dtype=jnp.float64).at[
            jnp.asarray(oec.kb_on_ia_list[c_pos], dtype=jnp.int32)
        ].add(jnp.einsum("tab,bc,tdc->tad", ov_on, d_mat_j, ov_on))
        vnl_on_ha += np.asarray(vnl_on_j)
        vnl_off_j = jnp.zeros((oec.n_edges_pad, oec.d_orb, oec.d_orb), dtype=jnp.float64)
        for k_pos in range(len(oec.kb_off_keys_by_zc[c_pos])):
            e_arr_j = jnp.asarray(oec.kb_off_e_nested[c_pos][k_pos], dtype=jnp.int32)
            l_arr_j = jnp.asarray(oec.kb_off_l_nested[c_pos][k_pos], dtype=jnp.int32)
            r_arr_j = jnp.asarray(oec.kb_off_r_nested[c_pos][k_pos], dtype=jnp.int32)
            # Chunk large triple contractions to keep VRAM tiny while saturating GPU GEMM
            n_triples = int(e_arr_j.shape[0])
            t_chunk = 32768
            for t0 in range(0, n_triples, t_chunk):
                ov_l = ov_all[l_arr_j[t0 : t0 + t_chunk]]
                ov_r = ov_all[r_arr_j[t0 : t0 + t_chunk]]
                vnl_off_j = vnl_off_j.at[e_arr_j[t0 : t0 + t_chunk]].add(
                    jnp.einsum("tab,bc,tdc->tad", ov_l, d_mat_j, ov_r)
                )
        vnl_off_ha += np.asarray(vnl_off_j)

    s_on_np = np.asarray(oec.s_on_const, dtype=np.float64)
    h1e_on_ev = (np.asarray(oec.t_on_ha_const, dtype=np.float64) + vnl_on_ha) * HARTREE_TO_EV
    h1e_off_ev = (t_off_ha + vnl_off_ha) * HARTREE_TO_EV
    return s_on_np, s_off, h1e_on_ev, h1e_off_ev


def assemble_bloch_overlap_chol_inv_np(
    s_on: np.ndarray,
    s_off: np.ndarray,
    phases_fwd_np: np.ndarray,
    src_e: np.ndarray,
    dst_e: np.ndarray,
    emask_e: np.ndarray,
    valid_orb_idx_np: np.ndarray,
    n_real: int,
    d_max: int,
) -> np.ndarray:
    """Vectorized GPU Bloch overlap `S(k)` assembly + batched `L(k)^{-1}` Cholesky inverse.

    Shared by dense (`ks_engine.py`), OTF (`otf_blocks.py`), and streaming
    (`streaming.py`) context builders so every backend gets $O(E)$ GPU-accelerated
    assembly and bit-for-bit identical `chol_inv_sk`.
    """
    sk_j = assemble_bloch_jax(
        jnp.asarray(s_on, dtype=jnp.float64),
        jnp.asarray(s_off, dtype=jnp.float64),
        jnp.asarray(phases_fwd_np, dtype=jnp.complex128),
        jnp.asarray(src_e, dtype=jnp.int32),
        jnp.asarray(dst_e, dtype=jnp.int32),
        n_real,
        edge_mask=jnp.asarray(emask_e, dtype=bool),
        valid_orb_indices=jnp.asarray(valid_orb_idx_np, dtype=jnp.int32),
    )
    m_valid = int(sk_j.shape[-1])
    chol_j = jax.vmap(jnp.linalg.cholesky)(sk_j)
    if not bool(jnp.all(jnp.isfinite(chol_j))):
        raise np.linalg.LinAlgError("Matrix is not positive definite")
    eye_j = jnp.eye(m_valid, dtype=jnp.complex128)
    chol_inv_j = jax.vmap(
        lambda l_m: jax.scipy.linalg.solve_triangular(l_m, eye_j, lower=True)
    )(chol_j)
    return np.asarray(chol_inv_j, dtype=np.complex128)


# ---------------------------------------------------------------------------
# 3. Pure-JAX PyTree 3D Periodic Ewald & Smooth OTF Grid Context
# ---------------------------------------------------------------------------


class EwaldJAXContext(eqx.Module):
    """PyTree shift tables for `C^infty` JAX Ewald summation."""

    eta_bohr_inv: float = eqx.field(static=True)
    r_cut_bohr: float = eqx.field(static=True)
    g_cut_bohr_inv: float = eqx.field(static=True)
    charges: Array
    r_pair_ia: Array
    r_pair_jb: Array
    r_pair_shift: Array
    g_shifts_nz: Array


def compile_ewald_context(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    *,
    eta_bohr_inv: float | None = None,
    disp_margin_bohr: float = 0.45,
) -> EwaldJAXContext:
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    omega = abs(float(np.linalg.det(lat_bohr)))
    charges = np.array([upf_map[int(z)].z_valence for z in structure.atomic_numbers], dtype=np.float64)
    n_atoms = len(charges)

    if eta_bohr_inv is None:
        eta = math.sqrt(math.pi) * ((n_atoms / omega) ** (1.0 / 6.0))
        eta = max(0.25, min(eta, 1.2))
    else:
        eta = float(eta_bohr_inv)

    r_cut_ew = 6.5 / eta
    r_shifts = enumerate_lattice_translations(lat_bohr, r_cut_ew + disp_margin_bohr)
    p_ia, p_jb, p_sh = [], [], []
    for sh in r_shifts:
        is_zero = int(sh[0]) == 0 and int(sh[1]) == 0 and int(sh[2]) == 0
        t_vec = sh @ lat_bohr
        for ia in range(n_atoms):
            for jb in range(n_atoms):
                if is_zero and ia == jb:
                    continue
                d = float(np.linalg.norm(coords_bohr[ia] - coords_bohr[jb] + t_vec))
                if d <= r_cut_ew + disp_margin_bohr:
                    p_ia.append(ia)
                    p_jb.append(jb)
                    p_sh.append((int(sh[0]), int(sh[1]), int(sh[2])))

    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    g_cut_ew = 13.0 * eta
    g_shifts = enumerate_lattice_translations(b_vecs, g_cut_ew + 0.5)
    g_nz = [
        (int(g[0]), int(g[1]), int(g[2]))
        for g in g_shifts
        if not (int(g[0]) == 0 and int(g[1]) == 0 and int(g[2]) == 0)
        and float(np.dot(g @ b_vecs, g @ b_vecs)) <= (g_cut_ew + 0.25) ** 2
    ]

    return EwaldJAXContext(
        eta_bohr_inv=eta,
        r_cut_bohr=r_cut_ew,
        g_cut_bohr_inv=g_cut_ew,
        charges=jnp.asarray(charges),
        r_pair_ia=jnp.asarray(p_ia, dtype=jnp.int32),
        r_pair_jb=jnp.asarray(p_jb, dtype=jnp.int32),
        r_pair_shift=jnp.asarray(p_sh, dtype=jnp.int32) if p_sh else jnp.zeros((0, 3), dtype=jnp.int32),
        g_shifts_nz=jnp.asarray(g_nz, dtype=jnp.int32) if g_nz else jnp.zeros((0, 3), dtype=jnp.int32),
    )


@eqx.filter_jit
def compute_ewald_ion_energy_jax(
    ew_ctx: EwaldJAXContext,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> Array:
    """Evaluate 3D periodic Ewald ion-ion energy `E_II` in eV in pure JAX (`C^infty`)."""
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    coords_bohr = coords_angstrom[: ew_ctx.charges.shape[0]] / BOHR_TO_ANGSTROM
    omega = jnp.abs(jnp.linalg.det(lat_bohr))
    eta = ew_ctx.eta_bohr_inv

    if ew_ctx.r_pair_ia.shape[0] > 0:
        disp = (
            coords_bohr[ew_ctx.r_pair_ia]
            - coords_bohr[ew_ctx.r_pair_jb]
            + ew_ctx.r_pair_shift.astype(coords_bohr.dtype) @ lat_bohr
        )
        d = jnp.sqrt(jnp.sum(disp * disp, axis=-1))
        q_prod = ew_ctx.charges[ew_ctx.r_pair_ia] * ew_ctx.charges[ew_ctx.r_pair_jb]
        e_real = jnp.sum(0.5 * q_prod * jax.scipy.special.erfc(eta * d) / d)
    else:
        e_real = jnp.asarray(0.0, dtype=coords_bohr.dtype)

    b_vecs = 2.0 * math.pi * jnp.linalg.inv(lat_bohr).T
    if ew_ctx.g_shifts_nz.shape[0] > 0:
        g_vecs = ew_ctx.g_shifts_nz.astype(coords_bohr.dtype) @ b_vecs
        g2 = jnp.sum(g_vecs * g_vecs, axis=-1)
        phases = coords_bohr @ g_vecs.T
        sf_re = jnp.sum(ew_ctx.charges[:, None] * jnp.cos(phases), axis=0)
        sf_im = jnp.sum(ew_ctx.charges[:, None] * jnp.sin(phases), axis=0)
        sf2 = sf_re * sf_re + sf_im * sf_im
        e_recip = jnp.sum(
            (2.0 * math.pi / omega) * (jnp.exp(-g2 / (4.0 * eta * eta)) / g2) * sf2
        )
    else:
        e_recip = jnp.asarray(0.0, dtype=coords_bohr.dtype)

    e_self = -(eta / math.sqrt(math.pi)) * jnp.sum(ew_ctx.charges * ew_ctx.charges)
    q_tot = jnp.sum(ew_ctx.charges)
    e_bg = -(math.pi / (2.0 * eta * eta * omega)) * (q_tot * q_tot)
    return (e_real + e_recip + e_self + e_bg) * HARTREE_TO_EV


class CompiledSmoothOrbitalBasisTable(eqx.Module):
    """`C^2`-smooth reduced radial spline table `u_{l,zeta}(r) = R_{l,zeta}(r) / r^l` for grid NAOs."""

    species_table: tuple[int, ...] = eqx.field(static=True)
    shell_ls_by_sp: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    rcut_by_sp: Array
    knots_by_sp: Array
    n_intervals_by_sp: Array
    spline_c_by_sp: Array
    orb_shell_idx: Array
    orb_ylm_idx: Array
    orb_valid_mask: Array


def compile_smooth_orbital_basis_table(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    species_table: Sequence[int],
) -> CompiledSmoothOrbitalBasisTable:
    sp_tuple = tuple(int(z) for z in species_table)
    n_sp = len(sp_tuple)
    lmax = max(basis_map[z].lmax for z in sp_tuple)
    d_orb = max(basis_map[z].num_orbitals for z in sp_tuple)
    max_shells = max(len(basis_map[z].shells) for z in sp_tuple)
    max_knots = max(len(basis_map[z].r_grid_bohr) for z in sp_tuple)
    max_int = max_knots - 1

    _ = real_ylm_quantum(lmax, np.array([[0.0, 0.0, 1.0]], dtype=np.float64))

    rcut_arr = np.zeros((n_sp,), dtype=np.float64)
    knots_arr = np.zeros((n_sp, max_knots), dtype=np.float64)
    n_int_arr = np.zeros((n_sp,), dtype=np.int32)
    c_arr = np.zeros((n_sp, max_shells, 4, max_int), dtype=np.float64)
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

        orb_cursor = 0
        for ish, sh in enumerate(bas.shells):
            spl = _fit_reduced_radial_spline(bas.r_grid_bohr, sh.values, sh.l)
            c_arr[sp_i, ish, :, : n_k - 1] = spl.c
            deg = 2 * sh.l + 1
            for m_off in range(deg):
                sh_idx_arr[sp_i, orb_cursor] = ish
                ylm_idx_arr[sp_i, orb_cursor] = sh.l * sh.l + m_off
                valid_arr[sp_i, orb_cursor] = 1.0
                orb_cursor += 1

    return CompiledSmoothOrbitalBasisTable(
        species_table=sp_tuple,
        shell_ls_by_sp=tuple(tuple(basis_map[z].shell_ls) for z in sp_tuple),
        lmax=lmax,
        d_orb=d_orb,
        rcut_by_sp=jnp.asarray(rcut_arr),
        knots_by_sp=jnp.asarray(knots_arr),
        n_intervals_by_sp=jnp.asarray(n_int_arr),
        spline_c_by_sp=jnp.asarray(c_arr),
        orb_shell_idx=jnp.asarray(sh_idx_arr),
        orb_ylm_idx=jnp.asarray(ylm_idx_arr),
        orb_valid_mask=jnp.asarray(valid_arr),
    )


def _eval_smooth_nao_block_jax(
    disp_bohr: Array,
    sp_idx: Array,
    img_valid: Array,
    point_mask: Array,
    basis_table: CompiledSmoothOrbitalBasisTable,
) -> Array:
    r2 = jnp.sum(disp_bohr * disp_bohr, axis=-1)
    rsh_all = regular_solid_harmonics_jax(basis_table.lmax, disp_bohr)
    pt_valid = point_mask > 0.5

    def _eval_img(r2_k: Array, rsh_k: Array, sp: Array, im_v: Array) -> Array:
        u_sh = eval_reduced_spline_c2_jax(
            r2_k,
            basis_table.knots_by_sp[sp],
            basis_table.n_intervals_by_sp[sp],
            basis_table.spline_c_by_sp[sp],
            basis_table.rcut_by_sp[sp],
        ).T
        u_orb = jnp.take(u_sh, basis_table.orb_shell_idx[sp], axis=0)
        rsh_orb = jnp.take(rsh_k, basis_table.orb_ylm_idx[sp], axis=-1).T
        v_mask = basis_table.orb_valid_mask[sp][:, None]
        active = im_v & pt_valid
        return jnp.where(active[None, :], u_orb * rsh_orb * v_mask, 0.0)

    phi_mk = jax.vmap(_eval_img)(r2, rsh_all, sp_idx, img_valid)
    return phi_mk.reshape(disp_bohr.shape[0] * basis_table.d_orb, disp_bohr.shape[1])


# ---------------------------------------------------------------------------
# 4. Degenerate-Safe `@jax.custom_jvp` Daleckii-Krein `(rho, W, mu)` Solver
# ---------------------------------------------------------------------------


def _find_fermi_level_bisection_jax(
    eigvals: Array,
    k_weights: Array,
    n_electrons: float,
    kt: Array,
    spin_degeneracy: float,
    smearing_type: SmearingType = "fd",
) -> Array:
    return _find_fermi_level_bisection(
        eigvals, k_weights, n_electrons, kt, spin_degeneracy, smearing_type
    )


@partial(jax.custom_jvp, nondiff_argnums=(3, 4, 5, 6))
def _ortho_rho_and_ew_jvp_boundary(
    h_re: Array,
    h_im: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array, Array]:
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    mu = _find_fermi_level_bisection_jax(
        eigvals, k_weights, n_electrons, kt, spin_degeneracy, smearing_type
    )
    f_occ, _, _ = smearing_occ_deriv_entropy_jax(
        eigvals, mu, kt, spin_degeneracy, smearing_type
    )
    ew_occ = f_occ * eigvals

    rho = jnp.einsum("kmn,kn,kln->kml", evecs, f_occ.astype(evecs.dtype), jnp.conj(evecs))
    ew = jnp.einsum("kmn,kn,kln->kml", evecs, ew_occ.astype(evecs.dtype), jnp.conj(evecs))
    rho = 0.5 * (rho + jnp.conj(jnp.swapaxes(rho, -1, -2)))
    ew = 0.5 * (ew + jnp.conj(jnp.swapaxes(ew, -1, -2)))
    return jnp.real(rho), jnp.imag(rho), jnp.real(ew), jnp.imag(ew), mu


@_ortho_rho_and_ew_jvp_boundary.defjvp
def _ortho_rho_and_ew_jvp_rule(
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
    smearing_type: SmearingType,
    primals: tuple[Array, Array, Array],
    tangents: tuple[Array, Array, Array],
):
    h_re, h_im, k_weights = primals
    dh_re, dh_im, dk_w = tangents
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    dh_mat = 0.5 * (
        (dh_re + jnp.swapaxes(dh_re, -1, -2)) + 1.0j * (dh_im - jnp.swapaxes(dh_im, -1, -2))
    )
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    mu = _find_fermi_level_bisection_jax(
        eigvals, k_weights, n_electrons, kt, spin_degeneracy, smearing_type
    )
    f_occ, df_de, _ = smearing_occ_deriv_entropy_jax(
        eigvals, mu, kt, spin_degeneracy, smearing_type
    )
    ew_occ = f_occ * eigvals

    rho = jnp.einsum("kmn,kn,kln->kml", evecs, f_occ.astype(evecs.dtype), jnp.conj(evecs))
    ew = jnp.einsum("kmn,kn,kln->kml", evecs, ew_occ.astype(evecs.dtype), jnp.conj(evecs))
    rho = 0.5 * (rho + jnp.conj(jnp.swapaxes(rho, -1, -2)))
    ew = 0.5 * (ew + jnp.conj(jnp.swapaxes(ew, -1, -2)))
    primal_out = (jnp.real(rho), jnp.imag(rho), jnp.real(ew), jnp.imag(ew), mu)

    dh_eig = jnp.einsum("kmn,kml,klp->knp", jnp.conj(evecs), dh_mat, evecs)
    de_diag = jnp.real(jnp.diagonal(dh_eig, axis1=-2, axis2=-1))

    dos_tot = jnp.sum(k_weights[:, None] * (-df_de))
    num_mu = jnp.sum(k_weights[:, None] * (-df_de) * de_diag) - jnp.sum(dk_w[:, None] * f_occ)
    safe_dos = jnp.where(jnp.abs(dos_tot) > 1.0e-20, dos_tot, 1.0)
    dmu = jnp.where(jnp.abs(dos_tot) > 1.0e-20, num_mu / safe_dos, 0.0)

    de_mat = eigvals[:, :, None] - eigvals[:, None, :]
    near = jnp.abs(de_mat) < (1.0e-6 * kt)
    safe_de = jnp.where(near, jnp.ones_like(de_mat), de_mat)

    k_rho = jnp.where(
        near,
        0.5 * (df_de[:, :, None] + df_de[:, None, :]),
        (f_occ[:, :, None] - f_occ[:, None, :]) / safe_de,
    )
    dg_de = f_occ + eigvals * df_de
    k_ew = jnp.where(
        near,
        0.5 * (dg_de[:, :, None] + dg_de[:, None, :]),
        (ew_occ[:, :, None] - ew_occ[:, None, :]) / safe_de,
    )

    idx = jnp.arange(eigvals.shape[-1])
    drho_eig = (k_rho.astype(dh_eig.dtype) * dh_eig).at[:, idx, idx].add(
        (-df_de * dmu).astype(dh_eig.dtype)
    )
    dew_eig = (k_ew.astype(dh_eig.dtype) * dh_eig).at[:, idx, idx].add(
        (-eigvals * df_de * dmu).astype(dh_eig.dtype)
    )

    drho = jnp.einsum("kmn,knp,klp->kml", evecs, drho_eig, jnp.conj(evecs))
    dew = jnp.einsum("kmn,knp,klp->kml", evecs, dew_eig, jnp.conj(evecs))
    drho = 0.5 * (drho + jnp.conj(jnp.swapaxes(drho, -1, -2)))
    dew = 0.5 * (dew + jnp.conj(jnp.swapaxes(dew, -1, -2)))
    return primal_out, (jnp.real(drho), jnp.imag(drho), jnp.real(dew), jnp.imag(dew), dmu)


def solve_realspace_rho_and_ew_jax(
    h_onsite: Array,
    h_offsite: Array,
    s_onsite: Array,
    s_offsite: Array,
    phases_fwd: Array,
    k_weights: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    n_real_atoms: int,
    n_nodes_pad: int,
    d_orb: int,
    valid_orb_indices: Array,
    *,
    n_electrons: float,
    smearing_ev: float = 0.02,
    spin_degeneracy: float = 2.0,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array, Array]:
    """Solve `(H(k), S(k))` for real-space `(rho_on, rho_off, ew_on, ew_off, mu)` with dynamic `S(R)`."""
    sm_type = normalize_smearing_type(smearing_type)
    hk = assemble_bloch_jax(
        h_onsite,
        h_offsite,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        edge_mask=edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    sk = assemble_bloch_jax(
        s_onsite,
        s_offsite,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        edge_mask=edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=sk.dtype), sk.shape)
    w_k = jax.vmap(lambda lm, em: jax.scipy.linalg.solve_triangular(lm, em, lower=True))(
        chol_l, eye_m
    )
    w_dag = jnp.conj(jnp.swapaxes(w_k, -1, -2))
    h_ortho = w_k @ hk @ w_dag
    h_ortho = 0.5 * (h_ortho + jnp.conj(jnp.swapaxes(h_ortho, -1, -2)))

    r_re, r_im, ew_re, ew_im, mu = _ortho_rho_and_ew_jvp_boundary(
        jnp.real(h_ortho),
        jnp.imag(h_ortho),
        k_weights,
        float(n_electrons),
        float(smearing_ev),
        float(spin_degeneracy),
        sm_type,
    )
    rho_ao = w_dag @ (r_re + 1.0j * r_im) @ w_k
    ew_ao = w_dag @ (ew_re + 1.0j * ew_im) @ w_k
    rho_ao = 0.5 * (rho_ao + jnp.conj(jnp.swapaxes(rho_ao, -1, -2)))
    ew_ao = 0.5 * (ew_ao + jnp.conj(jnp.swapaxes(ew_ao, -1, -2)))

    rho_on, rho_off = bloch_to_real_space_density_jax(
        rho_ao,
        k_weights,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        n_nodes_pad,
        edge_mask=edge_mask,
        d_orb=d_orb,
        valid_orb_indices=valid_orb_indices,
    )
    ew_on, ew_off = bloch_to_real_space_density_jax(
        ew_ao,
        k_weights,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        n_nodes_pad,
        edge_mask=edge_mask,
        d_orb=d_orb,
        valid_orb_indices=valid_orb_indices,
    )
    return rho_on, rho_off, ew_on, ew_off, mu


# ---------------------------------------------------------------------------
# 5. Coordinate-Differentiable Periodic KS PyTree Context
# ---------------------------------------------------------------------------


class DifferentiableKSContext(eqx.Module):
    """PyTree periodic NAO Kohn-Sham context (`C^2` in nuclear positions, zero HLO constant baking)."""

    name: str = eqx.field(static=True)
    species_table: tuple[int, ...] = eqx.field(static=True)
    atomic_numbers_tuple: tuple[int, ...] = eqx.field(static=True)
    uniq_z: tuple[int, ...] = eqx.field(static=True)
    n_real_atoms: int = eqx.field(static=True)
    n_nodes_pad: int = eqx.field(static=True)
    n_edges_pad: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    n_electrons: float = eqx.field(static=True)
    cutoff_angstrom: float = eqx.field(static=True)
    grid_shape: tuple[int, int, int] = eqx.field(static=True)
    has_nlcc: bool = eqx.field(static=True)
    nlcc_z_flags: tuple[bool, ...] = eqx.field(static=True)

    lattice_angstrom: Array
    cart_coords_angstrom: Array
    graph: PeriodicCrystalGraph
    k_frac: Array
    k_weights: Array
    phases_fwd: Array
    valid_orb_indices: Array
    one_e_ctx: CompiledOneElectronContext
    ewald_ctx: EwaldJAXContext
    smooth_basis_table: CompiledSmoothOrbitalBasisTable

    fft_freq_1: Array
    fft_freq_2: Array
    fft_freq_3: Array
    sph_mask: Array
    g_cart_masked: Array
    coulomb_kernel: Array
    atom_indices_per_z: tuple[Array, ...]
    form_vloc_per_z: tuple[Array, ...]
    form_core_per_z: tuple[Array | None, ...]

    blk_grid_idx: Array
    blk_point_mask: Array
    blk_img_atom: Array
    blk_img_shift: Array
    blk_img_sp_idx: Array
    blk_img_valid: Array
    blk_pair_is_onsite: Array
    blk_pair_is_offsite: Array
    blk_pair_idx: Array

    @property
    def structure(self) -> CrystalStructure:
        return CrystalStructure(
            lattice=np.asarray(self.lattice_angstrom, dtype=np.float64),
            atomic_numbers=np.asarray(self.atomic_numbers_tuple, dtype=np.int32),
            cart_coords=np.asarray(self.cart_coords_angstrom, dtype=np.float64),
        )


def _partition_dynamic_otf_blocks(
    structure: CrystalStructure,
    padded_graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    species_table: Sequence[int],
    grid_shape: tuple[int, int, int],
    *,
    disp_margin_bohr: float = 0.45,
    target_block_points: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from collections import deque

    from generative_h.dft.otf_blocks import (
        _enumerate_candidate_atom_images_np,
        _fill_block_pair_tables_np,
    )

    n1, n2, n3 = grid_shape
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    z_to_sp = {int(z): i for i, z in enumerate(species_table)}
    atom_sp = np.array([z_to_sp[int(z)] for z in structure.atomic_numbers], dtype=np.int32)
    atom_rcuts = np.array(
        [basis_map[int(z)].rcut_bohr + disp_margin_bohr for z in structure.atomic_numbers],
        dtype=np.float64,
    )
    max_rc = float(np.max(atom_rcuts))

    act_flat, act_i1, act_i2, act_i3 = compute_active_grid_indices(
        lat_bohr, coords_bohr, max_rc, grid_shape
    )
    n_act = len(act_flat)
    act_frac = np.stack([act_i1 / n1, act_i2 / n2, act_i3 / n3], axis=-1)
    act_cart = act_frac @ lat_bohr
    glob_min = act_cart.min(axis=0) if n_act > 0 else np.zeros((3,), dtype=np.float64)
    glob_max = act_cart.max(axis=0) if n_act > 0 else np.zeros((3,), dtype=np.float64)

    cell_diag = float(np.linalg.norm(np.abs(lat_bohr).sum(axis=0)))
    all_shifts = enumerate_lattice_translations(lat_bohr, max_rc + cell_diag + 0.5)
    cand_centers, cand_atoms, cand_sps, cand_rcuts, cand_shifts = (
        _enumerate_candidate_atom_images_np(
            all_shifts, lat_bohr, coords_bohr, atom_sp, atom_rcuts, glob_min, glob_max
        )
    )

    if n_act > 0:
        ext1 = max(1, int(act_i1.max() - act_i1.min() + 1))
        ext2 = max(1, int(act_i2.max() - act_i2.min() + 1))
        ext3 = max(1, int(act_i3.max() - act_i3.min() + 1))
        scale = (float(target_block_points) / max(1.0, float(ext1 * ext2 * ext3))) ** (1.0 / 3.0)
        st1 = max(1, int(round(ext1 * scale)))
        st2 = max(1, int(round(ext2 * scale)))
        st3 = max(1, int(round(ext3 * scale)))
        t1 = (act_i1 - act_i1.min()) // st1
        t2 = (act_i2 - act_i2.min()) // st2
        t3 = (act_i3 - act_i3.min()) // st3
        nt2, nt3 = int(t2.max()) + 1, int(t3.max()) + 1
        tile_keys = (t1.astype(np.int64) * nt2 + t2.astype(np.int64)) * nt3 + t3.astype(np.int64)
        order = np.argsort(tile_keys, kind="stable")
        split_pos = np.where(np.diff(tile_keys[order]) != 0)[0] + 1
        work_queue: deque[np.ndarray] = deque(g for g in np.split(order, split_pos) if len(g) > 0)
    else:
        work_queue = deque()

    def _intersect(pt_idx: np.ndarray) -> np.ndarray:
        if len(pt_idx) == 0 or len(cand_centers) == 0:
            return np.zeros((0,), dtype=np.int32)
        pts_b = act_cart[pt_idx]
        b_min, b_max = pts_b.min(axis=0), pts_b.max(axis=0)
        b_mid, b_half = 0.5 * (b_min + b_max), 0.5 * (b_max - b_min)
        excess = np.maximum(0.0, np.abs(cand_centers - b_mid[None, :]) - b_half[None, :])
        surv = np.where(np.sum(excess * excess, axis=-1) < (cand_rcuts * cand_rcuts))[0]
        if len(surv) == 0:
            return np.zeros((0,), dtype=np.int32)
        diff = pts_b[None, :, :] - cand_centers[surv, None, :]
        keep = np.min(np.sum(diff * diff, axis=-1), axis=1) < (cand_rcuts[surv] ** 2)
        return surv[keep].astype(np.int32)

    final_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    while work_queue:
        grp = work_queue.popleft()
        if len(grp) > target_block_points:
            pts_g = act_cart[grp]
            ax = int(np.argmax(pts_g.max(axis=0) - pts_g.min(axis=0)))
            ord_ax = np.argsort(pts_g[:, ax], kind="stable")
            mid = len(grp) // 2
            work_queue.appendleft(grp[ord_ax[mid:]])
            work_queue.appendleft(grp[ord_ax[:mid]])
            continue
        final_blocks.append((grp, _intersect(grp)))

    if not final_blocks:
        final_blocks.append((np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)))

    n_blk = len(final_blocks)
    pts_cap = max(1, max(len(g) for g, _ in final_blocks))
    max_img_obs = max(len(im) for _, im in final_blocks)
    img_cap = max(1, max_img_obs)

    if n_act < n1 * n2 * n3:
        used = np.zeros((n1 * n2 * n3,), dtype=bool)
        used[act_flat] = True
        dummy_g = int(np.argmin(used))
    else:
        dummy_g = 0

    blk_grid_idx = np.full((n_blk, pts_cap), dummy_g, dtype=np.int32)
    blk_point_mask = np.zeros((n_blk, pts_cap), dtype=np.float64)
    blk_img_atom = np.zeros((n_blk, img_cap), dtype=np.int32)
    blk_img_shift = np.zeros((n_blk, img_cap, 3), dtype=np.int32)
    blk_img_sp = np.zeros((n_blk, img_cap), dtype=np.int32)
    blk_img_valid = np.zeros((n_blk, img_cap), dtype=bool)

    for bi, (grp, imgs) in enumerate(final_blocks):
        kb, mb = len(grp), len(imgs)
        if kb > 0:
            blk_grid_idx[bi, :kb] = act_flat[grp].astype(np.int32)
            blk_point_mask[bi, :kb] = 1.0
        if mb > 0:
            blk_img_atom[bi, :mb] = cand_atoms[imgs]
            blk_img_shift[bi, :mb] = cand_shifts[imgs]
            blk_img_sp[bi, :mb] = cand_sps[imgs]
            blk_img_valid[bi, :mb] = True

    blk_pair_on, blk_pair_off, blk_pair_idx, _, _ = _fill_block_pair_tables_np(
        padded_graph, blk_img_atom, blk_img_shift, blk_img_valid, max_img_obs
    )

    return (
        blk_grid_idx,
        blk_point_mask,
        blk_img_atom,
        blk_img_shift,
        blk_img_sp,
        blk_img_valid,
        blk_pair_on,
        blk_pair_off,
        blk_pair_idx,
    )


def build_differentiable_ks_context(
    name: str,
    structure: CrystalStructure,
    raw_graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    species_table: Sequence[int] | None = None,
    cutoff_angstrom: float = 8.7,
    ecut_rho_ry: float = 135.0,
    kmesh: tuple[int, int, int] = (6, 6, 1),
    net_charge: float | None = None,
    disp_margin_bohr: float = 0.45,
    grid_shape: tuple[int, int, int] | None = None,
    otf_block_config: OTFBlockConfig | None = None,
    verify_pp_orb_match: bool = True,
) -> DifferentiableKSContext:
    """Build a PyTree coordinate-differentiable periodic NAO Kohn-Sham context."""
    n_real = len(structure.atomic_numbers)
    uniq_z = tuple(sorted({int(z) for z in structure.atomic_numbers}))
    if verify_pp_orb_match:
        validate_pp_orb_maps(basis_map, upf_map, species=uniq_z)
    sp_tuple = uniq_z if species_table is None else tuple(int(z) for z in species_table)
    min_req_cut = 2.0 * max(basis_map[z].rcut_bohr for z in uniq_z) * BOHR_TO_ANGSTROM
    if cutoff_angstrom < min_req_cut - 1.0e-3:
        raise ValueError(
            f"cutoff_angstrom={cutoff_angstrom:.4f} A truncates NAO overlap (requires >= 2*rcut = "
            f"{min_req_cut:.4f} A so Bloch S(k) remains strictly positive definite)."
        )
    d_max = max(basis_map[z].num_orbitals for z in sp_tuple)

    max_nodes_pad = n_real + 1
    max_edges_pad = int(np.sum(np.asarray(raw_graph.edge_mask))) + 1
    p_graph = _pad_periodic_graph_fast_np(raw_graph, max_nodes_pad, max_edges_pad, cutoff_angstrom)

    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    if grid_shape is None:
        grid_shape = _choose_fft_grid_shape(lat_bohr, ecut_rho_ry)
    else:
        grid_shape = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    n1, n2, n3 = grid_shape
    omega = abs(float(np.linalg.det(lat_bohr)))

    k_frac_np, k_weights_np = make_monkhorst_pack_kmesh(
        kmesh[0], kmesh[1], kmesh[2], time_reversal_reduce=True
    )
    shifts_np = np.asarray(p_graph.cell_shifts, dtype=np.float64)
    phases_fwd_np = np.exp(2.0j * np.pi * (k_frac_np @ shifts_np.T))
    valid_orb_idx_np = build_valid_orbital_indices(structure.atomic_numbers, basis_map, d_max)

    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    f1 = np.fft.fftfreq(n1) * n1
    f2 = np.fft.fftfreq(n2) * n2
    f3 = np.fft.fftfreq(n3) * n3
    gg1, gg2, gg3 = np.meshgrid(f1, f2, f3, indexing="ij")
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
    atom_indices_per_z: list[Array] = []
    form_vloc_per_z: list[Array] = []
    form_core_per_z: list[Array | None] = []
    nlcc_flags: list[bool] = []
    has_nlcc = False

    for z in uniq_z:
        atom_indices_per_z.append(
            jnp.asarray(
                [ia for ia, za in enumerate(structure.atomic_numbers) if int(za) == z], dtype=jnp.int32
            )
        )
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
        form_vloc_per_z.append(jnp.asarray((form_u[g_inv].reshape(n1, n2, n3)) * sph_mask))

        if upf.has_nlcc and upf.rho_core_bohr3 is not None:
            has_nlcc = True
            nlcc_flags.append(True)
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
            form_core_per_z.append(jnp.asarray((form_c[g_inv].reshape(n1, n2, n3)) * sph_mask))
        else:
            nlcc_flags.append(False)
            form_core_per_z.append(None)

    g_cart_masked = g_cart * sph_mask[..., None]
    coulomb_kernel = np.where(
        (g2_norm > 1e-12) & sph_mask, 4.0 * math.pi / np.maximum(g2_norm, 1e-30), 0.0
    )

    one_e_ctx = compile_one_electron_context(
        structure, p_graph, basis_map, upf_map, disp_margin_bohr=disp_margin_bohr, d_max=d_max
    )
    ewald_ctx = compile_ewald_context(structure, upf_map, disp_margin_bohr=disp_margin_bohr)
    smooth_tbl = compile_smooth_orbital_basis_table(basis_map, sp_tuple)

    target_pts = 256 if otf_block_config is None else otf_block_config.target_block_points
    (
        blk_grid_idx,
        blk_point_mask,
        blk_img_atom,
        blk_img_shift,
        blk_img_sp,
        blk_img_valid,
        blk_pair_on,
        blk_pair_off,
        blk_pair_idx,
    ) = _partition_dynamic_otf_blocks(
        structure,
        p_graph,
        basis_map,
        sp_tuple,
        grid_shape,
        disp_margin_bohr=disp_margin_bohr,
        target_block_points=target_pts,
    )
    z_ion_tot = sum(float(upf_map[int(z)].z_valence) for z in structure.atomic_numbers)
    q_net = float(structure.net_charge if net_charge is None else net_charge)
    n_elec = z_ion_tot - q_net
    if n_elec <= 0.0:
        raise ValueError(
            f"Invalid net_charge={q_net} for {name}: yields non-positive n_electrons={n_elec} "
            f"(neutral Z_ion={z_ion_tot})."
        )

    return DifferentiableKSContext(
        name=name,
        species_table=sp_tuple,
        atomic_numbers_tuple=tuple(int(z) for z in structure.atomic_numbers),
        uniq_z=uniq_z,
        n_real_atoms=n_real,
        n_nodes_pad=max_nodes_pad,
        n_edges_pad=max_edges_pad,
        d_orb=d_max,
        n_electrons=n_elec,
        cutoff_angstrom=cutoff_angstrom,
        grid_shape=grid_shape,
        has_nlcc=has_nlcc,
        nlcc_z_flags=tuple(nlcc_flags),
        lattice_angstrom=jnp.asarray(structure.lattice, dtype=jnp.float64),
        cart_coords_angstrom=jnp.asarray(structure.cart_coords, dtype=jnp.float64),
        graph=p_graph,
        k_frac=jnp.asarray(k_frac_np, dtype=jnp.float64),
        k_weights=jnp.asarray(k_weights_np, dtype=jnp.float64),
        phases_fwd=jnp.asarray(phases_fwd_np, dtype=jnp.complex128),
        valid_orb_indices=jnp.asarray(valid_orb_idx_np, dtype=jnp.int32),
        one_e_ctx=one_e_ctx,
        ewald_ctx=ewald_ctx,
        smooth_basis_table=smooth_tbl,
        fft_freq_1=jnp.asarray(f1, dtype=jnp.float64),
        fft_freq_2=jnp.asarray(f2, dtype=jnp.float64),
        fft_freq_3=jnp.asarray(f3, dtype=jnp.float64),
        sph_mask=jnp.asarray(sph_mask.astype(np.float64)),
        g_cart_masked=jnp.asarray(g_cart_masked, dtype=jnp.float64),
        coulomb_kernel=jnp.asarray(coulomb_kernel, dtype=jnp.float64),
        atom_indices_per_z=tuple(atom_indices_per_z),
        form_vloc_per_z=tuple(form_vloc_per_z),
        form_core_per_z=tuple(form_core_per_z),
        blk_grid_idx=jnp.asarray(blk_grid_idx, dtype=jnp.int32),
        blk_point_mask=jnp.asarray(blk_point_mask, dtype=jnp.float64),
        blk_img_atom=jnp.asarray(blk_img_atom, dtype=jnp.int32),
        blk_img_shift=jnp.asarray(blk_img_shift, dtype=jnp.int32),
        blk_img_sp_idx=jnp.asarray(blk_img_sp, dtype=jnp.int32),
        blk_img_valid=jnp.asarray(blk_img_valid),
        blk_pair_is_onsite=jnp.asarray(blk_pair_on),
        blk_pair_is_offsite=jnp.asarray(blk_pair_off),
        blk_pair_idx=jnp.asarray(blk_pair_idx, dtype=jnp.int32),
    )


def update_graph_coords_jax(
    graph: PeriodicCrystalGraph,
    coords_angstrom: Array,
    lattice_angstrom: Array,
    cutoff_angstrom: float,
) -> PeriodicCrystalGraph:
    """Differentiably update `edge_vec` and `edge_dist` of a static-topology `PeriodicCrystalGraph`."""
    n_real = coords_angstrom.shape[0]
    n_pad = graph.node_mask.shape[0]
    dt = coords_angstrom.dtype
    if n_pad > n_real:
        coords_pad = jnp.pad(coords_angstrom, ((0, n_pad - n_real), (0, 0)), constant_values=0.0)
    else:
        coords_pad = coords_angstrom

    raw_vec = (
        coords_pad[graph.edge_dst]
        + graph.cell_shifts.astype(dt) @ lattice_angstrom
        - coords_pad[graph.edge_src]
    )
    dummy_vec = jnp.array([0.0, 0.0, cutoff_angstrom + 1.0], dtype=dt)
    edge_vec = jnp.where(graph.edge_mask[:, None], raw_vec, dummy_vec)
    edge_dist = jnp.sqrt(jnp.sum(edge_vec * edge_vec, axis=-1))
    return eqx.tree_at(lambda g: (g.edge_vec, g.edge_dist), graph, (edge_vec, edge_dist))


def _eval_vloc_and_nlcc_jax(
    dctx: DifferentiableKSContext,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> tuple[Array, Array | None]:
    n1, n2, n3 = dctx.grid_shape
    inv_lat = jnp.linalg.inv(lattice_angstrom)
    frac = coords_angstrom[: dctx.n_real_atoms] @ inv_lat

    e1 = jnp.exp(-2.0j * math.pi * (frac[:, 0:1] * dctx.fft_freq_1[None, :]))
    e2 = jnp.exp(-2.0j * math.pi * (frac[:, 1:2] * dctx.fft_freq_2[None, :]))
    e3 = jnp.exp(-2.0j * math.pi * (frac[:, 2:3] * dctx.fft_freq_3[None, :]))

    vloc_g = jnp.zeros((n1, n2, n3), dtype=jnp.complex128)
    core_g = jnp.zeros((n1, n2, n3), dtype=jnp.complex128) if dctx.has_nlcc else None

    for pos in range(len(dctx.uniq_z)):
        a_idx = dctx.atom_indices_per_z[pos]
        sf_z = jnp.einsum("ai,aj,ak->ijk", e1[a_idx], e2[a_idx], e3[a_idx])
        vloc_g = vloc_g + dctx.form_vloc_per_z[pos] * sf_z
        if core_g is not None and dctx.nlcc_z_flags[pos]:
            f_core = dctx.form_core_per_z[pos]
            assert f_core is not None
            core_g = core_g + f_core * sf_z

    n_tot = float(n1 * n2 * n3)
    vloc_r = jnp.real(jnp.fft.ifftn(vloc_g) * n_tot)
    if core_g is None:
        return vloc_r, None
    core_raw = jnp.real(jnp.fft.ifftn(core_g) * n_tot)
    core_r = 0.5 * (core_raw + jnp.sqrt(core_raw * core_raw + 1.0e-12))
    return vloc_r, core_r


def _eval_dynamic_otf_grid_density_jax(
    dctx: DifferentiableKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> Array:
    """Evaluate 3D grid density `n_full(r; rho, R)` via flat `jax.lax.scan` (fast compile, low memory)."""
    n1, n2, n3 = dctx.grid_shape
    n_grid_tot = n1 * n2 * n3
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    coords_bohr = coords_angstrom[: dctx.n_real_atoms] / BOHR_TO_ANGSTROM
    d_orb = dctx.smooth_basis_table.d_orb
    n2_i, n3_i = int(n2), int(n3)
    n23_i = n2_i * n3_i

    @jax.checkpoint
    def _scan_block(
        n_acc: Array,
        xs: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, None]:
        g_idx, pt_mask, im_atom, im_sh, im_sp, im_valid, is_on, is_off, p_idx = xs
        i1 = g_idx // n23_i
        rem = g_idx - i1 * n23_i
        i2 = rem // n3_i
        i3 = rem - i2 * n3_i
        frac_pts = jnp.stack(
            [
                i1.astype(lat_bohr.dtype) / float(n1),
                i2.astype(lat_bohr.dtype) / float(n2),
                i3.astype(lat_bohr.dtype) / float(n3),
            ],
            axis=-1,
        )
        pts_bohr = frac_pts @ lat_bohr
        im_centers = coords_bohr[im_atom] + im_sh.astype(lat_bohr.dtype) @ lat_bohr
        disp = pts_bohr[None, :, :] - im_centers[:, None, :]

        phi_b = _eval_smooth_nao_block_jax(disp, im_sp, im_valid, pt_mask, dctx.smooth_basis_table)
        on_gather = rho_onsite[jnp.where(is_on, p_idx, 0)]
        off_gather = rho_offsite[jnp.where(is_off, p_idx, 0)]
        z_blk = jnp.zeros_like(on_gather)
        p_blk = jnp.where(
            is_on[:, :, None, None],
            on_gather,
            jnp.where(is_off[:, :, None, None], off_gather, z_blk),
        )
        m_pad = im_atom.shape[0]
        p_mat = p_blk.transpose(0, 2, 1, 3).reshape(m_pad * d_orb, m_pad * d_orb)
        n_b = jnp.sum(phi_b * (p_mat @ phi_b), axis=0) * pt_mask
        return n_acc.at[g_idx].add(n_b), None

    n_init = jnp.zeros((n_grid_tot,), dtype=rho_onsite.dtype)
    n_flat, _ = jax.lax.scan(
        _scan_block,
        n_init,
        (
            dctx.blk_grid_idx,
            dctx.blk_point_mask,
            dctx.blk_img_atom,
            dctx.blk_img_shift,
            dctx.blk_img_sp_idx,
            dctx.blk_img_valid,
            dctx.blk_pair_is_onsite,
            dctx.blk_pair_is_offsite,
            dctx.blk_pair_idx,
        ),
    )
    return n_flat.reshape(n1, n2, n3)


def evaluate_coord_ks_total_energy_jax(
    dctx: DifferentiableKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
    coords_angstrom: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    h1e_override: tuple[Array, Array] | None = None,
) -> Array:
    """Evaluate exact total Kohn-Sham energy `E_KS(rho, R)` in eV as a pure `C^2` JAX function."""
    lat_ang = dctx.lattice_angstrom
    lat_bohr = lat_ang / BOHR_TO_ANGSTROM
    omega = jnp.abs(jnp.linalg.det(lat_bohr))
    n1, n2, n3 = dctx.grid_shape
    dv = omega / float(n1 * n2 * n3)

    if h1e_override is None:
        _, _, h1e_on, h1e_off = compute_one_electron_matrices_jax(dctx.one_e_ctx, coords_angstrom, lat_ang)
    else:
        h1e_on, h1e_off = h1e_override

    e_1e = jnp.sum(rho_onsite * h1e_on) + jnp.sum(rho_offsite * h1e_off)
    n_full = _eval_dynamic_otf_grid_density_jax(dctx, rho_onsite, rho_offsite, coords_angstrom, lat_ang)
    vloc_r, rho_core_r = _eval_vloc_and_nlcc_jax(dctx, coords_angstrom, lat_ang)
    e_loc = dv * jnp.sum(n_full * vloc_r) * HARTREE_TO_EV
    e_h, e_xc = ks_hartree_and_xc_ev(
        n_full,
        dctx.g_cart_masked,
        dctx.coulomb_kernel,
        omega,
        dv,
        xc_functional,
        rho_core_full=rho_core_r,
    )
    e_ii = compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords_angstrom, lat_ang)
    return e_1e + e_loc + e_h + e_xc + e_ii


@eqx.filter_jit
def _jit_fock_from_rho(
    dctx: DifferentiableKSContext,
    r_on: Array,
    r_off: Array,
    coords: Array,
    h1_on: Array,
    h1_off: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    def _e_fn(rp: tuple[Array, Array]) -> Array:
        return evaluate_coord_ks_total_energy_jax(
            dctx, rp[0], rp[1], coords, xc_functional=xc_functional, h1e_override=(h1_on, h1_off)
        )

    e_val, (hon_r, hoff_r) = jax.value_and_grad(_e_fn)((r_on, r_off))
    nm = dctx.graph.node_mask[:, None, None].astype(hon_r.dtype)
    em = dctx.graph.edge_mask[:, None, None].astype(hoff_r.dtype)
    hon = 0.5 * (hon_r + jnp.swapaxes(hon_r, -1, -2)) * nm
    hoff = 0.5 * (hoff_r + jnp.swapaxes(hoff_r[dctx.graph.conj_edge_index], -1, -2)) * em
    return e_val, hon, hoff


@eqx.filter_jit
def _jit_rho_from_h(
    dctx: DifferentiableKSContext,
    hon: Array,
    hoff: Array,
    s_on: Array,
    s_off: Array,
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    r_on, r_off, _, _, mu_v = solve_realspace_rho_and_ew_jax(
        hon,
        hoff,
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
        smearing_type=smearing_type,
    )
    return r_on, r_off, mu_v


def evaluate_coord_fock_map_jax(
    dctx: DifferentiableKSContext,
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    coords_angstrom: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    """Self-consistent Fock operator `(H_in, R) -> (E_tot, H_out_on, H_out_off)` differentiable in `(H, R)`."""
    lat_ang = dctx.lattice_angstrom
    s_on, s_off, h1e_on, h1e_off = compute_one_electron_matrices_jax(
        dctx.one_e_ctx, coords_angstrom, lat_ang
    )
    rho_on, rho_off, _, _, _ = solve_realspace_rho_and_ew_jax(
        h_onsite_ev,
        h_offsite_ev,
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
        smearing_type=smearing_type,
    )
    return _jit_fock_from_rho(dctx, rho_on, rho_off, coords_angstrom, h1e_on, h1e_off, xc_functional)


def _negative_force_hf_pulay_jax(
    dctx: DifferentiableKSContext,
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    coords_angstrom: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array]:
    """Exact Hellmann-Feynman + Pulay energy gradient `G(H, R) = dF_KS/dR = -Forces` (`(N_real, 3)`)."""
    lat_ang = dctx.lattice_angstrom
    s_on0 = dctx.one_e_ctx.s_on_const
    coords_bohr = coords_angstrom[: dctx.n_real_atoms] / BOHR_TO_ANGSTROM
    lat_bohr = lat_ang / BOHR_TO_ANGSTROM
    safe_src = jnp.minimum(dctx.one_e_ctx.edge_src, dctx.n_real_atoms - 1)
    safe_dst = jnp.minimum(dctx.one_e_ctx.edge_dst, dctx.n_real_atoms - 1)
    vecs_bohr0 = (
        coords_bohr[safe_dst]
        + dctx.one_e_ctx.cell_shifts.astype(coords_bohr.dtype) @ lat_bohr
        - coords_bohr[safe_src]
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

    def _geom_proxy(r_coords: Array, r_on_fixed: Array, r_off_fixed: Array, ew_off_fixed: Array) -> tuple[Array, Array]:
        _, s_off_r, h1e_on_r, h1e_off_r = compute_one_electron_matrices_jax(
            dctx.one_e_ctx, r_coords, lat_ang
        )
        e_ks = evaluate_coord_ks_total_energy_jax(
            dctx,
            r_on_fixed,
            r_off_fixed,
            r_coords,
            xc_functional=xc_functional,
            h1e_override=(h1e_on_r, h1e_off_r),
        )
        pulay = -jnp.sum(ew_off_fixed * s_off_r)
        return e_ks + pulay, e_ks

    grad_r, e_tot = jax.grad(_geom_proxy, argnums=0, has_aux=True)(
        coords_angstrom, rho_on, rho_off, ew_off
    )
    return grad_r, e_tot


@eqx.filter_jit
def _jit_neg_force_and_energy(
    dctx: DifferentiableKSContext,
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    coords: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array]:
    return _negative_force_hf_pulay_jax(
        dctx,
        h_onsite_ev,
        h_offsite_ev,
        coords,
        xc_functional=xc_functional,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )


def compute_ks_forces_jax(
    dctx: DifferentiableKSContext,
    h_onsite_ev: Array,
    h_offsite_ev: Array,
    *,
    coords_angstrom: Array | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array]:
    """Compute `(total_energy_ev, forces_ev_per_angstrom)` (`(N_real, 3)`) via exact HF + Pulay AD."""
    sm_type = normalize_smearing_type(smearing_type)
    coords = dctx.cart_coords_angstrom if coords_angstrom is None else coords_angstrom
    grad_r, e_tot = _jit_neg_force_and_energy(
        dctx, h_onsite_ev, h_offsite_ev, coords, xc_functional, smearing_ev, sm_type
    )
    return e_tot, -grad_r


@eqx.filter_jit
def _compute_chol_inv_sk_jax(
    dctx: DifferentiableKSContext,
    s_on: Array,
    s_off: Array,
) -> Array:
    """Compute inverse Cholesky factors `W_k = L_k^{-1}` of `S(k)` once at fixed geometry."""
    sk = assemble_bloch_jax(
        s_on,
        s_off,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        edge_mask=dctx.graph.edge_mask,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    sk = 0.5 * (sk + jnp.conj(jnp.swapaxes(sk, -1, -2)))
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=sk.dtype), sk.shape)
    return jax.vmap(lambda lm, em: jax.scipy.linalg.solve_triangular(lm, em, lower=True))(
        chol_l, eye_m
    )


def _solve_rho_from_precomputed_chol_jax(
    dctx: DifferentiableKSContext,
    hon: Array,
    hoff: Array,
    chol_inv_sk: Array,
    smearing_ev: float,
    smearing_type: SmearingType,
) -> tuple[Array, Array, Array]:
    """Solve real-space `(rho_on, rho_off, mu)` from `(H_on, H_off)` reusing fixed `chol_inv_sk`."""
    hk = assemble_bloch_jax(
        hon,
        hoff,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        edge_mask=dctx.graph.edge_mask,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    rk, _, mu_v = solve_bloch_density_matrix_jax(
        hk,
        chol_inv_sk,
        dctx.k_weights,
        n_electrons=dctx.n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )
    r_on, r_off = bloch_to_real_space_density_jax(
        rk,
        dctx.k_weights,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        dctx.n_nodes_pad,
        edge_mask=dctx.graph.edge_mask,
        d_orb=dctx.d_orb,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    return r_on, r_off, mu_v


@eqx.filter_jit
def _run_dctx_scf_while_loop(
    dctx: DifferentiableKSContext,
    chol_inv_sk: Array,
    coords: Array,
    h1_on: Array,
    h1_off: Array,
    h_on0: Array,
    h_off0: Array,
    r_on0: Array,
    r_off0: Array,
    e0: Array,
    phi_blocks: Array | None,
    vloc_r: Array | None,
    rho_core_r: Array | None,
    e_ii_ev: Array | None,
    max_iter_j: Array,
    mix_beta_j: Array,
    tol_fock_j: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    diis_history: int = 6,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Single-compiled on-device Pulay-DIIS SCF loop for `DifferentiableKSContext`."""
    from generative_h.dft.gpu_eigensolver import _gpu_diis_update

    on_shape = r_on0.shape
    off_shape = r_off0.shape
    n_on_flat = int(np.prod(on_shape))
    n_tot_vec = n_on_flat + int(np.prod(off_shape))
    h_cap = max(2, int(diis_history))
    use_diis = int(diis_history) >= 2

    def _pack(a_on: Array, a_off: Array) -> Array:
        return jnp.concatenate([a_on.reshape(-1), a_off.reshape(-1)], axis=0)

    def _unpack(vec: Array) -> tuple[Array, Array]:
        return vec[:n_on_flat].reshape(on_shape), vec[n_on_flat:].reshape(off_shape)

    def _eval_fock(rn: Array, rf: Array) -> tuple[Array, Array, Array]:
        if phi_blocks is not None and vloc_r is not None and e_ii_ev is not None:
            return _fock_from_rho_cached_phi_core(
                dctx,
                phi_blocks,
                vloc_r,
                rho_core_r,
                dctx.g_cart_masked,
                dctx.coulomb_kernel,
                dctx.lattice_angstrom,
                rn,
                rf,
                h1_on,
                h1_off,
                e_ii_ev,
                xc_functional,
            )
        return _jit_fock_from_rho(dctx, rn, rf, coords, h1_on, h1_off, xc_functional)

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


def run_differentiable_scf(
    dctx: DifferentiableKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    coords_angstrom: Array | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    max_iter: int = 50,
    mix_beta: float = 0.35,
    diis_history: int = 6,
    tol_fock_ev: float = 1.0e-5,
    device_loop: bool = True,
) -> SCFResult:
    """Pulay-DIIS SCF reusing single-compiled top-level PyTree XLA kernels across any geometry."""
    sm_type = normalize_smearing_type(smearing_type)
    coords = dctx.cart_coords_angstrom if coords_angstrom is None else coords_angstrom
    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices_jax(
        dctx.one_e_ctx, coords, dctx.lattice_angstrom
    )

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

    use_cached_phi = _can_cache_phi_blocks(dctx)
    e_ii_j = compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords, dctx.lattice_angstrom)
    if use_cached_phi:
        phi_blocks: Array | None = _precompute_block_phi_jax(dctx, coords, dctx.lattice_angstrom)
        vloc_r, rho_core_r = _eval_vloc_and_nlcc_jax(dctx, coords, dctx.lattice_angstrom)

        def _eval_fock(rn: Array, rf: Array) -> tuple[Array, Array, Array]:
            assert phi_blocks is not None
            return _jit_fock_from_rho_cached_phi(
                dctx, phi_blocks, vloc_r, rho_core_r, rn, rf, h1_on, h1_off, e_ii_j, xc_functional
            )
    else:
        phi_blocks = None
        vloc_r = None
        rho_core_r = None

        def _eval_fock(rn: Array, rf: Array) -> tuple[Array, Array, Array]:
            return _jit_fock_from_rho(dctx, rn, rf, coords, h1_on, h1_off, xc_functional)

    e_tot, h_on, h_off = _eval_fock(rho_on, rho_off)
    if device_loop:
        chol_inv_sk = _compute_chol_inv_sk_jax(dctx, s_on, s_off)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = (
            _run_dctx_scf_while_loop(
                dctx,
                chol_inv_sk,
                coords,
                h1_on,
                h1_off,
                h_on,
                h_off,
                rho_on,
                rho_off,
                e_tot,
                phi_blocks,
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

    h_hist: list[np.ndarray] = []
    res_hist: list[np.ndarray] = []
    converged = False
    max_res = float("inf")
    mu_val = 0.0

    def _pack(a_on: Array, a_off: Array) -> np.ndarray:
        return np.concatenate([np.asarray(a_on).ravel(), np.asarray(a_off).ravel()])

    def _unpack(vec: np.ndarray) -> tuple[Array, Array]:
        n_on = int(np.prod(rho_on.shape))
        return (
            jnp.asarray(vec[:n_on].reshape(rho_on.shape)),
            jnp.asarray(vec[n_on:].reshape(rho_off.shape)),
        )

    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        rho_on_out, rho_off_out, mu_j = _jit_rho_from_h(
            dctx, h_on, h_off, s_on, s_off, smearing_ev, sm_type
        )
        mu_val = float(mu_j)
        e_tot, h_on_new, h_off_new = _eval_fock(rho_on_out, rho_off_out)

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

    e_ew = float(compute_ewald_ion_energy_jax(dctx.ewald_ctx, coords, dctx.lattice_angstrom))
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


# ---------------------------------------------------------------------------
# 6. Top-Level Compiled JVP Kernels for Matrix-Free JAX-DFPT & ML-AD
# ---------------------------------------------------------------------------


@eqx.filter_jit
def _precompute_block_phi_jax(
    dctx: DifferentiableKSContext,
    coords_angstrom: Array,
    lattice_angstrom: Array,
) -> Array:
    """Precompute smooth NAO grid values `(N_blocks, M_pad * D_orb, N_pts)` at fixed geometry."""
    n1, n2, n3 = dctx.grid_shape
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    coords_bohr = coords_angstrom[: dctx.n_real_atoms] / BOHR_TO_ANGSTROM
    n2_i, n3_i = int(n2), int(n3)
    n23_i = n2_i * n3_i

    def _scan_phi(_carry: None, xs: tuple[Array, Array, Array, Array, Array, Array]) -> tuple[None, Array]:
        g_idx, pt_mask, im_atom, im_sh, im_sp, im_valid = xs
        i1 = g_idx // n23_i
        rem = g_idx - i1 * n23_i
        i2 = rem // n3_i
        i3 = rem - i2 * n3_i
        frac_pts = jnp.stack(
            [
                i1.astype(lat_bohr.dtype) / float(n1),
                i2.astype(lat_bohr.dtype) / float(n2),
                i3.astype(lat_bohr.dtype) / float(n3),
            ],
            axis=-1,
        )
        pts_bohr = frac_pts @ lat_bohr
        im_centers = coords_bohr[im_atom] + im_sh.astype(lat_bohr.dtype) @ lat_bohr
        disp = pts_bohr[None, :, :] - im_centers[:, None, :]
        phi_b = _eval_smooth_nao_block_jax(disp, im_sp, im_valid, pt_mask, dctx.smooth_basis_table)
        return None, phi_b

    _, phi_blocks = jax.lax.scan(
        _scan_phi,
        None,
        (
            dctx.blk_grid_idx,
            dctx.blk_point_mask,
            dctx.blk_img_atom,
            dctx.blk_img_shift,
            dctx.blk_img_sp_idx,
            dctx.blk_img_valid,
        ),
    )
    return phi_blocks


def _eval_grid_density_from_phi_jax(
    dctx: DifferentiableKSContext,
    phi_blocks: Array,
    rho_onsite: Array,
    rho_offsite: Array,
) -> Array:
    """Fast BLAS grid density `n(r)` reusing precomputed block orbitals `phi_blocks`."""
    n1, n2, n3 = dctx.grid_shape
    n_grid_tot = n1 * n2 * n3
    d_orb = dctx.smooth_basis_table.d_orb
    m_pad = int(dctx.blk_img_atom.shape[1])

    def _scan_n(n_acc: Array, xs: tuple[Array, Array, Array, Array, Array, Array]) -> tuple[Array, None]:
        phi_b, g_idx, pt_mask, is_on, is_off, p_idx = xs
        on_g = rho_onsite[jnp.where(is_on, p_idx, 0)]
        off_g = rho_offsite[jnp.where(is_off, p_idx, 0)]
        p_blk = jnp.where(
            is_on[:, :, None, None],
            on_g,
            jnp.where(is_off[:, :, None, None], off_g, jnp.zeros_like(on_g)),
        )
        p_mat = p_blk.transpose(0, 2, 1, 3).reshape(m_pad * d_orb, m_pad * d_orb)
        n_b = jnp.sum(phi_b * (p_mat @ phi_b), axis=0) * pt_mask
        return n_acc.at[g_idx].add(n_b), None

    n_init = jnp.zeros((n_grid_tot,), dtype=rho_onsite.dtype)
    n_flat, _ = jax.lax.scan(
        _scan_n,
        n_init,
        (
            phi_blocks,
            dctx.blk_grid_idx,
            dctx.blk_point_mask,
            dctx.blk_pair_is_onsite,
            dctx.blk_pair_is_offsite,
            dctx.blk_pair_idx,
        ),
    )
    return n_flat.reshape(n1, n2, n3)


def _project_grid_potential_to_nao_from_phi_jax(
    dctx: DifferentiableKSContext,
    phi_blocks: Array,
    v_grid_3d: Array,
) -> tuple[Array, Array]:
    """Exact analytic BLAS projection of grid potential `v_grid_3d` (= dE/dn) into NAO `(H_on, H_off)`."""
    d_orb = dctx.smooth_basis_table.d_orb
    m_pad = int(dctx.blk_img_atom.shape[1])
    v_flat = v_grid_3d.reshape(-1)
    h_on_init = jnp.zeros((dctx.n_nodes_pad, d_orb, d_orb), dtype=v_flat.dtype)
    h_off_init = jnp.zeros((dctx.n_edges_pad, d_orb, d_orb), dtype=v_flat.dtype)

    def _scan_proj(
        carry: tuple[Array, Array],
        xs: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array], None]:
        hon_acc, hoff_acc = carry
        phi_b, g_idx, pt_mask, is_on, is_off, p_idx = xs
        v_b = v_flat[g_idx] * pt_mask
        h_mat = (phi_b * v_b[None, :]) @ phi_b.T
        h_blk = h_mat.reshape(m_pad, d_orb, m_pad, d_orb).transpose(0, 2, 1, 3)
        z_blk = jnp.zeros_like(h_blk)
        hon_acc = hon_acc.at[jnp.where(is_on, p_idx, 0)].add(
            jnp.where(is_on[:, :, None, None], h_blk, z_blk)
        )
        hoff_acc = hoff_acc.at[jnp.where(is_off, p_idx, 0)].add(
            jnp.where(is_off[:, :, None, None], h_blk, z_blk)
        )
        return (hon_acc, hoff_acc), None

    (hon_r, hoff_r), _ = jax.lax.scan(
        _scan_proj,
        (h_on_init, h_off_init),
        (
            phi_blocks,
            dctx.blk_grid_idx,
            dctx.blk_point_mask,
            dctx.blk_pair_is_onsite,
            dctx.blk_pair_is_offsite,
            dctx.blk_pair_idx,
        ),
    )
    nm = dctx.graph.node_mask[:, None, None].astype(hon_r.dtype)
    em = dctx.graph.edge_mask[:, None, None].astype(hoff_r.dtype)
    hon = 0.5 * (hon_r + jnp.swapaxes(hon_r, -1, -2)) * nm
    hoff = 0.5 * (hoff_r + jnp.swapaxes(hoff_r[dctx.graph.conj_edge_index], -1, -2)) * em
    return hon, hoff


def _can_cache_phi_blocks(
    dctx: DifferentiableKSContext, max_bytes: int | None = None
) -> bool:
    import os

    if max_bytes is None:
        env_gb = os.environ.get("GENH_PHI_CACHE_MAX_GB")
        if env_gb is not None:
            limit_bytes = int(float(env_gb) * 1_000_000_000)
        else:
            is_gpu = any(d.platform in ("gpu", "cuda", "rocm") for d in jax.devices())
            limit_bytes = 24_000_000_000 if is_gpu else 2_000_000_000
    else:
        limit_bytes = int(max_bytes)
    n_blk = int(dctx.blk_grid_idx.shape[0])
    n_pts = int(dctx.blk_grid_idx.shape[1])
    m_pad = int(dctx.blk_img_atom.shape[1])
    d_orb = int(dctx.smooth_basis_table.d_orb)
    return (n_blk * m_pad * d_orb * n_pts * 8) <= limit_bytes


def _fock_from_rho_cached_phi_core(
    dctx: DifferentiableKSContext,
    phi_blocks: Array,
    vloc_r: Array,
    rho_core_r: Array | None,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    lattice_angstrom: Array,
    r_on: Array,
    r_off: Array,
    h1_on: Array,
    h1_off: Array,
    e_ii_ev: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    """Analytic Fock build reusing cached `phi_blocks` at arbitrary `(lattice_angstrom, g_cart_masked)`."""
    lat_bohr = lattice_angstrom / BOHR_TO_ANGSTROM
    omega = jnp.abs(jnp.linalg.det(lat_bohr))
    n1, n2, n3 = dctx.grid_shape
    dv = omega / float(n1 * n2 * n3)

    n_full = _eval_grid_density_from_phi_jax(dctx, phi_blocks, r_on, r_off)

    def _e_hxc(n_arr: Array) -> Array:
        eh, exc = ks_hartree_and_xc_ev(
            n_arr,
            g_cart_masked,
            coulomb_kernel,
            omega,
            dv,
            xc_functional,
            rho_core_full=rho_core_r,
        )
        return eh + exc

    e_hxc, v_hxc_r = jax.value_and_grad(_e_hxc)(n_full)
    e_1e = jnp.sum(r_on * h1_on) + jnp.sum(r_off * h1_off)
    e_loc = dv * jnp.sum(n_full * vloc_r) * HARTREE_TO_EV
    e_tot = e_1e + e_loc + e_hxc + e_ii_ev

    v_tot_r = vloc_r * (dv * HARTREE_TO_EV) + v_hxc_r
    h_grid_on, h_grid_off = _project_grid_potential_to_nao_from_phi_jax(dctx, phi_blocks, v_tot_r)

    nm = dctx.graph.node_mask[:, None, None].astype(h1_on.dtype)
    em = dctx.graph.edge_mask[:, None, None].astype(h1_off.dtype)
    hon = (h1_on + h_grid_on) * nm
    hoff = (h1_off + h_grid_off) * em
    hon = 0.5 * (hon + jnp.swapaxes(hon, -1, -2))
    hoff = 0.5 * (hoff + jnp.swapaxes(hoff[dctx.graph.conj_edge_index], -1, -2))
    return e_tot, hon, hoff


@eqx.filter_jit
def _jit_fock_from_rho_cached_phi(
    dctx: DifferentiableKSContext,
    phi_blocks: Array,
    vloc_r: Array,
    rho_core_r: Array | None,
    r_on: Array,
    r_off: Array,
    h1_on: Array,
    h1_off: Array,
    e_ii_ev: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    """Fast analytic Fock build reusing cached `phi_blocks` and static `(vloc_r, rho_core_r)`."""
    return _fock_from_rho_cached_phi_core(
        dctx,
        phi_blocks,
        vloc_r,
        rho_core_r,
        dctx.g_cart_masked,
        dctx.coulomb_kernel,
        dctx.lattice_angstrom,
        r_on,
        r_off,
        h1_on,
        h1_off,
        e_ii_ev,
        xc_functional,
    )


class _LinearizedDFPTCache(eqx.Module):
    """Precomputed fixed-geometry Bloch eigenbasis, occupied-subspace Daleckii-Krein kernel & grid orbitals."""

    w_evecs: Array  # (N_k, N_valid, N_valid) complex128 = L^{-H} @ U
    w_evecs_occ: Array  # (N_k, N_valid, N_occ) complex128 occupied/partially-occupied slice
    k_rho_half: Array  # (N_k, N_valid, N_occ) float64 half-weighted Daleckii-Krein kernel
    df_de_occ: Array  # (N_k, N_occ) float64
    f_occ: Array  # (N_k, N_valid) float64
    df_de: Array  # (N_k, N_valid) float64
    dos_tot: Array  # scalar float64
    n_full_0: Array  # (N1, N2, N3) float64 converged density
    rho_core_r: Array | None
    phi_blocks: Array  # (N_blocks, M_pad * D, N_pts) float64


@eqx.filter_jit
def _build_linearized_dfpt_cache_full(
    dctx: DifferentiableKSContext,
    h_star: tuple[Array, Array],
    r0: Array,
    s_on0: Array,
    s_off0: Array,
    phi_blocks: Array,
    smearing_ev: float = 0.02,
    spin_degeneracy: float = 2.0,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
    """Factorize Bloch `(H*, S0)` and evaluate primal `n_full_0` ONCE for all DFPT GMRES solves."""
    hk = assemble_bloch_jax(
        h_star[0],
        h_star[1],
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
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    eye_m = jnp.broadcast_to(jnp.eye(sk.shape[-1], dtype=sk.dtype), sk.shape)
    w_k = jax.vmap(lambda lm, em: jax.scipy.linalg.solve_triangular(lm, em, lower=True))(
        chol_l, eye_m
    )
    w_dag = jnp.conj(jnp.swapaxes(w_k, -1, -2))
    h_ortho = w_k @ hk @ w_dag
    h_ortho = 0.5 * (h_ortho + jnp.conj(jnp.swapaxes(h_ortho, -1, -2)))

    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_ortho)
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    mu = _find_fermi_level_bisection_jax(
        eigvals, dctx.k_weights, float(dctx.n_electrons), kt, float(spin_degeneracy), smearing_type
    )
    f_occ, df_de, _ = smearing_occ_deriv_entropy_jax(
        eigvals, mu, kt, float(spin_degeneracy), smearing_type
    )
    dos_tot = jnp.sum(dctx.k_weights[:, None] * (-df_de))

    de_mat = eigvals[:, :, None] - eigvals[:, None, :]
    near = jnp.abs(de_mat) < (1.0e-6 * kt)
    safe_de = jnp.where(near, jnp.ones_like(de_mat), de_mat)
    k_rho = jnp.where(
        near,
        0.5 * (df_de[:, :, None] + df_de[:, None, :]),
        (f_occ[:, :, None] - f_occ[:, None, :]) / safe_de,
    )

    w_evecs = w_dag @ evecs
    rho_ao = jnp.einsum("kmn,kn,kln->kml", w_evecs, f_occ.astype(w_evecs.dtype), jnp.conj(w_evecs))
    rho_ao = 0.5 * (rho_ao + jnp.conj(jnp.swapaxes(rho_ao, -1, -2)))
    r_on0, r_off0 = bloch_to_real_space_density_jax(
        rho_ao,
        dctx.k_weights,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        dctx.n_nodes_pad,
        edge_mask=dctx.graph.edge_mask,
        d_orb=dctx.d_orb,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    n_full_0 = _eval_grid_density_from_phi_jax(dctx, phi_blocks, r_on0, r_off0)
    _, rho_core_r = _eval_vloc_and_nlcc_jax(dctx, r0, dctx.lattice_angstrom)
    return w_evecs, k_rho, f_occ, df_de, dos_tot, n_full_0, rho_core_r


def _build_linearized_dfpt_cache(
    dctx: DifferentiableKSContext,
    h_star: tuple[Array, Array],
    r0: Array,
    s_on0: Array,
    s_off0: Array,
    phi_blocks: Array,
    smearing_ev: float = 0.02,
    spin_degeneracy: float = 2.0,
    smearing_type: SmearingType = "fd",
) -> _LinearizedDFPTCache:
    """Build occupied-subspace-compressed `_LinearizedDFPTCache` (exact to machine precision)."""
    sm_type = normalize_smearing_type(smearing_type)
    w_evecs, k_rho, f_occ, df_de, dos_tot, n_full_0, rho_core_r = _build_linearized_dfpt_cache_full(
        dctx, h_star, r0, s_on0, s_off0, phi_blocks, smearing_ev, spin_degeneracy, sm_type
    )
    f_np = np.asarray(f_occ)
    df_np = np.asarray(df_de)
    # Include |f_np| > 1e-12 so negative MP1 occupation wings above E_F are never truncated.
    active_cols = np.where(np.any((np.abs(f_np) > 1.0e-12) | (np.abs(df_np) > 1.0e-14), axis=0))[0]
    n_valid = int(w_evecs.shape[-1])
    n_occ = int(active_cols[-1]) + 1 if len(active_cols) > 0 else n_valid
    n_occ = max(1, min(n_occ, n_valid))

    k_sub = k_rho[:, :, :n_occ]
    k_half = k_sub.at[:, :n_occ, :].multiply(0.5)
    return _LinearizedDFPTCache(
        w_evecs=w_evecs,
        w_evecs_occ=w_evecs[:, :, :n_occ],
        k_rho_half=k_half,
        df_de_occ=df_de[:, :n_occ],
        f_occ=f_occ,
        df_de=df_de,
        dos_tot=dos_tot,
        n_full_0=n_full_0,
        rho_core_r=rho_core_r,
        phi_blocks=phi_blocks,
    )


def _linearized_dn_from_dh_core(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dh: tuple[Array, Array],
) -> Array:
    """Exact occupied-subspace Bloch susceptibility `dn = M(dH)` (`4 N_ao^2 N_occ` FLOPs)."""
    dh_k = assemble_bloch_jax(
        dh[0],
        dh[1],
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        edge_mask=dctx.graph.edge_mask,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    dh_k = 0.5 * (dh_k + jnp.conj(jnp.swapaxes(dh_k, -1, -2)))
    w_all = cache.w_evecs
    w_occ = cache.w_evecs_occ
    w_all_dag = jnp.conj(jnp.swapaxes(w_all, -1, -2))
    w_occ_dag = jnp.conj(jnp.swapaxes(w_occ, -1, -2))

    # Occupied-subspace projection: O(N_ao^2 * N_occ) instead of O(N_ao^3)
    t_occ = dh_k @ w_occ  # (N_k, N_ao, N_occ)
    a_mat = w_all_dag @ t_occ  # (N_k, N_ao, N_occ)
    n_occ = w_occ.shape[-1]
    idx_occ = jnp.arange(n_occ)
    de_diag = jnp.real(a_mat[:, idx_occ, idx_occ])
    num_mu = jnp.sum(dctx.k_weights[:, None] * (-cache.df_de_occ) * de_diag)
    safe_dos = jnp.where(jnp.abs(cache.dos_tot) > 1.0e-20, cache.dos_tot, 1.0)
    dmu = jnp.where(jnp.abs(cache.dos_tot) > 1.0e-20, num_mu / safe_dos, 0.0)

    b_half = (cache.k_rho_half.astype(a_mat.dtype) * a_mat).at[:, idx_occ, idx_occ].add(
        (-0.5 * cache.df_de_occ * dmu).astype(a_mat.dtype)
    )
    drho_half = (w_all @ b_half) @ w_occ_dag
    drho_ao = drho_half + jnp.conj(jnp.swapaxes(drho_half, -1, -2))

    dr_on, dr_off = bloch_to_real_space_density_jax(
        drho_ao,
        dctx.k_weights,
        dctx.phases_fwd,
        dctx.graph.edge_src,
        dctx.graph.edge_dst,
        dctx.n_real_atoms,
        dctx.n_nodes_pad,
        edge_mask=dctx.graph.edge_mask,
        d_orb=dctx.d_orb,
        valid_orb_indices=dctx.valid_orb_indices,
    )
    return _eval_grid_density_from_phi_jax(dctx, cache.phi_blocks, dr_on, dr_off)


def _linearized_dv_from_dn_core(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dn_full: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> Array:
    """Exact linearized Hartree + XC potential kernel `dv_Hxc = K_Hxc(dn)`."""
    lat_bohr = dctx.lattice_angstrom / BOHR_TO_ANGSTROM
    omega = jnp.abs(jnp.linalg.det(lat_bohr))
    n1, n2, n3 = dctx.grid_shape
    dv = omega / float(n1 * n2 * n3)

    def _v_hxc_from_n(n_arr: Array) -> Array:
        def _e_hxc(x: Array) -> Array:
            eh, exc = ks_hartree_and_xc_ev(
                x,
                dctx.g_cart_masked,
                dctx.coulomb_kernel,
                omega,
                dv,
                xc_functional,
                rho_core_full=cache.rho_core_r,
            )
            return eh + exc

        return jax.grad(_e_hxc)(n_arr)

    _, dv_hxc = jax.jvp(_v_hxc_from_n, (cache.n_full_0,), (dn_full,))
    return dv_hxc


@eqx.filter_jit
def _jit_linearized_dv_from_dh(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dh: tuple[Array, Array],
    xc_functional: XCFunctionalName = "PBE",
) -> Array:
    """Compute `K_Hxc(M(dH))` on the 3D FFT grid."""
    dn = _linearized_dn_from_dh_core(dctx, cache, dh)
    return _linearized_dv_from_dn_core(dctx, cache, dn, xc_functional)


@eqx.filter_jit
def _jit_linearized_grid_matvec(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dv_in: Array,
    xc_functional: XCFunctionalName = "PBE",
) -> Array:
    """Compact `N_grid`-dimensional exact DFPT operator `(I - K_Hxc M P) dv_in`."""
    dh_tmp = _project_grid_potential_to_nao_from_phi_jax(dctx, cache.phi_blocks, dv_in)
    dn_tmp = _linearized_dn_from_dh_core(dctx, cache, dh_tmp)
    dv_out = _linearized_dv_from_dn_core(dctx, cache, dn_tmp, xc_functional)
    return dv_in - dv_out


@eqx.filter_jit
def _jit_project_dv_to_dh(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dv_in: Array,
) -> tuple[Array, Array]:
    """Project converged induced grid potential `dv_ind` back onto `(dH_on, dH_off)`."""
    return _project_grid_potential_to_nao_from_phi_jax(dctx, cache.phi_blocks, dv_in)


@eqx.filter_jit
def _jit_linearized_dielectric_matvec(
    dctx: DifferentiableKSContext,
    cache: _LinearizedDFPTCache,
    dh: tuple[Array, Array],
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array]:
    """Ultra-fast exact `(I - dF_Fock / dH) dh` reusing occupied-subspace eigenbasis & grid orbitals."""
    dv_hxc = _jit_linearized_dv_from_dh(dctx, cache, dh, xc_functional)
    jh_on, jh_off = _project_grid_potential_to_nao_from_phi_jax(dctx, cache.phi_blocks, dv_hxc)
    return dh[0] - jh_on, dh[1] - jh_off


@eqx.filter_jit
def _jit_fock_jvp_wrt_r(
    dctx: DifferentiableKSContext,
    h_star: tuple[Array, Array],
    r0: Array,
    dr: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array]:
    def _fn(c: Array) -> tuple[Array, Array]:
        _, hon, hoff = evaluate_coord_fock_map_jax(
            dctx,
            h_star[0],
            h_star[1],
            c,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            smearing_type=smearing_type,
        )
        return hon, hoff

    _, rhs_h = jax.jvp(_fn, (r0,), (dr,))
    return rhs_h


@eqx.filter_jit
def _jit_dielectric_matvec_h(
    dctx: DifferentiableKSContext,
    h_star: tuple[Array, Array],
    r0: Array,
    s_on0: Array,
    s_off0: Array,
    h1_on0: Array,
    h1_off0: Array,
    dh: tuple[Array, Array],
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array]:
    """Fast fixed-geometry dielectric response `(I - dF_Fock / dH) dh` reusing static `(S_0, H_{1e,0})`."""

    def _fock_only_h(hp: tuple[Array, Array]) -> tuple[Array, Array]:
        r_on, r_off, _, _, _ = solve_realspace_rho_and_ew_jax(
            hp[0],
            hp[1],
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
        _, hon, hoff = _jit_fock_from_rho(dctx, r_on, r_off, r0, h1_on0, h1_off0, xc_functional)
        return hon, hoff

    _, jh = jax.jvp(_fock_only_h, (h_star,), (dh,))
    return dh[0] - jh[0], dh[1] - jh[1]


@eqx.filter_jit
def _jit_grad_jvp_wrt_hr(
    dctx: DifferentiableKSContext,
    h_star: tuple[Array, Array],
    r0: Array,
    dh_star: tuple[Array, Array],
    dr: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
) -> Array:
    def _grad_fn(hp: tuple[Array, Array], c: Array) -> Array:
        g_r, _ = _negative_force_hf_pulay_jax(
            dctx,
            hp[0],
            hp[1],
            c,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            smearing_type=smearing_type,
        )
        return g_r

    _, d_grad = jax.jvp(_grad_fn, (h_star, r0), (dh_star, dr))
    return d_grad


@dataclass
class ADForceConstantResult:
    """Result of JAX Automatic Differentiation Force-Constant & `dH/dR` evaluation."""

    mode: str
    total_energy_ev: float
    fermi_energy_ev: float
    forces_ev_angstrom: np.ndarray  # (N_atoms, 3)
    selected_atom_indices: np.ndarray  # (N_sel,) int32
    ifc_selected_ev_ang2: np.ndarray  # (N_sel, 3, N_atoms, 3) d^2 E / (d R_{sel, a} d R_{J, b})
    h_onsite_ev: np.ndarray  # (N_nodes_pad, D, D)
    h_offsite_ev: np.ndarray  # (N_edges_pad, D, D)
    dh_onsite_ev_ang: np.ndarray  # (N_sel, 3, N_nodes_pad, D, D)
    dh_offsite_ev_ang: np.ndarray  # (N_sel, 3, N_edges_pad, D, D)
    s_onsite: np.ndarray  # (N_nodes_pad, D, D)
    s_offsite: np.ndarray  # (N_edges_pad, D, D)
    ds_dd_offsite_ang_inv: np.ndarray  # (N_edges_pad, 3, D, D)
    symmetry_reduction_factor: float = 1.0


def _dctx_to_crystal_structure(dctx: DifferentiableKSContext) -> CrystalStructure:
    """Reconstruct a `CrystalStructure` view from `dctx` for space-group symmetry analysis."""
    return CrystalStructure(
        lattice=np.asarray(dctx.lattice_angstrom, dtype=np.float64),
        atomic_numbers=np.asarray(dctx.atomic_numbers_tuple, dtype=np.int32),
        cart_coords=np.asarray(dctx.cart_coords_angstrom, dtype=np.float64)[: dctx.n_real_atoms],
    )


def _build_kerker_right_preconditioner_fn(
    dctx: DifferentiableKSContext,
    dos_tot_ev: float,
):
    """Analytic G-space Thomas-Fermi / Kerker preconditioner `M^{-1}(G) = G^2 / (G^2 + q_TF^2)`.

    Returns a callable `(N_grid,) -> (N_grid,)` for metals (`dos_tot_ev > 1e-6`), or `None` for
    insulators/semiconductors where no `G -> 0` metallic charge sloshing occurs.
    """
    if dos_tot_ev <= 1.0e-6:
        return None
    lat_bohr = np.asarray(dctx.lattice_angstrom, dtype=np.float64) / BOHR_TO_ANGSTROM
    omega_bohr3 = abs(float(np.linalg.det(lat_bohr)))
    dos_ha = float(dos_tot_ev) * HARTREE_TO_EV
    q_tf2 = 4.0 * math.pi * dos_ha / max(omega_bohr3, 1.0e-12)
    if q_tf2 <= 1.0e-8:
        return None

    n1, n2, n3 = dctx.grid_shape
    g_cart = np.asarray(dctx.g_cart_masked, dtype=np.float64)
    g2 = np.sum(g_cart * g_cart, axis=-1)
    g2_r = g2[:, :, : n3 // 2 + 1]
    kerker_r = np.where(g2_r > 1.0e-12, g2_r / (g2_r + q_tf2), 1.0)

    def _apply_kerker(vec: np.ndarray) -> np.ndarray:
        arr = vec.reshape((n1, n2, n3))
        arr_g = np.fft.rfftn(arr)
        return np.fft.irfftn(arr_g * kerker_r, s=(n1, n2, n3), axes=(0, 1, 2)).ravel()

    return _apply_kerker


def compute_dft_ad_ifc_and_dh_jax(
    dctx: DifferentiableKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    scf_result: SCFResult | None = None,
    selected_atom_indices: Sequence[int] | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    scf_tol_fock_ev: float = 1.0e-6,
    scf_max_iter: int = 55,
    dfpt_gmres_tol: float = 1.0e-7,
    dfpt_gmres_maxiter: int = 35,
    use_symmetry: bool = True,
    symprec: float = 1.0e-4,
    use_grid_space_gmres: bool = True,
    use_kerker_preconditioner: bool = True,
) -> ADForceConstantResult:
    """Analytical Matrix-Free JAX-DFPT computing exact Force Constants `Phi` AND `dH_SCF / dR`.

    Accelerations (all exact to machine/GMRES precision):
    - General space-group symmetry reduction (`use_symmetry=True`) with Hamiltonian-invariance
      self-verification guard, reducing `3 * N_sel` perturbations to the minimal irreducible basis
      (e.g., 3x on fcc Pb and graphene, 6x on diamond Si) and reconstructing BOTH `Phi` and
      `dH_SCF/dR` via exact orthogonal Cartesian + real-SH Wigner-D equivariance.
    - Occupied-subspace Bloch susceptibility factorization (`4 N_ao^2 N_occ` FLOPs).
    - Compact `N_grid`-dimensional induced-potential GMRES (`use_grid_space_gmres=True`) with
      analytic G-space Thomas-Fermi/Kerker right-preconditioning for metals.
    """
    sm_type = normalize_smearing_type(smearing_type)
    scf = (
        run_differentiable_scf(
            dctx,
            basis_map,
            upf_map,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
            tol_fock_ev=scf_tol_fock_ev,
            max_iter=scf_max_iter,
        )
        if scf_result is None
        else scf_result
    )
    h_star = (jnp.asarray(scf.h_onsite_ev), jnp.asarray(scf.h_offsite_ev))
    r0 = dctx.cart_coords_angstrom
    sel_atoms = (
        np.arange(dctx.n_real_atoms, dtype=np.int32)
        if selected_atom_indices is None
        else np.asarray(selected_atom_indices, dtype=np.int32)
    )

    s_on0, s_off0, h1_on0, h1_off0 = compute_one_electron_matrices_jax(
        dctx.one_e_ctx, r0, dctx.lattice_angstrom
    )
    _, _, ds_dd = compute_overlap_and_pair_grad_jax(dctx.one_e_ctx, r0, dctx.lattice_angstrom)
    g0_j, _ = _jit_neg_force_and_energy(
        dctx, h_star[0], h_star[1], r0, xc_functional, smearing_ev, sm_type
    )
    g0 = np.asarray(g0_j)

    shape_on = scf.h_onsite_ev.shape
    shape_off = scf.h_offsite_ev.shape
    n_on_flat = int(np.prod(shape_on))
    n_tot_flat = n_on_flat + int(np.prod(shape_off))

    def _pack_h(a_on: Array, a_off: Array) -> np.ndarray:
        return np.concatenate([np.asarray(a_on).ravel(), np.asarray(a_off).ravel()])

    def _unpack_h(vec: np.ndarray) -> tuple[Array, Array]:
        return (
            jnp.asarray(vec[:n_on_flat].reshape(shape_on)),
            jnp.asarray(vec[n_on_flat:].reshape(shape_off)),
        )

    # General space-group perturbation reduction (verified against converged H_star)
    sym_plan = None
    sym_ep: list[np.ndarray] = []
    sym_d: list[np.ndarray] = []
    struct_view = _dctx_to_crystal_structure(dctx)
    if use_symmetry and len(sel_atoms) > 0:
        from generative_h.physics.symmetry import (
            prepare_verified_symmetry_plan,
            unfold_ifc_and_dh_by_symmetry,
        )

        sym_plan, sym_ep, sym_d = prepare_verified_symmetry_plan(
            struct_view,
            dctx.graph,
            sel_atoms,
            scf.h_onsite_ev,
            scf.h_offsite_ev,
            basis_map,
            dctx.species_table,
            symprec=symprec,
            ham_tol_ev=max(1.0e-3, 100.0 * float(scf.max_fock_residual_ev)),
        )
        perts_to_solve = list(sym_plan.irreducible_perturbations)
        sym_factor = float(sym_plan.speedup_factor)
    else:
        perts_to_solve = [(s_i, alpha) for s_i in range(len(sel_atoms)) for alpha in range(3)]
        sym_factor = 1.0

    use_cached = _can_cache_phi_blocks(dctx)
    dfpt_cache: _LinearizedDFPTCache | None = None
    grid_shape = dctx.grid_shape
    n_grid_flat = int(np.prod(grid_shape))
    kerker_fn = None

    if use_cached:
        phi_blocks_0 = _precompute_block_phi_jax(dctx, r0, dctx.lattice_angstrom)
        dfpt_cache = _build_linearized_dfpt_cache(
            dctx,
            h_star,
            r0,
            s_on0,
            s_off0,
            phi_blocks_0,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
        )
        if use_grid_space_gmres:
            if use_kerker_preconditioner:
                kerker_fn = _build_kerker_right_preconditioner_fn(dctx, float(dfpt_cache.dos_tot))

            def _grid_matvec_np(vec: np.ndarray) -> np.ndarray:
                v_in = kerker_fn(vec) if kerker_fn is not None else vec
                out_g = _jit_linearized_grid_matvec(
                    dctx, dfpt_cache, jnp.asarray(v_in.reshape(grid_shape)), xc_functional
                )
                return np.array(out_g, dtype=np.float64, copy=True).ravel()

            grid_lin_op = LinearOperator(
                (n_grid_flat, n_grid_flat), matvec=_grid_matvec_np, dtype=np.float64
            )
            lin_op = None
        else:

            def _matvec_np(vec: np.ndarray) -> np.ndarray:
                dh_pair = _unpack_h(vec)
                out_on, out_off = _jit_linearized_dielectric_matvec(
                    dctx, dfpt_cache, dh_pair, xc_functional
                )
                return _pack_h(out_on, out_off)

            lin_op = LinearOperator((n_tot_flat, n_tot_flat), matvec=_matvec_np, dtype=np.float64)
            grid_lin_op = None
    else:

        def _matvec_np(vec: np.ndarray) -> np.ndarray:
            dh_pair = _unpack_h(vec)
            out_on, out_off = _jit_dielectric_matvec_h(
                dctx,
                h_star,
                r0,
                s_on0,
                s_off0,
                h1_on0,
                h1_off0,
                dh_pair,
                xc_functional,
                smearing_ev,
                sm_type,
            )
            return _pack_h(out_on, out_off)

        lin_op = LinearOperator((n_tot_flat, n_tot_flat), matvec=_matvec_np, dtype=np.float64)
        grid_lin_op = None

    n_irred = len(perts_to_solve)
    ifc_irred = np.zeros((n_irred, dctx.n_real_atoms, 3), dtype=np.float64)
    dh_on_irred = np.zeros((n_irred, *shape_on), dtype=np.float64)
    dh_off_irred = np.zeros((n_irred, *shape_off), dtype=np.float64)

    for ir_idx, (s_i, alpha) in enumerate(perts_to_solve):
        atom_idx = int(sel_atoms[s_i])
        dr = jnp.zeros_like(r0).at[atom_idx, alpha].set(1.0)
        rhs_on, rhs_off = _jit_fock_jvp_wrt_r(
            dctx, h_star, r0, dr, xc_functional, smearing_ev, sm_type
        )
        if not (bool(jnp.all(jnp.isfinite(rhs_on))) and bool(jnp.all(jnp.isfinite(rhs_off)))):
            raise FloatingPointError(
                "Non-finite DFPT RHS encountered (verify overlap S(k) positive-definiteness and cutoff)."
            )

        if grid_lin_op is not None and dfpt_cache is not None:
            dv_rhs = np.array(
                _jit_linearized_dv_from_dh(dctx, dfpt_cache, (rhs_on, rhs_off), xc_functional),
                dtype=np.float64,
                copy=True,
            ).ravel()
            if float(np.linalg.norm(dv_rhs)) < 1.0e-15:
                dh_star = (rhs_on, rhs_off)
            else:
                y_sol, _info = gmres(
                    grid_lin_op,
                    dv_rhs,
                    rtol=dfpt_gmres_tol,
                    atol=dfpt_gmres_tol,
                    maxiter=dfpt_gmres_maxiter,
                )
                dv_ind = kerker_fn(y_sol) if kerker_fn is not None else y_sol
                dh_ind_on, dh_ind_off = _jit_project_dv_to_dh(
                    dctx, dfpt_cache, jnp.asarray(dv_ind.reshape(grid_shape))
                )
                dh_star = (rhs_on + dh_ind_on, rhs_off + dh_ind_off)
        else:
            assert lin_op is not None
            rhs_vec = _pack_h(rhs_on, rhs_off)
            if float(np.linalg.norm(rhs_vec)) < 1.0e-15:
                dh_star = (jnp.zeros_like(h_star[0]), jnp.zeros_like(h_star[1]))
            else:
                sol_vec, _info = gmres(
                    lin_op,
                    rhs_vec,
                    rtol=dfpt_gmres_tol,
                    atol=dfpt_gmres_tol,
                    maxiter=dfpt_gmres_maxiter,
                )
                dh_star = _unpack_h(sol_vec)

        d_grad = _jit_grad_jvp_wrt_hr(
            dctx, h_star, r0, dh_star, dr, xc_functional, smearing_ev, sm_type
        )
        ifc_irred[ir_idx] = np.asarray(d_grad)
        dh_on_irred[ir_idx] = np.asarray(dh_star[0])
        dh_off_irred[ir_idx] = np.asarray(dh_star[1])

    if sym_plan is not None:
        ifc_sel, dh_on_all, dh_off_all = unfold_ifc_and_dh_by_symmetry(
            sym_plan,
            struct_view,
            dctx.graph,
            ifc_irred,
            dh_on_irred,
            dh_off_irred,
            edge_perms=sym_ep,
            d_per_species=sym_d,
            species_table=dctx.species_table,
        )
    else:
        n_sel = len(sel_atoms)
        ifc_sel = ifc_irred.reshape((n_sel, 3, dctx.n_real_atoms, 3))
        dh_on_all = dh_on_irred.reshape((n_sel, 3, *shape_on))
        dh_off_all = dh_off_irred.reshape((n_sel, 3, *shape_off))

    return ADForceConstantResult(
        mode="dft_ad",
        total_energy_ev=scf.total_energy_ev,
        fermi_energy_ev=scf.fermi_energy_ev,
        forces_ev_angstrom=-g0,
        selected_atom_indices=sel_atoms,
        ifc_selected_ev_ang2=ifc_sel,
        h_onsite_ev=np.asarray(h_star[0]),
        h_offsite_ev=np.asarray(h_star[1]),
        dh_onsite_ev_ang=dh_on_all,
        dh_offsite_ev_ang=dh_off_all,
        s_onsite=np.asarray(s_on0),
        s_offsite=np.asarray(s_off0),
        ds_dd_offsite_ang_inv=np.asarray(ds_dd),
        symmetry_reduction_factor=sym_factor,
    )


def _ml_predict_h_sliced(
    dctx: DifferentiableKSContext, model: GenerativeHModel, coords: Array
) -> tuple[Array, Array]:
    g_r = update_graph_coords_jax(dctx.graph, coords, dctx.lattice_angstrom, dctx.cutoff_angstrom)
    model_sp = tuple(int(z) for z in model.config.species_table)
    if tuple(int(z) for z in dctx.species_table) != model_sp:
        z_to_m = {z: i for i, z in enumerate(model_sp)}
        remap = jnp.asarray([z_to_m[int(z)] for z in dctx.species_table], dtype=jnp.int32)
        g_r = eqx.tree_at(lambda g: g.species_idx, g_r, remap[g_r.species_idx])
    hon, hoff = model(g_r)
    d_ctx = dctx.d_orb
    return hon[:, :d_ctx, :d_ctx], hoff[:, :d_ctx, :d_ctx]


def _ml_grad_and_aux_core(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    coords: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    include_fock_residual_correction: bool = True,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, tuple[Array, Array, Array, Array]]:
    lat_ang = dctx.lattice_angstrom
    hon, hoff = _ml_predict_h_sliced(dctx, model, coords)
    g_hf, e_tot = _negative_force_hf_pulay_jax(
        dctx,
        hon,
        hoff,
        coords,
        xc_functional=xc_functional,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )
    s_on, s_off, h1_on, h1_off = compute_one_electron_matrices_jax(dctx.one_e_ctx, coords, lat_ang)
    r_on, r_off, _, _, mu_v = solve_realspace_rho_and_ew_jax(
        hon,
        hoff,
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
        smearing_type=smearing_type,
    )
    if not include_fock_residual_correction:
        return g_hf, (e_tot, mu_v, hon, hoff)

    e_f, hks_on, hks_off = _jit_fock_from_rho(
        dctx, r_on, r_off, coords, h1_on, h1_off, xc_functional
    )
    res_on = jax.lax.stop_gradient(hks_on - hon)
    res_off = jax.lax.stop_gradient(hks_off - hoff)

    def _res_proxy(c_in: Array) -> Array:
        hon_c, hoff_c = _ml_predict_h_sliced(dctx, model, c_in)
        s_on_c, s_off_c, _, _ = compute_one_electron_matrices_jax(dctx.one_e_ctx, c_in, lat_ang)
        r_on_c, r_off_c, _, _, _ = solve_realspace_rho_and_ew_jax(
            hon_c,
            hoff_c,
            s_on_c,
            s_off_c,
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
        return jnp.sum(res_on * r_on_c) + jnp.sum(res_off * r_off_c)

    g_res = jax.grad(_res_proxy)(coords)
    return g_hf + g_res, (e_f, mu_v, hon, hoff)


@eqx.filter_jit
def _jit_ml_primal(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    include_fock_residual_correction: bool = True,
    smearing_type: SmearingType = "fd",
):
    return _ml_grad_and_aux_core(
        dctx,
        model,
        dctx.cart_coords_angstrom,
        xc_functional,
        smearing_ev,
        include_fock_residual_correction,
        smearing_type,
    )


@eqx.filter_jit
def _jit_ml_single_jvp(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    dr: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    include_fock_residual_correction: bool = True,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    r0 = dctx.cart_coords_angstrom
    _, dg = jax.jvp(
        lambda c: _ml_grad_and_aux_core(
            dctx, model, c, xc_functional, smearing_ev, include_fock_residual_correction, smearing_type
        )[0],
        (r0,),
        (dr,),
    )
    _, (dhon, dhoff) = jax.jvp(lambda c: _ml_predict_h_sliced(dctx, model, c), (r0,), (dr,))
    return dg, dhon, dhoff


@eqx.filter_jit
def _jit_ml_grad_at_coords(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    coords: Array,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    include_fock_residual_correction: bool = False,
    smearing_type: SmearingType = "fd",
) -> Array:
    return _ml_grad_and_aux_core(
        dctx, model, coords, xc_functional, smearing_ev, include_fock_residual_correction, smearing_type
    )[0]


def compute_ml_variational_ifc_and_dh_jax(
    dctx: DifferentiableKSContext,
    model: GenerativeHModel,
    *,
    selected_atom_indices: Sequence[int] | None = None,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    include_fock_residual_correction: bool = False,
    fock_residual_fd_step_ang: float = 5.0e-4,
    jvp_batch_size: int = 1,
    use_symmetry: bool = True,
    symprec: float = 1.0e-4,
) -> ADForceConstantResult:
    """SCF-Free Variational Kohn-Sham Force Constants & `dH_theta/dR` from a trained `GenerativeHModel`.

    Notes
    -----
    - `include_fock_residual_correction=False` (default): directly differentiates the exact
      Hellmann-Feynman + Pulay force `F_HF+Pulay(H_theta(R), R)` via forward-mode `jax.jvp`,
      which only passes once through the degenerate-safe Daleckii-Krein custom JVP and mirrors
      the linear-response DFPT formula with `(H_SCF, dH_SCF/dR) -> (H_theta, dH_theta/dR)`.
    - `include_fock_residual_correction=True`: includes the non-self-consistent Harris-Foulkes
      residual force `Tr[(H_KS(rho_theta) - H_theta) * d(rho_theta)/dR]` so that forces equal
      the exact gradient of `F_KS[rho_theta(R), R]`. To avoid 2nd-order AD singularities of
      `jnp.linalg.eigh` on degenerate supercells and `stop_gradient` Hessian inconsistency,
      the IFC columns in this mode are evaluated via central finite differences of the exact
      total force `g_hf + g_res` while `dH_theta/dR` remains exact forward-mode `jax.jvp`.
      Note that for ML models with finite `dH_theta/dR` error, the variational quadratic
      penalty `+0.5 <d_rho | chi_KS^-1 | d_rho>` can stiffen `corr=True` phonons; therefore
      `include_fock_residual_correction=False` is recommended for phonon dispersions.
    """
    del jvp_batch_size
    sm_type = normalize_smearing_type(smearing_type)
    sel_atoms = (
        np.arange(dctx.n_real_atoms, dtype=np.int32)
        if selected_atom_indices is None
        else np.asarray(selected_atom_indices, dtype=np.int32)
    )
    g0_j, (e0_j, mu0_j, hon0_j, hoff0_j) = _jit_ml_primal(
        dctx, model, xc_functional, smearing_ev, include_fock_residual_correction, sm_type
    )
    g0_np = np.asarray(g0_j)
    hon0_np = np.asarray(hon0_j)
    hoff0_np = np.asarray(hoff0_j)

    sym_plan = None
    sym_ep: list[np.ndarray] = []
    sym_d: list[np.ndarray] = []
    struct_view = _dctx_to_crystal_structure(dctx)
    if use_symmetry and len(sel_atoms) > 0:
        from generative_h.physics.symmetry import (
            prepare_verified_symmetry_plan,
            unfold_ifc_and_dh_by_symmetry,
        )

        sym_plan, sym_ep, sym_d = prepare_verified_symmetry_plan(
            struct_view,
            dctx.graph,
            sel_atoms,
            hon0_np,
            hoff0_np,
            None,
            dctx.species_table,
            shell_ls_by_sp=dctx.smooth_basis_table.shell_ls_by_sp,
            symprec=symprec,
            ham_tol_ev=1.0e-3,
        )
        perts_to_solve = list(sym_plan.irreducible_perturbations)
        sym_factor = float(sym_plan.speedup_factor)
    else:
        perts_to_solve = [(s_i, alpha) for s_i in range(len(sel_atoms)) for alpha in range(3)]
        sym_factor = 1.0

    n_irred = len(perts_to_solve)
    ifc_irred = np.zeros((n_irred, dctx.n_real_atoms, 3), dtype=np.float64)
    dh_on_irred = np.zeros((n_irred, *hon0_np.shape), dtype=np.float64)
    dh_off_irred = np.zeros((n_irred, *hoff0_np.shape), dtype=np.float64)

    r0 = dctx.cart_coords_angstrom
    if not include_fock_residual_correction:
        for ir_idx, (s_i, alpha) in enumerate(perts_to_solve):
            atom_idx = int(sel_atoms[s_i])
            dr = jnp.zeros_like(r0).at[atom_idx, alpha].set(1.0)
            dg, dhon, dhoff = _jit_ml_single_jvp(
                dctx, model, dr, xc_functional, smearing_ev, False, sm_type
            )
            ifc_irred[ir_idx] = np.asarray(dg)
            dh_on_irred[ir_idx] = np.asarray(dhon)
            dh_off_irred[ir_idx] = np.asarray(dhoff)
    else:
        eps = float(fock_residual_fd_step_ang)
        d_ctx = dctx.d_orb
        for ir_idx, (s_i, alpha) in enumerate(perts_to_solve):
            atom_idx = int(sel_atoms[s_i])
            dr = jnp.zeros_like(r0).at[atom_idx, alpha].set(1.0)
            gp = _jit_ml_grad_at_coords(
                dctx, model, r0 + eps * dr, xc_functional, smearing_ev, True, sm_type
            )
            gm = _jit_ml_grad_at_coords(
                dctx, model, r0 - eps * dr, xc_functional, smearing_ev, True, sm_type
            )
            dhon, dhoff = _jit_model_single_jvp(
                model, dctx.graph, r0, dctx.lattice_angstrom, dctx.cutoff_angstrom, dr
            )
            ifc_irred[ir_idx] = (np.asarray(gp) - np.asarray(gm)) / (2.0 * eps)
            dh_on_irred[ir_idx] = np.asarray(dhon[:, :d_ctx, :d_ctx])
            dh_off_irred[ir_idx] = np.asarray(dhoff[:, :d_ctx, :d_ctx])

    if sym_plan is not None:
        ifc_sel, dh_on_all, dh_off_all = unfold_ifc_and_dh_by_symmetry(
            sym_plan,
            struct_view,
            dctx.graph,
            ifc_irred,
            dh_on_irred,
            dh_off_irred,
            edge_perms=sym_ep,
            d_per_species=sym_d,
            species_table=dctx.species_table,
        )
    else:
        n_sel = len(sel_atoms)
        ifc_sel = ifc_irred.reshape((n_sel, 3, dctx.n_real_atoms, 3))
        dh_on_all = dh_on_irred.reshape((n_sel, 3, *hon0_np.shape))
        dh_off_all = dh_off_irred.reshape((n_sel, 3, *hoff0_np.shape))

    s_on, s_off, ds_dd = compute_overlap_and_pair_grad_jax(
        dctx.one_e_ctx, dctx.cart_coords_angstrom, dctx.lattice_angstrom
    )
    return ADForceConstantResult(
        mode="ml_variational",
        total_energy_ev=float(e0_j),
        fermi_energy_ev=float(mu0_j),
        forces_ev_angstrom=-g0_np,
        selected_atom_indices=sel_atoms,
        ifc_selected_ev_ang2=ifc_sel,
        h_onsite_ev=hon0_np,
        h_offsite_ev=hoff0_np,
        dh_onsite_ev_ang=dh_on_all,
        dh_offsite_ev_ang=dh_off_all,
        s_onsite=np.asarray(s_on),
        s_offsite=np.asarray(s_off),
        ds_dd_offsite_ang_inv=np.asarray(ds_dd),
        symmetry_reduction_factor=sym_factor,
    )


@eqx.filter_jit
def _jit_model_primal(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    r0: Array,
    lat_ang: Array,
    rcut: float,
) -> tuple[Array, Array]:
    return model(update_graph_coords_jax(graph, r0, lat_ang, rcut))


@eqx.filter_jit
def _jit_model_single_jvp(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
    r0: Array,
    lat_ang: Array,
    rcut: float,
    dr: Array,
) -> tuple[Array, Array]:
    def _pred(coords: Array) -> tuple[Array, Array]:
        return model(update_graph_coords_jax(graph, coords, lat_ang, rcut))

    _, (dhon, dhoff) = jax.jvp(_pred, (r0,), (dr,))
    return dhon, dhoff


def compute_ml_hamiltonian_jacobian_jax(
    model: GenerativeHModel,
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    *,
    cutoff_angstrom: float | None = None,
    selected_atom_indices: Sequence[int] | None = None,
    jvp_batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grid-free `jax.jvp` extraction of `(h_on, h_off, dh_on, dh_off, selected_atoms)`."""
    del jvp_batch_size
    n_real = structure.num_atoms
    r0 = jnp.asarray(structure.cart_coords, dtype=jnp.float64)
    lat_ang = jnp.asarray(structure.lattice, dtype=jnp.float64)
    rcut = float(model.config.cutoff if cutoff_angstrom is None else cutoff_angstrom)
    sel_atoms = (
        np.arange(n_real, dtype=np.int32)
        if selected_atom_indices is None
        else np.asarray(selected_atom_indices, dtype=np.int32)
    )

    hon0_j, hoff0_j = _jit_model_primal(model, graph, r0, lat_ang, rcut)
    hon0_np = np.asarray(hon0_j)
    hoff0_np = np.asarray(hoff0_j)

    n_sel = len(sel_atoms)
    dh_on = np.zeros((n_sel, 3, *hon0_np.shape), dtype=hon0_np.dtype)
    dh_off = np.zeros((n_sel, 3, *hoff0_np.shape), dtype=hoff0_np.dtype)

    for s_i, atom_idx in enumerate(sel_atoms):
        for alpha in range(3):
            dr = jnp.zeros((n_real, 3), dtype=jnp.float64).at[int(atom_idx), alpha].set(1.0)
            dhon_j, dhoff_j = _jit_model_single_jvp(model, graph, r0, lat_ang, rcut, dr)
            dh_on[s_i, alpha] = np.asarray(dhon_j)
            dh_off[s_i, alpha] = np.asarray(dhoff_j)

    return hon0_np, hoff0_np, dh_on, dh_off, sel_atoms
