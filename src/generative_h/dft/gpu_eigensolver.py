"""GPU Sparse-Block Generalized Eigensolver (Preconditioned Block-LOBPCG),
On-Device Whole-SCF Static JIT (`jax.lax.while_loop` + GPU Pulay-DIIS),
GPU Batched Band Structure Solver, and XLA Persistent Compilation Cache.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.dft.density_matrix import (
    SmearingType,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    normalize_smearing_type,
    smearing_occ_deriv_entropy_jax,
    smearing_occ_per_spin_jax,
    solve_bloch_density_matrix_spin_jax,
)
from generative_h.dft.ks_engine import (
    AnyKSContext,
    PeriodicKSContext,
    SCFResult,
    build_label_free_atomic_density,
    build_label_free_atomic_density_spin,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.dft.otf_blocks import (
    PeriodicOTFContext,
    evaluate_otf_energy_and_fock_spin_tensors,
    evaluate_otf_energy_and_fock_tensors,
    precompute_otf_phi_blocks_jax,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import CrystalStructure, PeriodicCrystalGraph
from generative_h.physics.band import BandPathResult, make_kpath

EigensolverMode = Literal["dense_eigh", "sparse_chefsi", "sparse_lobpcg", "whitened_lobpcg", "auto"]


def enable_xla_persistent_cache(cache_dir: str | Path) -> Path:
    """Enable JAX/XLA persistent disk compilation cache and two-center spline cache."""
    from generative_h.dft.ad_forces import enable_two_center_spline_cache

    cdir = Path(cache_dir).expanduser().resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cdir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cdir)
    enable_two_center_spline_cache(cdir / "two_center_splines")
    return cdir


# ---------------------------------------------------------------------------
# 1. Sparse-Block (BSR) Periodic Bloch Operator: O(N_nz * D^2 * N_bands)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseBlochTopology:
    """Pre-grouped sparse `(src, dst)` block-row topology for $O(N)$ Bloch matvecs `H(k) @ X`."""

    n_real_atoms: int
    d_orb: int
    n_valid_orb: int
    n_unique_pairs: int
    # Unique nonzero (ia, ja) block pairs sorted by ia (for zero-atomic segment_sum)
    pair_src: Array  # (P,) int32, sorted ascending
    pair_dst: Array  # (P,) int32
    # Maps every real edge e -> unique pair index in [0, P)
    edge_real_idx: Array  # (E_real,) int32
    edge_to_pair: Array  # (E_real,) int32, sorted by edge_to_pair for segment_sum
    valid_orb_indices: Array  # (M_valid,) int32


def build_sparse_bloch_topology(
    graph: PeriodicCrystalGraph,
    n_real_atoms: int,
    d_orb: int,
    valid_orb_indices: np.ndarray | Array,
) -> SparseBlochTopology:
    """Build sorted BSR `(src, dst)` sparse topology once from a periodic crystal graph."""
    e_mask = np.asarray(graph.edge_mask, dtype=bool)
    src = np.asarray(graph.edge_src, dtype=np.int32)
    dst = np.asarray(graph.edge_dst, dtype=np.int32)
    valid_e = np.where(e_mask & (src < n_real_atoms) & (dst < n_real_atoms))[0].astype(np.int32)

    if len(valid_e) == 0:
        return SparseBlochTopology(
            n_real_atoms=n_real_atoms,
            d_orb=d_orb,
            n_valid_orb=int(len(valid_orb_indices)),
            n_unique_pairs=0,
            pair_src=jnp.zeros((0,), dtype=jnp.int32),
            pair_dst=jnp.zeros((0,), dtype=jnp.int32),
            edge_real_idx=jnp.zeros((0,), dtype=jnp.int32),
            edge_to_pair=jnp.zeros((0,), dtype=jnp.int32),
            valid_orb_indices=jnp.asarray(valid_orb_indices, dtype=jnp.int32),
        )

    pair_keys = src[valid_e].astype(np.int64) * n_real_atoms + dst[valid_e].astype(np.int64)
    uniq_keys, inv = np.unique(pair_keys, return_inverse=True)
    # Sort edges by unique pair id so segment_sum(indices_are_sorted=True) uses zero atomics
    order = np.argsort(inv, kind="stable")
    valid_e_sorted = valid_e[order]
    inv_sorted = inv[order].astype(np.int32)

    p_src = (uniq_keys // n_real_atoms).astype(np.int32)
    p_dst = (uniq_keys % n_real_atoms).astype(np.int32)

    return SparseBlochTopology(
        n_real_atoms=n_real_atoms,
        d_orb=d_orb,
        n_valid_orb=int(len(valid_orb_indices)),
        n_unique_pairs=int(len(uniq_keys)),
        pair_src=jnp.asarray(p_src, dtype=jnp.int32),
        pair_dst=jnp.asarray(p_dst, dtype=jnp.int32),
        edge_real_idx=jnp.asarray(valid_e_sorted, dtype=jnp.int32),
        edge_to_pair=jnp.asarray(inv_sorted, dtype=jnp.int32),
        valid_orb_indices=jnp.asarray(valid_orb_indices, dtype=jnp.int32),
    )


def assemble_bsr_bloch_blocks_jax(
    m_off: Array,
    phases_fwd: Array,
    edge_real_idx: Array,
    edge_to_pair: Array,
    n_unique_pairs: int,
) -> Array:
    """Fold real-space edges into k-dependent BSR blocks `M_blk(k, p, d1, d2)` without dense NxN."""
    m_real = m_off[edge_real_idx]  # (E_real, D, D)
    ph_real = phases_fwd[:, edge_real_idx]  # (Nk, E_real)

    def _one_k(ph_k: Array) -> Array:
        weighted = ph_k[:, None, None] * m_real.astype(jnp.complex128)
        return jax.ops.segment_sum(
            weighted, edge_to_pair, num_segments=n_unique_pairs, indices_are_sorted=True
        )

    return jax.vmap(_one_k)(ph_real)  # (Nk, P, D, D)


def apply_bsr_bloch_matvec_single_k(
    m_on_real: Array,  # (N_real, D, D) float64/complex128
    m_blk_k: Array,  # (P, D, D) complex128
    pair_src: Array,  # (P,) int32, sorted ascending
    pair_dst: Array,  # (P,) int32
    valid_orb_indices: Array,  # (M_valid,) int32
    x_k: Array,  # (M_valid, Nb) complex128
    n_real_atoms: int,
    d_orb: int,
    *,
    pair_chunk_size: int | None = None,
) -> Array:
    """Apply sparse-block Bloch operator `M(k) @ X` in $O(P D^2 N_b)$ with $O(C D N_b)$ peak memory.

    Chunks pair contractions via `jax.lax.scan` so large sparse systems (200–1000+ atoms)
    never materialize `(P, D, Nb)` in device memory.
    """
    n_b = int(x_k.shape[-1])
    x_full = jnp.zeros((n_real_atoms * d_orb, n_b), dtype=x_k.dtype).at[valid_orb_indices].set(x_k)
    x_at = x_full.reshape(n_real_atoms, d_orb, n_b)

    # On-site diagonal blocks: (N_real, D, D) @ (N_real, D, Nb)
    y_at = jnp.einsum("ade,aeb->adb", m_on_real.astype(x_k.dtype), x_at)

    # Sparse off-site BSR blocks: sorted segment_sum by pair_src (zero atomics)
    n_pairs = int(m_blk_k.shape[0])
    if n_pairs > 0:
        if pair_chunk_size is None:
            chunk_sz = 256 if (d_orb * n_b > 4096) else 512
        else:
            chunk_sz = max(1, int(pair_chunk_size))

        if n_pairs <= chunk_sz:
            x_dst = x_at[pair_dst]
            prod = jnp.einsum("pde,peb->pdb", m_blk_k, x_dst)
            y_off = jax.ops.segment_sum(
                prod, pair_src, num_segments=n_real_atoms, indices_are_sorted=True
            )
            y_at = y_at + y_off
        else:
            n_chunks = (n_pairs + chunk_sz - 1) // chunk_sz
            pad_n = n_chunks * chunk_sz - n_pairs
            if pad_n > 0:
                m_blk_p = jnp.concatenate(
                    [m_blk_k, jnp.zeros((pad_n, d_orb, d_orb), dtype=m_blk_k.dtype)], axis=0
                )
                src_p = jnp.concatenate(
                    [pair_src, jnp.full((pad_n,), n_real_atoms, dtype=pair_src.dtype)], axis=0
                )
                dst_p = jnp.concatenate(
                    [pair_dst, jnp.zeros((pad_n,), dtype=pair_dst.dtype)], axis=0
                )
            else:
                m_blk_p, src_p, dst_p = m_blk_k, pair_src, pair_dst

            m_chunks = m_blk_p.reshape(n_chunks, chunk_sz, d_orb, d_orb)
            src_chunks = src_p.reshape(n_chunks, chunk_sz)
            dst_chunks = dst_p.reshape(n_chunks, chunk_sz)
            y_init = jnp.concatenate(
                [y_at, jnp.zeros((1, d_orb, n_b), dtype=y_at.dtype)], axis=0
            )

            def _chunk_body(
                y_acc: Array,
                chunk: tuple[Array, Array, Array],
            ) -> tuple[Array, None]:
                mb_c, s_c, d_c = chunk
                x_c = x_at[d_c]
                prod_c = jnp.einsum("pde,peb->pdb", mb_c, x_c)
                y_c = jax.ops.segment_sum(
                    prod_c, s_c, num_segments=n_real_atoms + 1, indices_are_sorted=True
                )
                return y_acc + y_c, None

            y_pad_out, _ = jax.lax.scan(_chunk_body, y_init, (m_chunks, src_chunks, dst_chunks))
            y_at = y_pad_out[:n_real_atoms]

    return y_at.reshape(n_real_atoms * d_orb, n_b)[valid_orb_indices]


# ---------------------------------------------------------------------------
# 2. GPU Preconditioned Block-LOBPCG (Generalized Sparse & Cholesky-Whitened)
# ---------------------------------------------------------------------------


def _svqb_orthonormalize_metric(
    v: Array,
    sv: Array,
    tol: float = 1e-12,
) -> tuple[Array, Array]:
    """Rank-revealing $S$-orthonormalization (`V^H S V = I`) via small Gram `eigh` (SVQB).

    Never fails on near-linearly-dependent trial blocks `[X, W, P]`, unlike Cholesky QR.
    """
    gram = jnp.conj(v.T) @ sv
    gram = 0.5 * (gram + jnp.conj(gram.T))
    evals, evecs = jnp.linalg.eigh(gram)
    max_ev = jnp.maximum(jnp.max(evals), 1e-30)
    keep = evals > (tol * max_ev)
    inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.maximum(evals, tol * max_ev)), 0.0)
    t_mat = evecs * inv_sqrt[None, :]
    return v @ t_mat, sv @ t_mat


def _rayleigh_ritz_subspace(
    u: Array,
    hu: Array,
    su: Array,
    n_bands: int,
    tol: float = 1e-12,
) -> tuple[Array, Array, Array, Array]:
    """Solve small projected generalized eigenproblem `(U^H H U) c = lambda (U^H S U) c` stably."""
    g_s = jnp.conj(u.T) @ su
    g_s = 0.5 * (g_s + jnp.conj(g_s.T))
    s_vals, s_vecs = jnp.linalg.eigh(g_s)
    max_sv = jnp.maximum(jnp.max(s_vals), 1e-30)
    keep = s_vals > (tol * max_sv)
    inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.maximum(s_vals, tol * max_sv)), 0.0)
    w_mat = s_vecs * inv_sqrt[None, :]  # (dim, dim)

    g_h = jnp.conj(u.T) @ hu
    g_h = 0.5 * (g_h + jnp.conj(g_h.T))
    h_red = jnp.conj(w_mat.T) @ (g_h @ w_mat)
    h_red = 0.5 * (h_red + jnp.conj(h_red.T))
    # Push dropped null-space directions to +1e8 so they are never selected as lowest bands
    null_shift = jnp.where(keep, 0.0, 1e8)
    h_red = h_red + jnp.diag(null_shift)

    lam_all, c_red = jnp.linalg.eigh(h_red)
    lam = lam_all[:n_bands]
    c_proj = w_mat @ c_red[:, :n_bands]  # (dim, n_bands)
    x_new = u @ c_proj
    hx_new = hu @ c_proj
    sx_new = su @ c_proj
    return lam, x_new, hx_new, sx_new


def _lobpcg_single_k_generalized(
    apply_h,
    apply_s,
    apply_precond,
    x_init: Array,  # (M_valid, n_bands) complex128
    *,
    max_iter: int = 40,
    tol_res: float = 1e-8,
) -> tuple[Array, Array, Array]:
    """Preconditioned Block-LOBPCG for $H C = S C \\Lambda$ using only sparse matvecs."""
    n_bands = x_init.shape[1]

    # Initial S-orthonormalization + Rayleigh-Ritz
    sx0 = apply_s(x_init)
    x, sx = _svqb_orthonormalize_metric(x_init, sx0)
    hx = apply_h(x)
    lam, x, hx, sx = _rayleigh_ritz_subspace(x, hx, sx, n_bands)

    p_init = jnp.zeros_like(x)
    hp_init = jnp.zeros_like(x)
    sp_init = jnp.zeros_like(x)

    def _cond(state):
        it, _lam, _x, _hx, _sx, _p, _hp, _sp, max_r = state
        return (it < max_iter) & (max_r > tol_res)

    def _body(state):
        it, lam_c, x_c, hx_c, sx_c, p_c, hp_c, sp_c, _max_r = state
        # Residual R = H X - S X Lambda
        res = hx_c - sx_c * lam_c[None, :]

        # Preconditioned residual W = T(R), S-orthogonalized against X
        w_raw = apply_precond(res, lam_c)
        w_proj = w_raw - x_c @ (jnp.conj(sx_c.T) @ w_raw)
        sw_proj = apply_s(w_proj)
        w, sw = _svqb_orthonormalize_metric(w_proj, sw_proj, tol=1e-13)
        hw = apply_h(w)

        # Build [X, W] on iter 0 or [X, W, P] on iter >= 1 (fixed 3m static shape via zero P on iter 0!)
        use_p = (it > 0).astype(x_c.dtype)
        p_eff = p_c * use_p
        hp_eff = hp_c * use_p
        sp_eff = sp_c * use_p

        u = jnp.concatenate([x_c, w, p_eff], axis=1)
        hu = jnp.concatenate([hx_c, hw, hp_eff], axis=1)
        su = jnp.concatenate([sx_c, sw, sp_eff], axis=1)

        # Rayleigh-Ritz on 3m subspace
        g_s = jnp.conj(u.T) @ su
        g_s = 0.5 * (g_s + jnp.conj(g_s.T))
        s_vals, s_vecs = jnp.linalg.eigh(g_s)
        max_sv = jnp.maximum(jnp.max(s_vals), 1e-30)
        keep = s_vals > (1e-12 * max_sv)
        inv_sqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.maximum(s_vals, 1e-12 * max_sv)), 0.0)
        w_mat = s_vecs * inv_sqrt[None, :]

        g_h = jnp.conj(u.T) @ hu
        g_h = 0.5 * (g_h + jnp.conj(g_h.T))
        h_red = jnp.conj(w_mat.T) @ (g_h @ w_mat)
        h_red = 0.5 * (h_red + jnp.conj(h_red.T))
        h_red = h_red + jnp.diag(jnp.where(keep, 0.0, 1e8))

        lam_all, c_red = jnp.linalg.eigh(h_red)
        lam_new = lam_all[:n_bands]
        c_full = w_mat @ c_red[:, :n_bands]  # (3m, m)

        c_x = c_full[:n_bands, :]
        c_wp = c_full[n_bands:, :]
        wp = jnp.concatenate([w, p_eff], axis=1)
        hwp = jnp.concatenate([hw, hp_eff], axis=1)
        swp = jnp.concatenate([sw, sp_eff], axis=1)

        p_new_raw = wp @ c_wp
        hp_new_raw = hwp @ c_wp
        sp_new_raw = swp @ c_wp

        x_new = x_c @ c_x + p_new_raw
        hx_new = hx_c @ c_x + hp_new_raw
        sx_new = sx_c @ c_x + sp_new_raw

        # Keep P well-scaled to prevent drift
        p_norm = jnp.maximum(jnp.linalg.norm(p_new_raw, axis=0), 1e-15)
        p_new = p_new_raw / p_norm[None, :]
        hp_new = hp_new_raw / p_norm[None, :]
        sp_new = sp_new_raw / p_norm[None, :]

        res_new = hx_new - sx_new * lam_new[None, :]
        max_r_new = jnp.max(jnp.linalg.norm(res_new, axis=0))
        return (it + 1, lam_new, x_new, hx_new, sx_new, p_new, hp_new, sp_new, max_r_new)

    init_res = jnp.max(jnp.linalg.norm(hx - sx * lam[None, :], axis=0))
    _, lam_f, x_f, _hx_f, _sx_f, _p_f, _hp_f, _sp_f, max_r_f = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), lam, x, hx, sx, p_init, hp_init, sp_init, init_res)
    )
    return lam_f, x_f, max_r_f


def solve_bloch_sparse_lobpcg_jax(
    h_on: Array,
    h_off: Array,
    s_on: Array,
    s_off: Array,
    phases_fwd: Array,
    topo: SparseBlochTopology,
    x_init: Array,  # (Nk, M_valid, n_bands) complex128
    *,
    chol_inv_sk: Array | None = None,
    max_iter: int = 40,
    tol_res: float = 1e-7,
) -> tuple[Array, Array, Array]:
    """Batched GPU sparse-block generalized LOBPCG across all k-points simultaneously.

    When `chol_inv_sk` is None, uses pure $O(N)$ sparse-block `H(k) @ X` and `S(k) @ X` matvecs
    with block-diagonal inverse preconditioning (zero dense $N\\times N$ allocation!).
    When `chol_inv_sk` is supplied, uses exact $S(k)^{-1} = L^{-H} L^{-1}$ preconditioning so even
    strongly ill-conditioned overlap matrices (`cond(S) ~ 10^6`) converge in a few steps.
    """
    n_real = topo.n_real_atoms
    d_orb = topo.d_orb
    h_on_real = h_on[:n_real]
    s_on_real = s_on[:n_real]

    h_blk = assemble_bsr_bloch_blocks_jax(
        h_off, phases_fwd, topo.edge_real_idx, topo.edge_to_pair, topo.n_unique_pairs
    )
    s_blk = assemble_bsr_bloch_blocks_jax(
        s_off, phases_fwd, topo.edge_real_idx, topo.edge_to_pair, topo.n_unique_pairs
    )

    # Precompute per-atom block-diagonal S_on^{-1} for cheap O(N * D^3) preconditioner
    s_on_reg = s_on_real + 1e-8 * jnp.eye(d_orb, dtype=s_on_real.dtype)[None, :, :]
    s_on_inv = jnp.linalg.inv(s_on_reg).astype(jnp.complex128)  # (N_real, D, D)

    def _solve_one_k(h_blk_k: Array, s_blk_k: Array, x0_k: Array, l_inv_k: Array | None):
        def apply_h(x: Array) -> Array:
            return apply_bsr_bloch_matvec_single_k(
                h_on_real, h_blk_k, topo.pair_src, topo.pair_dst, topo.valid_orb_indices, x, n_real, d_orb
            )

        def apply_s(x: Array) -> Array:
            return apply_bsr_bloch_matvec_single_k(
                s_on_real, s_blk_k, topo.pair_src, topo.pair_dst, topo.valid_orb_indices, x, n_real, d_orb
            )

        if l_inv_k is not None:
            # Exact S(k)^{-1} preconditioner: T(R) = L^{-H} (L^{-1} R)
            l_inv_h = jnp.conj(l_inv_k.T)

            def apply_precond(res: Array, _lam: Array) -> Array:
                return l_inv_h @ (l_inv_k @ res)
        else:
            # Pure O(N) block-diagonal S_on^{-1} preconditioner (zero NxN matrices)
            def apply_precond(res: Array, _lam: Array) -> Array:
                n_b = res.shape[-1]
                r_full = jnp.zeros((n_real * d_orb, n_b), dtype=res.dtype).at[topo.valid_orb_indices].set(res)
                r_at = r_full.reshape(n_real, d_orb, n_b)
                y_at = jnp.einsum("ade,aeb->adb", s_on_inv, r_at)
                return y_at.reshape(n_real * d_orb, n_b)[topo.valid_orb_indices]

        return _lobpcg_single_k_generalized(
            apply_h, apply_s, apply_precond, x0_k, max_iter=max_iter, tol_res=tol_res
        )

    if chol_inv_sk is None:
        return jax.vmap(lambda hb, sb, x0: _solve_one_k(hb, sb, x0, None))(h_blk, s_blk, x_init)
    return jax.vmap(_solve_one_k)(h_blk, s_blk, x_init, chol_inv_sk)


def _chefsi_estimate_upper_bound_batched(apply_h_batched, n_k: int, n_dim: int, key: Array, n_steps: int = 8) -> Array:
    """Batched Lanczos/power upper spectral bound `b_k >= lambda_max(H_tilde_k)` for all k at once."""
    v0 = jax.random.normal(key, (n_k, n_dim, 1), dtype=jnp.float64).astype(jnp.complex128)
    v0 = v0 / jnp.maximum(jnp.linalg.norm(v0, axis=1, keepdims=True), 1e-30)

    def _step(_i: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        v, v_prev, beta_prev = carry
        w = apply_h_batched(v) - beta_prev[:, None, None] * v_prev
        alpha = jnp.real(jnp.sum(jnp.conj(v) * w, axis=(1, 2)))
        w = w - alpha[:, None, None] * v
        beta = jnp.linalg.norm(w, axis=(1, 2))
        v_next = jnp.where(beta[:, None, None] > 1e-14, w / jnp.maximum(beta[:, None, None], 1e-30), v)
        return (v_next, v, beta)

    v_f, _, beta_f = jax.lax.fori_loop(
        0, n_steps, _step, (v0, jnp.zeros_like(v0), jnp.zeros((n_k,), dtype=jnp.float64))
    )
    lam_est = jnp.real(jnp.sum(jnp.conj(v_f) * apply_h_batched(v_f), axis=(1, 2)))
    return lam_est + jnp.maximum(2.0 * beta_f, 5.0)  # (Nk,)


def _chefsi_filter_batched_k(
    apply_h_batched,
    x_in: Array,  # (Nk, M_valid, n_bands) complex128
    lam_prev: Array,  # (Nk, n_bands) float64
    upper_bound: Array,  # (Nk,) float64
    *,
    degree: int = 20,
) -> tuple[Array, Array]:
    """Batched-k CheFSI pass: ONE `fori_loop` over `degree` (zero `vmap(fori_loop)` XLA blowup!)."""
    a = jnp.max(lam_prev, axis=-1) + 0.5  # (Nk,)
    b = jnp.maximum(upper_bound, a + 2.0)
    a0 = jnp.min(lam_prev, axis=-1) - 0.5

    e = 0.5 * (b - a)
    c = 0.5 * (b + a)
    denom_s = jnp.where(jnp.abs(a0 - c) > 1e-6, a0 - c, -e)
    sigma1 = e / denom_s  # (Nk,)

    y0 = x_in
    y1 = (sigma1 / e)[:, None, None] * (apply_h_batched(y0) - c[:, None, None] * y0)

    def _cheb_step(_j: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        ym1, y, sig = carry
        sig_new = 1.0 / (2.0 / sigma1 - sig)
        y_next = (
            (2.0 * sig_new / e)[:, None, None] * (apply_h_batched(y) - c[:, None, None] * y)
            - (sig * sig_new)[:, None, None] * ym1
        )
        return (y, y_next, sig_new)

    _, y_filt, _ = jax.lax.fori_loop(1, degree, _cheb_step, (y0, y1, sigma1))

    # Batched GPU QR + tiny (n_bands x n_bands) Rayleigh-Ritz eigh
    q_mat, _ = jnp.linalg.qr(y_filt)  # (Nk, M_valid, n_bands)
    hq = apply_h_batched(q_mat)
    h_sub = jnp.einsum("knb,knc->kbc", jnp.conj(q_mat), hq)
    h_sub = 0.5 * (h_sub + jnp.conj(jnp.swapaxes(h_sub, -1, -2)))
    evals, u_sub = jnp.linalg.eigh(h_sub)
    x_new = jnp.einsum("knb,kbc->knc", q_mat, u_sub)
    return evals, x_new


def solve_bloch_sparse_chefsi_jax(
    h_on: Array,
    h_off: Array,
    chol_inv_sk: Array,  # (Nk, M_valid, M_valid)
    phases_fwd: Array,
    topo: SparseBlochTopology,
    x_tilde_prev: Array,  # (Nk, M_valid, n_bands) complex128
    lam_prev: Array,  # (Nk, n_bands) float64
    *,
    degree: int = 20,
    n_passes: int = 2,
    edge_src: Array | None = None,
    edge_dst: Array | None = None,
    edge_mask: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Fast batched-k GPU Sparse/Subspace CheFSI (`O(P D^2 n_bands + n_bands^3)`).

    Automatically selects BSR sparse matvec when block sparsity < 60% (large 200-1000 atom cells)
    and batched whitened Tensor-Core GEMM `H_tilde @ Y` when compact cells have dense k-blocks,
    with batched-k inside `fori_loop` so XLA compiles in ~2s instead of minutes.
    """
    n_real = topo.n_real_atoms
    d_orb = topo.d_orb
    n_k = int(phases_fwd.shape[0])
    m_valid = int(x_tilde_prev.shape[1])
    l_inv_h = jnp.conj(jnp.swapaxes(chol_inv_sk, -1, -2))  # (Nk, M, M)

    use_bsr_matvec = (topo.n_unique_pairs <= int(0.60 * n_real * n_real)) or (edge_src is None)

    if not use_bsr_matvec and edge_src is not None and edge_dst is not None:
        hk = assemble_bloch_jax(
            h_on, h_off, phases_fwd, edge_src, edge_dst, n_real,
            edge_mask=edge_mask, valid_orb_indices=topo.valid_orb_indices,
        )
        h_tilde = chol_inv_sk @ hk @ l_inv_h
        h_tilde = 0.5 * (h_tilde + jnp.conj(jnp.swapaxes(h_tilde, -1, -2)))

        def apply_h_batched(x: Array) -> Array:
            return h_tilde @ x
    else:
        h_on_real = h_on[:n_real].astype(jnp.complex128)
        h_blk = assemble_bsr_bloch_blocks_jax(
            h_off, phases_fwd, topo.edge_real_idx, topo.edge_to_pair, topo.n_unique_pairs
        )

        def apply_h_batched(x: Array) -> Array:
            x_phys = l_inv_h @ x
            y_phys = jax.vmap(
                lambda hb, xp: apply_bsr_bloch_matvec_single_k(
                    h_on_real, hb, topo.pair_src, topo.pair_dst, topo.valid_orb_indices, xp, n_real, d_orb
                )
            )(h_blk, x_phys)
            return chol_inv_sk @ y_phys

    b_up = _chefsi_estimate_upper_bound_batched(
        apply_h_batched, n_k, m_valid, jax.random.PRNGKey(31415), n_steps=8
    )

    def _pass(_p: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        lam_c, x_c = carry
        return _chefsi_filter_batched_k(apply_h_batched, x_c, lam_c, b_up, degree=degree)

    evals_f, x_tilde_f = jax.lax.fori_loop(0, n_passes, _pass, (lam_prev, x_tilde_prev))
    c_phys_f = l_inv_h @ x_tilde_f
    return evals_f, x_tilde_f, c_phys_f


def _solve_mu_bisection_jax(
    eigvals: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    smearing_type: SmearingType = "fd",
    spin_degeneracy: float = 2.0,
) -> Array:
    """Exact 64-step bisection chemical potential `mu` on GPU."""
    sigma = jnp.asarray(smearing_ev, dtype=jnp.float64)
    lo = jnp.min(eigvals) - 20.0 * sigma - 1.0
    hi = jnp.max(eigvals) + 20.0 * sigma + 1.0

    def _step(_i: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        l_b, h_b = bounds
        mid = 0.5 * (l_b + h_b)
        occ = spin_degeneracy * smearing_occ_per_spin_jax(eigvals, mid, sigma, smearing_type)
        ne = jnp.sum(k_weights[:, None] * occ)
        return jnp.where(ne < n_electrons, mid, l_b), jnp.where(ne < n_electrons, h_b, mid)

    lo_f, hi_f = jax.lax.fori_loop(0, 64, _step, (lo, hi))
    return 0.5 * (lo_f + hi_f)


def _density_matrix_from_partial_bands_jax(
    eigvals: Array,  # (Nk, n_bands) float64
    evecs: Array,  # (Nk, M_valid, n_bands) complex128 (S-orthonormal C)
    k_weights: Array,  # (Nk,)
    phases_fwd: Array,  # (Nk, E_pad)
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    n_real_atoms: int,
    n_nodes_pad: int,
    n_electrons: float,
    smearing_ev: float,
    valid_orb_indices: Array,
    d_orb: int,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    """Compute real-space `(rho_on, rho_off, mu)` directly from partial occupied+frontier bands."""
    mu = _solve_mu_bisection_jax(eigvals, k_weights, n_electrons, smearing_ev, smearing_type)
    f_occ, _, _ = smearing_occ_deriv_entropy_jax(
        eigvals, mu, jnp.asarray(smearing_ev, dtype=jnp.float64), 2.0, smearing_type
    )
    # rho(k) = C(k) diag(f_occ) C(k)^H
    rho_k = jnp.einsum("knb,kb,kmb->knm", evecs, f_occ, jnp.conj(evecs))
    r_on, r_off = bloch_to_real_space_density_jax(
        rho_k,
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
    return r_on, r_off, mu


# ---------------------------------------------------------------------------
# 3. Whole-SCF Static JIT (`jax.lax.while_loop` + On-Device GPU Pulay-DIIS)
# ---------------------------------------------------------------------------


def _gpu_diis_update(
    v_in: Array,
    v_out: Array,
    h_hist: Array,  # (H, N_vec), H >= 2
    r_hist: Array,  # (H, N_vec), H >= 2
    count: Array,  # () int32
    mix_beta: float | Array,
    *,
    use_diis: bool = True,
) -> tuple[Array, Array, Array, Array]:
    """100% on-device GPU Pulay-DIIS extrapolation (zero host transfers, static shapes)."""
    h_cap = h_hist.shape[0]
    res = v_out - v_in

    # Roll circular/FIFO history buffer statically on device
    h_new = jnp.concatenate([h_hist[1:], v_out[None, :]], axis=0)
    r_new = jnp.concatenate([r_hist[1:], res[None, :]], axis=0)
    new_count = jnp.minimum(count + 1, jnp.int32(h_cap))
    v_next_lin = (1.0 - mix_beta) * v_in + mix_beta * v_out
    if not use_diis:
        return v_next_lin, h_new, r_new, new_count

    # Active slots are the last `new_count` rows of r_new
    slot_ids = jnp.arange(h_cap, dtype=jnp.int32)
    active = slot_ids >= (h_cap - new_count)
    r_act = jnp.where(active[:, None], r_new, 0.0)

    # Gram matrix B_{ij} = <r_i | r_j>
    gram = r_act @ r_act.T  # (H, H)
    # Inactive diagonal entries set to 1.0, off-diag 0.0, Lagrange constraint 0 for inactive rows
    eye_h = jnp.eye(h_cap, dtype=v_in.dtype)
    gram_reg = jnp.where(active[:, None] & active[None, :], gram, 0.0) + jnp.where(
        active[:, None], 1e-14 * eye_h, eye_h
    )
    act_f = active.astype(v_in.dtype)

    b_mat = jnp.zeros((h_cap + 1, h_cap + 1), dtype=v_in.dtype)
    b_mat = b_mat.at[:h_cap, :h_cap].set(gram_reg)
    b_mat = b_mat.at[:h_cap, h_cap].set(-act_f)
    b_mat = b_mat.at[h_cap, :h_cap].set(-act_f)
    rhs = jnp.zeros((h_cap + 1,), dtype=v_in.dtype).at[h_cap].set(-1.0)

    sol = jnp.linalg.solve(b_mat, rhs)
    coeffs = jnp.where(active, sol[:h_cap], 0.0)
    v_diis = coeffs @ h_new
    r_diis = coeffs @ r_new
    v_next_diis = v_diis - (1.0 - mix_beta) * r_diis
    valid_diis = (new_count >= 2) & jnp.all(jnp.isfinite(v_next_diis))
    v_next = jnp.where(valid_diis, v_next_diis, v_next_lin)
    return v_next, h_new, r_new, new_count


def _build_initial_trial_vectors(
    h_on: Array,
    h_off: Array,
    chol_inv_sk: Array,
    phases_fwd: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_orb_indices: Array,
    n_real_atoms: int,
    n_bands: int,
    *,
    use_random_init: bool = False,
) -> Array:
    """Create S-orthonormal initial eigenvectors `(Nk, M_valid, n_bands)` for LOBPCG warm-start."""
    n_k = int(phases_fwd.shape[0])
    m_valid = int(valid_orb_indices.shape[0])
    if use_random_init:
        key = jax.random.PRNGKey(2026)
        zr = jax.random.normal(key, (n_k, m_valid, n_bands), dtype=jnp.float64)
        zi = jax.random.normal(jax.random.PRNGKey(2027), (n_k, m_valid, n_bands), dtype=jnp.float64)
        return (zr + 1.0j * zi).astype(jnp.complex128)
    # 1-step initial H^(0) solve gives exact starting subspace for all subsequent LOBPCG SCF steps
    hk = assemble_bloch_jax(
        h_on, h_off, phases_fwd, edge_src, edge_dst, n_real_atoms,
        edge_mask=edge_mask, valid_orb_indices=valid_orb_indices,
    )

    def _init_k(h_k: Array, l_inv: Array) -> Array:
        h_o = l_inv @ h_k @ jnp.conj(l_inv.T)
        h_o = 0.5 * (h_o + jnp.conj(h_o.T))
        _, u = jnp.linalg.eigh(h_o)
        # Convert back to S-orthonormal C = L^{-H} U
        return jnp.conj(l_inv.T) @ u[:, :n_bands]

    return jax.vmap(_init_k)(hk, chol_inv_sk)


def _run_scf_loop_core(
    r_on_init: Array,
    r_off_init: Array,
    fock_fn,
    s_onsite: Array,
    s_offsite: Array,
    chol_inv_sk: Array,
    phases_fwd: Array,
    k_weights: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_orb_indices: Array,
    pair_src: Array,
    pair_dst: Array,
    edge_real_idx: Array,
    edge_to_pair: Array,
    *,
    n_real_atoms: int,
    n_nodes_pad: int,
    d_orb: int,
    n_unique_pairs: int,
    n_electrons: float,
    smearing_ev: float,
    smearing_type: SmearingType,
    max_iter: int | Array,
    mix_beta: float | Array,
    diis_history: int,
    tol_fock_ev: float | Array,
    solver_eff: str,
    n_bands: int,
    lobpcg_max_iter: int | Array,
    lobpcg_tol: float | Array,
):
    rho_on_shape = r_on_init.shape
    rho_off_shape = r_off_init.shape
    n_on_flat = int(np.prod(rho_on_shape))
    n_tot_vec = n_on_flat + int(np.prod(rho_off_shape))

    def _pack(a_on: Array, a_off: Array) -> Array:
        return jnp.concatenate([a_on.reshape(-1), a_off.reshape(-1)], axis=0)

    def _unpack(vec: Array) -> tuple[Array, Array]:
        return vec[:n_on_flat].reshape(rho_on_shape), vec[n_on_flat:].reshape(rho_off_shape)

    e0, h_on0, h_off0 = fock_fn(r_on_init, r_off_init)
    topo_local = SparseBlochTopology(
        n_real_atoms=n_real_atoms,
        d_orb=d_orb,
        n_valid_orb=int(valid_orb_indices.shape[0]),
        n_unique_pairs=n_unique_pairs,
        pair_src=pair_src,
        pair_dst=pair_dst,
        edge_real_idx=edge_real_idx,
        edge_to_pair=edge_to_pair,
        valid_orb_indices=valid_orb_indices,
    )

    if solver_eff == "sparse_chefsi":
        # Initialize whitened eigenvectors X_tilde and eigenvalues from 1-step H^(0) or 3 CheFSI passes
        hk0 = assemble_bloch_jax(
            h_on0, h_off0, phases_fwd, edge_src, edge_dst, n_real_atoms,
            edge_mask=edge_mask, valid_orb_indices=valid_orb_indices,
        )

        def _init_chefsi_k(h_k: Array, l_inv: Array) -> tuple[Array, Array]:
            h_o = l_inv @ h_k @ jnp.conj(l_inv.T)
            h_o = 0.5 * (h_o + jnp.conj(h_o.T))
            ev, u = jnp.linalg.eigh(h_o)
            return ev[:n_bands], u[:, :n_bands]

        lam_init, x_init = jax.vmap(_init_chefsi_k)(hk0, chol_inv_sk)
    elif solver_eff in ("sparse_lobpcg", "whitened_lobpcg"):
        x_init = _build_initial_trial_vectors(
            h_on0,
            h_off0,
            chol_inv_sk,
            phases_fwd,
            edge_src,
            edge_dst,
            edge_mask,
            valid_orb_indices,
            n_real_atoms,
            n_bands,
            use_random_init=False,
        )
        lam_init = jnp.zeros((phases_fwd.shape[0], n_bands), dtype=jnp.float64)
    else:
        x_init = jnp.zeros((1,), dtype=jnp.complex128)
        lam_init = jnp.zeros((1,), dtype=jnp.float64)

    h_cap = max(2, int(diis_history))
    use_diis = int(diis_history) >= 2
    h_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)
    r_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)

    def _cond(state):
        it, converged, *_ = state
        return (it < max_iter) & (~converged)

    def _body(state):
        it, _conv, h_on, h_off, _r_on, _r_off, _e_tot, _mu, _max_r, h_hist, r_hist, cnt, x_prev, lam_prev = state

        if solver_eff == "sparse_chefsi":
            eigvals, x_cur, c_phys = solve_bloch_sparse_chefsi_jax(
                h_on,
                h_off,
                chol_inv_sk,
                phases_fwd,
                topo_local,
                x_prev,
                lam_prev,
                degree=20,
                n_passes=2,
                edge_src=edge_src,
                edge_dst=edge_dst,
                edge_mask=edge_mask,
            )
            lam_cur = eigvals
            r_on_out, r_off_out, mu_j = _density_matrix_from_partial_bands_jax(
                eigvals,
                c_phys,
                k_weights,
                phases_fwd,
                edge_src,
                edge_dst,
                edge_mask,
                n_real_atoms,
                n_nodes_pad,
                n_electrons,
                smearing_ev,
                valid_orb_indices,
                d_orb,
                smearing_type,
            )
        elif solver_eff in ("sparse_lobpcg", "whitened_lobpcg"):
            chol_pre = chol_inv_sk if solver_eff == "whitened_lobpcg" else None
            eigvals, x_cur, _ = solve_bloch_sparse_lobpcg_jax(
                h_on,
                h_off,
                s_onsite,
                s_offsite,
                phases_fwd,
                topo_local,
                x_prev,
                chol_inv_sk=chol_pre,
                max_iter=lobpcg_max_iter,
                tol_res=lobpcg_tol,
            )
            lam_cur = eigvals
            r_on_out, r_off_out, mu_j = _density_matrix_from_partial_bands_jax(
                eigvals,
                x_cur,
                k_weights,
                phases_fwd,
                edge_src,
                edge_dst,
                edge_mask,
                n_real_atoms,
                n_nodes_pad,
                n_electrons,
                smearing_ev,
                valid_orb_indices,
                d_orb,
                smearing_type,
            )
        else:
            from generative_h.dft.density_matrix import solve_bloch_density_matrix_jax

            hk = assemble_bloch_jax(
                h_on,
                h_off,
                phases_fwd,
                edge_src,
                edge_dst,
                n_real_atoms,
                edge_mask=edge_mask,
                valid_orb_indices=valid_orb_indices,
            )
            rk, _, mu_j = solve_bloch_density_matrix_jax(
                hk,
                chol_inv_sk,
                k_weights,
                n_electrons=n_electrons,
                smearing_ev=smearing_ev,
                smearing_type=smearing_type,
            )
            r_on_out, r_off_out = bloch_to_real_space_density_jax(
                rk,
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
            x_cur = x_prev
            lam_cur = lam_prev

        e_new, h_on_new, h_off_new = fock_fn(r_on_out, r_off_out)
        v_in = _pack(h_on, h_off)
        v_out = _pack(h_on_new, h_off_new)
        max_r_new = jnp.max(jnp.abs(v_out - v_in))
        is_conv = max_r_new < tol_fock_ev

        v_next, h_hist_n, r_hist_n, cnt_n = _gpu_diis_update(
            v_in, v_out, h_hist, r_hist, cnt, mix_beta, use_diis=use_diis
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
            x_cur,
            lam_cur,
        )

    init_state = (
        jnp.int32(0),
        jnp.bool_(False),
        h_on0,
        h_off0,
        r_on_init,
        r_off_init,
        e0,
        jnp.float64(0.0),
        jnp.float64(jnp.inf),
        h_hist0,
        r_hist0,
        jnp.int32(0),
        x_init,
        lam_init,
    )
    final_state = jax.lax.while_loop(_cond, _body, init_state)
    it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f, *_ = final_state
    return it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f


@partial(
    jax.jit,
    static_argnames=(
        "grid_shape",
        "xc_functional",
        "n_real_atoms",
        "n_nodes_pad",
        "d_orb",
        "n_unique_pairs",
        "n_electrons",
        "smearing_ev",
        "smearing_type",
        "diis_history",
        "solver_eff",
        "n_bands",
    ),
)
def _whole_scf_otf_jit(
    r_on_init,
    r_off_init,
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
    node_mask,
    edge_mask,
    conj_edge_index,
    omega_bohr3,
    dv_bohr3,
    e_ewald_ev,
    rho_core_full_bohr3,
    cached_phi,
    s_onsite,
    s_offsite,
    chol_inv_sk,
    phases_fwd,
    k_weights,
    edge_src,
    edge_dst,
    valid_orb_indices,
    pair_src,
    pair_dst,
    edge_real_idx,
    edge_to_pair,
    *,
    grid_shape,
    xc_functional,
    n_real_atoms,
    n_nodes_pad,
    d_orb,
    n_unique_pairs,
    n_electrons,
    smearing_ev,
    smearing_type,
    max_iter,
    mix_beta,
    diis_history,
    tol_fock_ev,
    solver_eff,
    n_bands,
    lobpcg_max_iter,
    lobpcg_tol,
):
    def _fock(r_on, r_off):
        return evaluate_otf_energy_and_fock_tensors(
            r_on, r_off, lattice_bohr, h1e_onsite_ev, h1e_offsite_ev, vloc_full_ha,
            g_cart_masked, coulomb_kernel, blk_grid_idx, blk_point_mask,
            blk_img_centers_bohr, blk_img_sp_idx, blk_img_valid,
            blk_pair_is_onsite, blk_pair_is_offsite, blk_pair_idx, basis_table,
            node_mask, edge_mask, conj_edge_index, omega_bohr3, dv_bohr3, e_ewald_ev,
            grid_shape, xc_functional, rho_core_full_bohr3, cached_phi_blocks=cached_phi,
        )

    return _run_scf_loop_core(
        r_on_init, r_off_init, _fock, s_onsite, s_offsite, chol_inv_sk, phases_fwd,
        k_weights, edge_src, edge_dst, edge_mask, valid_orb_indices,
        pair_src, pair_dst, edge_real_idx, edge_to_pair,
        n_real_atoms=n_real_atoms, n_nodes_pad=n_nodes_pad, d_orb=d_orb,
        n_unique_pairs=n_unique_pairs, n_electrons=n_electrons, smearing_ev=smearing_ev,
        smearing_type=smearing_type, max_iter=max_iter, mix_beta=mix_beta,
        diis_history=diis_history, tol_fock_ev=tol_fock_ev, solver_eff=solver_eff,
        n_bands=n_bands, lobpcg_max_iter=lobpcg_max_iter, lobpcg_tol=lobpcg_tol,
    )


@partial(
    jax.jit,
    static_argnames=(
        "n_img_pad",
        "grid_shape",
        "xc_functional",
        "n_real_atoms",
        "n_nodes_pad",
        "d_orb",
        "n_unique_pairs",
        "n_electrons",
        "smearing_ev",
        "smearing_type",
        "diis_history",
        "solver_eff",
        "n_bands",
    ),
)
def _whole_scf_dense_jit(
    r_on_init,
    r_off_init,
    psi_grid,
    h1e_onsite_ev,
    h1e_offsite_ev,
    vloc_active_ha,
    active_grid_idx,
    active_point_mask,
    g_cart_masked,
    coulomb_kernel,
    on_pair_img,
    on_pair_atom,
    off_pair_img1,
    off_pair_img2,
    off_pair_edge,
    node_mask,
    edge_mask,
    conj_edge_index,
    omega_bohr3,
    dv_bohr3,
    e_ewald_ev,
    rho_core_full_bohr3,
    s_onsite,
    s_offsite,
    chol_inv_sk,
    phases_fwd,
    k_weights,
    edge_src,
    edge_dst,
    valid_orb_indices,
    pair_src,
    pair_dst,
    edge_real_idx,
    edge_to_pair,
    *,
    n_img_pad,
    grid_shape,
    xc_functional,
    n_real_atoms,
    n_nodes_pad,
    d_orb,
    n_unique_pairs,
    n_electrons,
    smearing_ev,
    smearing_type,
    max_iter,
    mix_beta,
    diis_history,
    tol_fock_ev,
    solver_eff,
    n_bands,
    lobpcg_max_iter,
    lobpcg_tol,
):
    from generative_h.dft.ks_engine import evaluate_ks_energy_and_fock_tensors

    def _fock(r_on, r_off):
        return evaluate_ks_energy_and_fock_tensors(
            r_on, r_off, psi_grid, h1e_onsite_ev, h1e_offsite_ev, vloc_active_ha,
            active_grid_idx, active_point_mask, g_cart_masked, coulomb_kernel,
            on_pair_img, on_pair_atom, off_pair_img1, off_pair_img2, off_pair_edge,
            node_mask, edge_mask, conj_edge_index, omega_bohr3, dv_bohr3, e_ewald_ev,
            n_img_pad, d_orb, grid_shape, xc_functional, rho_core_full_bohr3,
        )

    return _run_scf_loop_core(
        r_on_init, r_off_init, _fock, s_onsite, s_offsite, chol_inv_sk, phases_fwd,
        k_weights, edge_src, edge_dst, edge_mask, valid_orb_indices,
        pair_src, pair_dst, edge_real_idx, edge_to_pair,
        n_real_atoms=n_real_atoms, n_nodes_pad=n_nodes_pad, d_orb=d_orb,
        n_unique_pairs=n_unique_pairs, n_electrons=n_electrons, smearing_ev=smearing_ev,
        smearing_type=smearing_type, max_iter=max_iter, mix_beta=mix_beta,
        diis_history=diis_history, tol_fock_ev=tol_fock_ev, solver_eff=solver_eff,
        n_bands=n_bands, lobpcg_max_iter=lobpcg_max_iter, lobpcg_tol=lobpcg_tol,
    )


def run_nao_scf_fast_jax(
    ctx: AnyKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    max_iter: int = 80,
    mix_beta: float = 0.35,
    diis_history: int = 8,
    tol_fock_ev: float = 1e-5,
    eigensolver: EigensolverMode = "auto",
    n_extra_bands: int = 16,
    lobpcg_max_iter: int = 35,
    lobpcg_tol: float = 1e-8,
    cache_phi_max_gb: float = 8.0,
    cached_phi_override: Array | None = None,
) -> SCFResult:
    """Module-level statically compiled whole-SCF GPU solver (zero CPU-GPU sync inside SCF loop)."""
    sm_type = normalize_smearing_type(smearing_type)
    is_otf = isinstance(ctx, PeriodicOTFContext)
    m_valid = int(ctx.valid_orb_indices.shape[0])
    n_occ = int(np.ceil(ctx.n_electrons / 2.0))
    n_bands = min(m_valid, n_occ + max(8, int(n_extra_bands)))

    solver_eff = eigensolver
    if solver_eff == "auto":
        # Keep cuSOLVER dense_eigh as default for moderate basis sizes (M_valid < 6000),
        # where dense diagonalization stays fast and memory-safe; switch to sparse CheFSI
        # only for very large sparse systems with a small occupied subspace fraction.
        solver_eff = "sparse_chefsi" if (m_valid >= 6000 and n_bands <= int(0.45 * m_valid)) else "dense_eigh"
    if solver_eff in ("sparse_chefsi", "sparse_lobpcg", "whitened_lobpcg") and n_bands >= m_valid:
        solver_eff = "dense_eigh"

    cached_phi: Array | None = cached_phi_override
    if cached_phi is None and is_otf and cache_phi_max_gb > 0.0:
        phi_bytes = int(ctx.n_blocks_pad) * int(ctx.img_cap) * int(ctx.d_orb) * int(ctx.pts_cap) * 8
        if phi_bytes <= int(cache_phi_max_gb * (1024**3)):
            cached_phi = precompute_otf_phi_blocks_jax(
                ctx.lattice_bohr,
                ctx.blk_grid_idx,
                ctx.blk_point_mask,
                ctx.blk_img_centers_bohr,
                ctx.blk_img_sp_idx,
                ctx.blk_img_valid,
                ctx.basis_table,
                ctx.grid_shape,
            )

    if solver_eff in ("sparse_chefsi", "sparse_lobpcg", "whitened_lobpcg"):
        topo = build_sparse_bloch_topology(ctx.graph, ctx.n_real_atoms, ctx.d_orb, ctx.valid_orb_indices)
        p_src, p_dst, e_real, e_pair, n_up = (
            topo.pair_src, topo.pair_dst, topo.edge_real_idx, topo.edge_to_pair, topo.n_unique_pairs
        )
    else:
        z0 = jnp.zeros((0,), dtype=jnp.int32)
        p_src, p_dst, e_real, e_pair, n_up = z0, z0, z0, z0, 0

    rho_on_0, rho_off_0 = build_label_free_atomic_density(ctx, basis_map, upf_map)
    n_nodes_pad = int(ctx.s_onsite.shape[0])
    max_iter_j = jnp.int32(max_iter)
    mix_beta_j = jnp.float64(mix_beta)
    tol_fock_j = jnp.float64(tol_fock_ev)
    lob_iter_j = jnp.int32(lobpcg_max_iter)
    lob_tol_j = jnp.float64(lobpcg_tol)

    if is_otf:
        assert isinstance(ctx, PeriodicOTFContext)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = _whole_scf_otf_jit(
            rho_on_0,
            rho_off_0,
            ctx.lattice_bohr,
            ctx.h1e_onsite_ev,
            ctx.h1e_offsite_ev,
            ctx.vloc_full_ha,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            ctx.blk_grid_idx,
            ctx.blk_point_mask,
            ctx.blk_img_centers_bohr,
            ctx.blk_img_sp_idx,
            ctx.blk_img_valid,
            ctx.blk_pair_is_onsite,
            ctx.blk_pair_is_offsite,
            ctx.blk_pair_idx,
            ctx.basis_table,
            ctx.graph.node_mask,
            ctx.graph.edge_mask,
            ctx.graph.conj_edge_index,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
            ctx.rho_core_full_bohr3,
            cached_phi,
            ctx.s_onsite,
            ctx.s_offsite,
            ctx.chol_inv_sk,
            ctx.phases_fwd,
            ctx.k_weights,
            ctx.graph.edge_src,
            ctx.graph.edge_dst,
            ctx.valid_orb_indices,
            p_src,
            p_dst,
            e_real,
            e_pair,
            grid_shape=ctx.grid_shape,
            xc_functional=xc_functional,
            n_real_atoms=ctx.n_real_atoms,
            n_nodes_pad=n_nodes_pad,
            d_orb=ctx.d_orb,
            n_unique_pairs=n_up,
            n_electrons=ctx.n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
            max_iter=max_iter_j,
            mix_beta=mix_beta_j,
            diis_history=int(diis_history),
            tol_fock_ev=tol_fock_j,
            solver_eff=solver_eff,
            n_bands=n_bands,
            lobpcg_max_iter=lob_iter_j,
            lobpcg_tol=lob_tol_j,
        )
    else:
        assert isinstance(ctx, PeriodicKSContext)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = _whole_scf_dense_jit(
            rho_on_0,
            rho_off_0,
            ctx.psi_grid,
            ctx.h1e_onsite_ev,
            ctx.h1e_offsite_ev,
            ctx.vloc_active_ha,
            ctx.active_grid_idx,
            ctx.active_point_mask,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            ctx.on_pair_img,
            ctx.on_pair_atom,
            ctx.off_pair_img1,
            ctx.off_pair_img2,
            ctx.off_pair_edge,
            ctx.graph.node_mask,
            ctx.graph.edge_mask,
            ctx.graph.conj_edge_index,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
            ctx.rho_core_full_bohr3,
            ctx.s_onsite,
            ctx.s_offsite,
            ctx.chol_inv_sk,
            ctx.phases_fwd,
            ctx.k_weights,
            ctx.graph.edge_src,
            ctx.graph.edge_dst,
            ctx.valid_orb_indices,
            p_src,
            p_dst,
            e_real,
            e_pair,
            n_img_pad=ctx.n_img_pad,
            grid_shape=ctx.grid_shape,
            xc_functional=xc_functional,
            n_real_atoms=ctx.n_real_atoms,
            n_nodes_pad=n_nodes_pad,
            d_orb=ctx.d_orb,
            n_unique_pairs=n_up,
            n_electrons=ctx.n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
            max_iter=max_iter_j,
            mix_beta=mix_beta_j,
            diis_history=int(diis_history),
            tol_fock_ev=tol_fock_j,
            solver_eff=solver_eff,
            n_bands=n_bands,
            lobpcg_max_iter=lob_iter_j,
            lobpcg_tol=lob_tol_j,
        )

    jax.block_until_ready(h_on_f)
    return SCFResult(
        converged=bool(conv_f),
        iterations=int(it_f),
        total_energy_ev=float(e_f),
        electronic_energy_ev=float(e_f) - float(ctx.e_ewald_ev),
        ewald_energy_ev=float(ctx.e_ewald_ev),
        fermi_energy_ev=float(mu_f),
        max_fock_residual_ev=float(max_r_f),
        h_onsite_ev=np.asarray(h_on_f),
        h_offsite_ev=np.asarray(h_off_f),
        rho_onsite=np.asarray(r_on_f),
        rho_offsite=np.asarray(r_off_f),
    )


def _run_scf_spin_loop_core(
    r_on_spin_init: Array,
    r_off_spin_init: Array,
    fock_spin_fn,
    chol_inv_sk: Array,
    phases_fwd: Array,
    k_weights: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_orb_indices: Array,
    *,
    n_real_atoms: int,
    n_nodes_pad: int,
    d_orb: int,
    n_electrons: float,
    smearing_ev: float,
    smearing_type: SmearingType,
    max_iter: Array,
    mix_beta: Array,
    diis_history: int,
    tol_fock_ev: Array,
):
    """On-device collinear spin-polarized Pulay-DIIS SCF loop (`jax.lax.while_loop`)."""
    on_shape = r_on_spin_init.shape
    off_shape = r_off_spin_init.shape
    n_on_flat = int(np.prod(on_shape))
    n_tot_vec = n_on_flat + int(np.prod(off_shape))
    h_cap = max(2, int(diis_history))
    use_diis = int(diis_history) >= 2

    def _pack(a_on: Array, a_off: Array) -> Array:
        return jnp.concatenate([a_on.reshape(-1), a_off.reshape(-1)], axis=0)

    def _unpack(vec: Array) -> tuple[Array, Array]:
        return vec[:n_on_flat].reshape(on_shape), vec[n_on_flat:].reshape(off_shape)

    e0, h_on0, h_off0 = fock_spin_fn(r_on_spin_init, r_off_spin_init)
    h_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)
    r_hist0 = jnp.zeros((h_cap, n_tot_vec), dtype=jnp.float64)

    def _cond(state):
        it, converged, *_ = state
        return (it < max_iter) & (~converged)

    def _body(state):
        it, _conv, h_on, h_off, _r_on, _r_off, _e_tot, _mu, _max_r, h_hist, r_hist, cnt = state

        hk_up = assemble_bloch_jax(
            h_on[0],
            h_off[0],
            phases_fwd,
            edge_src,
            edge_dst,
            n_real_atoms,
            edge_mask=edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
        hk_dn = assemble_bloch_jax(
            h_on[1],
            h_off[1],
            phases_fwd,
            edge_src,
            edge_dst,
            n_real_atoms,
            edge_mask=edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
        hk_spin = jnp.stack([hk_up, hk_dn], axis=0)
        rk_spin, _, mu_j = solve_bloch_density_matrix_spin_jax(
            hk_spin,
            chol_inv_sk,
            k_weights,
            n_electrons=n_electrons,
            smearing_ev=smearing_ev,
            smearing_type=smearing_type,
        )
        r_on_u, r_off_u = bloch_to_real_space_density_jax(
            rk_spin[0],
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
        r_on_d, r_off_d = bloch_to_real_space_density_jax(
            rk_spin[1],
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
        r_on_out = jnp.stack([r_on_u, r_on_d], axis=0)
        r_off_out = jnp.stack([r_off_u, r_off_d], axis=0)

        e_new, h_on_new, h_off_new = fock_spin_fn(r_on_out, r_off_out)
        v_in = _pack(h_on, h_off)
        v_out = _pack(h_on_new, h_off_new)
        max_r_new = jnp.max(jnp.abs(v_out - v_in))
        is_conv = max_r_new < tol_fock_ev

        v_next, h_hist_n, r_hist_n, cnt_n = _gpu_diis_update(
            v_in, v_out, h_hist, r_hist, cnt, mix_beta, use_diis=use_diis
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
        r_on_spin_init,
        r_off_spin_init,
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


@partial(
    jax.jit,
    static_argnames=(
        "grid_shape",
        "xc_functional",
        "n_real_atoms",
        "n_nodes_pad",
        "d_orb",
        "n_electrons",
        "smearing_ev",
        "smearing_type",
        "diis_history",
    ),
)
def _whole_scf_spin_otf_jit(
    r_on_init,
    r_off_init,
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
    node_mask,
    edge_mask,
    conj_edge_index,
    omega_bohr3,
    dv_bohr3,
    e_ewald_ev,
    rho_core_full_bohr3,
    cached_phi,
    chol_inv_sk,
    phases_fwd,
    k_weights,
    edge_src,
    edge_dst,
    valid_orb_indices,
    max_iter,
    mix_beta,
    tol_fock_ev,
    *,
    grid_shape,
    xc_functional,
    n_real_atoms,
    n_nodes_pad,
    d_orb,
    n_electrons,
    smearing_ev,
    smearing_type,
    diis_history,
):
    def _fock_spin(r_on_s, r_off_s):
        return evaluate_otf_energy_and_fock_spin_tensors(
            r_on_s,
            r_off_s,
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
            node_mask,
            edge_mask,
            conj_edge_index,
            omega_bohr3,
            dv_bohr3,
            e_ewald_ev,
            grid_shape,
            xc_functional,
            rho_core_full_bohr3,
            cached_phi_blocks=cached_phi,
        )

    return _run_scf_spin_loop_core(
        r_on_init,
        r_off_init,
        _fock_spin,
        chol_inv_sk,
        phases_fwd,
        k_weights,
        edge_src,
        edge_dst,
        edge_mask,
        valid_orb_indices,
        n_real_atoms=n_real_atoms,
        n_nodes_pad=n_nodes_pad,
        d_orb=d_orb,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
        max_iter=max_iter,
        mix_beta=mix_beta,
        diis_history=diis_history,
        tol_fock_ev=tol_fock_ev,
    )


@partial(
    jax.jit,
    static_argnames=(
        "n_img_pad",
        "grid_shape",
        "xc_functional",
        "n_real_atoms",
        "n_nodes_pad",
        "d_orb",
        "n_electrons",
        "smearing_ev",
        "smearing_type",
        "diis_history",
    ),
)
def _whole_scf_spin_dense_jit(
    r_on_init,
    r_off_init,
    psi_grid,
    h1e_onsite_ev,
    h1e_offsite_ev,
    vloc_active_ha,
    active_grid_idx,
    active_point_mask,
    g_cart_masked,
    coulomb_kernel,
    on_pair_img,
    on_pair_atom,
    off_pair_img1,
    off_pair_img2,
    off_pair_edge,
    node_mask,
    edge_mask,
    conj_edge_index,
    omega_bohr3,
    dv_bohr3,
    e_ewald_ev,
    rho_core_full_bohr3,
    chol_inv_sk,
    phases_fwd,
    k_weights,
    edge_src,
    edge_dst,
    valid_orb_indices,
    max_iter,
    mix_beta,
    tol_fock_ev,
    *,
    n_img_pad,
    grid_shape,
    xc_functional,
    n_real_atoms,
    n_nodes_pad,
    d_orb,
    n_electrons,
    smearing_ev,
    smearing_type,
    diis_history,
):
    from generative_h.dft.ks_engine import evaluate_ks_energy_and_fock_spin_tensors

    def _fock_spin(r_on_s, r_off_s):
        return evaluate_ks_energy_and_fock_spin_tensors(
            r_on_s,
            r_off_s,
            psi_grid,
            h1e_onsite_ev,
            h1e_offsite_ev,
            vloc_active_ha,
            active_grid_idx,
            active_point_mask,
            g_cart_masked,
            coulomb_kernel,
            on_pair_img,
            on_pair_atom,
            off_pair_img1,
            off_pair_img2,
            off_pair_edge,
            node_mask,
            edge_mask,
            conj_edge_index,
            omega_bohr3,
            dv_bohr3,
            e_ewald_ev,
            n_img_pad,
            d_orb,
            grid_shape,
            xc_functional,
            rho_core_full_bohr3,
        )

    return _run_scf_spin_loop_core(
        r_on_init,
        r_off_init,
        _fock_spin,
        chol_inv_sk,
        phases_fwd,
        k_weights,
        edge_src,
        edge_dst,
        edge_mask,
        valid_orb_indices,
        n_real_atoms=n_real_atoms,
        n_nodes_pad=n_nodes_pad,
        d_orb=d_orb,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
        max_iter=max_iter,
        mix_beta=mix_beta,
        diis_history=diis_history,
        tol_fock_ev=tol_fock_ev,
    )


def run_nao_scf_spin_jax(
    ctx: AnyKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    max_iter: int = 80,
    mix_beta: float = 0.25,
    diis_history: int = 8,
    tol_fock_ev: float = 1e-5,
    initial_magnetic_moments: np.ndarray | Sequence[float] | None = None,
    cache_phi_max_gb: float = 8.0,
    cached_phi_override: Array | None = None,
) -> SCFResult:
    """Collinear spin-polarized on-device NAO Kohn-Sham SCF solver (LSDA / spin-PBE)."""
    sm_type = normalize_smearing_type(smearing_type)
    is_otf = isinstance(ctx, PeriodicOTFContext)

    cached_phi: Array | None = cached_phi_override
    if cached_phi is None and is_otf and cache_phi_max_gb > 0.0:
        phi_bytes = int(ctx.n_blocks_pad) * int(ctx.img_cap) * int(ctx.d_orb) * int(ctx.pts_cap) * 8
        if phi_bytes <= int(cache_phi_max_gb * (1024**3)):
            cached_phi = precompute_otf_phi_blocks_jax(
                ctx.lattice_bohr,
                ctx.blk_grid_idx,
                ctx.blk_point_mask,
                ctx.blk_img_centers_bohr,
                ctx.blk_img_sp_idx,
                ctx.blk_img_valid,
                ctx.basis_table,
                ctx.grid_shape,
            )

    rho_on_0, rho_off_0 = build_label_free_atomic_density_spin(
        ctx, basis_map, upf_map, initial_magnetic_moments=initial_magnetic_moments
    )
    n_nodes_pad = int(ctx.s_onsite.shape[0])
    max_iter_j = jnp.int32(max_iter)
    mix_beta_j = jnp.float64(mix_beta)
    tol_fock_j = jnp.float64(tol_fock_ev)

    if is_otf:
        assert isinstance(ctx, PeriodicOTFContext)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = (
            _whole_scf_spin_otf_jit(
                rho_on_0,
                rho_off_0,
                ctx.lattice_bohr,
                ctx.h1e_onsite_ev,
                ctx.h1e_offsite_ev,
                ctx.vloc_full_ha,
                ctx.g_cart_masked,
                ctx.coulomb_kernel,
                ctx.blk_grid_idx,
                ctx.blk_point_mask,
                ctx.blk_img_centers_bohr,
                ctx.blk_img_sp_idx,
                ctx.blk_img_valid,
                ctx.blk_pair_is_onsite,
                ctx.blk_pair_is_offsite,
                ctx.blk_pair_idx,
                ctx.basis_table,
                ctx.graph.node_mask,
                ctx.graph.edge_mask,
                ctx.graph.conj_edge_index,
                jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
                ctx.rho_core_full_bohr3,
                cached_phi,
                ctx.chol_inv_sk,
                ctx.phases_fwd,
                ctx.k_weights,
                ctx.graph.edge_src,
                ctx.graph.edge_dst,
                ctx.valid_orb_indices,
                max_iter_j,
                mix_beta_j,
                tol_fock_j,
                grid_shape=ctx.grid_shape,
                xc_functional=xc_functional,
                n_real_atoms=ctx.n_real_atoms,
                n_nodes_pad=n_nodes_pad,
                d_orb=ctx.d_orb,
                n_electrons=ctx.n_electrons,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
                diis_history=int(diis_history),
            )
        )
    else:
        assert isinstance(ctx, PeriodicKSContext)
        it_f, conv_f, h_on_f, h_off_f, r_on_f, r_off_f, e_f, mu_f, max_r_f = (
            _whole_scf_spin_dense_jit(
                rho_on_0,
                rho_off_0,
                ctx.psi_grid,
                ctx.h1e_onsite_ev,
                ctx.h1e_offsite_ev,
                ctx.vloc_active_ha,
                ctx.active_grid_idx,
                ctx.active_point_mask,
                ctx.g_cart_masked,
                ctx.coulomb_kernel,
                ctx.on_pair_img,
                ctx.on_pair_atom,
                ctx.off_pair_img1,
                ctx.off_pair_img2,
                ctx.off_pair_edge,
                ctx.graph.node_mask,
                ctx.graph.edge_mask,
                ctx.graph.conj_edge_index,
                jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
                jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
                ctx.rho_core_full_bohr3,
                ctx.chol_inv_sk,
                ctx.phases_fwd,
                ctx.k_weights,
                ctx.graph.edge_src,
                ctx.graph.edge_dst,
                ctx.valid_orb_indices,
                max_iter_j,
                mix_beta_j,
                tol_fock_j,
                n_img_pad=ctx.n_img_pad,
                grid_shape=ctx.grid_shape,
                xc_functional=xc_functional,
                n_real_atoms=ctx.n_real_atoms,
                n_nodes_pad=n_nodes_pad,
                d_orb=ctx.d_orb,
                n_electrons=ctx.n_electrons,
                smearing_ev=smearing_ev,
                smearing_type=sm_type,
                diis_history=int(diis_history),
            )
        )

    jax.block_until_ready(h_on_f)
    r_on_np = np.asarray(r_on_f, dtype=np.float64)
    r_off_np = np.asarray(r_off_f, dtype=np.float64)
    s_on_np = np.asarray(ctx.s_onsite, dtype=np.float64)
    s_off_np = np.asarray(ctx.s_offsite, dtype=np.float64)
    e_src = np.asarray(ctx.graph.edge_src, dtype=np.int32)
    e_mask = np.asarray(ctx.graph.edge_mask, dtype=bool)
    n_real = ctx.n_real_atoms

    # Mulliken spin population per atom: m_i = Tr((rho_up - rho_dn) S)_i
    drho_on = r_on_np[0, :n_real] - r_on_np[1, :n_real]
    drho_off = r_off_np[0] - r_off_np[1]
    m_atom = np.sum(drho_on * s_on_np[:n_real], axis=(-1, -2))
    edge_m_contrib = np.sum(drho_off * s_off_np, axis=(-1, -2))
    valid_e = np.nonzero(e_mask & (e_src < n_real))[0]
    if len(valid_e) > 0:
        np.add.at(m_atom, e_src[valid_e], edge_m_contrib[valid_e])
    tot_mag = float(np.sum(m_atom))

    return SCFResult(
        converged=bool(conv_f),
        iterations=int(it_f),
        total_energy_ev=float(e_f),
        electronic_energy_ev=float(e_f) - float(ctx.e_ewald_ev),
        ewald_energy_ev=float(ctx.e_ewald_ev),
        fermi_energy_ev=float(mu_f),
        max_fock_residual_ev=float(max_r_f),
        h_onsite_ev=np.asarray(h_on_f),
        h_offsite_ev=np.asarray(h_off_f),
        rho_onsite=r_on_np,
        rho_offsite=r_off_np,
        spin_polarized=True,
        total_magnetization=tot_mag,
        atomic_magnetic_moments=m_atom,
    )


# ---------------------------------------------------------------------------
# 4. GPU Batched Band Structure Solver (Dense GPU `eigh` or Sparse LOBPCG)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("n_real",))
def _solve_bands_dense_jit(
    h_on: Array,
    h_off: Array,
    s_on: Array,
    s_off: Array,
    ph: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_idx_j: Array,
    *,
    n_real: int,
) -> Array:
    hk = assemble_bloch_jax(
        h_on, h_off, ph, edge_src, edge_dst, n_real,
        edge_mask=edge_mask, valid_orb_indices=valid_idx_j,
    )
    sk = assemble_bloch_jax(
        s_on, s_off, ph, edge_src, edge_dst, n_real,
        edge_mask=edge_mask, valid_orb_indices=valid_idx_j,
    )

    def _one_k(h_k: Array, s_k: Array) -> Array:
        chol = jnp.linalg.cholesky(s_k)
        lhs = jax.scipy.linalg.solve_triangular(chol, h_k, lower=True)
        h_o = jax.scipy.linalg.solve_triangular(chol, jnp.conj(lhs.T), lower=True)
        h_o = 0.5 * (h_o + jnp.conj(h_o.T))
        return jnp.linalg.eigvalsh(h_o)

    return jax.vmap(_one_k)(hk, sk)


@partial(jax.jit, static_argnames=("n_real", "d_orb", "n_unique_pairs", "n_bands"))
def _solve_bands_sparse_jit(
    h_on: Array,
    h_off: Array,
    s_on: Array,
    s_off: Array,
    ph: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_idx_j: Array,
    pair_src: Array,
    pair_dst: Array,
    edge_real_idx: Array,
    edge_to_pair: Array,
    *,
    n_real: int,
    d_orb: int,
    n_unique_pairs: int,
    n_bands: int,
) -> Array:
    m_valid = int(valid_idx_j.shape[0])
    sk = assemble_bloch_jax(
        s_on, s_off, ph, edge_src, edge_dst, n_real,
        edge_mask=edge_mask, valid_orb_indices=valid_idx_j,
    )
    eye_m = jnp.eye(m_valid, dtype=jnp.complex128)
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    chol_inv = jax.vmap(
        lambda l_m: jax.scipy.linalg.solve_triangular(l_m, eye_m, lower=True)
    )(chol_l)
    x0 = _build_initial_trial_vectors(
        h_on, h_off, chol_inv, ph, edge_src, edge_dst,
        edge_mask, valid_idx_j, n_real, n_bands, use_random_init=True,
    )
    topo_l = SparseBlochTopology(
        n_real_atoms=n_real,
        d_orb=d_orb,
        n_valid_orb=m_valid,
        n_unique_pairs=n_unique_pairs,
        pair_src=pair_src,
        pair_dst=pair_dst,
        edge_real_idx=edge_real_idx,
        edge_to_pair=edge_to_pair,
        valid_orb_indices=valid_idx_j,
    )
    eigs, _, _ = solve_bloch_sparse_lobpcg_jax(
        h_on, h_off, s_on, s_off, ph, topo_l, x0,
        chol_inv_sk=chol_inv, max_iter=60, tol_res=1e-7,
    )
    return eigs


@partial(jax.jit, static_argnames=("n_real", "d_orb", "n_unique_pairs", "n_bands"))
def _solve_bands_chefsi_jit(
    h_on: Array,
    h_off: Array,
    s_on: Array,
    s_off: Array,
    ph: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    valid_idx_j: Array,
    pair_src: Array,
    pair_dst: Array,
    edge_real_idx: Array,
    edge_to_pair: Array,
    *,
    n_real: int,
    d_orb: int,
    n_unique_pairs: int,
    n_bands: int,
) -> Array:
    m_valid = int(valid_idx_j.shape[0])
    n_k = int(ph.shape[0])
    sk = assemble_bloch_jax(
        s_on, s_off, ph, edge_src, edge_dst, n_real,
        edge_mask=edge_mask, valid_orb_indices=valid_idx_j,
    )
    eye_m = jnp.eye(m_valid, dtype=jnp.complex128)
    chol_l = jax.vmap(jnp.linalg.cholesky)(sk)
    chol_inv = jax.vmap(
        lambda l_m: jax.scipy.linalg.solve_triangular(l_m, eye_m, lower=True)
    )(chol_l)
    # Solve ONLY k=0 (1 k-point!) to get exact physical subspace seed for all n_k path points
    hk0 = assemble_bloch_jax(
        h_on, h_off, ph[:1], edge_src, edge_dst, n_real,
        edge_mask=edge_mask, valid_orb_indices=valid_idx_j,
    )[0]
    l0 = chol_inv[0]
    h_o0 = l0 @ hk0 @ jnp.conj(l0.T)
    h_o0 = 0.5 * (h_o0 + jnp.conj(h_o0.T))
    ev0, u0 = jnp.linalg.eigh(h_o0)
    # Mix small random perturbation into Gamma seed so all non-Gamma symmetry irreps have nonzero overlap
    noise = (
        jax.random.normal(jax.random.PRNGKey(9001), (n_k, m_valid, n_bands), dtype=jnp.float64)
        + 1.0j * jax.random.normal(jax.random.PRNGKey(9002), (n_k, m_valid, n_bands), dtype=jnp.float64)
    )
    x0 = u0[:, :n_bands][None, :, :] + 0.15 * noise
    lam0 = jnp.broadcast_to(ev0[:n_bands][None, :], (n_k, n_bands))

    topo_l = SparseBlochTopology(
        n_real_atoms=n_real,
        d_orb=d_orb,
        n_valid_orb=m_valid,
        n_unique_pairs=n_unique_pairs,
        pair_src=pair_src,
        pair_dst=pair_dst,
        edge_real_idx=edge_real_idx,
        edge_to_pair=edge_to_pair,
        valid_orb_indices=valid_idx_j,
    )
    eigs, _, _ = solve_bloch_sparse_chefsi_jax(
        h_on, h_off, chol_inv, ph, topo_l, x0, lam0, degree=24, n_passes=4,
        edge_src=edge_src, edge_dst=edge_dst, edge_mask=edge_mask,
    )
    return eigs


def compute_band_structure_gpu_jax(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    h_onsite: np.ndarray | Array,
    h_offsite: np.ndarray | Array,
    s_onsite: np.ndarray | Array,
    s_offsite: np.ndarray | Array,
    valid_orb_indices: np.ndarray | Array,
    *,
    high_sym_points: Sequence[tuple[str, Sequence[float]]],
    points_per_segment: int = 25,
    fermi_energy_ev: float = 0.0,
    eigensolver: EigensolverMode = "dense_eigh",
    n_bands: int | None = None,
) -> tuple[BandPathResult, np.ndarray]:
    """GPU-batched band structure along a high-symmetry k-path (returns `(BandPathResult, raw_eigs)`)."""
    k_frac_np, k_dist, tick_pos, tick_lbls = make_kpath(
        structure, high_sym_points, points_per_segment=points_per_segment
    )
    n_real = int(np.sum(np.asarray(graph.node_mask)))
    d_orb = int(np.asarray(h_onsite).shape[-1])
    valid_idx_j = jnp.asarray(valid_orb_indices, dtype=jnp.int32)
    m_valid = int(valid_idx_j.shape[0])

    n_nodes_g = int(np.asarray(graph.node_mask).shape[0])
    n_edges_g = int(np.asarray(graph.edge_src).shape[0])
    h_on_j = jnp.asarray(h_onsite, dtype=jnp.float64)[:n_nodes_g]
    h_off_j = jnp.asarray(h_offsite, dtype=jnp.float64)[:n_edges_g]
    s_on_j = jnp.asarray(s_onsite, dtype=jnp.float64)[:n_nodes_g]
    s_off_j = jnp.asarray(s_offsite, dtype=jnp.float64)[:n_edges_g]
    shifts_j = jnp.asarray(graph.cell_shifts, dtype=jnp.float64)
    k_frac_j = jnp.asarray(k_frac_np, dtype=jnp.float64)
    phases_j = jnp.exp(2.0j * jnp.pi * (k_frac_j @ shifts_j.T))

    if eigensolver == "sparse_chefsi" and n_bands is not None and n_bands < m_valid:
        topo = build_sparse_bloch_topology(graph, n_real, d_orb, valid_orb_indices)
        eigvals_j = _solve_bands_chefsi_jit(
            h_on_j, h_off_j, s_on_j, s_off_j, phases_j,
            graph.edge_src, graph.edge_dst, graph.edge_mask, valid_idx_j,
            topo.pair_src, topo.pair_dst, topo.edge_real_idx, topo.edge_to_pair,
            n_real=n_real, d_orb=d_orb, n_unique_pairs=topo.n_unique_pairs, n_bands=n_bands,
        )
    elif eigensolver in ("sparse_lobpcg", "whitened_lobpcg") and n_bands is not None and n_bands < m_valid:
        topo = build_sparse_bloch_topology(graph, n_real, d_orb, valid_orb_indices)
        eigvals_j = _solve_bands_sparse_jit(
            h_on_j, h_off_j, s_on_j, s_off_j, phases_j,
            graph.edge_src, graph.edge_dst, graph.edge_mask, valid_idx_j,
            topo.pair_src, topo.pair_dst, topo.edge_real_idx, topo.edge_to_pair,
            n_real=n_real, d_orb=d_orb, n_unique_pairs=topo.n_unique_pairs, n_bands=n_bands,
        )
    else:
        eigvals_j = _solve_bands_dense_jit(
            h_on_j, h_off_j, s_on_j, s_off_j, phases_j,
            graph.edge_src, graph.edge_dst, graph.edge_mask, valid_idx_j,
            n_real=n_real,
        )

    jax.block_until_ready(eigvals_j)
    eigvals_raw = np.asarray(eigvals_j, dtype=np.float64)
    if n_bands is not None and eigvals_raw.shape[1] > n_bands:
        eigvals_raw = eigvals_raw[:, :n_bands]

    return (
        BandPathResult(
            k_frac=k_frac_np,
            k_dist=k_dist,
            tick_positions=tick_pos,
            tick_labels=tick_lbls,
            eigenvalues_ev=eigvals_raw - float(fermi_energy_ev),
            fermi_energy_ev=float(fermi_energy_ev),
        ),
        eigvals_raw,
    )
