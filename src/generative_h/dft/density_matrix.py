"""Pure-JAX differentiable Bloch assembly, Cholesky whitening, and Daleckii-Krein degenerate-safe
`@jax.custom_vjp` Fermi-Dirac density matrix & Mermin entropy solver.

Eliminates standard `eigh` `1 / (E_n - E_m)` `NaN` backward singularities at crystal band
degeneracies (such as Graphene's `K`-point Dirac cone) via the smooth matrix-function divided
difference `K_{nm} -> f'(E_n)` combined with Implicit Function Theorem differentiation of the
electron-conserving chemical potential `mu`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

if TYPE_CHECKING:
    from generative_h.dft.orb_upf import NumericalOrbitalBasis


def build_valid_orbital_indices(
    atomic_numbers: Sequence[int],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    d_orb: int,
) -> np.ndarray:
    """Return 1D `int32` flat indices of physical (unpadded) orbitals inside `(N_real * d_orb,)`."""
    idx_list: list[int] = []
    for ia, z in enumerate(atomic_numbers):
        di = int(basis_map[int(z)].num_orbitals)
        if di > d_orb:
            raise ValueError(
                f"Atom {ia} (Z={int(z)}) has {di} orbitals exceeding block width d_orb={d_orb}."
            )
        base = ia * d_orb
        idx_list.extend(range(base, base + di))
    return np.asarray(idx_list, dtype=np.int32)


def make_monkhorst_pack_kmesh(
    nk1: int,
    nk2: int,
    nk3: int = 1,
    *,
    time_reversal_reduce: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a Gamma-centered `(nk1, nk2, nk3)` fractional k-mesh and normalized weights `sum(w) = 1`.

    When `time_reversal_reduce=True`, pairs `+k` and `-k (mod 1)` using `rho(-k) = rho(k)^*` for
    time-reversal-invariant real Hamiltonians, cutting the number of diagonalizations nearly in half
    with zero approximation to real-space density matrices `rho(R)` or band energies.
    """
    n_tot = nk1 * nk2 * nk3
    if not time_reversal_reduce:
        g1, g2, g3 = np.meshgrid(
            np.arange(nk1) / nk1,
            np.arange(nk2) / nk2,
            np.arange(nk3) / nk3,
            indexing="ij",
        )
        k_frac = np.stack([g1.ravel(), g2.ravel(), g3.ravel()], axis=-1).astype(np.float64)
        weights = np.full((n_tot,), 1.0 / n_tot, dtype=np.float64)
        return k_frac, weights

    k_list: list[list[float]] = []
    w_list: list[float] = []
    visited: set[tuple[int, int, int]] = set()
    for i1 in range(nk1):
        for i2 in range(nk2):
            for i3 in range(nk3):
                if (i1, i2, i3) in visited:
                    continue
                j1, j2, j3 = (-i1) % nk1, (-i2) % nk2, (-i3) % nk3
                visited.add((i1, i2, i3))
                visited.add((j1, j2, j3))
                k_list.append([i1 / nk1, i2 / nk2, i3 / nk3])
                mult = 1.0 if (j1, j2, j3) == (i1, i2, i3) else 2.0
                w_list.append(mult / n_tot)

    return np.array(k_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def assemble_bloch_jax(
    h_onsite: Array,
    h_offsite: Array,
    phases_fwd: Array,
    edge_src: Array,
    edge_dst: Array,
    n_real_atoms: int,
    *,
    edge_mask: Array | None = None,
    valid_orb_indices: Array | None = None,
) -> Array:
    """Pure-JAX differentiable Bloch matrix assembly `H(k)` of shape `(N_k, M, M)`.

    When `valid_orb_indices` is provided for heterogeneous multi-species bases (`d_i < d_orb`),
    slices out zero-padded dummy orbital rows/columns so `M = M_valid = sum_i d_i` contains only
    physical orbitals and `S(k)` remains strictly positive definite.

    Parameters
    ----------
    h_onsite:
        `(N_nodes_pad, D, D)` real or complex on-site blocks.
    h_offsite:
        `(N_edges_pad, D, D)` real or complex off-site blocks.
    phases_fwd:
        `(N_k, N_edges_pad)` complex Bloch factors `exp(+i 2*pi k_frac . R_e)`.
    edge_src, edge_dst:
        `(N_edges_pad,)` int32 atom indices in `[0, N_nodes_pad)`.
    n_real_atoms:
        Static count of real (unpadded) unit-cell atoms `N_real`.
    edge_mask:
        Optional `(N_edges_pad,)` boolean mask zeroing padded dummy edges.
    valid_orb_indices:
        Optional `(M_valid,)` int32 indices into `[0, N_real * D)` for heterogeneous bases.
    """
    n_k = phases_fwd.shape[0]
    d_orb = h_onsite.shape[-1]
    c_dtype = jnp.result_type(h_onsite.dtype, jnp.complex64)

    h_on_real = h_onsite[:n_real_atoms].astype(c_dtype)
    if edge_mask is not None:
        h_off_masked = h_offsite.astype(c_dtype) * edge_mask[:, None, None].astype(c_dtype)
    else:
        h_off_masked = h_offsite.astype(c_dtype)

    # Allocate (N_k, N_real + 1, N_real + 1, D, D) with 1 sentinel sink slot for padded edges
    n_pad_slot = n_real_atoms + 1
    hk_blocks = jnp.zeros((n_k, n_pad_slot, n_pad_slot, d_orb, d_orb), dtype=c_dtype)

    at_idx = jnp.arange(n_real_atoms, dtype=jnp.int32)
    hk_blocks = hk_blocks.at[:, at_idx, at_idx].add(h_on_real[None, :, :, :])

    safe_src = jnp.where(
        (edge_src < n_real_atoms) & (edge_dst < n_real_atoms), edge_src, n_real_atoms
    )
    safe_dst = jnp.where(
        (edge_src < n_real_atoms) & (edge_dst < n_real_atoms), edge_dst, n_real_atoms
    )
    edge_terms = phases_fwd[:, :, None, None].astype(c_dtype) * h_off_masked[None, :, :, :]

    def _scatter_single_k(blk_k: Array, terms_k: Array) -> Array:
        return blk_k.at[safe_src, safe_dst].add(terms_k)

    hk_blocks = jax.vmap(_scatter_single_k)(hk_blocks, edge_terms)
    hk = hk_blocks[:, :n_real_atoms, :n_real_atoms].transpose(0, 1, 3, 2, 4).reshape(
        n_k, n_real_atoms * d_orb, n_real_atoms * d_orb
    )
    if valid_orb_indices is not None and valid_orb_indices.shape[0] != n_real_atoms * d_orb:
        hk = hk[:, valid_orb_indices, :][:, :, valid_orb_indices]
    return 0.5 * (hk + jnp.conj(jnp.swapaxes(hk, -1, -2)))


def _find_fermi_level_bisection(
    eigvals: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
) -> Array:
    """Solve `sum_{k,n} w_k * g_s / (1 + exp((E_{nk} - mu) / kT)) = N_e` to 64-bit precision."""
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    lo = jnp.min(eigvals) - 30.0 * kt - 5.0
    hi = jnp.max(eigvals) + 30.0 * kt + 5.0

    def _body(_i: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        low, high = bounds
        mid = 0.5 * (low + high)
        occ = spin_degeneracy * jax.nn.sigmoid((mid - eigvals) / kt)
        ne_mid = jnp.sum(k_weights[:, None] * occ)
        new_low = jnp.where(ne_mid < n_electrons, mid, low)
        new_high = jnp.where(ne_mid >= n_electrons, mid, high)
        return (new_low, new_high)

    lo_f, hi_f = jax.lax.fori_loop(0, 64, _body, (lo, hi))
    return 0.5 * (lo_f + hi_f)


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _orthonormal_fermi_dirac_real_boundary(
    h_re: Array,
    h_im: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
) -> tuple[Array, Array, Array, Array]:
    """Real-array custom-VJP boundary `(H_re, H_im, w_k) -> (rho_re, rho_im, -T*S_ent, mu)`."""
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    mu = _find_fermi_level_bisection(eigvals, k_weights, n_electrons, smearing_ev, spin_degeneracy)

    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    x = (mu - eigvals) / kt
    p = jax.nn.sigmoid(x)
    f_occ = spin_degeneracy * p

    # Electronic Mermin entropy term -T * S_ent = kT * g_s * sum w_k [p ln p + (1-p) ln(1-p)]
    # Note: p ln p + (1-p) ln(1-p) = -softplus(x) + x * p - ... stably via log_sigmoid!
    log_p = jax.nn.log_sigmoid(x)
    log_1mp = jax.nn.log_sigmoid(-x)
    ent_per_state = jnp.where((p > 1e-15) & (p < 1.0 - 1e-15), p * log_p + (1.0 - p) * log_1mp, 0.0)
    minus_ts = kt * spin_degeneracy * jnp.sum(k_weights[:, None] * ent_per_state)

    rho_ortho = jnp.einsum("kmn,kn,kln->kml", evecs, f_occ.astype(evecs.dtype), jnp.conj(evecs))
    rho_ortho = 0.5 * (rho_ortho + jnp.conj(jnp.swapaxes(rho_ortho, -1, -2)))
    return jnp.real(rho_ortho), jnp.imag(rho_ortho), minus_ts, mu


def _fermi_dirac_fwd(
    h_re: Array,
    h_im: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
):
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    mu = _find_fermi_level_bisection(eigvals, k_weights, n_electrons, smearing_ev, spin_degeneracy)

    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    x = (mu - eigvals) / kt
    p = jax.nn.sigmoid(x)
    f_occ = spin_degeneracy * p

    log_p = jax.nn.log_sigmoid(x)
    log_1mp = jax.nn.log_sigmoid(-x)
    ent_per_state = jnp.where((p > 1e-15) & (p < 1.0 - 1e-15), p * log_p + (1.0 - p) * log_1mp, 0.0)
    minus_ts = kt * spin_degeneracy * jnp.sum(k_weights[:, None] * ent_per_state)

    rho_ortho = jnp.einsum("kmn,kn,kln->kml", evecs, f_occ.astype(evecs.dtype), jnp.conj(evecs))
    rho_ortho = 0.5 * (rho_ortho + jnp.conj(jnp.swapaxes(rho_ortho, -1, -2)))
    out = (jnp.real(rho_ortho), jnp.imag(rho_ortho), minus_ts, mu)
    saved = (eigvals, evecs, f_occ, p, mu, k_weights)
    return out, saved


def _fermi_dirac_bwd(
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
    saved,
    cotangents,
):
    del n_electrons
    eigvals, evecs, f_occ, p, mu, k_weights = saved
    g_rho_re, g_rho_im, g_ent, g_mu = cotangents

    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    # df / dE = -(g_s / kT) * p * (1 - p) <= 0
    df_de = -(spin_degeneracy / kt) * p * (1.0 - p)

    # Hermitianize incoming real/imag density-matrix cotangents so sum(g_re*dr_re + g_im*dr_im) = Tr(G * d_rho)
    g_mat = 0.5 * (
        (g_rho_re + jnp.swapaxes(g_rho_re, -1, -2))
        + 1.0j * (g_rho_im - jnp.swapaxes(g_rho_im, -1, -2))
    )
    g_eig = jnp.einsum("kmn,kml,klp->knp", jnp.conj(evecs), g_mat, evecs)
    g_diag = jnp.real(jnp.diagonal(g_eig, axis1=-2, axis2=-1))  # (N_k, M)

    # Smooth Daleckii-Krein divided-difference matrix K_{nm} = (f_n - f_m) / (E_n - E_m)
    de_mat = eigvals[:, :, None] - eigvals[:, None, :]
    df_mat = f_occ[:, :, None] - f_occ[:, None, :]
    avg_df = 0.5 * (df_de[:, :, None] + df_de[:, None, :])
    near_deg = jnp.abs(de_mat) < (1e-6 * kt)
    safe_de = jnp.where(near_deg, jnp.ones_like(de_mat), de_mat)
    k_mat = jnp.where(near_deg, avg_df, df_mat / safe_de)

    # Implicit chemical-potential conservation term (plus any direct cotangent g_mu on mu)
    dos_tot = jnp.sum(k_weights[:, None] * (-df_de))
    c_mu = jnp.sum((-df_de) * (g_diag + g_ent * k_weights[:, None] * (mu - eigvals))) + g_mu
    ratio_mu = jnp.where(dos_tot > 1e-20, c_mu / jnp.maximum(dos_tot, 1e-20), 0.0)

    diag_corr = df_de * (g_ent * k_weights[:, None] * (mu - eigvals) - k_weights[:, None] * ratio_mu)

    h_bar_eig = k_mat.astype(g_eig.dtype) * g_eig
    idx_m = jnp.arange(eigvals.shape[-1])
    h_bar_eig = h_bar_eig.at[:, idx_m, idx_m].add(diag_corr.astype(g_eig.dtype))

    h_bar = jnp.einsum("kmn,knp,klp->kml", evecs, h_bar_eig, jnp.conj(evecs))
    h_bar = 0.5 * (h_bar + jnp.conj(jnp.swapaxes(h_bar, -1, -2)))
    return (jnp.real(h_bar), jnp.imag(h_bar), jnp.zeros_like(k_weights))


_orthonormal_fermi_dirac_real_boundary.defvjp(_fermi_dirac_fwd, _fermi_dirac_bwd)


def solve_bloch_density_matrix_jax(
    hk: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    *,
    n_electrons: float,
    smearing_ev: float = 0.05,
    spin_degeneracy: float = 2.0,
) -> tuple[Array, Array, Array]:
    """Solve `H(k) C = S(k) C E` -> `(rho_k, minus_ts_ev, mu_ev)` with degenerate-safe AD.

    Parameters
    ----------
    hk:
        `(N_k, M, M)` complex128 Hermitian Bloch Hamiltonians in eV.
    chol_inv_sk:
        `(N_k, M, M)` precomputed inverse Cholesky factors `W_k = L_k^{-1}` where `S(k) = L_k L_k^dagger`.
    k_weights:
        `(N_k,)` normalized Brillouin-zone weights (`sum(k_weights) = 1`).
    """
    w_dag = jnp.conj(jnp.swapaxes(chol_inv_sk, -1, -2))
    h_ortho = chol_inv_sk @ hk @ w_dag
    h_ortho = 0.5 * (h_ortho + jnp.conj(jnp.swapaxes(h_ortho, -1, -2)))

    rho_re, rho_im, minus_ts, mu = _orthonormal_fermi_dirac_real_boundary(
        jnp.real(h_ortho),
        jnp.imag(h_ortho),
        k_weights,
        float(n_electrons),
        float(smearing_ev),
        float(spin_degeneracy),
    )
    rho_ortho = rho_re + 1.0j * rho_im
    rho_ao = w_dag @ rho_ortho @ chol_inv_sk
    rho_ao = 0.5 * (rho_ao + jnp.conj(jnp.swapaxes(rho_ao, -1, -2)))
    return rho_ao, minus_ts, mu


def bloch_to_real_space_density_jax(
    rho_k: Array,
    k_weights: Array,
    phases_fwd: Array,
    edge_src: Array,
    edge_dst: Array,
    n_real_atoms: int,
    n_nodes_pad: int,
    *,
    edge_mask: Array | None = None,
    d_orb: int | None = None,
    valid_orb_indices: Array | None = None,
) -> tuple[Array, Array]:
    """Inverse Bloch transform `rho(k) -> (rho_onsite, rho_offsite)` aligned with `(h_onsite, h_offsite)`.

    Supports both homogeneous `(N_k, N_real * D, N_real * D)` and compact heterogeneous
    `(N_k, M_valid, M_valid)` Bloch density matrices when `valid_orb_indices` and `d_orb` are supplied.
    """
    n_k = rho_k.shape[0]
    m_in = int(rho_k.shape[-1])
    if valid_orb_indices is not None and d_orb is not None and m_in != n_real_atoms * d_orb:
        m_full = n_real_atoms * int(d_orb)
        # Separable 1D scatters with unique_indices=True avoid an O(m_in^2) 2D fancy-index
        # scatter in XLA GPU (which otherwise serialized on H100 and took >12s vs <1ms).
        tmp = jnp.zeros((n_k, m_full, m_in), dtype=rho_k.dtype)
        tmp = tmp.at[:, valid_orb_indices, :].set(rho_k, unique_indices=True)
        rho_full = jnp.zeros((n_k, m_full, m_full), dtype=rho_k.dtype)
        rho_full = rho_full.at[:, :, valid_orb_indices].set(tmp, unique_indices=True)
        d_eff = int(d_orb)
        rho_blk = rho_full.reshape(n_k, n_real_atoms, d_eff, n_real_atoms, d_eff)
    else:
        d_eff = m_in // n_real_atoms if d_orb is None else int(d_orb)
        rho_blk = rho_k.reshape(n_k, n_real_atoms, d_eff, n_real_atoms, d_eff)

    at_idx = jnp.arange(n_real_atoms, dtype=jnp.int32)
    on_real = jax.vmap(
        lambda ia: jnp.sum(k_weights[:, None, None] * jnp.real(rho_blk[:, ia, :, ia, :]), axis=0)
    )(at_idx)
    rho_on = jnp.zeros((n_nodes_pad, d_eff, d_eff), dtype=k_weights.dtype).at[:n_real_atoms].set(on_real)

    safe_src = jnp.minimum(edge_src, n_real_atoms - 1)
    safe_dst = jnp.minimum(edge_dst, n_real_atoms - 1)
    phases_inv = jnp.conj(phases_fwd)

    def _gather_edge(ee: Array) -> Array:
        ia, ja = safe_src[ee], safe_dst[ee]
        return jnp.sum(
            k_weights[:, None, None]
            * jnp.real(phases_inv[:, ee][:, None, None] * rho_blk[:, ia, :, ja, :]),
            axis=0,
        )

    rho_off = jax.vmap(_gather_edge)(jnp.arange(edge_src.shape[0], dtype=jnp.int32))
    if edge_mask is not None:
        rho_off = rho_off * edge_mask[:, None, None].astype(rho_off.dtype)
    return rho_on, rho_off
