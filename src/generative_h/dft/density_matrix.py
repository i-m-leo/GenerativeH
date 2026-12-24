"""Pure-JAX differentiable Bloch assembly, Cholesky whitening, and Daleckii-Krein degenerate-safe
`@jax.custom_vjp` Fermi-Dirac density matrix & Mermin entropy solver.

Eliminates standard `eigh` `1 / (E_n - E_m)` `NaN` backward singularities at crystal band
degeneracies (such as Graphene's `K`-point Dirac cone) via the smooth matrix-function divided
difference `K_{nm} -> f'(E_n)` combined with Implicit Function Theorem differentiation of the
electron-conserving chemical potential `mu`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

SmearingType = Literal["fd", "gaussian", "mp1"]


def normalize_smearing_type(smearing_type: str) -> SmearingType:
    """Normalize user smearing aliases into canonical `'fd'`, `'gaussian'`, or `'mp1'`."""
    key = smearing_type.strip().lower().replace("-", "").replace("_", "")
    if key in ("fd", "fermidirac", "fermi"):
        return "fd"
    if key in ("gaussian", "gauss"):
        return "gaussian"
    if key in ("mp1", "mp", "methfesselpaxton", "methfesselpaxton1"):
        return "mp1"
    raise ValueError(
        f"Unsupported smearing_type={smearing_type!r}; expected 'fd', 'gaussian', or 'mp1'."
    )


def smearing_occ_per_spin_jax(
    eigvals: Array,
    mu: Array,
    sigma: Array,
    smearing_type: SmearingType = "fd",
) -> Array:
    """Per-spin occupation `p(x)` for `x = (E - mu) / sigma` (`fd`, `gaussian`, or `mp1`)."""
    if smearing_type == "fd":
        return jax.nn.sigmoid((mu - eigvals) / sigma)
    x = (eigvals - mu) / sigma
    if smearing_type == "gaussian":
        return 0.5 * jax.scipy.special.erfc(x)
    if smearing_type == "mp1":
        inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
        return 0.5 * jax.scipy.special.erfc(x) - (0.5 * inv_sqrt_pi) * x * jnp.exp(-x * x)
    raise ValueError(f"Unsupported smearing_type={smearing_type!r}")


def smearing_occ_deriv_entropy_jax(
    eigvals: Array,
    mu: Array,
    sigma: Array,
    spin_degeneracy: float,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    """Return `(f_occ, df_de, minus_ts_per_state_ev)` satisfying `d(E*f - T*S)/dE|_mu = f + mu*df/dE`."""
    if smearing_type == "fd":
        y = (mu - eigvals) / sigma
        p = jax.nn.sigmoid(y)
        f_occ = spin_degeneracy * p
        df_de = -(spin_degeneracy / sigma) * p * (1.0 - p)
        log_p = jax.nn.log_sigmoid(y)
        log_1mp = jax.nn.log_sigmoid(-y)
        ent = jnp.where((p > 1e-15) & (p < 1.0 - 1e-15), p * log_p + (1.0 - p) * log_1mp, 0.0)
        return f_occ, df_de, sigma * spin_degeneracy * ent

    x = (eigvals - mu) / sigma
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    x2 = x * x
    exp_mx2 = jnp.exp(-x2)
    if smearing_type == "gaussian":
        p = 0.5 * jax.scipy.special.erfc(x)
        f_occ = spin_degeneracy * p
        df_de = -(spin_degeneracy / sigma) * inv_sqrt_pi * exp_mx2
        ent_ev = -spin_degeneracy * (0.5 * sigma * inv_sqrt_pi) * exp_mx2
        return f_occ, df_de, ent_ev

    if smearing_type == "mp1":
        # Methfessel-Paxton order-1 (PRB 40, 3616 (1989); matches QE `m-p` / `w1gauss`):
        #   p(x) = 0.5 * erfc(x) - (1 / (2*sqrt(pi))) * x * exp(-x^2)
        #   p'(x) = -(1 / sqrt(pi)) * (3/2 - x^2) * exp(-x^2)
        #   (-TS)_state = -g_s * (sigma / (4*sqrt(pi))) * (1 - 2*x^2) * exp(-x^2)
        p = 0.5 * jax.scipy.special.erfc(x) - (0.5 * inv_sqrt_pi) * x * exp_mx2
        f_occ = spin_degeneracy * p
        df_de = -(spin_degeneracy / sigma) * inv_sqrt_pi * (1.5 - x2) * exp_mx2
        ent_ev = -spin_degeneracy * (0.25 * sigma * inv_sqrt_pi) * (1.0 - 2.0 * x2) * exp_mx2
        return f_occ, df_de, ent_ev

    raise ValueError(f"Unsupported smearing_type={smearing_type!r}")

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
    smearing_ev: float | Array,
    spin_degeneracy: float,
    smearing_type: SmearingType = "fd",
) -> Array:
    """Solve `sum_{k,n} w_k * g_s * p((E_{nk} - mu) / sigma) = N_e` to 64-bit precision."""
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    lo = jnp.min(eigvals) - 30.0 * kt - 5.0
    hi = jnp.max(eigvals) + 30.0 * kt + 5.0

    def _body(_i: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        low, high = bounds
        mid = 0.5 * (low + high)
        occ = spin_degeneracy * smearing_occ_per_spin_jax(eigvals, mid, kt, smearing_type)
        ne_mid = jnp.sum(k_weights[:, None] * occ)
        new_low = jnp.where(ne_mid < n_electrons, mid, low)
        new_high = jnp.where(ne_mid >= n_electrons, mid, high)
        return (new_low, new_high)

    lo_f, hi_f = jax.lax.fori_loop(0, 64, _body, (lo, hi))
    return 0.5 * (lo_f + hi_f)


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _orthonormal_fermi_dirac_real_boundary(
    h_re: Array,
    h_im: Array,
    k_weights: Array,
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array]:
    """Real-array custom-VJP boundary `(H_re, H_im, w_k) -> (rho_re, rho_im, -T*S_ent, mu)`."""
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    mu = _find_fermi_level_bisection(
        eigvals, k_weights, n_electrons, kt, spin_degeneracy, smearing_type
    )
    f_occ, _, ent_per_state_ev = smearing_occ_deriv_entropy_jax(
        eigvals, mu, kt, spin_degeneracy, smearing_type
    )
    minus_ts = jnp.sum(k_weights[:, None] * ent_per_state_ev)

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
    smearing_type: SmearingType = "fd",
):
    h_mat = 0.5 * ((h_re + jnp.swapaxes(h_re, -1, -2)) + 1.0j * (h_im - jnp.swapaxes(h_im, -1, -2)))
    eigvals, evecs = jax.vmap(jnp.linalg.eigh)(h_mat)
    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)
    mu = _find_fermi_level_bisection(
        eigvals, k_weights, n_electrons, kt, spin_degeneracy, smearing_type
    )
    f_occ, df_de, ent_per_state_ev = smearing_occ_deriv_entropy_jax(
        eigvals, mu, kt, spin_degeneracy, smearing_type
    )
    minus_ts = jnp.sum(k_weights[:, None] * ent_per_state_ev)

    rho_ortho = jnp.einsum("kmn,kn,kln->kml", evecs, f_occ.astype(evecs.dtype), jnp.conj(evecs))
    rho_ortho = 0.5 * (rho_ortho + jnp.conj(jnp.swapaxes(rho_ortho, -1, -2)))
    out = (jnp.real(rho_ortho), jnp.imag(rho_ortho), minus_ts, mu)
    saved = (eigvals, evecs, f_occ, df_de, mu, k_weights)
    return out, saved


def _fermi_dirac_bwd(
    n_electrons: float,
    smearing_ev: float,
    spin_degeneracy: float,
    smearing_type: SmearingType,
    saved,
    cotangents,
):
    del n_electrons, spin_degeneracy, smearing_type
    eigvals, evecs, f_occ, df_de, mu, k_weights = saved
    g_rho_re, g_rho_im, g_ent, g_mu = cotangents

    kt = jnp.asarray(smearing_ev, dtype=eigvals.dtype)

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

    # Implicit chemical-potential conservation term (exact for all variational smearings)
    dos_tot = jnp.sum(k_weights[:, None] * (-df_de))
    c_mu = jnp.sum((-df_de) * (g_diag + g_ent * k_weights[:, None] * (mu - eigvals))) + g_mu
    safe_dos = jnp.where(jnp.abs(dos_tot) > 1e-20, dos_tot, 1.0)
    ratio_mu = jnp.where(jnp.abs(dos_tot) > 1e-20, c_mu / safe_dos, 0.0)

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
    smearing_type: SmearingType = "fd",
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
    smearing_type:
        Electronic smearing function: `'fd'` (Fermi-Dirac, default), `'gaussian'`, or `'mp1'`
        (Methfessel-Paxton order-1).
    """
    sm_type = normalize_smearing_type(smearing_type)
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
        sm_type,
    )
    rho_ortho = rho_re + 1.0j * rho_im
    rho_ao = w_dag @ rho_ortho @ chol_inv_sk
    rho_ao = 0.5 * (rho_ao + jnp.conj(jnp.swapaxes(rho_ao, -1, -2)))
    return rho_ao, minus_ts, mu


def solve_bloch_density_matrix_spin_jax(
    hk_spin: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    *,
    n_electrons: float,
    smearing_ev: float = 0.05,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array]:
    """Collinear spin-polarized solver `H_s(k) C_s = S(k) C_s E_s` with common chemical potential `mu`.

    Parameters
    ----------
    hk_spin:
        `(2, N_k, M, M)` complex128 Hermitian Bloch Hamiltonians in eV (`0 = up`, `1 = down`).
    chol_inv_sk:
        `(N_k, M, M)` precomputed inverse Cholesky factors `W_k = L_k^{-1}`.
    k_weights:
        `(N_k,)` normalized Brillouin-zone weights (`sum(k_weights) = 1`).
    """
    sm_type = normalize_smearing_type(smearing_type)
    n_k = int(chol_inv_sk.shape[0])
    w_dag = jnp.conj(jnp.swapaxes(chol_inv_sk, -1, -2))
    h_ortho_spin = chol_inv_sk[None, :, :, :] @ hk_spin @ w_dag[None, :, :, :]
    h_ortho_spin = 0.5 * (h_ortho_spin + jnp.conj(jnp.swapaxes(h_ortho_spin, -1, -2)))

    m_dim = int(h_ortho_spin.shape[-1])
    h_flat = h_ortho_spin.reshape(2 * n_k, m_dim, m_dim)
    wk_flat = jnp.concatenate([k_weights, k_weights], axis=0)

    # spin_degeneracy = 1.0 since both spin-up and spin-down channels are solved explicitly
    rho_re, rho_im, minus_ts, mu = _orthonormal_fermi_dirac_real_boundary(
        jnp.real(h_flat),
        jnp.imag(h_flat),
        wk_flat,
        float(n_electrons),
        float(smearing_ev),
        1.0,
        sm_type,
    )
    rho_ortho_spin = (rho_re + 1.0j * rho_im).reshape(2, n_k, m_dim, m_dim)
    rho_ao_spin = w_dag[None, :, :, :] @ rho_ortho_spin @ chol_inv_sk[None, :, :, :]
    rho_ao_spin = 0.5 * (rho_ao_spin + jnp.conj(jnp.swapaxes(rho_ao_spin, -1, -2)))
    return rho_ao_spin, minus_ts, mu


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
        # Pure coalesced 1D gather via zero-padded row/col (eliminates 4,367 ms XLA 2D fancy scatter!)
        inv_map = jnp.full((m_full,), m_in, dtype=jnp.int32).at[valid_orb_indices].set(
            jnp.arange(m_in, dtype=jnp.int32), unique_indices=True
        )
        rho_pad = jnp.pad(rho_k, ((0, 0), (0, 1), (0, 1)), mode="constant", constant_values=0.0)
        rho_full = rho_pad[:, inv_map, :][:, :, inv_map]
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
    pair_id = safe_src * n_real_atoms + safe_dst  # (E_pad,)

    # Contiguous (N_k, N_real*N_real, D*D) layout avoids 4D (E, N_k, D, D) strided gather blowup
    # Coalesced 1D gather over padded (N_k, N_real * D) avoids slow 2D fancy scatter indexing.
    rho_pair = rho_blk.transpose(0, 1, 3, 2, 4).reshape(
        n_k, n_real_atoms * n_real_atoms, d_eff * d_eff
    )
    rho_pair_re = jnp.real(rho_pair)
    rho_pair_im = jnp.imag(rho_pair)

    # Re(w_k * conj(phases_fwd) * rho_k) = (w_k * Re(ph)) * Re(rho) + (w_k * Im(ph)) * Im(rho)
    w_re = k_weights[:, None] * jnp.real(phases_fwd)  # (N_k, E_pad)
    w_im = k_weights[:, None] * jnp.imag(phases_fwd)  # (N_k, E_pad)

    def _accum_k(carry: Array, xs: tuple[Array, Array, Array, Array]) -> tuple[Array, None]:
        re_k, im_k, wre_k, wim_k = xs
        # Coalesced gather along contiguous D*D dimension
        acc = carry + wre_k[:, None] * re_k[pair_id] + wim_k[:, None] * im_k[pair_id]
        return acc, None

    init_off = jnp.zeros((edge_src.shape[0], d_eff * d_eff), dtype=k_weights.dtype)
    rho_off_flat, _ = jax.lax.scan(_accum_k, init_off, (rho_pair_re, rho_pair_im, w_re, w_im))
    rho_off = rho_off_flat.reshape(edge_src.shape[0], d_eff, d_eff)
    if edge_mask is not None:
        rho_off = rho_off * edge_mask[:, None, None].astype(rho_off.dtype)
    return rho_on, rho_off
