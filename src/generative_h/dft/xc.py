"""Pure-JAX differentiable spin-unpolarized Exchange-Correlation (XC) functionals:
PW92 Local Density Approximation (LDA) and Perdew-Burke-Ernzerhof (PBE) GGA.
"""

from __future__ import annotations

import math
from typing import Literal

import jax.numpy as jnp
from jax import Array

XCFunctionalName = Literal["PBE", "LDA"]


def lda_pw92_exc_per_electron(n_safe: Array) -> tuple[Array, Array]:
    """Return `(e_x, e_c)` per electron in Hartree for spin-unpolarized PW92 LDA.

    References
    ----------
    J. P. Perdew and Y. Wang, *Phys. Rev. B* **45**, 13244 (1992).
    """
    cx = -(3.0 / 4.0) * ((3.0 / math.pi) ** (1.0 / 3.0))
    ex = cx * (n_safe ** (1.0 / 3.0))

    rs = (3.0 / (4.0 * math.pi * n_safe)) ** (1.0 / 3.0)
    rs_half = jnp.sqrt(rs)

    a_pw = 0.0310907
    alpha1 = 0.21370
    b1 = 7.5957
    b2 = 3.5876
    b3 = 1.6382
    b4 = 0.49294

    denom = 2.0 * a_pw * (b1 * rs_half + b2 * rs + b3 * rs * rs_half + b4 * (rs**2))
    ec = -2.0 * a_pw * (1.0 + alpha1 * rs) * jnp.log1p(1.0 / denom)
    return ex, ec


def lda_pw92_exc_density(n_raw: Array) -> Array:
    """Spin-unpolarized PW92 LDA XC energy per unit volume `n * eps_xc(n)` (Hartree / Bohr^3)."""
    n_safe = jnp.maximum(n_raw, 1e-20)
    ex, ec = lda_pw92_exc_per_electron(n_safe)
    return jnp.where(n_raw > 1e-18, n_raw * (ex + ec), 0.0)


def pbe_exc_density(n_raw: Array, sigma_raw: Array) -> Array:
    """Spin-unpolarized PBE GGA XC energy per unit volume `n * eps_xc(n, |grad n|^2)` (Ha / Bohr^3).

    Matches Libxc `GGA_X_PBE + GGA_C_PBE` (`iexc = 4` in SG15 ONCV UPF and ABACUS PBE).
    Uses smooth vacuum floors (`n >= 1e-20`, `sigma >= 1e-40`) so reverse-mode JAX automatic
    differentiation (`V_xc = dE_xc / dn` through spectral FFT gradients) is strictly NaN-free.

    References
    ----------
    J. P. Perdew, K. Burke, and M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
    """
    n_safe = jnp.maximum(n_raw, 1e-20)
    sigma_safe = jnp.maximum(sigma_raw, 1e-40)

    ex_lda, ec_lda = lda_pw92_exc_per_electron(n_safe)

    # 1. PBE GGA exchange enhancement factor F_x(s)
    kf = (3.0 * (math.pi**2) * n_safe) ** (1.0 / 3.0)
    s2 = sigma_safe / ((2.0 * kf * n_safe) ** 2)
    kappa = 0.804
    mu = 0.2195149727645171  # beta * pi^2 / 3
    fx = 1.0 + kappa - kappa / (1.0 + (mu / kappa) * s2)
    ex_pbe = ex_lda * fx

    # 2. PBE GGA correlation gradient correction H(r_s, t)
    ks2 = (4.0 / math.pi) * kf
    t2 = sigma_safe / (4.0 * ks2 * (n_safe**2))

    beta = 0.06672455060314922
    gamma = (1.0 - math.log(2.0)) / (math.pi**2)
    bg = beta / gamma

    arg_exp = jnp.clip(-ec_lda / gamma, -50.0, 50.0)
    a_pbe = bg / jnp.maximum(jnp.expm1(arg_exp), 1e-30)
    at2 = a_pbe * t2
    h_pbe = gamma * jnp.log1p(bg * t2 * ((1.0 + at2) / (1.0 + at2 + (at2**2))))

    return jnp.where(n_raw > 1e-18, n_raw * (ex_pbe + ec_lda + h_pbe), 0.0)


def _pw92_g_func(
    rs: Array,
    rs_half: Array,
    a_pw: float,
    alpha1: float,
    b1: float,
    b2: float,
    b3: float,
    b4: float,
) -> Array:
    """PW92 helper `G(r_s; A, alpha1, b1, b2, b3, b4)` (Perdew & Wang, PRB 45, 13244 (1992))."""
    denom = 2.0 * a_pw * (b1 * rs_half + b2 * rs + b3 * rs * rs_half + b4 * (rs**2))
    return -2.0 * a_pw * (1.0 + alpha1 * rs) * jnp.log1p(1.0 / denom)


def lda_pw92_spin_exc_per_electron(n_up_safe: Array, n_dn_safe: Array) -> tuple[Array, Array]:
    """Return `(e_x, e_c)` per electron in Hartree for collinear spin-polarized PW92 LSDA.

    Reduces identically to `lda_pw92_exc_per_electron(n)` at `n_up = n_dn = n / 2` and keeps
    reverse-mode JAX derivatives strictly finite even at full spin polarization `|zeta| = 1`.
    """
    n_tot = n_up_safe + n_dn_safe
    zeta = jnp.clip((n_up_safe - n_dn_safe) / n_tot, -1.0, 1.0)
    zp = jnp.maximum(1.0 + zeta, 1e-20)
    zm = jnp.maximum(1.0 - zeta, 1e-20)

    # Exact spin-scaling relation for LSDA exchange
    cx = -(3.0 / 4.0) * ((3.0 / math.pi) ** (1.0 / 3.0))
    ex_unpol = cx * (n_tot ** (1.0 / 3.0))
    spin_x_fac = 0.5 * (zp ** (4.0 / 3.0) + zm ** (4.0 / 3.0))
    ex = ex_unpol * spin_x_fac

    # Exact PW92 spin-polarized correlation interpolation
    rs = (3.0 / (4.0 * math.pi * n_tot)) ** (1.0 / 3.0)
    rs_half = jnp.sqrt(rs)
    ec0 = _pw92_g_func(rs, rs_half, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ec1 = _pw92_g_func(rs, rs_half, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    minus_ac = _pw92_g_func(rs, rs_half, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
    alpha_c = -minus_ac

    f_denom = (2.0 ** (4.0 / 3.0)) - 2.0
    f_dd0 = 4.0 / (9.0 * ((2.0 ** (1.0 / 3.0)) - 1.0))
    f_zeta = (zp ** (4.0 / 3.0) + zm ** (4.0 / 3.0) - 2.0) / f_denom
    z4 = zeta**4
    ec = ec0 + alpha_c * (f_zeta / f_dd0) * (1.0 - z4) + (ec1 - ec0) * f_zeta * z4
    return ex, ec


def lda_pw92_spin_exc_density(n_up_raw: Array, n_dn_raw: Array) -> Array:
    """Collinear spin-polarized PW92 LSDA XC energy per unit volume `n * eps_xc(n_up, n_dn)` (Ha/Bohr^3)."""
    n_up_safe = jnp.maximum(n_up_raw, 0.5e-20)
    n_dn_safe = jnp.maximum(n_dn_raw, 0.5e-20)
    n_tot_raw = n_up_raw + n_dn_raw
    ex, ec = lda_pw92_spin_exc_per_electron(n_up_safe, n_dn_safe)
    return jnp.where(n_tot_raw > 1e-18, n_tot_raw * (ex + ec), 0.0)


def _pbe_unpol_ex_density(n_safe: Array, sigma_safe: Array) -> Array:
    """Unpolarized PBE exchange energy density `n * eps_x^{PBE}(n, |grad n|^2)` (Ha / Bohr^3)."""
    cx = -(3.0 / 4.0) * ((3.0 / math.pi) ** (1.0 / 3.0))
    ex_lda = cx * (n_safe ** (1.0 / 3.0))
    kf = (3.0 * (math.pi**2) * n_safe) ** (1.0 / 3.0)
    s2 = sigma_safe / ((2.0 * kf * n_safe) ** 2)
    kappa = 0.804
    mu = 0.2195149727645171
    fx = 1.0 + kappa - kappa / (1.0 + (mu / kappa) * s2)
    return n_safe * ex_lda * fx


def pbe_spin_exc_density(
    n_up_raw: Array,
    n_dn_raw: Array,
    sigma_uu_raw: Array,
    sigma_dd_raw: Array,
    sigma_tot_raw: Array,
) -> Array:
    """Collinear spin-polarized PBE GGA XC energy per unit volume (Ha / Bohr^3).

    Uses exact PBE spin-scaling for exchange:
        `e_x^{PBE}(n_up, n_dn) = 0.5 * [e_x^{unpol}(2 n_up, 4 |grad n_up|^2)
                                      + e_x^{unpol}(2 n_dn, 4 |grad n_dn|^2)]`
    and exact PBE spin-polarized correlation with `phi(zeta) = 0.5 * [(1+zeta)^{2/3} + (1-zeta)^{2/3}]`.
    Matches Libxc `GGA_X_PBE + GGA_C_PBE` and OpenMX `GGA-PBE` with `SpinPolarization on`.
    """
    n_up_safe = jnp.maximum(n_up_raw, 0.5e-20)
    n_dn_safe = jnp.maximum(n_dn_raw, 0.5e-20)
    n_tot_raw = n_up_raw + n_dn_raw
    n_tot_safe = n_up_safe + n_dn_safe

    sig_uu_safe = jnp.maximum(sigma_uu_raw, 0.25e-40)
    sig_dd_safe = jnp.maximum(sigma_dd_raw, 0.25e-40)
    sig_tot_safe = jnp.maximum(sigma_tot_raw, 1e-40)

    # 1. Exact spin-scaled PBE exchange
    ex_up = jnp.where(n_up_raw > 0.5e-18, _pbe_unpol_ex_density(2.0 * n_up_safe, 4.0 * sig_uu_safe), 0.0)
    ex_dn = jnp.where(n_dn_raw > 0.5e-18, _pbe_unpol_ex_density(2.0 * n_dn_safe, 4.0 * sig_dd_safe), 0.0)
    ex_pbe_vol = 0.5 * (ex_up + ex_dn)

    # 2. Spin-polarized PW92 correlation + PBE gradient correction H(r_s, zeta, t)
    _, ec_lsda = lda_pw92_spin_exc_per_electron(n_up_safe, n_dn_safe)
    zeta = jnp.clip((n_up_safe - n_dn_safe) / n_tot_safe, -1.0, 1.0)
    zp = jnp.maximum(1.0 + zeta, 1e-20)
    zm = jnp.maximum(1.0 - zeta, 1e-20)
    phi = 0.5 * (zp ** (2.0 / 3.0) + zm ** (2.0 / 3.0))
    phi3 = phi**3

    kf = (3.0 * (math.pi**2) * n_tot_safe) ** (1.0 / 3.0)
    ks2 = (4.0 / math.pi) * kf
    t2 = sig_tot_safe / (4.0 * (phi**2) * ks2 * (n_tot_safe**2))

    beta = 0.06672455060314922
    gamma = (1.0 - math.log(2.0)) / (math.pi**2)
    bg = beta / gamma

    arg_exp = jnp.clip(-ec_lsda / (gamma * phi3), -50.0, 50.0)
    a_pbe = bg / jnp.maximum(jnp.expm1(arg_exp), 1e-30)
    at2 = a_pbe * t2
    h_pbe = gamma * phi3 * jnp.log1p(bg * t2 * ((1.0 + at2) / (1.0 + at2 + (at2**2))))

    ec_pbe_vol = jnp.where(n_tot_raw > 1e-18, n_tot_raw * (ec_lsda + h_pbe), 0.0)
    return ex_pbe_vol + ec_pbe_vol
