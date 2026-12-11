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
