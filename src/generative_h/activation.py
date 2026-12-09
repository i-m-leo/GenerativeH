"""Smooth cutoff envelopes, radial basis expansions, and dual-mode EquiformerV3 activations:
1. `activation_mode = "strict"` (default): Strict algebraic scalar-gated SwiGLU with O(3)
   inner-product invariants — exact machine-precision O(3) equivariance (<1e-14 in float64),
   guaranteeing zero symmetry-breaking splitting at high-symmetry k-points (e.g. Dirac cones).
2. `activation_mode = "s2"`: EquiformerV3 `SwiGLU-S²` (`SeparableGateS2Activation_SwiGLU_Merge`)
   evaluating many-body products on a Gauss-Legendre spherical quadrature grid on S^2 while
   preserving exact spatial inversion parity `I = -I_3`.
"""

from __future__ import annotations

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.so2_ops import EquivariantChannelLinear, O2Linear, _degree_index_map
from generative_h.symmetry import physical_spherical_harmonics

ActivationMode = Literal["strict", "s2"]


def smooth_leaky_relu(x: Array, negative_slope: float = 0.2) -> Array:
    """C^infty smooth LeakyReLU helper matching EquiformerV3 attention logits."""
    alpha = negative_slope
    return alpha * x + (1.0 - alpha) * jax.nn.softplus(x)


class PolynomialEnvelope(eqx.Module):
    """EquiformerV3 / eSEN C^2-smooth polynomial cutoff envelope vanishing for `d >= cutoff`."""

    cutoff: float = eqx.field(static=True)
    exponent: int = eqx.field(static=True)

    def __init__(self, cutoff: float, exponent: int = 5) -> None:
        if exponent <= 0:
            raise ValueError("PolynomialEnvelope exponent must be positive.")
        self.cutoff = float(cutoff)
        self.exponent = int(exponent)

    def __call__(self, distance: Array) -> Array:
        p = float(self.exponent)
        a = -(p + 1.0) * (p + 2.0) / 2.0
        b = p * (p + 2.0)
        c = -p * (p + 1.0) / 2.0
        u = distance / self.cutoff
        poly = 1.0 + a * (u**p) + b * (u ** (p + 1.0)) + c * (u ** (p + 2.0))
        return jnp.where(
            (distance > 1e-12) & (u < 1.0), poly.astype(distance.dtype), jnp.zeros_like(distance)
        )


class RadialBesselMLP(eqx.Module):
    """Smooth radial Bessel basis weighted by `PolynomialEnvelope` + 2-layer SiLU MLP."""

    cutoff: float = eqx.field(static=True)
    num_basis: int = eqx.field(static=True)
    envelope: PolynomialEnvelope
    freqs: Array
    lin1: eqx.nn.Linear
    lin2: eqx.nn.Linear

    def __init__(
        self,
        cutoff: float,
        num_basis: int,
        out_dim: int,
        *,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.cutoff = float(cutoff)
        self.num_basis = int(num_basis)
        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)
        # Learnable or fixed Bessel frequencies n * pi / cutoff
        self.freqs = jnp.arange(1, num_basis + 1, dtype=dtype) * (math.pi / cutoff)
        k1, k2 = jax.random.split(key)
        self.lin1 = eqx.nn.Linear(num_basis, out_dim, dtype=dtype, key=k1)
        self.lin2 = eqx.nn.Linear(out_dim, out_dim, dtype=dtype, key=k2)
        # Cast eqx.nn.Linear weights explicitly in case Equinox defaults float32
        self.lin1 = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.lin1
        )
        self.lin2 = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.lin2
        )

    def __call__(self, distance: Array) -> Array:
        """Map distances `(E,)` -> radial embeddings `(E, out_dim)`."""
        safe_d = jnp.maximum(distance, 1e-8)[..., None]
        norm_factor = math.sqrt(2.0 / self.cutoff)
        bessel = norm_factor * jnp.sin(self.freqs[None, :] * safe_d) / safe_d
        env = self.envelope(distance)[..., None]
        rbf = bessel * env

        def _mlp(v: Array) -> Array:
            return self.lin2(jax.nn.silu(self.lin1(v)))

        return jax.vmap(_mlp)(rbf) * env


def _build_s2_quadrature(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute Gauss-Legendre spherical grid transforms `(Y_to_grid, Y_from_grid)` on S^2.

    Uses `n_theta = 2 * lmax + 3` Gauss-Legendre polar nodes and `n_phi = 4 * (lmax + 1)`
    uniform azimuthal nodes so spherical harmonic integration up to degree `2 * lmax` is
    exact on the sphere (`Y_from_grid @ Y_to_grid = I_{(lmax+1)**2}`).
    """
    n_theta = 2 * lmax + 3
    n_phi = 4 * (lmax + 1)
    cos_t, w_t = np.polynomial.legendre.leggauss(n_theta)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t**2, 0.0))
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi

    # Grid Cartesian unit vectors in physical (x, y, z) coordinates
    tt_sin, pp = np.meshgrid(sin_t, phis, indexing="ij")
    tt_cos, _ = np.meshgrid(cos_t, phis, indexing="ij")
    ww, _ = np.meshgrid(w_t * w_phi, phis, indexing="ij")

    pts = np.stack([tt_sin * np.cos(pp), tt_sin * np.sin(pp), tt_cos], axis=-1).reshape(-1, 3)
    weights = ww.reshape(-1)  # sums to 4 * pi!

    # Note: component-normalized real spherical harmonics satisfy:
    # (1 / (4 * pi)) * integral_{S^2} Y_{lm}(u) Y_{l'm'}(u) dOmega = delta_{ll'} delta_{mm'}!
    y_to_grid = np.asarray(
        physical_spherical_harmonics(lmax, jnp.asarray(pts, dtype=jnp.float64), normalize=True),
        dtype=np.float64,
    )  # (G, D)
    y_from_grid = (y_to_grid * (weights[:, None] / (4.0 * np.pi))).T  # (D, G)
    return y_to_grid, y_from_grid


class EquivariantSwiGLUCore(eqx.Module):
    """Switchable EquiformerV3 nonlinearity core supporting `'strict'` and `'s2'` modes.

    Given `x_two` of shape `(..., 2 * C_hidden, 2, D)` and `extra_scalars` of shape
    `(..., (2 + 2 * (lmax + 1)) * C_hidden)`, returns activated `(..., C_hidden, 2, D)`.
    """

    lmax: int = eqx.field(static=True)
    c_hidden: int = eqx.field(static=True)
    mode: ActivationMode = eqx.field(static=True)
    gate_proj: Array  # (C_hidden, 2, lmax + 1) scale on inner-product invariants

    def __init__(
        self,
        lmax: int,
        c_hidden: int,
        mode: ActivationMode = "strict",
        *,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        if mode not in ("strict", "s2"):
            raise ValueError(f"Unsupported activation_mode={mode!r}; expected 'strict' or 's2'.")
        self.lmax = int(lmax)
        self.c_hidden = int(c_hidden)
        self.mode = mode
        self.gate_proj = jnp.full((c_hidden, 2, lmax + 1), 0.2, dtype=dtype)

    def __call__(self, x_two: Array, extra_scalars: Array) -> Array:
        c = self.c_hidden
        n_l = self.lmax + 1
        x1 = x_two[..., :c, :, :]
        x2 = x_two[..., c:, :, :]

        # Split extra_scalars into scalar SwiGLU (s1, s2) and per-(c, sigma, l) gate bias
        s1 = extra_scalars[..., :c]
        s2 = extra_scalars[..., c : 2 * c]
        gate_raw = extra_scalars[..., 2 * c :].reshape(*x1.shape[:-3], c, 2, n_l)
        scalar_swiglu = jax.nn.silu(s1) * s2

        l_map = _degree_index_map(self.lmax)

        if self.mode == "strict":
            # Exact O(3)-invariant degree-wise inner product <x1_{c,s,l}, x2_{c,s,l}> / sqrt(2l+1)
            invariants = []
            for l in range(n_l):
                sl = slice(l * l, (l + 1) * (l + 1))
                dot_l = jnp.sum(x1[..., sl] * x2[..., sl], axis=-1) / math.sqrt(2 * l + 1)
                invariants.append(dot_l)
            inv_tensor = jnp.stack(invariants, axis=-1)  # (..., C, 2, lmax + 1)
            gates = jax.nn.sigmoid(gate_raw + self.gate_proj * inv_tensor)  # (..., C, 2, lmax + 1)
            y = x1 * gates[..., l_map]
            # Merge scalar SwiGLU shortcut onto (sigma=+1, l=0) with 1/sqrt(2) variance preservation
            scale_rt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=x_two.dtype)
            merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
            return y.at[..., :, 0, 0].set(merged_0e)

        # Mode == "s2": EquiformerV3 SeparableGateS2Activation_SwiGLU_Merge on S^2 grid
        # with exact spatial inversion parity conservation!
        y_to_grid_np, y_from_grid_np = _build_s2_quadrature(self.lmax)
        y_to_grid = jnp.asarray(y_to_grid_np, dtype=x_two.dtype)  # (G, D)
        y_from_grid = jnp.asarray(y_from_grid_np, dtype=x_two.dtype)  # (D, G)

        g1 = jnp.einsum("gd,...csd->...csg", y_to_grid, x1)
        g2 = jnp.einsum("gd,...csd->...csg", y_to_grid, x2)

        g1_pos, g1_neg = g1[..., 0, :], g1[..., 1, :]
        g2_pos, g2_neg = g2[..., 0, :], g2[..., 1, :]

        # Parity-preserving S^2 nonlinear interaction:
        #   sigma_out = +1: SiLU(g1_+) * g2_+ + 0.5 * (g1_- * g2_-)  [even under u -> -u with sign]
        #   sigma_out = -1: SiLU(g1_+) * g2_-                        [odd under u -> -u with sign]
        act_pos = (jax.nn.silu(g1_pos) * g2_pos + 0.5 * (g1_neg * g2_neg)) * jnp.asarray(
            1.0 / math.sqrt(1.25), dtype=x_two.dtype
        )
        act_neg = jax.nn.silu(g1_pos) * g2_neg
        act_grid = jnp.stack([act_pos, act_neg], axis=-2)  # (..., C, 2, G)

        y_s2 = jnp.einsum("dg,...csg->...csd", y_from_grid, act_grid)
        gates = jax.nn.sigmoid(gate_raw)
        y = y_s2 * gates[..., l_map]
        scale_rt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=x_two.dtype)
        merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
        return y.at[..., :, 0, 0].set(merged_0e)


class GlobalVertexFFN(eqx.Module):
    """Global-frame O(3)-equivariant Feed-Forward Network for vertex features."""

    fc1: EquivariantChannelLinear
    act: EquivariantSwiGLUCore
    fc2: EquivariantChannelLinear

    def __init__(
        self,
        lmax: int,
        c_model: int,
        c_hidden: int,
        mode: ActivationMode = "strict",
        *,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2 = jax.random.split(key)
        extra_dim = (2 + 2 * (lmax + 1)) * c_hidden
        self.fc1 = EquivariantChannelLinear(
            lmax, c_model, 2 * c_hidden, extra_scalar_out=extra_dim, dtype=dtype, key=k1
        )
        self.act = EquivariantSwiGLUCore(lmax, c_hidden, mode=mode, dtype=dtype)
        self.fc2 = EquivariantChannelLinear(lmax, c_hidden, c_model, dtype=dtype, key=k2)

    def __call__(self, v: Array) -> Array:
        x_two, extra = self.fc1(v)
        h = self.act(x_two, extra)
        return self.fc2(h)


class LocalBondFFN(eqx.Module):
    """Bond-aligned local-coordinate O(2)-equivariant Feed-Forward Network for edges."""

    fc1: O2Linear
    rad_proj: eqx.nn.Linear
    act: EquivariantSwiGLUCore
    fc2: O2Linear

    def __init__(
        self,
        lmax: int,
        c_in: int,
        c_hidden: int,
        c_out: int,
        radial_dim: int,
        mode: ActivationMode = "strict",
        *,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        extra_dim = (2 + 2 * (lmax + 1)) * c_hidden
        self.fc1 = O2Linear(lmax, c_in, 2 * c_hidden, extra_m0_out=extra_dim, dtype=dtype, key=k1)
        self.rad_proj = eqx.nn.Linear(radial_dim, extra_dim, dtype=dtype, key=k2)
        self.rad_proj = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.rad_proj
        )
        self.act = EquivariantSwiGLUCore(lmax, c_hidden, mode=mode, dtype=dtype)
        self.fc2 = O2Linear(lmax, c_hidden, c_out, dtype=dtype, key=k3)

    def __call__(self, x_local: Array, radial_emb: Array) -> Array:
        x_two, extra = self.fc1(x_local)
        extra = extra + jax.vmap(self.rad_proj)(radial_emb)
        h = self.act(x_two, extra)
        return self.fc2(h)
