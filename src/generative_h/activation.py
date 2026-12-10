"""Smooth cutoff envelopes, radial basis expansions, and dual-mode EquiformerV3 / Local-O(2)
activations without Python degree loops or scatter-update buffer copies.
"""

from __future__ import annotations

import functools
import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.so2_ops import (
    EquivariantChannelLinear,
    O2Linear,
    _build_j_basis_matrix,
    _degree_index_map,
    _scalar_00_mask,
)
from generative_h.symmetry import physical_spherical_harmonics

ActivationMode = Literal["strict", "s2"]


def smooth_leaky_relu(x: Array, negative_slope: float = 0.2) -> Array:
    """C^infty smooth LeakyReLU helper matching EquiformerV3 attention logits."""
    alpha = jnp.asarray(negative_slope, dtype=x.dtype)
    one = jnp.ones((), dtype=x.dtype)
    return alpha * x + (one - alpha) * jax.nn.softplus(x)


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
        self.freqs = jnp.arange(1, num_basis + 1, dtype=dtype) * (math.pi / cutoff)
        k1, k2 = jax.random.split(key)
        self.lin1 = eqx.nn.Linear(num_basis, out_dim, dtype=dtype, key=k1)
        self.lin2 = eqx.nn.Linear(out_dim, out_dim, dtype=dtype, key=k2)
        self.lin1 = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.lin1
        )
        self.lin2 = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.lin2
        )

    def __call__(self, distance: Array) -> Array:
        """Map distances `(E,)` -> radial embeddings `(E, out_dim)`."""
        safe_d = jnp.maximum(distance, jnp.asarray(1e-8, dtype=distance.dtype))[..., None]
        norm_factor = jnp.asarray(math.sqrt(2.0 / self.cutoff), dtype=distance.dtype)
        bessel = norm_factor * jnp.sin(self.freqs[None, :] * safe_d) / safe_d
        env = self.envelope(distance)[..., None]
        rbf = bessel * env
        # Vectorized dense matrix multiplications instead of per-edge vmap over eqx.nn.Linear
        h = jax.nn.silu(rbf @ self.lin1.weight.T + self.lin1.bias)
        out = h @ self.lin2.weight.T + self.lin2.bias
        return out * env


@functools.cache
def _degree_pool_matrix(lmax: int) -> np.ndarray:
    """Cached `(lmax + 1, (lmax + 1)**2)` matrix summing `m=-l..+l` weighted by `1/sqrt(2l+1)`."""
    d_sh = (lmax + 1) ** 2
    mat = np.zeros((lmax + 1, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        mat[l, l * l : (l + 1) * (l + 1)] = 1.0 / math.sqrt(2 * l + 1)
    return mat


@functools.cache
def _build_s2_quadrature(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute antipodally symmetric Gauss-Legendre spherical grid transforms on S^2."""
    n_theta = 2 * lmax + 3
    n_phi = 4 * (lmax + 1)
    cos_t, w_t = np.polynomial.legendre.leggauss(n_theta)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t**2, 0.0))
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi

    tt_sin, pp = np.meshgrid(sin_t, phis, indexing="ij")
    tt_cos, _ = np.meshgrid(cos_t, phis, indexing="ij")
    ww, _ = np.meshgrid(w_t * w_phi, phis, indexing="ij")

    pts = np.stack([tt_sin * np.cos(pp), tt_sin * np.sin(pp), tt_cos], axis=-1).reshape(-1, 3)
    weights = ww.reshape(-1)

    y_to_grid = np.asarray(
        physical_spherical_harmonics(lmax, jnp.asarray(pts, dtype=jnp.float64), normalize=True),
        dtype=np.float64,
    )
    y_from_grid = (y_to_grid * (weights[:, None] / (4.0 * np.pi))).T
    return y_to_grid, y_from_grid


class EquivariantSwiGLUCore(eqx.Module):
    """Fused loop-free & scatter-free EquiformerV3 nonlinearity (`'strict'` and `'s2'`).

    Note: In the J-aligned local O(2) frame (`is_local_frame=True`), `B_J` is orthogonal on
    each degree `l` (`<B_J x1, B_J x2>_l == <x1, x2>_l`), so `'strict'` inner-product invariants
    are invariant under `B_J`, while `'s2'` temporarily undoes `B_J` on `sigma = -1` before
    evaluating spherical harmonics on S^2 and reapplies `B_J` afterward.
    """

    lmax: int = eqx.field(static=True)
    c_hidden: int = eqx.field(static=True)
    mode: ActivationMode = eqx.field(static=True)
    is_local_frame: bool = eqx.field(static=True)
    gate_proj: Array  # (C_hidden, 2, lmax + 1)

    def __init__(
        self,
        lmax: int,
        c_hidden: int,
        mode: ActivationMode = "strict",
        *,
        is_local_frame: bool = False,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        if mode not in ("strict", "s2"):
            raise ValueError(f"Unsupported activation_mode={mode!r}; expected 'strict' or 's2'.")
        self.lmax = int(lmax)
        self.c_hidden = int(c_hidden)
        self.mode = mode
        self.is_local_frame = bool(is_local_frame)
        if mode == "s2":
            _build_s2_quadrature(self.lmax)
        self.gate_proj = jnp.full((c_hidden, 2, lmax + 1), 0.2, dtype=dtype)

    def __call__(self, x_two: Array, extra_scalars: Array) -> Array:
        c = self.c_hidden
        n_l = self.lmax + 1
        d_sh = n_l * n_l
        x1 = x_two[..., :c, :, :]
        x2 = x_two[..., c:, :, :]

        s1 = extra_scalars[..., :c]
        s2 = extra_scalars[..., c : 2 * c]
        gate_raw = extra_scalars[..., 2 * c :].reshape(*x1.shape[:-3], c, 2, n_l)
        scalar_swiglu = jax.nn.silu(s1) * s2

        l_map = _degree_index_map(self.lmax)
        mask_00 = jnp.asarray(_scalar_00_mask(d_sh), dtype=x_two.dtype)
        scale_rt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=x_two.dtype)

        if self.mode == "strict":
            pool_mat = jnp.asarray(_degree_pool_matrix(self.lmax), dtype=x_two.dtype)
            inv_tensor = jnp.einsum("ld,...csd->...csl", pool_mat, x1 * x2)
            gates = jax.nn.sigmoid(gate_raw + self.gate_proj * inv_tensor)
            y = x1 * gates[..., l_map]
            merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
            return y + (merged_0e - y[..., :, 0, 0])[..., None, None] * mask_00

        # Mode == "s2": S^2 quadrature activation
        if self.is_local_frame:
            b_j = jnp.asarray(_build_j_basis_matrix(self.lmax), dtype=x_two.dtype)
            x1_sh = jnp.stack(
                [x1[..., 0, :], jnp.einsum("ji,...cj->...ci", b_j, x1[..., 1, :])], axis=-2
            )
            x2_sh = jnp.stack(
                [x2[..., 0, :], jnp.einsum("ji,...cj->...ci", b_j, x2[..., 1, :])], axis=-2
            )
        else:
            x1_sh, x2_sh = x1, x2

        y_to_grid_np, y_from_grid_np = _build_s2_quadrature(self.lmax)
        y_to_grid = jnp.asarray(y_to_grid_np, dtype=x_two.dtype)
        y_from_grid = jnp.asarray(y_from_grid_np, dtype=x_two.dtype)

        g1 = jnp.einsum("gd,...csd->...csg", y_to_grid, x1_sh)
        g2 = jnp.einsum("gd,...csd->...csg", y_to_grid, x2_sh)

        g1_pos, g1_neg = g1[..., 0, :], g1[..., 1, :]
        g2_pos, g2_neg = g2[..., 0, :], g2[..., 1, :]

        act_pos = (jax.nn.silu(g1_pos) * g2_pos + 0.5 * (g1_neg * g2_neg)) * jnp.asarray(
            1.0 / math.sqrt(1.25), dtype=x_two.dtype
        )
        act_neg = jax.nn.silu(g1_pos) * g2_neg
        act_grid = jnp.stack([act_pos, act_neg], axis=-2)

        y_s2 = jnp.einsum("dg,...csg->...csd", y_from_grid, act_grid)
        if self.is_local_frame:
            b_j = jnp.asarray(_build_j_basis_matrix(self.lmax), dtype=x_two.dtype)
            y_s2 = jnp.stack(
                [y_s2[..., 0, :], jnp.einsum("ij,...cj->...ci", b_j, y_s2[..., 1, :])], axis=-2
            )

        gates = jax.nn.sigmoid(gate_raw)
        y = y_s2 * gates[..., l_map]
        merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
        return y + (merged_0e - y[..., :, 0, 0])[..., None, None] * mask_00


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
        self.act = EquivariantSwiGLUCore(
            lmax, c_hidden, mode=mode, is_local_frame=False, dtype=dtype
        )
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
        self.act = EquivariantSwiGLUCore(
            lmax, c_hidden, mode=mode, is_local_frame=True, dtype=dtype
        )
        self.fc2 = O2Linear(lmax, c_hidden, c_out, dtype=dtype, key=k3)

    def __call__(self, x_local: Array, radial_emb: Array) -> Array:
        x_two, extra = self.fc1(x_local)
        extra = extra + (radial_emb @ self.rad_proj.weight.T + self.rad_proj.bias)
        h = self.act(x_two, extra)
        return self.fc2(h)
