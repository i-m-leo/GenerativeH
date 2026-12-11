"""Smooth cutoff envelopes, radial basis expansions, and `O(2) x Z_2^T` parity-complete
equivariant nonlinearities (`arXiv:2608.16592v2` + `EquiformerV3`).

Includes:
  - Full-degree local `m = 0` nonlinearities (`SwiGLU` on reflection/time-even `0ee`, odd `tanh`
    gating on `0oe`, `0eo`, `0oo`, and bitwise-XOR `(q1*q2, t1*t2)` bilinear scalar products).
  - Global/local cross-time-parity bilinear coupling (`0eo` x `(t)` -> `(-t)`) when `n_sectors == 4`.
  - Antipodally symmetric `S^2` quadrature grid activation (`mode="s2"`) for both 2 and 4 sectors.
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
    IrrepRep,
    IrrepTuple,
    O2Linear,
    _active_cl_mask,
    _build_j_basis_matrix,
    _degree_index_map,
    _is_uniform_channels,
    _resolve_channels_tuple,
    _scalar_00_mask,
)
from generative_h.symmetry import physical_spherical_harmonics

ActivationMode = Literal["strict", "s2"]


def smooth_leaky_relu(x: Array, negative_slope: float = 0.2) -> Array:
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
        safe_d = jnp.maximum(distance, jnp.asarray(1e-8, dtype=distance.dtype))[..., None]
        norm_factor = jnp.asarray(math.sqrt(2.0 / self.cutoff), dtype=distance.dtype)
        bessel = norm_factor * jnp.sin(self.freqs[None, :] * safe_d) / safe_d
        env = self.envelope(distance)[..., None]
        rbf = bessel * env
        h = jax.nn.silu(rbf @ self.lin1.weight.T + self.lin1.bias)
        out = h @ self.lin2.weight.T + self.lin2.bias
        return out * env


@functools.cache
def _degree_pool_matrix(lmax: int) -> np.ndarray:
    d_sh = (lmax + 1) ** 2
    mat = np.zeros((lmax + 1, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        mat[l, l * l : (l + 1) * (l + 1)] = 1.0 / math.sqrt(2 * l + 1)
    return mat


@functools.cache
def _m0_embed_matrix(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(m0_idx, m0_to_d)` where `m0_to_d` has shape `(lmax + 1, (lmax + 1)**2)`."""
    d_sh = (lmax + 1) ** 2
    m0_idx = np.array([l * l + l for l in range(lmax + 1)], dtype=np.int32)
    m0_to_d = np.zeros((lmax + 1, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        m0_to_d[l, l * l + l] = 1.0
    return m0_idx, m0_to_d


@functools.cache
def _xor_coupling_tensor(n_sectors: int) -> np.ndarray:
    """Parity multiplication tensor `X[s1, s2, s_out] = 1` iff `(s1 ^ s2) == s_out`."""
    mat = np.zeros((n_sectors, n_sectors, n_sectors), dtype=np.float64)
    for s1 in range(n_sectors):
        for s2 in range(n_sectors):
            mat[s1, s2, s1 ^ s2] = 1.0 / float(n_sectors)
    return mat


@functools.cache
def _build_s2_quadrature(lmax: int) -> tuple[np.ndarray, np.ndarray]:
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
    """Parity- and time-reversal-complete nonlinearity (`'strict'` and `'s2'`, `n_sectors in {2, 4}`)."""

    lmax: int = eqx.field(static=True)
    c_hidden: int = eqx.field(static=True)
    c_hidden_by_l: tuple[int, ...] = eqx.field(static=True)
    is_uniform: bool = eqx.field(static=True)
    n_sectors: int = eqx.field(static=True)
    mode: ActivationMode = eqx.field(static=True)
    is_local_frame: bool = eqx.field(static=True)

    gate_proj: Array  # (C_hidden, n_sectors, lmax + 1)
    local_m0_scale: Array | None  # (C_hidden, n_sectors, lmax + 1) when is_local_frame=True
    time_cross_scale: Array | None  # (C_hidden,) when n_sectors == 4

    def __init__(
        self,
        lmax: int,
        c_hidden: int,
        mode: ActivationMode = "strict",
        *,
        c_hidden_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        is_local_frame: bool = False,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        if mode not in ("strict", "s2"):
            raise ValueError(f"Unsupported activation_mode={mode!r}; expected 'strict' or 's2'.")
        self.lmax = int(lmax)
        h_by_l = _resolve_channels_tuple(c_hidden_by_l, c_hidden, self.lmax)
        self.c_hidden_by_l = h_by_l
        self.c_hidden = max(h_by_l)
        self.is_uniform = _is_uniform_channels(h_by_l, self.c_hidden)
        self.n_sectors = int(n_sectors)
        self.mode = mode
        self.is_local_frame = bool(is_local_frame)
        if mode == "s2":
            _build_s2_quadrature(self.lmax)

        self.gate_proj = jnp.full((self.c_hidden, n_sectors, lmax + 1), 0.2, dtype=dtype)
        self.local_m0_scale = (
            jnp.full((self.c_hidden, n_sectors, lmax + 1), 0.25, dtype=dtype)
            if is_local_frame
            else None
        )
        self.time_cross_scale = (
            jnp.full((self.c_hidden,), 0.25, dtype=dtype) if n_sectors == 4 else None
        )

    def _local_m0_enhancement(self, x1: Array, x2: Array) -> Array:
        """Local O(2) x Z_2^T `m = 0` full-degree nonlinearity (`arXiv:2608.16592v2` Fig. 2b & Table 1).

        - `sector 0 (0ee)` across `l = 0..lmax`: `SiLU(m0_1) * m0_2`.
        - `sectors s > 0 (0oe, 0eo, 0oo)`: odd `tanh(m0_1) * sigmoid(m0_2_0ee)`.
        - Exact bitwise-XOR bilinear parity product `sum_{s1 ^ s2 == s_out} m0_1[s1] * m0_2[s2]`.
        """
        assert self.local_m0_scale is not None
        m0_idx, m0_to_d_np = _m0_embed_matrix(self.lmax)
        m0_1 = x1[..., m0_idx]  # (..., C, n_sectors, lmax + 1)
        m0_2 = x2[..., m0_idx]

        even_act = jax.nn.silu(m0_1[..., 0:1, :]) * m0_2[..., 0:1, :]
        gate_0ee = jax.nn.sigmoid(m0_2[..., 0:1, :])
        odd_act = jnp.tanh(m0_1[..., 1:, :]) * gate_0ee
        label_preserving = jnp.concatenate([even_act, odd_act], axis=-2)

        xor_t = jnp.asarray(_xor_coupling_tensor(self.n_sectors), dtype=x1.dtype)
        bilinear = jnp.einsum("...cal,...cbl,abs->...csl", m0_1, m0_2, xor_t)

        m0_out = (label_preserving + bilinear) * self.local_m0_scale
        m0_to_d = jnp.asarray(m0_to_d_np, dtype=x1.dtype)
        return jnp.einsum("...csl,ld->...csd", m0_out, m0_to_d)

    def _call_tuple_strict(self, x_two: IrrepTuple, extra_scalars: Array) -> IrrepTuple:
        c = self.c_hidden
        n_l = self.lmax + 1
        dtype = x_two[0].dtype
        c0 = self.c_hidden_by_l[0]
        s1 = extra_scalars[..., :c0]
        s2 = extra_scalars[..., c : c + c0]
        gate_raw = extra_scalars[..., 2 * c :].reshape(*x_two[0].shape[:-3], c, self.n_sectors, n_l)
        scalar_swiglu = jax.nn.silu(s1) * s2
        scale_rt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=dtype)
        xor_t = (
            jnp.asarray(_xor_coupling_tensor(self.n_sectors), dtype=dtype)
            if (self.is_local_frame and self.local_m0_scale is not None)
            else None
        )
        s_0eo = (
            jnp.tanh(x_two[0][..., c0:, 2, 0]) * self.time_cross_scale[:c0]
            if (self.n_sectors == 4 and self.time_cross_scale is not None)
            else None
        )
        t_perm = jnp.array([2, 3, 0, 1]) if self.n_sectors == 4 else None

        y_list: list[Array] = []
        for l, c_l in enumerate(self.c_hidden_by_l):
            x1_l = x_two[l][..., :c_l, :, :]
            x2_l = x_two[l][..., c_l:, :, :]
            inv_0ee_l = jnp.sum(x1_l * x2_l, axis=-1)  # (..., c_l, n_sectors)
            if self.n_sectors == 4:
                t_shared = 0.5 * (inv_0ee_l[..., :2] + inv_0ee_l[..., 2:4])
                inv_eff_l = inv_0ee_l + jnp.concatenate([t_shared, t_shared], axis=-1)
            else:
                inv_eff_l = inv_0ee_l

            gates_l = jax.nn.sigmoid(
                gate_raw[..., :c_l, :, l] + self.gate_proj[:c_l, :, l] * inv_eff_l
            )
            y_l = x1_l * gates_l[..., None]

            if xor_t is not None and self.local_m0_scale is not None:
                m0_1 = x1_l[..., :, :, l]
                m0_2 = x2_l[..., :, :, l]
                even_act = jax.nn.silu(m0_1[..., 0:1]) * m0_2[..., 0:1]
                gate_0ee = jax.nn.sigmoid(m0_2[..., 0:1])
                odd_act = jnp.tanh(m0_1[..., 1:]) * gate_0ee
                label_pres = jnp.concatenate([even_act, odd_act], axis=-1)
                bilinear = jnp.einsum("...ca,...cb,abs->...cs", m0_1, m0_2, xor_t)
                m0_add = (label_pres + bilinear) * self.local_m0_scale[:c_l, :, l]
                y_l = y_l.at[..., :, :, l].add(m0_add)

            if s_0eo is not None and t_perm is not None:
                y_l = y_l + s_0eo[..., :c_l, None, None] * x1_l[..., t_perm, :]

            if l == 0:
                merged_0e = (y_l[..., :, 0, 0] + scalar_swiglu) * scale_rt2
                y_l = y_l.at[..., :, 0, 0].set(merged_0e)

            y_list.append(y_l)
        return tuple(y_list)

    def __call__(self, x_two: IrrepRep, extra_scalars: Array) -> IrrepRep:
        if isinstance(x_two, tuple):
            if self.mode == "strict":
                return self._call_tuple_strict(x_two, extra_scalars)
            # S^2 quadrature fallback for tuple inputs
            d_sh = (self.lmax + 1) ** 2
            batch_shape = x_two[0].shape[:-3]
            packed = jnp.zeros((*batch_shape, 2 * self.c_hidden, self.n_sectors, d_sh), dtype=x_two[0].dtype)
            for l, c_l in enumerate(self.c_hidden_by_l):
                s0, s1 = l * l, (l + 1) * (l + 1)
                packed = packed.at[..., :c_l, :, s0:s1].set(x_two[l][..., :c_l, :, :])
                packed = packed.at[..., self.c_hidden : self.c_hidden + c_l, :, s0:s1].set(
                    x_two[l][..., c_l:, :, :]
                )
            y_arr = self.__call__(packed, extra_scalars)
            assert not isinstance(y_arr, tuple)
            return tuple(
                y_arr[..., :c_l, :, l * l : (l + 1) * (l + 1)]
                for l, c_l in enumerate(self.c_hidden_by_l)
            )

        c = self.c_hidden
        n_l = self.lmax + 1
        d_sh = n_l * n_l
        if self.is_uniform:
            x1 = x_two[..., :c, :, :]
            x2 = x_two[..., c:, :, :]
        else:
            batch_shape = x_two.shape[:-3]
            x1 = jnp.zeros((*batch_shape, c, self.n_sectors, d_sh), dtype=x_two.dtype)
            x2 = jnp.zeros((*batch_shape, c, self.n_sectors, d_sh), dtype=x_two.dtype)
            for l, c_l in enumerate(self.c_hidden_by_l):
                s0, s1 = l * l, (l + 1) * (l + 1)
                x1 = x1.at[..., :c_l, :, s0:s1].set(x_two[..., :c_l, :, s0:s1])
                x2 = x2.at[..., :c_l, :, s0:s1].set(x_two[..., c_l : 2 * c_l, :, s0:s1])

        s1 = extra_scalars[..., :c]
        s2 = extra_scalars[..., c : 2 * c]
        gate_raw = extra_scalars[..., 2 * c :].reshape(*x1.shape[:-3], c, self.n_sectors, n_l)
        scalar_swiglu = jax.nn.silu(s1) * s2

        l_map = _degree_index_map(self.lmax)
        mask_00 = jnp.asarray(_scalar_00_mask(d_sh, self.n_sectors), dtype=x_two.dtype)
        scale_rt2 = jnp.asarray(1.0 / math.sqrt(2.0), dtype=x_two.dtype)

        if self.mode == "strict":
            pool_mat = jnp.asarray(_degree_pool_matrix(self.lmax), dtype=x_two.dtype)
            # Self-sector dot products <x1_s, x2_s>_l have q^2 = +1 and t^2 = +1 -> pure 0ee!
            inv_0ee = jnp.einsum("ld,...csd->...csl", pool_mat, x1 * x2)
            if self.n_sectors == 4:
                # Pool 0ee invariants across both t=+1 and t=-1 so magnetic order modulates all gates
                t_shared = 0.5 * (inv_0ee[..., :2, :] + inv_0ee[..., 2:4, :])
                inv_eff = inv_0ee + jnp.concatenate([t_shared, t_shared], axis=-2)
            else:
                inv_eff = inv_0ee

            gates = jax.nn.sigmoid(gate_raw + self.gate_proj * inv_eff)
            y = x1 * gates[..., l_map]

            if self.is_local_frame and self.local_m0_scale is not None:
                y = y + self._local_m0_enhancement(x1, x2)

            if self.n_sectors == 4 and self.time_cross_scale is not None:
                # Exact O(3) x Z_2^T cross-time-parity coupling via 0eo scalar (sector 2, l=0, m=0)
                s_0eo = jnp.tanh(x2[..., :, 2, 0]) * self.time_cross_scale  # (..., C)
                x1_tflip = x1[..., :, jnp.array([2, 3, 0, 1]), :]
                y = y + s_0eo[..., None, None] * x1_tflip

            merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
            y = y + (merged_0e - y[..., :, 0, 0])[..., None, None] * mask_00
            if not self.is_uniform:
                y = y * jnp.asarray(_active_cl_mask(self.c_hidden_by_l, self.lmax), dtype=y.dtype)
            return y

        # Mode == "s2": S^2 quadrature activation supporting n_sectors in {2, 4}
        if self.is_local_frame:
            b_j = jnp.asarray(_build_j_basis_matrix(self.lmax), dtype=x_two.dtype)

            def _undo_j(arr: Array) -> Array:
                odd_q = jnp.einsum("ji,...csj->...csi", b_j, arr[..., 1::2, :])
                if self.n_sectors == 2:
                    return jnp.stack([arr[..., 0, :], odd_q[..., 0, :]], axis=-2)
                return jnp.stack(
                    [arr[..., 0, :], odd_q[..., 0, :], arr[..., 2, :], odd_q[..., 1, :]], axis=-2
                )

            x1_sh, x2_sh = _undo_j(x1), _undo_j(x2)
        else:
            x1_sh, x2_sh = x1, x2

        y_to_grid_np, y_from_grid_np = _build_s2_quadrature(self.lmax)
        y_to_grid = jnp.asarray(y_to_grid_np, dtype=x_two.dtype)
        y_from_grid = jnp.asarray(y_from_grid_np, dtype=x_two.dtype)

        g1 = jnp.einsum("gd,...csd->...csg", y_to_grid, x1_sh)
        g2 = jnp.einsum("gd,...csd->...csg", y_to_grid, x2_sh)

        c125 = jnp.asarray(1.0 / math.sqrt(1.25), dtype=x_two.dtype)
        act_0 = (
            jax.nn.silu(g1[..., 0, :]) * g2[..., 0, :] + 0.5 * (g1[..., 1, :] * g2[..., 1, :])
        ) * c125
        act_1 = jax.nn.silu(g1[..., 0, :]) * g2[..., 1, :]
        if self.n_sectors == 4:
            # Add magnetic t=-1 * t=-1 -> t=+1 and t=+1 * t=-1 -> t=-1 on S^2
            act_0 = (
                act_0 + 0.5 * (g1[..., 2, :] * g2[..., 2, :] + g1[..., 3, :] * g2[..., 3, :]) * c125
            )
            act_1 = act_1 + 0.5 * (g1[..., 2, :] * g2[..., 3, :] + g1[..., 3, :] * g2[..., 2, :])
            act_2 = jax.nn.silu(g1[..., 0, :]) * g2[..., 2, :] + 0.5 * (
                g1[..., 1, :] * g2[..., 3, :]
            )
            act_3 = jax.nn.silu(g1[..., 0, :]) * g2[..., 3, :] + 0.5 * (
                g1[..., 1, :] * g2[..., 2, :]
            )
            act_grid = jnp.stack([act_0, act_1, act_2, act_3], axis=-2)
        else:
            act_grid = jnp.stack([act_0, act_1], axis=-2)

        y_s2 = jnp.einsum("dg,...csg->...csd", y_from_grid, act_grid)
        if self.is_local_frame:
            b_j = jnp.asarray(_build_j_basis_matrix(self.lmax), dtype=x_two.dtype)
            odd_q = jnp.einsum("ij,...csj->...csi", b_j, y_s2[..., 1::2, :])
            if self.n_sectors == 2:
                y_s2 = jnp.stack([y_s2[..., 0, :], odd_q[..., 0, :]], axis=-2)
            else:
                y_s2 = jnp.stack(
                    [y_s2[..., 0, :], odd_q[..., 0, :], y_s2[..., 2, :], odd_q[..., 1, :]], axis=-2
                )

        gates = jax.nn.sigmoid(gate_raw)
        y = y_s2 * gates[..., l_map]
        merged_0e = (y[..., :, 0, 0] + scalar_swiglu) * scale_rt2
        return y + (merged_0e - y[..., :, 0, 0])[..., None, None] * mask_00


class GlobalVertexFFN(eqx.Module):
    """Global-frame `O(3) x Z_2^T`-equivariant Feed-Forward Network for vertex features."""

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
        channels_by_l: tuple[int, ...] | None = None,
        c_hidden_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2 = jax.random.split(key)
        c_by_l = _resolve_channels_tuple(channels_by_l, c_model, lmax)
        h_by_l = _resolve_channels_tuple(c_hidden_by_l, c_hidden, lmax)
        h_max = max(h_by_l)
        extra_dim = (2 + n_sectors * (lmax + 1)) * h_max
        self.fc1 = EquivariantChannelLinear(
            lmax,
            max(c_by_l),
            2 * h_max,
            c_in_by_l=c_by_l,
            c_out_by_l=tuple(2 * h for h in h_by_l),
            extra_scalar_out=extra_dim,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k1,
        )
        self.act = EquivariantSwiGLUCore(
            lmax,
            h_max,
            mode=mode,
            c_hidden_by_l=h_by_l,
            n_sectors=n_sectors,
            is_local_frame=False,
            dtype=dtype,
        )
        self.fc2 = EquivariantChannelLinear(
            lmax,
            h_max,
            max(c_by_l),
            c_in_by_l=h_by_l,
            c_out_by_l=c_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k2,
        )

    def __call__(self, v: IrrepRep) -> IrrepRep:
        x_two, extra = self.fc1(v)
        h = self.act(x_two, extra)
        return self.fc2(h)


class LocalBondFFN(eqx.Module):
    """Bond-aligned local-coordinate `O(2) x Z_2^T`-equivariant Feed-Forward Network for edges."""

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
        c_in_by_l: tuple[int, ...] | None = None,
        c_hidden_by_l: tuple[int, ...] | None = None,
        c_out_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        in_by_l = _resolve_channels_tuple(c_in_by_l, c_in, lmax)
        h_by_l = _resolve_channels_tuple(c_hidden_by_l, c_hidden, lmax)
        out_by_l = _resolve_channels_tuple(c_out_by_l, c_out, lmax)
        h_max = max(h_by_l)
        extra_dim = (2 + n_sectors * (lmax + 1)) * h_max
        self.fc1 = O2Linear(
            lmax,
            max(in_by_l),
            2 * h_max,
            c_in_by_l=in_by_l,
            c_out_by_l=tuple(2 * h for h in h_by_l),
            extra_m0_out=extra_dim,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k1,
        )
        self.rad_proj = eqx.nn.Linear(radial_dim, extra_dim, dtype=dtype, key=k2)
        self.rad_proj = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.rad_proj
        )
        self.act = EquivariantSwiGLUCore(
            lmax,
            h_max,
            mode=mode,
            c_hidden_by_l=h_by_l,
            n_sectors=n_sectors,
            is_local_frame=True,
            dtype=dtype,
        )
        self.fc2 = O2Linear(
            lmax,
            h_max,
            max(out_by_l),
            c_in_by_l=h_by_l,
            c_out_by_l=out_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k3,
        )

    def __call__(self, x_local: IrrepRep, radial_emb: Array) -> IrrepRep:
        x_two, extra = self.fc1(x_local)
        extra = extra + (radial_emb @ self.rad_proj.weight.T + self.rad_proj.bias)
        h = self.act(x_two, extra)
        return self.fc2(h)
