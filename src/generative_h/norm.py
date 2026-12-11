"""EquiformerV3 Merged Equivariant LayerNorm extended to `O(3) x Z_2^T` (`n_sectors in {2, 4}`)."""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.so2_ops import (
    IrrepRep,
    _active_cl_mask,
    _degree_index_map,
    _is_uniform_channels,
    _resolve_channels_tuple,
    _scalar_00_mask,
)


@functools.cache
def _degree_balance_weights(lmax: int, n_sectors: int = 2) -> np.ndarray:
    """Return `(1, n_sectors, (lmax+1)**2)` degree-balanced weights summing to `1.0`."""
    d_sh = (lmax + 1) ** 2
    w = np.zeros((1, n_sectors, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        val = 1.0 / (float(n_sectors) * (lmax + 1) * (2 * l + 1))
        w[:, :, l * l : (l + 1) * (l + 1)] = val
    return w


@functools.cache
def _degree_balance_weights_flex(
    lmax: int, channels_by_l: tuple[int, ...], n_sectors: int = 2
) -> np.ndarray:
    """Return `(C_max, n_sectors, (lmax+1)**2)` degree-balanced weights summing to `1.0`."""
    c_max = max(channels_by_l)
    d_sh = (lmax + 1) ** 2
    w = np.zeros((c_max, n_sectors, d_sh), dtype=np.float64)
    for l, c_l in enumerate(channels_by_l):
        val = 1.0 / (float(c_l) * float(n_sectors) * (lmax + 1) * (2 * l + 1))
        w[:c_l, :, l * l : (l + 1) * (l + 1)] = val
    return w


class EquivariantMergeLayerNorm(eqx.Module):
    """EquiformerV3 Merged LayerNorm for `(..., C, n_sectors, (lmax+1)**2)` equivariant tensors.

    Centers and biases strictly the `0ee` scalar `(sector=0, l=0, m=0)` while normalizing all
    `(sector, l, m)` components with a single shared `0ee` degree-balanced RMS factor.
    """

    lmax: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    channels_by_l: tuple[int, ...] = eqx.field(static=True)
    is_uniform: bool = eqx.field(static=True)
    n_sectors: int = eqx.field(static=True)
    centering: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    affine_weight: Array  # (channels, n_sectors, lmax + 1)
    affine_bias_0e: Array | None  # (channels,)

    def __init__(
        self,
        lmax: int,
        channels: int,
        *,
        channels_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        centering: bool = True,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        self.lmax = int(lmax)
        c_by_l = _resolve_channels_tuple(channels_by_l, channels, self.lmax)
        self.channels_by_l = c_by_l
        self.channels = max(c_by_l)
        self.is_uniform = _is_uniform_channels(c_by_l, self.channels)
        self.n_sectors = int(n_sectors)
        self.centering = bool(centering)
        self.eps = float(eps)
        self.affine_weight = jnp.ones((self.channels, n_sectors, lmax + 1), dtype=dtype)
        self.affine_bias_0e = jnp.zeros((self.channels,), dtype=dtype) if centering else None

    def __call__(self, x: IrrepRep) -> IrrepRep:
        if isinstance(x, tuple):
            x_list = list(x)
            if self.centering:
                mean_0e = jnp.mean(x_list[0][..., :, 0, 0], axis=-1, keepdims=True)
                x_list[0] = x_list[0].at[..., :, 0, 0].add(-mean_0e)

            shared_var = jnp.zeros(x_list[0].shape[:-3], dtype=x_list[0].dtype)
            for l, x_l in enumerate(x_list):
                denom = float(self.n_sectors * (self.lmax + 1) * (2 * l + 1))
                shared_var = shared_var + jnp.mean(jnp.sum(x_l * x_l, axis=(-2, -1)), axis=-1) / denom

            inv_rms = jax.lax.rsqrt(shared_var + jnp.asarray(self.eps, dtype=x_list[0].dtype))[
                ..., None, None, None
            ]
            y_list = []
            for l, x_l in enumerate(x_list):
                c_l = x_l.shape[-3]
                gamma_l = self.affine_weight[:c_l, :, l][:, :, None]
                y_l = (x_l * inv_rms) * gamma_l
                if l == 0 and self.affine_bias_0e is not None:
                    y_l = y_l.at[..., :, 0, 0].add(self.affine_bias_0e[:c_l])
                y_list.append(y_l)
            return tuple(y_list)

        d_sh = (self.lmax + 1) ** 2
        mask_00 = jnp.asarray(_scalar_00_mask(d_sh, self.n_sectors), dtype=x.dtype)
        c0 = self.channels_by_l[0]
        if self.centering:
            if self.is_uniform or c0 == self.channels:
                mean_0e = jnp.mean(x[..., :, 0, 0], axis=-1, keepdims=True)
                x = x - mean_0e[..., None, None] * mask_00
            else:
                mean_0e = jnp.mean(x[..., :c0, 0, 0], axis=-1, keepdims=True)
                x = x.at[..., :c0, 0, 0].add(-mean_0e)

        if self.is_uniform:
            bal = jnp.asarray(_degree_balance_weights(self.lmax, self.n_sectors), dtype=x.dtype)
            sq_weighted = (x * x) * bal
            shared_var = jnp.mean(jnp.sum(sq_weighted, axis=(-2, -1)), axis=-1)
        else:
            bal = jnp.asarray(
                _degree_balance_weights_flex(self.lmax, self.channels_by_l, self.n_sectors),
                dtype=x.dtype,
            )
            sq_weighted = (x * x) * bal
            shared_var = jnp.sum(sq_weighted, axis=(-3, -2, -1))

        inv_rms = jax.lax.rsqrt(shared_var + jnp.asarray(self.eps, dtype=x.dtype))[
            ..., None, None, None
        ]

        l_map = _degree_index_map(self.lmax)
        gamma = self.affine_weight[:, :, l_map]
        y = (x * inv_rms) * gamma
        if self.affine_bias_0e is not None:
            if self.is_uniform or c0 == self.channels:
                y = y + self.affine_bias_0e[:, None, None] * mask_00
            else:
                y = y.at[..., :c0, 0, 0].add(self.affine_bias_0e[:c0])
        if not self.is_uniform:
            y = y * jnp.asarray(_active_cl_mask(self.channels_by_l, self.lmax), dtype=x.dtype)
        return y
