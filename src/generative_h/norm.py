"""EquiformerV3 Merged Equivariant LayerNorm (`arXiv:2604.09130`) without scatter-copy updates."""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.so2_ops import _degree_index_map, _scalar_00_mask


@functools.cache
def _degree_balance_weights(lmax: int) -> np.ndarray:
    """Return `(1, 2, (lmax+1)**2)` degree-balanced weights summing to `1.0` over `(2, D)`."""
    d_sh = (lmax + 1) ** 2
    w = np.zeros((1, 2, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        val = 1.0 / (2.0 * (lmax + 1) * (2 * l + 1))
        w[:, :, l * l : (l + 1) * (l + 1)] = val
    return w


class EquivariantMergeLayerNorm(eqx.Module):
    """EquiformerV3 Merged LayerNorm for `(..., C, 2, (lmax+1)**2)` equivariant tensors."""

    lmax: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    centering: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    affine_weight: Array  # (channels, 2, lmax + 1)
    affine_bias_0e: Array | None  # (channels,)

    def __init__(
        self,
        lmax: int,
        channels: int,
        *,
        centering: bool = True,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        self.lmax = int(lmax)
        self.channels = int(channels)
        self.centering = bool(centering)
        self.eps = float(eps)
        self.affine_weight = jnp.ones((channels, 2, lmax + 1), dtype=dtype)
        self.affine_bias_0e = jnp.zeros((channels,), dtype=dtype) if centering else None

    def __call__(self, x: Array) -> Array:
        """Normalize `(..., C, 2, (lmax+1)**2)` with shared degree-balanced RMS."""
        d_sh = (self.lmax + 1) ** 2
        mask_00 = jnp.asarray(_scalar_00_mask(d_sh), dtype=x.dtype)
        if self.centering:
            mean_0e = jnp.mean(x[..., :, 0, 0], axis=-1, keepdims=True)  # (..., 1)
            x = x - mean_0e[..., None, None] * mask_00

        bal = jnp.asarray(_degree_balance_weights(self.lmax), dtype=x.dtype)
        sq_weighted = (x * x) * bal
        shared_var = jnp.mean(jnp.sum(sq_weighted, axis=(-2, -1)), axis=-1)
        inv_rms = jax.lax.rsqrt(shared_var + jnp.asarray(self.eps, dtype=x.dtype))[
            ..., None, None, None
        ]

        l_map = _degree_index_map(self.lmax)
        gamma = self.affine_weight[:, :, l_map]
        y = (x * inv_rms) * gamma
        if self.affine_bias_0e is not None:
            y = y + self.affine_bias_0e[:, None, None] * mask_00
        return y
