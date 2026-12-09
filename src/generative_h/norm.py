"""EquiformerV3 Merged Equivariant LayerNorm (`arXiv:2604.09130`).

Computes a single degree-balanced variance across all `(sigma, l, m)` components while
centering only the true `O(3)` invariant scalar `(sigma=+1, l=0)`. Preserves relative
magnitude ratios across angular degrees `l = 0..L_max` and maintains strict `O(3)` equivariance.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.so2_ops import _degree_index_map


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
        if self.centering:
            s_0e = x[..., :, 0, 0]
            mean_0e = jnp.mean(s_0e, axis=-1, keepdims=True)
            x = x.at[..., :, 0, 0].set(s_0e - mean_0e)

        bal = jnp.asarray(_degree_balance_weights(self.lmax), dtype=x.dtype)
        # Shared variance averaged across channels C and degree-balanced over (sigma, l, m)
        sq_weighted = (x * x) * bal
        shared_var = jnp.mean(jnp.sum(sq_weighted, axis=(-2, -1)), axis=-1)
        inv_rms = jax.lax.rsqrt(shared_var + jnp.asarray(self.eps, dtype=x.dtype))[
            ..., None, None, None
        ]

        x_norm = x * inv_rms
        l_map = _degree_index_map(self.lmax)
        gamma = self.affine_weight[:, :, l_map]  # (C, 2, D)
        y = x_norm * gamma
        if self.affine_bias_0e is not None:
            y = y.at[..., :, 0, 0].add(self.affine_bias_0e)
        return y


import jax  # noqa: E402
