"""O(2)/SO(2) bond-aligned local coordinate transformations and equivariant linear layers.

Implements parity-complete local O(2) frame transformations (Xu & Xie, `arXiv:2608.16592v2`;
DeepH-2, `arXiv:2401.17015`; EquiformerV3, `arXiv:2604.09130`). By absorbing the orthogonal
`J = [[0, -1], [1, 0]]` change of basis on unnatural-parity (`sigma = p*(-1)^l = -1, m > 0`)
components directly into the precomputed local-frame Wigner-D matrices `D_o2` of shape
`(E, 2, D, D)`, both `sigma = +1` and `sigma = -1` share the identical 2D O(2) representation
`(m, 0)` for every `m > 0`. Consequently, each `m > 0` order requires only a SINGLE fused real
matrix multiplication (GEMM) and a single static index gather with zero scatter-update copies.
"""

from __future__ import annotations

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.symmetry import physical_wigner_d_per_degree


@functools.cache
def _degree_index_map(lmax: int) -> np.ndarray:
    """Map flat SH component `0..(lmax+1)**2 - 1` -> degree `l in 0..lmax`."""
    out = np.zeros(((lmax + 1) ** 2,), dtype=np.int32)
    for l in range(lmax + 1):
        out[l * l : (l + 1) * (l + 1)] = l
    return out


@functools.cache
def _scalar_00_mask(d_sh: int) -> np.ndarray:
    """Static `(1, 2, d_sh)` mask selecting `(sigma=+1, l=0, m=0)` without `.at[].set()`."""
    mask = np.zeros((1, 2, d_sh), dtype=np.float64)
    mask[0, 0, 0] = 1.0
    return mask


@functools.cache
def _build_j_basis_matrix(lmax: int) -> np.ndarray:
    """Orthogonal `(D, D)` basis change `B_J` applying `J = [[0, -1], [1, 0]]` to `(+m, -m)`.

    Satisfies `B_J @ (-F) @ B_J.T = F` for `F = diag(1, -1)` and `B_J @ R_m(theta) @ B_J.T = R_m(theta)`,
    aligning reflection-odd (`sigma = -1`) `m > 0` channels with natural-parity (`sigma = +1`)
    channels inside the local O(2) frame (`arXiv:2608.16592v2`, Eq. 7 & Appendix F).
    """
    d_sh = (lmax + 1) ** 2
    b_j = np.zeros((d_sh, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        b_j[l * l + l, l * l + l] = 1.0  # m = 0 unchanged
        for m in range(1, l + 1):
            idx_pos = l * l + l + m
            idx_neg = l * l + l - m
            # (h'_+m, h'_-m) = (-h_-m, +h_+m)
            b_j[idx_pos, idx_neg] = -1.0
            b_j[idx_neg, idx_pos] = 1.0
    return b_j


@functools.cache
def _o2_packing_tables(
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...], np.ndarray]:
    """Precompute flat `(2 * D)` gather indices for `m=0` / `m>0` and single-gather inverse permutation."""
    d_sh = (lmax + 1) ** 2
    m0_pos_sd = np.array([0 * d_sh + (l * l + l) for l in range(lmax + 1)], dtype=np.int32)
    m0_neg_sd = np.array([1 * d_sh + (l * l + l) for l in range(lmax + 1)], dtype=np.int32)

    pair_sd_list: list[np.ndarray] = []
    packed_chunks = [m0_pos_sd, m0_neg_sd]
    for m in range(1, lmax + 1):
        pos_sd = np.array(
            [s * d_sh + (l * l + l + m) for s in (0, 1) for l in range(m, lmax + 1)],
            dtype=np.int32,
        )
        neg_sd = np.array(
            [s * d_sh + (l * l + l - m) for s in (0, 1) for l in range(m, lmax + 1)],
            dtype=np.int32,
        )
        pair_sd = np.stack([pos_sd, neg_sd], axis=0)  # (2_pm, 2 * n_l)
        pair_sd_list.append(pair_sd)
        packed_chunks.append(pair_sd.reshape(-1))

    packed_order = np.concatenate(packed_chunks, axis=0)
    inv_perm = np.argsort(packed_order).astype(np.int32)
    return m0_pos_sd, m0_neg_sd, tuple(pair_sd_list), inv_perm


def build_local_bond_frames(edge_vec: Array) -> Array:
    """Construct right-handed SO(3) rotation matrices aligning `edge_vec` with local `z'=[0,0,1]`."""
    norm = jnp.maximum(jnp.linalg.norm(edge_vec, axis=-1, keepdims=True), 1e-12)
    z_p = edge_vec / norm

    ref1 = jnp.array([0.0, 0.0, 1.0], dtype=edge_vec.dtype)
    ref2 = jnp.array([0.0, 1.0, 0.0], dtype=edge_vec.dtype)
    use_ref1 = jnp.abs(z_p[..., 2:3]) < 0.9
    ref = jnp.where(use_ref1, ref1, ref2)

    x_raw = jnp.cross(ref, z_p)
    x_norm = jnp.maximum(jnp.linalg.norm(x_raw, axis=-1, keepdims=True), 1e-12)
    x_p = x_raw / x_norm
    y_p = jnp.cross(z_p, x_p)

    return jnp.stack([x_p, y_p, z_p], axis=-2)


def compute_bond_wigner_d(edge_vec: Array, lmax: int) -> Array:
    """Compute `(E, 2, D, D)` J-absorbed physical Wigner-D matrices into local O(2) bond frames.

    Sector `0` (`sigma = +1`) uses `D_pos = D(R_loc)`; sector `1` (`sigma = -1`) uses
    `D_neg = B_J @ D(R_loc)` so both sectors share identical reflection action `F = diag(1, -1)`
    for all `m > 0` inside the local frame.
    """
    r_loc = build_local_bond_frames(edge_vec)
    d_pos = jax.vmap(lambda r: physical_wigner_d_per_degree(lmax, r))(r_loc)
    b_j = jnp.asarray(_build_j_basis_matrix(lmax), dtype=edge_vec.dtype)
    d_neg = jnp.einsum("ij,ejk->eik", b_j, d_pos)
    return jnp.stack([d_pos, d_neg], axis=1)


def rotate_to_local(wigner_d: Array, x_global: Array) -> Array:
    """Transform `(E, ..., C, 2, D)` global O(3) features into each edge's J-aligned local O(2) frame."""
    if wigner_d.ndim == 4:
        return jnp.einsum("esij,e...csj->e...csi", wigner_d, x_global)
    return jnp.einsum("eij,e...csj->e...csi", wigner_d, x_global)


def rotate_to_global(wigner_d: Array, x_local: Array) -> Array:
    """Inverse-transform `(E, ..., C, 2, D)` local O(2) features back to the global O(3) frame."""
    if wigner_d.ndim == 4:
        return jnp.einsum("esji,e...csj->e...csi", wigner_d, x_local)
    return jnp.einsum("eji,e...csj->e...csi", wigner_d, x_local)


class O2Linear(eqx.Module):
    """Fused single-GEMM parity-complete local O(2) linear layer (`EquiformerV3` + `EquivariantX`).

    Operates in the J-aligned local O(2) frame on `(..., C_in, 2, (lmax+1)**2)` tensors:
      - `m = 0, sigma = +1` (`0e`): dense GEMM with optional bias and `extra_m0_out` scalars.
      - `m = 0, sigma = -1` (`0o`): bias-free dense GEMM.
      - `m = 1..lmax` (`mm`): a SINGLE real GEMM per `m` mixing `[sigma=+1, sigma=-1]` across
        `l = m..lmax`, reconstructed via a single contiguous gather with zero `.at[].set()` copies.
    """

    lmax: int = eqx.field(static=True)
    c_in: int = eqx.field(static=True)
    c_out: int = eqx.field(static=True)
    extra_m0_out: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)

    w_m0_pos: Array
    b_m0_pos: Array | None
    w_m0_neg: Array
    w_m: tuple[Array, ...]

    def __init__(
        self,
        lmax: int,
        c_in: int,
        c_out: int,
        *,
        extra_m0_out: int = 0,
        use_bias: bool = True,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.extra_m0_out = int(extra_m0_out)
        self.use_bias = bool(use_bias)

        n_m0_in = (lmax + 1) * c_in
        n_m0_out_pos = (lmax + 1) * c_out + extra_m0_out
        n_m0_out_neg = (lmax + 1) * c_out

        keys = jax.random.split(key, 2 + lmax)
        std_m0 = 1.0 / math.sqrt(n_m0_in)
        self.w_m0_pos = jax.random.normal(keys[0], (n_m0_in, n_m0_out_pos), dtype=dtype) * std_m0
        self.b_m0_pos = jnp.zeros((n_m0_out_pos,), dtype=dtype) if use_bias else None
        self.w_m0_neg = jax.random.normal(keys[1], (n_m0_in, n_m0_out_neg), dtype=dtype) * std_m0

        wm_list = []
        for m in range(1, lmax + 1):
            n_l = lmax - m + 1
            fan_in = 2 * n_l * c_in
            fan_out = 2 * n_l * c_out
            std_m = 1.0 / math.sqrt(fan_in)
            wm_list.append(jax.random.normal(keys[1 + m], (fan_in, fan_out), dtype=dtype) * std_m)
        self.w_m = tuple(wm_list)

    def __call__(self, x_local: Array) -> Array | tuple[Array, Array]:
        """Apply fused O(2)-equivariant linear projection on `(..., C_in, 2, (lmax+1)**2)`."""
        batch_shape = x_local.shape[:-3]
        d_sh = (self.lmax + 1) ** 2
        m0_pos_sd, m0_neg_sd, pair_sd_tuple, inv_perm = _o2_packing_tables(self.lmax)

        x_flat = x_local.reshape(*batch_shape, self.c_in, 2 * d_sh)

        # m = 0 (0e and 0o)
        x_m0_p = x_flat[..., m0_pos_sd].reshape(*batch_shape, -1)
        out_m0_p = x_m0_p @ self.w_m0_pos
        if self.b_m0_pos is not None:
            out_m0_p = out_m0_p + self.b_m0_pos

        main_m0_dim = (self.lmax + 1) * self.c_out
        y_m0_p = out_m0_p[..., :main_m0_dim].reshape(*batch_shape, self.c_out, self.lmax + 1)

        x_m0_n = x_flat[..., m0_neg_sd].reshape(*batch_shape, -1)
        y_m0_n = (x_m0_n @ self.w_m0_neg).reshape(*batch_shape, self.c_out, self.lmax + 1)

        # m = 1..lmax: single fused real GEMM per m across both parities and (+m, -m)
        ym_chunks = [y_m0_p, y_m0_n]
        for idx_m, pair_sd in enumerate(pair_sd_tuple):
            two_nl = pair_sd.shape[1]
            # Gather (*batch, c_in, 2_pm, 2*n_l) -> swap to (*batch, 2_pm, c_in * 2*n_l)
            xm = jnp.swapaxes(x_flat[..., pair_sd], -3, -2).reshape(
                *batch_shape, 2, self.c_in * two_nl
            )
            ym = (xm @ self.w_m[idx_m]).reshape(*batch_shape, 2, self.c_out, two_nl)
            ym_chunks.append(jnp.swapaxes(ym, -3, -2).reshape(*batch_shape, self.c_out, 2 * two_nl))

        y_packed = jnp.concatenate(ym_chunks, axis=-1)
        y_out = y_packed[..., inv_perm].reshape(*batch_shape, self.c_out, 2, d_sh)

        if self.extra_m0_out > 0:
            return y_out, out_m0_p[..., main_m0_dim:]
        return y_out


class EquivariantChannelLinear(eqx.Module):
    """Global-frame O(3)-equivariant channel-mixing linear layer per `(sigma, l)` block."""

    lmax: int = eqx.field(static=True)
    c_in: int = eqx.field(static=True)
    c_out: int = eqx.field(static=True)
    extra_scalar_out: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)

    weight: Array  # (2, lmax + 1, c_in, c_out)
    bias_0e: Array | None  # (c_out,)
    w_extra: Array | None  # (c_in, extra_scalar_out)
    b_extra: Array | None  # (extra_scalar_out,)

    def __init__(
        self,
        lmax: int,
        c_in: int,
        c_out: int,
        *,
        extra_scalar_out: int = 0,
        use_bias: bool = True,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.extra_scalar_out = int(extra_scalar_out)
        self.use_bias = bool(use_bias)

        k1, k2 = jax.random.split(key)
        std = 1.0 / math.sqrt(c_in)
        self.weight = jax.random.normal(k1, (2, lmax + 1, c_in, c_out), dtype=dtype) * std
        self.bias_0e = jnp.zeros((c_out,), dtype=dtype) if use_bias else None

        if extra_scalar_out > 0:
            self.w_extra = jax.random.normal(k2, (c_in, extra_scalar_out), dtype=dtype) * std
            self.b_extra = jnp.zeros((extra_scalar_out,), dtype=dtype) if use_bias else None
        else:
            self.w_extra = None
            self.b_extra = None

    def __call__(self, x: Array) -> Array | tuple[Array, Array]:
        """Apply channel-wise O(3)-equivariant projection on `(..., C_in, 2, (lmax+1)**2)`."""
        d_sh = (self.lmax + 1) ** 2
        l_map = _degree_index_map(self.lmax)
        w_expanded = self.weight[:, l_map, :, :]  # (2, D, C_in, C_out)
        y = jnp.einsum("...csd,sdco->...osd", x, w_expanded)
        if self.bias_0e is not None:
            mask_00 = jnp.asarray(_scalar_00_mask(d_sh), dtype=x.dtype)
            y = y + self.bias_0e[:, None, None] * mask_00

        if self.extra_scalar_out > 0 and self.w_extra is not None:
            s_in = x[..., :, 0, 0]
            extra = s_in @ self.w_extra
            if self.b_extra is not None:
                extra = extra + self.b_extra
            return y, extra
        return y
