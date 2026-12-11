"""O(2) x Z_2^T bond-aligned local coordinate transformations and equivariant linear layers.

Unifies parity-complete and time-reversal-complete local O(2) representations (`arXiv:2608.16592v2`
EquivariantX/mTACE; DeepH-2 `arXiv:2401.17015`; EquiformerV3 `arXiv:2604.09130`; xDeepH):
  - `n_sectors = 2` (time-even non-magnetic systems):
      sectors `0: (t=+1, q=+1)` and `1: (t=+1, q=-1)`.
  - `n_sectors = 4` (magnetic systems with SOC, `O(3) x Z_2^T`):
      sectors `0: (+1, +1) [0ee]`, `1: (+1, -1) [0oe]`, `2: (-1, +1) [0eo]`, `3: (-1, -1) [0oo]`,
      where `q = p * (-1)^l` is the local reflection character and `t in {+1, -1}` is time parity.
"""

from __future__ import annotations

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.symmetry import _so3_wigner_d_blocks, physical_wigner_d_per_degree

IrrepTuple = tuple[Array, ...]
IrrepRep = Array | IrrepTuple


@functools.cache
def _degree_index_map(lmax: int) -> np.ndarray:
    """Map flat SH component `0..(lmax+1)**2 - 1` -> degree `l in 0..lmax`."""
    out = np.zeros(((lmax + 1) ** 2,), dtype=np.int32)
    for l in range(lmax + 1):
        out[l * l : (l + 1) * (l + 1)] = l
    return out


@functools.cache
def _scalar_00_mask(d_sh: int, n_sectors: int = 2) -> np.ndarray:
    """Static `(1, n_sectors, d_sh)` mask selecting true `0ee` scalar `(sector=0, l=0, m=0)`."""
    mask = np.zeros((1, n_sectors, d_sh), dtype=np.float64)
    mask[0, 0, 0] = 1.0
    return mask


@functools.cache
def _build_j_basis_matrix(lmax: int) -> np.ndarray:
    """Orthogonal `(D, D)` basis change `B_J` applying `J = [[0, -1], [1, 0]]` to `(+m, -m)`."""
    d_sh = (lmax + 1) ** 2
    b_j = np.zeros((d_sh, d_sh), dtype=np.float64)
    for l in range(lmax + 1):
        b_j[l * l + l, l * l + l] = 1.0
        for m in range(1, l + 1):
            idx_pos = l * l + l + m
            idx_neg = l * l + l - m
            b_j[idx_pos, idx_neg] = -1.0
            b_j[idx_neg, idx_pos] = 1.0
    return b_j


@functools.cache
def _active_cl_mask(channels_by_l: tuple[int, ...], lmax: int) -> np.ndarray:
    """Return `(1, C_max, 1, D)` mask with 1.0 for active `(c < channels_by_l[l], l)` slots."""
    c_max = max(channels_by_l)
    d_sh = (lmax + 1) ** 2
    mask = np.zeros((1, c_max, 1, d_sh), dtype=np.float64)
    for l, c_l in enumerate(channels_by_l):
        mask[0, :c_l, 0, l * l : (l + 1) * (l + 1)] = 1.0
    return mask


def _resolve_channels_tuple(
    channels_by_l: tuple[int, ...] | None, c_scalar: int, lmax: int
) -> tuple[int, ...]:
    if channels_by_l is None:
        return (int(c_scalar),) * (lmax + 1)
    if len(channels_by_l) != lmax + 1:
        raise ValueError(f"channels_by_l length ({len(channels_by_l)}) != lmax+1 ({lmax + 1}).")
    return tuple(int(c) for c in channels_by_l)


def _is_uniform_channels(channels_by_l: tuple[int, ...], c_scalar: int) -> bool:
    return all(c == c_scalar for c in channels_by_l)


@functools.cache
def _o2_flex_tables(
    lmax: int,
    c_in_by_l: tuple[int, ...],
    c_out_by_l: tuple[int, ...],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
]:
    """Precompute flat `(C * 2 * D)` gather/scatter indices for channel-flexible O(2) linear."""
    d_sh = (lmax + 1) ** 2
    stride_in = 2 * d_sh
    stride_out = 2 * d_sh

    def _m0_idx(c_by_l: tuple[int, ...], sec: int, stride: int) -> np.ndarray:
        return np.array(
            [
                c * stride + sec * d_sh + (l * l + l)
                for l, c_l in enumerate(c_by_l)
                for c in range(c_l)
            ],
            dtype=np.int32,
        )

    m0_pos_in = _m0_idx(c_in_by_l, 0, stride_in)
    m0_neg_in = _m0_idx(c_in_by_l, 1, stride_in)
    m0_pos_out = _m0_idx(c_out_by_l, 0, stride_out)
    m0_neg_out = _m0_idx(c_out_by_l, 1, stride_out)

    def _pair_idx(c_by_l: tuple[int, ...], m: int, stride: int) -> np.ndarray:
        pos = [
            c * stride + s * d_sh + (l * l + l + m)
            for s in (0, 1)
            for l in range(m, lmax + 1)
            for c in range(c_by_l[l])
        ]
        neg = [
            c * stride + s * d_sh + (l * l + l - m)
            for s in (0, 1)
            for l in range(m, lmax + 1)
            for c in range(c_by_l[l])
        ]
        return np.stack([np.array(pos, dtype=np.int32), np.array(neg, dtype=np.int32)], axis=0)

    pair_in_tuple = tuple(_pair_idx(c_in_by_l, m, stride_in) for m in range(1, lmax + 1))
    pair_out_tuple = tuple(_pair_idx(c_out_by_l, m, stride_out) for m in range(1, lmax + 1))
    return m0_pos_in, m0_neg_in, m0_pos_out, m0_neg_out, pair_in_tuple, pair_out_tuple


@functools.cache
def _o2_packing_tables(
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...], np.ndarray]:
    """Precompute flat `(2 * D)` gather indices for a 2-sector (`q=+1, q=-1`) fixed-`t` block."""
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
        pair_sd = np.stack([pos_sd, neg_sd], axis=0)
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


def compute_bond_wigner_d(edge_vec: Array, lmax: int, n_sectors: int = 2) -> Array:
    """Compute `(E, n_sectors, D, D)` J-absorbed physical Wigner-D matrices into local O(2) frames.

    Because the reference bond direction `r_ij ~ 1oe` is time-reversal even (`t = +1`), frame
    rotations depend only on reflection character `q = (-1)^(s % 2)` (`arXiv:2608.16592v2` Eq. 15).
    """
    r_loc = build_local_bond_frames(edge_vec)
    d_pos = jax.vmap(lambda r: physical_wigner_d_per_degree(lmax, r))(r_loc)
    b_j = jnp.asarray(_build_j_basis_matrix(lmax), dtype=edge_vec.dtype)
    d_neg = jnp.einsum("ij,ejk->eik", b_j, d_pos)
    if n_sectors == 2:
        return jnp.stack([d_pos, d_neg], axis=1)
    if n_sectors == 4:
        return jnp.stack([d_pos, d_neg, d_pos, d_neg], axis=1)
    raise ValueError(f"Unsupported n_sectors={n_sectors}; expected 2 or 4.")


def compute_bond_wigner_d_per_l(
    edge_vec: Array, lmax: int, n_sectors: int = 2
) -> tuple[Array, ...]:
    """Compute per-degree `(E, n_sectors, 2l+1, 2l+1)` J-absorbed Wigner-D blocks (zero padding)."""
    r_loc = build_local_bond_frames(edge_vec)
    blocks_pos = jax.vmap(lambda r: _so3_wigner_d_blocks(lmax, r))(r_loc)
    b_j_full = _build_j_basis_matrix(lmax)
    out: list[Array] = []
    for l, d_pos in enumerate(blocks_pos):
        s0, s1 = l * l, (l + 1) * (l + 1)
        b_j_l = jnp.asarray(b_j_full[s0:s1, s0:s1], dtype=edge_vec.dtype)
        d_neg = jnp.einsum("ij,ejk->eik", b_j_l, d_pos)
        if n_sectors == 2:
            out.append(jnp.stack([d_pos, d_neg], axis=1))
        elif n_sectors == 4:
            out.append(jnp.stack([d_pos, d_neg, d_pos, d_neg], axis=1))
        else:
            raise ValueError(f"Unsupported n_sectors={n_sectors}; expected 2 or 4.")
    return tuple(out)


def rotate_to_local(wigner_d: Array | tuple[Array, ...], x_global: IrrepRep) -> IrrepRep:
    """Transform global features (`Array` or per-`l` `tuple`) into J-aligned local O(2) frames."""
    if isinstance(x_global, tuple):
        assert isinstance(wigner_d, tuple)
        out = [x_global[0]]  # l=0 scalar is rotation-invariant (D^(0) = [[1]])
        for d_l, x_l in zip(wigner_d[1:], x_global[1:], strict=True):
            out.append(jnp.einsum("esij,e...csj->e...csi", d_l, x_l))
        return tuple(out)
    assert not isinstance(wigner_d, tuple)
    if wigner_d.ndim == 4:
        return jnp.einsum("esij,e...csj->e...csi", wigner_d, x_global)
    return jnp.einsum("eij,e...csj->e...csi", wigner_d, x_global)


def rotate_to_global(wigner_d: Array | tuple[Array, ...], x_local: IrrepRep) -> IrrepRep:
    """Inverse-transform local O(2) features (`Array` or per-`l` `tuple`) to global frame."""
    if isinstance(x_local, tuple):
        assert isinstance(wigner_d, tuple)
        out = [x_local[0]]
        for d_l, x_l in zip(wigner_d[1:], x_local[1:], strict=True):
            out.append(jnp.einsum("esji,e...csj->e...csi", d_l, x_l))
        return tuple(out)
    assert not isinstance(wigner_d, tuple)
    if wigner_d.ndim == 4:
        return jnp.einsum("esji,e...csj->e...csi", wigner_d, x_local)
    return jnp.einsum("eji,e...csj->e...csi", wigner_d, x_local)


def _apply_two_sector_o2(
    x_2sec: Array,
    lmax: int,
    c_in: int,
    c_out: int,
    w_m0_pos: Array,
    b_m0_pos: Array | None,
    w_m0_neg: Array,
    w_m: tuple[Array, ...],
) -> tuple[Array, Array]:
    """Single-GEMM per-order O(2) linear map on a 2-sector `(..., C_in, 2, D)` fixed-`t` block."""
    batch_shape = x_2sec.shape[:-3]
    d_sh = (lmax + 1) ** 2
    m0_pos_sd, m0_neg_sd, pair_sd_tuple, inv_perm = _o2_packing_tables(lmax)

    x_flat = x_2sec.reshape(*batch_shape, c_in, 2 * d_sh)

    x_m0_p = x_flat[..., m0_pos_sd].reshape(*batch_shape, -1)
    out_m0_p = x_m0_p @ w_m0_pos
    if b_m0_pos is not None:
        out_m0_p = out_m0_p + b_m0_pos

    main_m0_dim = (lmax + 1) * c_out
    y_m0_p = out_m0_p[..., :main_m0_dim].reshape(*batch_shape, c_out, lmax + 1)

    x_m0_n = x_flat[..., m0_neg_sd].reshape(*batch_shape, -1)
    y_m0_n = (x_m0_n @ w_m0_neg).reshape(*batch_shape, c_out, lmax + 1)

    ym_chunks = [y_m0_p, y_m0_n]
    for idx_m, pair_sd in enumerate(pair_sd_tuple):
        two_nl = pair_sd.shape[1]
        xm = jnp.swapaxes(x_flat[..., pair_sd], -3, -2).reshape(*batch_shape, 2, c_in * two_nl)
        ym = (xm @ w_m[idx_m]).reshape(*batch_shape, 2, c_out, two_nl)
        ym_chunks.append(jnp.swapaxes(ym, -3, -2).reshape(*batch_shape, c_out, 2 * two_nl))

    y_packed = jnp.concatenate(ym_chunks, axis=-1)
    y_out = y_packed[..., inv_perm].reshape(*batch_shape, c_out, 2, d_sh)
    return y_out, out_m0_p[..., main_m0_dim:]


def _apply_two_sector_o2_flex(
    x_2sec: Array,
    lmax: int,
    c_in_max: int,
    c_out_max: int,
    c_in_by_l: tuple[int, ...],
    c_out_by_l: tuple[int, ...],
    w_m0_pos: Array,
    b_m0_pos: Array | None,
    w_m0_neg: Array,
    w_m: tuple[Array, ...],
) -> tuple[Array, Array]:
    """Channel-flexible per-order O(2) linear map on a 2-sector `(..., C_in, 2, D)` block."""
    batch_shape = x_2sec.shape[:-3]
    d_sh = (lmax + 1) ** 2
    m0_pos_in, m0_neg_in, m0_pos_out, m0_neg_out, pair_in_t, pair_out_t = _o2_flex_tables(
        lmax, c_in_by_l, c_out_by_l
    )

    x_flat = x_2sec.reshape(*batch_shape, c_in_max * 2 * d_sh)

    out_m0_p = x_flat[..., m0_pos_in] @ w_m0_pos
    if b_m0_pos is not None:
        out_m0_p = out_m0_p + b_m0_pos

    main_m0_dim = sum(c_out_by_l)
    y_flat = jnp.zeros((*batch_shape, c_out_max * 2 * d_sh), dtype=x_2sec.dtype)
    y_flat = y_flat.at[..., m0_pos_out].set(out_m0_p[..., :main_m0_dim])
    y_flat = y_flat.at[..., m0_neg_out].set(x_flat[..., m0_neg_in] @ w_m0_neg)

    for idx_m in range(lmax):
        xm = x_flat[..., pair_in_t[idx_m]]  # (..., 2, sum_in_m)
        ym = xm @ w_m[idx_m]  # (..., 2, sum_out_m)
        y_flat = y_flat.at[..., pair_out_t[idx_m]].set(ym)

    y_out = y_flat.reshape(*batch_shape, c_out_max, 2, d_sh)
    return y_out, out_m0_p[..., main_m0_dim:]


def _apply_two_sector_o2_tuple(
    x_2sec: IrrepTuple,
    lmax: int,
    c_in_by_l: tuple[int, ...],
    c_out_by_l: tuple[int, ...],
    w_m0_pos: Array,
    b_m0_pos: Array | None,
    w_m0_neg: Array,
    w_m: tuple[Array, ...],
) -> tuple[IrrepTuple, Array]:
    """Zero-padding, scatter-free per-`l` O(2) linear map on `tuple[(..., C_in_l, 2, 2l+1)]`."""
    # m = 0 (sectors 0 and 1 decouple)
    x_m0_p = jnp.concatenate([x_2sec[l][..., :, 0, l] for l in range(lmax + 1)], axis=-1)
    out_m0_p = x_m0_p @ w_m0_pos
    if b_m0_pos is not None:
        out_m0_p = out_m0_p + b_m0_pos

    main_m0_dim = sum(c_out_by_l)
    m0_offsets = np.cumsum(c_out_by_l[:-1]).tolist()
    y_m0_p_list = jnp.split(out_m0_p[..., :main_m0_dim], m0_offsets, axis=-1)

    x_m0_n = jnp.concatenate([x_2sec[l][..., :, 1, l] for l in range(lmax + 1)], axis=-1)
    out_m0_n = x_m0_n @ w_m0_neg
    y_m0_n_list = jnp.split(out_m0_n, m0_offsets, axis=-1)

    # Store per-(l, s, m) outputs: comp[l][s][m_idx_from_-l_to_+l]
    comp: list[list[list[Array]]] = [
        [[None] * (2 * l + 1), [None] * (2 * l + 1)] for l in range(lmax + 1)  # type: ignore[list-item]
    ]
    for l in range(lmax + 1):
        comp[l][0][l] = y_m0_p_list[l]
        comp[l][1][l] = y_m0_n_list[l]

    # m = 1..lmax: single GEMM per m across all (s in {0,1}, l >= m)
    for m in range(1, lmax + 1):
        pos_s0 = jnp.concatenate([x_2sec[l][..., :, 0, l + m] for l in range(m, lmax + 1)], axis=-1)
        pos_s1 = jnp.concatenate([x_2sec[l][..., :, 1, l + m] for l in range(m, lmax + 1)], axis=-1)
        neg_s0 = jnp.concatenate([x_2sec[l][..., :, 0, l - m] for l in range(m, lmax + 1)], axis=-1)
        neg_s1 = jnp.concatenate([x_2sec[l][..., :, 1, l - m] for l in range(m, lmax + 1)], axis=-1)
        xm = jnp.stack(
            [jnp.concatenate([pos_s0, pos_s1], axis=-1), jnp.concatenate([neg_s0, neg_s1], axis=-1)],
            axis=-2,
        )  # (..., 2, 2 * sum_{l>=m} c_in_l)
        ym = xm @ w_m[m - 1]  # (..., 2, 2 * sum_{l>=m} c_out_l)

        half_out = sum(c_out_by_l[m:])
        splits_m: list[int] = []
        acc = 0
        for s in (0, 1):
            for l in range(m, lmax + 1):
                if s > 0 or l > m:
                    splits_m.append(acc)
                acc += c_out_by_l[l]
        # Build cumulative split points for all (s, l >= m) blocks
        block_sizes = [c_out_by_l[l] for _ in (0, 1) for l in range(m, lmax + 1)]
        split_pts = np.cumsum(block_sizes[:-1]).tolist()
        pos_chunks = jnp.split(ym[..., 0, :], split_pts, axis=-1)
        neg_chunks = jnp.split(ym[..., 1, :], split_pts, axis=-1)
        _ = half_out
        idx = 0
        for s in (0, 1):
            for l in range(m, lmax + 1):
                comp[l][s][l + m] = pos_chunks[idx]
                comp[l][s][l - m] = neg_chunks[idx]
                idx += 1

    y_tuple = tuple(
        jnp.stack(
            [jnp.stack(comp[l][0], axis=-1), jnp.stack(comp[l][1], axis=-1)],
            axis=-2,
        )
        for l in range(lmax + 1)
    )
    return y_tuple, out_m0_p[..., main_m0_dim:]


class O2Linear(eqx.Module):
    """Fused single-GEMM `O(2) x Z_2^T`-equivariant local linear layer (`n_sectors in {2, 4}`).

    Linear operations preserve time-reversal parity `t` (`arXiv:2608.16592v2` Sec. 4.5):
    `t = +1` (`sectors 0..1`) admits bias and `extra_m0_out` on `0ee`, while `t = -1`
    (`sectors 2..3`, instantiated only when `n_sectors == 4`) is strictly bias-free.
    """

    lmax: int = eqx.field(static=True)
    c_in: int = eqx.field(static=True)
    c_out: int = eqx.field(static=True)
    c_in_by_l: tuple[int, ...] = eqx.field(static=True)
    c_out_by_l: tuple[int, ...] = eqx.field(static=True)
    is_uniform: bool = eqx.field(static=True)
    extra_m0_out: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)
    n_sectors: int = eqx.field(static=True)

    w_m0_pos: Array
    b_m0_pos: Array | None
    w_m0_neg: Array
    w_m: tuple[Array, ...]

    # Time-odd (t = -1) linear weights (allocated only when n_sectors == 4)
    w_m0_pos_to: Array | None
    w_m0_neg_to: Array | None
    w_m_to: tuple[Array, ...]

    def __init__(
        self,
        lmax: int,
        c_in: int,
        c_out: int,
        *,
        c_in_by_l: tuple[int, ...] | None = None,
        c_out_by_l: tuple[int, ...] | None = None,
        extra_m0_out: int = 0,
        use_bias: bool = True,
        n_sectors: int = 2,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        if n_sectors not in (2, 4):
            raise ValueError(f"n_sectors must be 2 or 4, got {n_sectors}")
        self.lmax = int(lmax)
        in_by_l = _resolve_channels_tuple(c_in_by_l, c_in, self.lmax)
        out_by_l = _resolve_channels_tuple(c_out_by_l, c_out, self.lmax)
        self.c_in_by_l = in_by_l
        self.c_out_by_l = out_by_l
        self.c_in = max(in_by_l)
        self.c_out = max(out_by_l)
        self.is_uniform = _is_uniform_channels(in_by_l, self.c_in) and _is_uniform_channels(
            out_by_l, self.c_out
        )
        self.extra_m0_out = int(extra_m0_out)
        self.use_bias = bool(use_bias)
        self.n_sectors = int(n_sectors)

        n_m0_in = sum(in_by_l)
        n_m0_out_pos = sum(out_by_l) + extra_m0_out
        n_m0_out_neg = sum(out_by_l)

        k_te, k_to = jax.random.split(key)
        keys = jax.random.split(k_te, 2 + lmax)
        std_m0 = 1.0 / math.sqrt(n_m0_in)
        self.w_m0_pos = jax.random.normal(keys[0], (n_m0_in, n_m0_out_pos), dtype=dtype) * std_m0
        self.b_m0_pos = jnp.zeros((n_m0_out_pos,), dtype=dtype) if use_bias else None
        self.w_m0_neg = jax.random.normal(keys[1], (n_m0_in, n_m0_out_neg), dtype=dtype) * std_m0

        wm_list = []
        for m in range(1, lmax + 1):
            fan_in = 2 * sum(in_by_l[m:])
            fan_out = 2 * sum(out_by_l[m:])
            std_m = 1.0 / math.sqrt(max(fan_in, 1))
            wm_list.append(jax.random.normal(keys[1 + m], (fan_in, fan_out), dtype=dtype) * std_m)
        self.w_m = tuple(wm_list)

        if n_sectors == 4:
            keys_to = jax.random.split(k_to, 2 + lmax)
            self.w_m0_pos_to = (
                jax.random.normal(keys_to[0], (n_m0_in, n_m0_out_neg), dtype=dtype) * std_m0
            )
            self.w_m0_neg_to = (
                jax.random.normal(keys_to[1], (n_m0_in, n_m0_out_neg), dtype=dtype) * std_m0
            )
            wm_to_list = []
            for m in range(1, lmax + 1):
                fan_in = 2 * sum(in_by_l[m:])
                fan_out = 2 * sum(out_by_l[m:])
                std_m = 1.0 / math.sqrt(max(fan_in, 1))
                wm_to_list.append(
                    jax.random.normal(keys_to[1 + m], (fan_in, fan_out), dtype=dtype) * std_m
                )
            self.w_m_to = tuple(wm_to_list)
        else:
            self.w_m0_pos_to = None
            self.w_m0_neg_to = None
            self.w_m_to = ()

    def __call__(self, x_local: IrrepRep) -> IrrepRep | tuple[IrrepRep, Array]:
        """Apply `O(2) x Z_2^T`-equivariant linear projection on `Array` or per-`l` `tuple`."""
        if isinstance(x_local, tuple):
            x_te = tuple(x_l[..., :2, :] for x_l in x_local)
            y_te, extra = _apply_two_sector_o2_tuple(
                x_te,
                self.lmax,
                self.c_in_by_l,
                self.c_out_by_l,
                self.w_m0_pos,
                self.b_m0_pos,
                self.w_m0_neg,
                self.w_m,
            )
            if self.n_sectors == 4:
                assert self.w_m0_pos_to is not None and self.w_m0_neg_to is not None
                x_to = tuple(x_l[..., 2:4, :] for x_l in x_local)
                y_to, _ = _apply_two_sector_o2_tuple(
                    x_to,
                    self.lmax,
                    self.c_in_by_l,
                    self.c_out_by_l,
                    self.w_m0_pos_to,
                    None,
                    self.w_m0_neg_to,
                    self.w_m_to,
                )
                y_out: IrrepRep = tuple(
                    jnp.concatenate([a, b], axis=-2) for a, b in zip(y_te, y_to, strict=True)
                )
            else:
                y_out = y_te
            if self.extra_m0_out > 0:
                return y_out, extra
            return y_out

        if self.is_uniform:
            y_te, extra = _apply_two_sector_o2(
                x_local[..., :2, :],
                self.lmax,
                self.c_in,
                self.c_out,
                self.w_m0_pos,
                self.b_m0_pos,
                self.w_m0_neg,
                self.w_m,
            )
            if self.n_sectors == 4:
                assert self.w_m0_pos_to is not None and self.w_m0_neg_to is not None
                y_to, _ = _apply_two_sector_o2(
                    x_local[..., 2:4, :],
                    self.lmax,
                    self.c_in,
                    self.c_out,
                    self.w_m0_pos_to,
                    None,
                    self.w_m0_neg_to,
                    self.w_m_to,
                )
                y_out = jnp.concatenate([y_te, y_to], axis=-2)
            else:
                y_out = y_te
        else:
            y_te, extra = _apply_two_sector_o2_flex(
                x_local[..., :2, :],
                self.lmax,
                self.c_in,
                self.c_out,
                self.c_in_by_l,
                self.c_out_by_l,
                self.w_m0_pos,
                self.b_m0_pos,
                self.w_m0_neg,
                self.w_m,
            )
            if self.n_sectors == 4:
                assert self.w_m0_pos_to is not None and self.w_m0_neg_to is not None
                y_to, _ = _apply_two_sector_o2_flex(
                    x_local[..., 2:4, :],
                    self.lmax,
                    self.c_in,
                    self.c_out,
                    self.c_in_by_l,
                    self.c_out_by_l,
                    self.w_m0_pos_to,
                    None,
                    self.w_m0_neg_to,
                    self.w_m_to,
                )
                y_out = jnp.concatenate([y_te, y_to], axis=-2)
            else:
                y_out = y_te

        if self.extra_m0_out > 0:
            return y_out, extra
        return y_out


class EquivariantChannelLinear(eqx.Module):
    """Global-frame `O(3) x Z_2^T`-equivariant channel-mixing linear layer per `(sector, l)`."""

    lmax: int = eqx.field(static=True)
    c_in: int = eqx.field(static=True)
    c_out: int = eqx.field(static=True)
    c_in_by_l: tuple[int, ...] = eqx.field(static=True)
    c_out_by_l: tuple[int, ...] = eqx.field(static=True)
    is_uniform: bool = eqx.field(static=True)
    extra_scalar_out: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)
    n_sectors: int = eqx.field(static=True)

    weight: Array  # (n_sectors, lmax + 1, c_in, c_out) or per-l tuple when flexible
    weight_per_l: tuple[Array, ...]
    bias_0e: Array | None
    w_extra: Array | None
    b_extra: Array | None

    def __init__(
        self,
        lmax: int,
        c_in: int,
        c_out: int,
        *,
        c_in_by_l: tuple[int, ...] | None = None,
        c_out_by_l: tuple[int, ...] | None = None,
        extra_scalar_out: int = 0,
        use_bias: bool = True,
        n_sectors: int = 2,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        in_by_l = _resolve_channels_tuple(c_in_by_l, c_in, self.lmax)
        out_by_l = _resolve_channels_tuple(c_out_by_l, c_out, self.lmax)
        self.c_in_by_l = in_by_l
        self.c_out_by_l = out_by_l
        self.c_in = max(in_by_l)
        self.c_out = max(out_by_l)
        self.is_uniform = _is_uniform_channels(in_by_l, self.c_in) and _is_uniform_channels(
            out_by_l, self.c_out
        )
        self.extra_scalar_out = int(extra_scalar_out)
        self.use_bias = bool(use_bias)
        self.n_sectors = int(n_sectors)

        k1, k2 = jax.random.split(key)
        if self.is_uniform:
            std = 1.0 / math.sqrt(self.c_in)
            self.weight = (
                jax.random.normal(k1, (n_sectors, lmax + 1, self.c_in, self.c_out), dtype=dtype)
                * std
            )
            self.weight_per_l = ()
        else:
            self.weight = jnp.zeros((0,), dtype=dtype)
            l_keys = jax.random.split(k1, lmax + 1)
            self.weight_per_l = tuple(
                jax.random.normal(
                    l_keys[l], (n_sectors, in_by_l[l], out_by_l[l]), dtype=dtype
                )
                / math.sqrt(in_by_l[l])
                for l in range(lmax + 1)
            )

        self.bias_0e = jnp.zeros((out_by_l[0],), dtype=dtype) if use_bias else None

        if extra_scalar_out > 0:
            std0 = 1.0 / math.sqrt(in_by_l[0])
            self.w_extra = (
                jax.random.normal(k2, (in_by_l[0], extra_scalar_out), dtype=dtype) * std0
            )
            self.b_extra = jnp.zeros((extra_scalar_out,), dtype=dtype) if use_bias else None
        else:
            self.w_extra = None
            self.b_extra = None

    def __call__(self, x: IrrepRep) -> IrrepRep | tuple[IrrepRep, Array]:
        if isinstance(x, tuple):
            y_list = []
            for l in range(self.lmax + 1):
                w_l = self.weight[:, l, :, :] if self.is_uniform else self.weight_per_l[l]
                y_l = jnp.einsum("...csd,sco->...osd", x[l], w_l)
                if l == 0 and self.bias_0e is not None:
                    y_l = y_l.at[..., :, 0, 0].add(self.bias_0e)
                y_list.append(y_l)
            y_tup: IrrepRep = tuple(y_list)
            if self.extra_scalar_out > 0 and self.w_extra is not None:
                s_in = x[0][..., :, 0, 0]
                extra = s_in @ self.w_extra
                if self.b_extra is not None:
                    extra = extra + self.b_extra
                return y_tup, extra
            return y_tup

        d_sh = (self.lmax + 1) ** 2
        if self.is_uniform:
            l_map = _degree_index_map(self.lmax)
            w_expanded = self.weight[:, l_map, :, :]
            y = jnp.einsum("...csd,sdco->...osd", x, w_expanded)
        else:
            batch_shape = x.shape[:-3]
            y = jnp.zeros((*batch_shape, self.c_out, self.n_sectors, d_sh), dtype=x.dtype)
            for l in range(self.lmax + 1):
                c_i, c_o = self.c_in_by_l[l], self.c_out_by_l[l]
                s0, s1 = l * l, (l + 1) * (l + 1)
                x_l = x[..., :c_i, :, s0:s1]
                y_l = jnp.einsum("...csd,sco->...osd", x_l, self.weight_per_l[l])
                y = y.at[..., :c_o, :, s0:s1].set(y_l)

        if self.bias_0e is not None:
            c0 = self.c_out_by_l[0]
            if self.is_uniform or c0 == self.c_out:
                mask_00 = jnp.asarray(_scalar_00_mask(d_sh, self.n_sectors), dtype=x.dtype)
                y = y + self.bias_0e[:, None, None] * mask_00
            else:
                y = y.at[..., :c0, 0, 0].add(self.bias_0e)

        if self.extra_scalar_out > 0 and self.w_extra is not None:
            s_in = x[..., : self.c_in_by_l[0], 0, 0]
            extra = s_in @ self.w_extra
            if self.b_extra is not None:
                extra = extra + self.b_extra
            return y, extra
        return y
