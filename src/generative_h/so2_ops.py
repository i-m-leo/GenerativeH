"""O(2)/SO(2) bond-aligned local coordinate transformations and equivariant linear layers.

Combines EquiformerV3's `SO2_Linear` (`arXiv:2604.09130`) with DeepH-2's full O(3) parity
conservation (`arXiv:2401.17015`). By splitting irreps along the reduced mirror character
`sigma = p * (-1)^l in {+1, -1}` under mirror reflection `M_{y'}` across the local `x'-z'`
plane (the stabilizer `O(2) = SO(2) x| {I, M_{y'}}` of the bond vector `z' = r_hat`),
diagonal SO(2) weights preserve `sigma` while skew-symmetric SO(2) weights flip `sigma`.
This achieves exact machine-precision O(3) equivariance (both 3D rotations and spatial
inversion `-I`) at `O(L_max^2)` linear cost while naturally generating pseudotensors
(`0o, 1e, 2o, 3e, 4o`) needed for `p-p`, `p-d`, and `d-d` DFT Hamiltonian blocks.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.symmetry import physical_wigner_d_per_degree


def build_local_bond_frames(edge_vec: Array) -> Array:
    """Construct right-handed SO(3) rotation matrices aligning `edge_vec` with local `z'=[0,0,1]`.

    Parameters
    ----------
    edge_vec:
        Cartesian bond vectors of shape `(E, 3)` in physical `(x, y, z)` coordinates.

    Returns
    -------
    `R_loc` of shape `(E, 3, 3)` with `det(R_loc) = +1` and `R_loc @ r_hat = [0, 0, 1]`.
    Note: Any two valid right-handed frames for the same bond differ by a planar rotation
    `R_z(gamma) in SO(2)`, which cancels identically across `D(R_loc)^T o O2Linear o D(R_loc)`.
    """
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

    # Rows [x_p; y_p; z_p] map global vector v -> (x_p . v, y_p . v, z_p . v)
    return jnp.stack([x_p, y_p, z_p], axis=-2)


def compute_bond_wigner_d(edge_vec: Array, lmax: int) -> Array:
    """Compute `(E, (lmax+1)**2, (lmax+1)**2)` physical Wigner-D matrices into local bond frames."""
    r_loc = build_local_bond_frames(edge_vec)
    return jax.vmap(lambda r: physical_wigner_d_per_degree(lmax, r))(r_loc)


def rotate_to_local(wigner_d: Array, x_global: Array) -> Array:
    """Rotate `(E, C, 2, D)` global equivariant features into each edge's local bond frame."""
    return jnp.einsum("eij,ecsj->ecsi", wigner_d, x_global)


def rotate_to_global(wigner_d: Array, x_local: Array) -> Array:
    """Counter-rotate `(E, C, 2, D)` local bond features back to the global crystal frame."""
    return jnp.einsum("eji,ecsj->ecsi", wigner_d, x_local)


def _m_indices_for_lmax(
    lmax: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Precompute flat indices in `0..(lmax+1)**2 - 1` for `m=0` and `(+m, -m)` pairs."""
    m0_idx = np.array([l * l + l for l in range(lmax + 1)], dtype=np.int32)
    pos_m_tuple = tuple(
        np.array([l * l + l + m for l in range(m, lmax + 1)], dtype=np.int32)
        for m in range(1, lmax + 1)
    )
    neg_m_tuple = tuple(
        np.array([l * l + l - m for l in range(m, lmax + 1)], dtype=np.int32)
        for m in range(1, lmax + 1)
    )
    return m0_idx, pos_m_tuple, neg_m_tuple


class O2Linear(eqx.Module):
    """Full-O(3)-equivariant local-coordinate SO(2)/O(2) linear layer (`EquiformerV3` + `DeepH-2`).

    Operates on tensors in the bond-aligned frame `(z' || r_ij)` with trailing shape
    `(C_in, 2, (lmax + 1)**2)`, where axis `-2` indexes reduced mirror parity
    `sigma = p * (-1)^l in {0: +1 (natural), 1: -1 (pseudotensor)}`.

    - `m = 0`: independent dense projections on `sigma = +1` (with optional bias and
      `extra_m0_out` invariant scalar outputs) and `sigma = -1` (strictly bias-free).
    - `m > 0`: block-structured planar SO(2) weights across `l = m..lmax`, where real-part
      weights `w_rr` preserve `sigma` and imaginary/skew weights `w_ri` flip `sigma`.
    """

    lmax: int = eqx.field(static=True)
    c_in: int = eqx.field(static=True)
    c_out: int = eqx.field(static=True)
    extra_m0_out: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)

    w_m0_pos: Array
    b_m0_pos: Array | None
    w_m0_neg: Array
    w_rr_pp: tuple[Array, ...]
    w_rr_nn: tuple[Array, ...]
    w_ri_pn: tuple[Array, ...]
    w_ri_np: tuple[Array, ...]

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

        keys = jax.random.split(key, 2 + 4 * lmax)
        std_m0 = 1.0 / math.sqrt(n_m0_in)
        self.w_m0_pos = jax.random.normal(keys[0], (n_m0_in, n_m0_out_pos), dtype=dtype) * std_m0
        self.b_m0_pos = jnp.zeros((n_m0_out_pos,), dtype=dtype) if use_bias else None
        self.w_m0_neg = jax.random.normal(keys[1], (n_m0_in, n_m0_out_neg), dtype=dtype) * std_m0

        rr_pp, rr_nn, ri_pn, ri_np = [], [], [], []
        for m in range(1, lmax + 1):
            n_l = lmax - m + 1
            fan_in = n_l * c_in
            # Two orthogonal paths (diagonal + skew) contribute to each output -> 1 / sqrt(2 * fan_in)
            std_m = 1.0 / math.sqrt(2.0 * fan_in)
            k_base = 2 + 4 * (m - 1)
            shape = (fan_in, n_l * c_out)
            rr_pp.append(jax.random.normal(keys[k_base], shape, dtype=dtype) * std_m)
            rr_nn.append(jax.random.normal(keys[k_base + 1], shape, dtype=dtype) * std_m)
            ri_pn.append(jax.random.normal(keys[k_base + 2], shape, dtype=dtype) * std_m)
            ri_np.append(jax.random.normal(keys[k_base + 3], shape, dtype=dtype) * std_m)

        self.w_rr_pp = tuple(rr_pp)
        self.w_rr_nn = tuple(rr_nn)
        self.w_ri_pn = tuple(ri_pn)
        self.w_ri_np = tuple(ri_np)

    def __call__(self, x_local: Array) -> Array | tuple[Array, Array]:
        """Apply O(2)-equivariant linear projection on `(..., C_in, 2, (lmax+1)**2)`."""
        batch_shape = x_local.shape[:-3]
        d_sh = (self.lmax + 1) ** 2
        m0_idx, pos_m_tuple, neg_m_tuple = _m_indices_for_lmax(self.lmax)

        x_pos = x_local[..., 0, :]  # (..., C_in, D)
        x_neg = x_local[..., 1, :]  # (..., C_in, D)

        y_pos = jnp.zeros((*batch_shape, self.c_out, d_sh), dtype=x_local.dtype)
        y_neg = jnp.zeros((*batch_shape, self.c_out, d_sh), dtype=x_local.dtype)

        # m = 0 block
        x_m0_p = x_pos[..., m0_idx].reshape(*batch_shape, -1)
        out_m0_p = x_m0_p @ self.w_m0_pos
        if self.b_m0_pos is not None:
            out_m0_p = out_m0_p + self.b_m0_pos

        main_m0_dim = (self.lmax + 1) * self.c_out
        m0_p_irreps = out_m0_p[..., :main_m0_dim].reshape(*batch_shape, self.c_out, self.lmax + 1)
        y_pos = y_pos.at[..., m0_idx].set(m0_p_irreps)

        x_m0_n = x_neg[..., m0_idx].reshape(*batch_shape, -1)
        m0_n_irreps = (x_m0_n @ self.w_m0_neg).reshape(*batch_shape, self.c_out, self.lmax + 1)
        y_neg = y_neg.at[..., m0_idx].set(m0_n_irreps)

        # m = 1..lmax blocks
        for idx_m in range(self.lmax):
            pos_idx = pos_m_tuple[idx_m]
            neg_idx = neg_m_tuple[idx_m]
            n_l = len(pos_idx)

            xp_pos = x_pos[..., pos_idx].reshape(*batch_shape, -1)
            xp_neg = x_pos[..., neg_idx].reshape(*batch_shape, -1)
            xn_pos = x_neg[..., pos_idx].reshape(*batch_shape, -1)
            xn_neg = x_neg[..., neg_idx].reshape(*batch_shape, -1)

            # sigma = +1 output: diagonal from sigma=+1, skew from sigma=-1
            yp_pos = (xp_pos @ self.w_rr_pp[idx_m] - xn_neg @ self.w_ri_np[idx_m]).reshape(
                *batch_shape, self.c_out, n_l
            )
            yp_neg = (xp_neg @ self.w_rr_pp[idx_m] + xn_pos @ self.w_ri_np[idx_m]).reshape(
                *batch_shape, self.c_out, n_l
            )

            # sigma = -1 output: diagonal from sigma=-1, skew from sigma=+1
            yn_pos = (xn_pos @ self.w_rr_nn[idx_m] - xp_neg @ self.w_ri_pn[idx_m]).reshape(
                *batch_shape, self.c_out, n_l
            )
            yn_neg = (xn_neg @ self.w_rr_nn[idx_m] + xp_pos @ self.w_ri_pn[idx_m]).reshape(
                *batch_shape, self.c_out, n_l
            )

            y_pos = y_pos.at[..., pos_idx].set(yp_pos)
            y_pos = y_pos.at[..., neg_idx].set(yp_neg)
            y_neg = y_neg.at[..., pos_idx].set(yn_pos)
            y_neg = y_neg.at[..., neg_idx].set(yn_neg)

        y_out = jnp.stack([y_pos, y_neg], axis=-2)
        if self.extra_m0_out > 0:
            extra_m0 = out_m0_p[..., main_m0_dim:]
            return y_out, extra_m0
        return y_out


def _degree_index_map(lmax: int) -> np.ndarray:
    """Map flat SH component `0..(lmax+1)**2 - 1` -> degree `l in 0..lmax`."""
    out = np.zeros(((lmax + 1) ** 2,), dtype=np.int32)
    for l in range(lmax + 1):
        out[l * l : (l + 1) * (l + 1)] = l
    return out


class EquivariantChannelLinear(eqx.Module):
    """Global-frame O(3)-equivariant channel-mixing linear layer per `(sigma, l)` block.

    Mixes `c_in -> c_out` independently for each `(sigma, l)` without mixing `m` components,
    with optional bias and extra scalar outputs on `(sigma = +1, l = 0)`.
    """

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
        l_map = _degree_index_map(self.lmax)
        w_expanded = self.weight[:, l_map, :, :]  # (2, D, C_in, C_out)
        y = jnp.einsum("...csd,sdco->...osd", x, w_expanded)
        if self.bias_0e is not None:
            y = y.at[..., :, 0, 0].add(self.bias_0e)

        if self.extra_scalar_out > 0 and self.w_extra is not None:
            s_in = x[..., :, 0, 0]  # (..., C_in) true 0e scalars
            extra = s_in @ self.w_extra
            if self.b_extra is not None:
                extra = extra + self.b_extra
            return y, extra
        return y
