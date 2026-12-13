"""DeepH-2 Equivariant Local-Coordinate Transformer (`ELCTBlock`) extended to `O(2) x Z_2^T`."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from generative_h.activation import (
    ActivationMode,
    EquivariantSwiGLUCore,
    GlobalVertexFFN,
    LocalBondFFN,
    PolynomialEnvelope,
    smooth_leaky_relu,
)
from generative_h.norm import EquivariantMergeLayerNorm
from generative_h.so2_ops import (
    EquivariantChannelLinear,
    IrrepRep,
    IrrepTuple,
    O2Linear,
    _is_uniform_channels,
    _resolve_channels_tuple,
    rotate_to_global,
    rotate_to_local,
)


class SO2MultiHeadVertexAttention(eqx.Module):
    """Bond-aligned `O(2) x Z_2^T` multi-head graph attention with smooth radius cutoff."""

    lmax: int = eqx.field(static=True)
    c_model: int = eqx.field(static=True)
    channels_by_l: tuple[int, ...] = eqx.field(static=True)
    is_uniform: bool = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    alpha_dim: int = eqx.field(static=True)
    n_sectors: int = eqx.field(static=True)

    msg_in: O2Linear
    rad_to_extra: eqx.nn.Linear
    msg_act: EquivariantSwiGLUCore
    msg_val: O2Linear

    alpha_norm: eqx.nn.LayerNorm
    alpha_vec: Array
    rad_to_alpha: eqx.nn.Linear
    envelope: PolynomialEnvelope
    out_proj: EquivariantChannelLinear

    def __init__(
        self,
        lmax: int,
        c_model: int,
        num_heads: int,
        radial_dim: int,
        cutoff: float,
        *,
        channels_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        alpha_dim: int = 16,
        activation_mode: ActivationMode = "strict",
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        c_by_l = _resolve_channels_tuple(channels_by_l, c_model, self.lmax)
        c_max = max(c_by_l)
        if any(c % num_heads != 0 for c in c_by_l):
            raise ValueError(
                f"All channels_by_l ({c_by_l}) must be divisible by num_heads ({num_heads})."
            )
        self.channels_by_l = c_by_l
        self.c_model = c_max
        self.is_uniform = _is_uniform_channels(c_by_l, c_max)
        self.num_heads = int(num_heads)
        self.head_dim = c_max // num_heads
        self.alpha_dim = int(alpha_dim)
        self.n_sectors = int(n_sectors)

        k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
        extra_act_dim = (2 + n_sectors * (lmax + 1)) * c_max
        total_extra = extra_act_dim + num_heads * alpha_dim

        self.msg_in = O2Linear(
            lmax,
            3 * c_max,
            2 * c_max,
            c_in_by_l=tuple(3 * c for c in c_by_l),
            c_out_by_l=tuple(2 * c for c in c_by_l),
            extra_m0_out=total_extra,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k1,
        )
        self.rad_to_extra = eqx.nn.Linear(radial_dim, extra_act_dim, dtype=dtype, key=k2)
        self.rad_to_extra = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.rad_to_extra
        )
        self.msg_act = EquivariantSwiGLUCore(
            lmax,
            c_max,
            mode=activation_mode,
            c_hidden_by_l=c_by_l,
            n_sectors=n_sectors,
            is_local_frame=True,
            dtype=dtype,
        )
        self.msg_val = O2Linear(
            lmax,
            c_max,
            c_max,
            c_in_by_l=c_by_l,
            c_out_by_l=c_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k3,
        )

        self.alpha_norm = eqx.nn.LayerNorm(alpha_dim, dtype=dtype)
        self.alpha_norm = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.alpha_norm
        )
        self.alpha_vec = jax.random.normal(k4, (num_heads, alpha_dim), dtype=dtype) / math.sqrt(
            alpha_dim
        )
        self.rad_to_alpha = eqx.nn.Linear(radial_dim, num_heads * alpha_dim, dtype=dtype, key=k5)
        self.rad_to_alpha = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.rad_to_alpha
        )
        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)
        self.out_proj = EquivariantChannelLinear(
            lmax,
            c_max,
            c_max,
            c_in_by_l=c_by_l,
            c_out_by_l=c_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k6,
        )

    def __call__(
        self,
        v_norm: IrrepRep,
        e_norm: IrrepRep,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        radial_emb: Array,
        bond_wigner_d: Array | IrrepTuple,
        node_mask: Array,
        edge_mask: Array,
    ) -> IrrepRep:
        is_tup = isinstance(v_norm, tuple)
        dtype = v_norm[0].dtype if is_tup else v_norm.dtype
        n_nodes = v_norm[0].shape[0] if is_tup else v_norm.shape[0]
        n_edges = edge_src.shape[0]
        d_sh = (self.lmax + 1) ** 2

        if is_tup:
            assert isinstance(e_norm, tuple)
            x_cat_global: IrrepRep = tuple(
                jnp.concatenate([v_l[edge_src], v_l[edge_dst], e_l], axis=1)
                for v_l, e_l in zip(v_norm, e_norm, strict=True)
            )
        else:
            assert not isinstance(e_norm, tuple)
            x_cat_global = jnp.concatenate([v_norm[edge_src], v_norm[edge_dst], e_norm], axis=1)
        x_cat_local = rotate_to_local(bond_wigner_d, x_cat_global)

        x_two, extra_all = self.msg_in(x_cat_local)
        extra_act_dim = (2 + self.n_sectors * (self.lmax + 1)) * self.c_model
        extra_act = extra_all[:, :extra_act_dim] + (
            radial_emb @ self.rad_to_extra.weight.T + self.rad_to_extra.bias
        )
        alpha_raw = extra_all[:, extra_act_dim:] + (
            radial_emb @ self.rad_to_alpha.weight.T + self.rad_to_alpha.bias
        )

        # In magnetic 4-sector mode, also inject 0ee magnetic dot-product scalar into attention logits
        if self.n_sectors == 4:
            if isinstance(x_cat_local, tuple):
                mag_dot = jnp.mean(
                    jnp.sum(x_cat_local[0][:, :, 2:4, :] * x_cat_local[0][:, :, 2:4, :], axis=(-2, -1)),
                    axis=-1,
                    keepdims=True,
                )
            else:
                mag_dot = jnp.mean(
                    jnp.sum(x_cat_local[:, :, 2:4, :] * x_cat_local[:, :, 2:4, :], axis=(-2, -1)),
                    axis=-1,
                    keepdims=True,
                )
            alpha_raw = alpha_raw + 0.1 * mag_dot

        msg_hidden = self.msg_act(x_two, extra_act)
        val_local = self.msg_val(msg_hidden)

        alpha_heads = alpha_raw.reshape(n_edges, self.num_heads, self.alpha_dim)
        a_mean = jnp.mean(alpha_heads, axis=-1, keepdims=True)
        a_var = jnp.var(alpha_heads, axis=-1, keepdims=True)
        eps = jnp.asarray(self.alpha_norm.eps, dtype=dtype)
        alpha_normed = (alpha_heads - a_mean) * jax.lax.rsqrt(a_var + eps)
        if self.alpha_norm.weight is not None:
            alpha_normed = alpha_normed * self.alpha_norm.weight
        if self.alpha_norm.bias is not None:
            alpha_normed = alpha_normed + self.alpha_norm.bias

        alpha_act = smooth_leaky_relu(alpha_normed, negative_slope=0.2)
        logits = jnp.einsum("eha,ha->eh", alpha_act, self.alpha_vec)

        valid_env = self.envelope(edge_dist) * edge_mask.astype(dtype)
        masked_logits = jnp.where(
            edge_mask[:, None], logits, jnp.asarray(-1e30, dtype=dtype)
        )
        max_per_node = jax.lax.stop_gradient(
            jax.ops.segment_max(masked_logits, edge_src, num_segments=n_nodes)
        )
        shifted_logits = jnp.where(
            edge_mask[:, None],
            jnp.maximum(logits - max_per_node[edge_src], jnp.asarray(-60.0, dtype=dtype)),
            jnp.asarray(-60.0, dtype=dtype),
        )
        exp_weights = valid_env[:, None] * jnp.exp(shifted_logits)
        denom = jax.ops.segment_sum(exp_weights, edge_src, num_segments=n_nodes) + jnp.asarray(
            1e-12, dtype=dtype
        )
        attn = exp_weights / denom[edge_src]

        if isinstance(val_local, tuple):
            weighted_local: IrrepRep = tuple(
                val_l.reshape(n_edges, self.num_heads, c_l // self.num_heads, self.n_sectors, 2 * l + 1)
                * attn[:, :, None, None, None]
                for l, (val_l, c_l) in enumerate(zip(val_local, self.channels_by_l, strict=True))
            )
            weighted_local = tuple(
                w_l.reshape(n_edges, c_l, self.n_sectors, 2 * l + 1)
                for l, (w_l, c_l) in enumerate(zip(weighted_local, self.channels_by_l, strict=True))
            )
            weighted_global = rotate_to_global(bond_wigner_d, weighted_local)
            assert isinstance(weighted_global, tuple)
            agg_nodes: IrrepRep = tuple(
                jax.ops.segment_sum(wg_l, edge_src, num_segments=n_nodes) for wg_l in weighted_global
            )
            out = self.out_proj(agg_nodes)
            assert isinstance(out, tuple)
            n_mask = node_mask[:, None, None, None].astype(dtype)
            return tuple(o_l * n_mask for o_l in out)

        if self.is_uniform:
            val_heads = val_local.reshape(
                n_edges, self.num_heads, self.head_dim, self.n_sectors, d_sh
            )
            weighted_local_arr = (val_heads * attn[:, :, None, None, None]).reshape(
                n_edges, self.c_model, self.n_sectors, d_sh
            )
        else:
            head_idx = jnp.arange(self.c_model, dtype=jnp.int32) % self.num_heads
            weighted_local_arr = val_local * attn[:, head_idx, None, None]
        weighted_global_arr = rotate_to_global(bond_wigner_d, weighted_local_arr)

        agg_nodes_arr = jax.ops.segment_sum(weighted_global_arr, edge_src, num_segments=n_nodes)
        out_arr = self.out_proj(agg_nodes_arr)
        return out_arr * node_mask[:, None, None, None].astype(dtype)


class ELCTBlock(eqx.Module):
    """Single DeepH-2 `O(2) x Z_2^T` Equivariant Local-Coordinate Transformer block."""

    v_norm1: EquivariantMergeLayerNorm
    e_norm1: EquivariantMergeLayerNorm
    attn: SO2MultiHeadVertexAttention

    v_norm2: EquivariantMergeLayerNorm
    v_ffn: GlobalVertexFFN

    v_norm3: EquivariantMergeLayerNorm
    e_norm2: EquivariantMergeLayerNorm
    e_ffn: LocalBondFFN
    envelope: PolynomialEnvelope

    def __init__(
        self,
        lmax: int,
        c_model: int,
        num_heads: int,
        ffn_hidden: int,
        radial_dim: int,
        cutoff: float,
        *,
        channels_by_l: tuple[int, ...] | None = None,
        n_sectors: int = 2,
        activation_mode: ActivationMode = "strict",
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        c_by_l = _resolve_channels_tuple(channels_by_l, c_model, lmax)
        c_max = max(c_by_l)
        ffn_by_l = tuple(max(1, round(c * ffn_hidden / c_max)) for c in c_by_l)
        ffn_max = max(ffn_by_l)
        self.v_norm1 = EquivariantMergeLayerNorm(
            lmax, c_max, channels_by_l=c_by_l, n_sectors=n_sectors, dtype=dtype
        )
        self.e_norm1 = EquivariantMergeLayerNorm(
            lmax, c_max, channels_by_l=c_by_l, n_sectors=n_sectors, dtype=dtype
        )
        self.attn = SO2MultiHeadVertexAttention(
            lmax=lmax,
            c_model=c_max,
            num_heads=num_heads,
            radial_dim=radial_dim,
            cutoff=cutoff,
            channels_by_l=c_by_l,
            n_sectors=n_sectors,
            activation_mode=activation_mode,
            dtype=dtype,
            key=k1,
        )

        self.v_norm2 = EquivariantMergeLayerNorm(
            lmax, c_max, channels_by_l=c_by_l, n_sectors=n_sectors, dtype=dtype
        )
        self.v_ffn = GlobalVertexFFN(
            lmax=lmax,
            c_model=c_max,
            c_hidden=ffn_max,
            mode=activation_mode,
            channels_by_l=c_by_l,
            c_hidden_by_l=ffn_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k2,
        )

        self.v_norm3 = EquivariantMergeLayerNorm(
            lmax, c_max, channels_by_l=c_by_l, n_sectors=n_sectors, dtype=dtype
        )
        self.e_norm2 = EquivariantMergeLayerNorm(
            lmax, c_max, channels_by_l=c_by_l, n_sectors=n_sectors, dtype=dtype
        )
        self.e_ffn = LocalBondFFN(
            lmax=lmax,
            c_in=3 * c_max,
            c_hidden=ffn_max,
            c_out=c_max,
            radial_dim=radial_dim,
            mode=activation_mode,
            c_in_by_l=tuple(3 * c for c in c_by_l),
            c_hidden_by_l=ffn_by_l,
            c_out_by_l=c_by_l,
            n_sectors=n_sectors,
            dtype=dtype,
            key=k3,
        )
        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)

    def __call__(
        self,
        v: IrrepRep,
        e: IrrepRep,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        radial_emb: Array,
        bond_wigner_d: Array | IrrepTuple,
        node_mask: Array,
        edge_mask: Array,
    ) -> tuple[IrrepRep, IrrepRep]:
        dv = self.attn(
            self.v_norm1(v),
            self.e_norm1(e),
            edge_src,
            edge_dst,
            edge_dist,
            radial_emb,
            bond_wigner_d,
            node_mask,
            edge_mask,
        )
        if isinstance(v, tuple):
            assert isinstance(e, tuple) and isinstance(dv, tuple)
            dtype = v[0].dtype
            v = tuple(vl + dvl for vl, dvl in zip(v, dv, strict=True))
            v_mask_f = node_mask[:, None, None, None].astype(dtype)
            dv_ffn = self.v_ffn(self.v_norm2(v))
            assert isinstance(dv_ffn, tuple)
            v = tuple(vl + dfl * v_mask_f for vl, dfl in zip(v, dv_ffn, strict=True))

            v_n3 = self.v_norm3(v)
            e_n2 = self.e_norm2(e)
            assert isinstance(v_n3, tuple) and isinstance(e_n2, tuple)
            edge_cat_global: IrrepRep = tuple(
                jnp.concatenate([vn_l[edge_src], vn_l[edge_dst], en_l], axis=1)
                for vn_l, en_l in zip(v_n3, e_n2, strict=True)
            )
            edge_cat_local = rotate_to_local(bond_wigner_d, edge_cat_global)
            de_local = self.e_ffn(edge_cat_local, radial_emb)
            de_global = rotate_to_global(bond_wigner_d, de_local)
            assert isinstance(de_global, tuple)
            valid_env = (self.envelope(edge_dist) * edge_mask.astype(dtype))[:, None, None, None]
            e = tuple(el + del_l * valid_env for el, del_l in zip(e, de_global, strict=True))
            return v, e

        assert not isinstance(e, tuple) and not isinstance(dv, tuple)
        v = v + dv

        v_mask_f = node_mask[:, None, None, None].astype(v.dtype)
        v = v + self.v_ffn(self.v_norm2(v)) * v_mask_f

        v_n3 = self.v_norm3(v)
        e_n2 = self.e_norm2(e)
        edge_cat_global_arr = jnp.concatenate([v_n3[edge_src], v_n3[edge_dst], e_n2], axis=1)
        edge_cat_local_arr = rotate_to_local(bond_wigner_d, edge_cat_global_arr)

        de_local_arr = self.e_ffn(edge_cat_local_arr, radial_emb)
        de_global_arr = rotate_to_global(bond_wigner_d, de_local_arr)
        valid_env = (self.envelope(edge_dist) * edge_mask.astype(v.dtype))[:, None, None, None]
        e = e + de_global_arr * valid_env
        return v, e
