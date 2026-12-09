"""DeepH-2 Equivariant Local-Coordinate Transformer (`ELCTBlock`, `arXiv:2401.17015`)
upgraded with EquiformerV3 (`arXiv:2604.09130`) innovations:
  1. Pre-norm `EquivariantMergeLayerNorm` preserving cross-degree magnitude ratios.
  2. Bond-aligned `O2Linear` + nonlinear `EquivariantSwiGLUCore` value message pathway
     weighted by smooth polynomial cutoff multi-head attention (`O(|E|)` vertex aggregation).
  3. Dedicated `O(|E|)` bond-frame `LocalBondFFN` edge update stream predicting off-site
     Hamiltonian blocks without `O(|E| * <k>)` line-graph message passing overhead.
"""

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
    O2Linear,
    rotate_to_global,
    rotate_to_local,
)


class SO2MultiHeadVertexAttention(eqx.Module):
    """Bond-aligned O(2)/SO(2) multi-head graph attention with smooth radius cutoff."""

    lmax: int = eqx.field(static=True)
    c_model: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    alpha_dim: int = eqx.field(static=True)

    msg_in: O2Linear
    rad_to_extra: eqx.nn.Linear
    msg_act: EquivariantSwiGLUCore
    msg_val: O2Linear

    alpha_norm: eqx.nn.LayerNorm
    alpha_vec: Array  # (num_heads, alpha_dim)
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
        alpha_dim: int = 16,
        activation_mode: ActivationMode = "strict",
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        if c_model % num_heads != 0:
            raise ValueError(f"c_model ({c_model}) must be divisible by num_heads ({num_heads}).")
        self.lmax = int(lmax)
        self.c_model = int(c_model)
        self.num_heads = int(num_heads)
        self.head_dim = c_model // num_heads
        self.alpha_dim = int(alpha_dim)

        k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
        extra_act_dim = (2 + 2 * (lmax + 1)) * c_model
        total_extra = extra_act_dim + num_heads * alpha_dim

        # Concatenate (v_src, v_dst, e_ij) in bond frame -> 3 * c_model channels
        self.msg_in = O2Linear(
            lmax, 3 * c_model, 2 * c_model, extra_m0_out=total_extra, dtype=dtype, key=k1
        )
        self.rad_to_extra = eqx.nn.Linear(radial_dim, extra_act_dim, dtype=dtype, key=k2)
        self.rad_to_extra = jax.tree_util.tree_map(
            lambda a: a.astype(dtype) if eqx.is_array(a) else a, self.rad_to_extra
        )
        self.msg_act = EquivariantSwiGLUCore(lmax, c_model, mode=activation_mode, dtype=dtype)
        self.msg_val = O2Linear(lmax, c_model, c_model, dtype=dtype, key=k3)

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
        self.out_proj = EquivariantChannelLinear(lmax, c_model, c_model, dtype=dtype, key=k6)

    def __call__(
        self,
        v_norm: Array,
        e_norm: Array,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        radial_emb: Array,
        bond_wigner_d: Array,
        node_mask: Array,
        edge_mask: Array,
    ) -> Array:
        n_nodes = v_norm.shape[0]
        n_edges = edge_src.shape[0]
        d_sh = (self.lmax + 1) ** 2

        # Gather (v_i, v_j, e_ij) and rotate into bond frame (z' || r_ij)
        x_cat_global = jnp.concatenate(
            [v_norm[edge_src], v_norm[edge_dst], e_norm], axis=1
        )  # (E, 3*C, 2, D)
        x_cat_local = rotate_to_local(bond_wigner_d, x_cat_global)

        x_two, extra_all = self.msg_in(x_cat_local)
        extra_act_dim = (2 + 2 * (self.lmax + 1)) * self.c_model
        extra_act = extra_all[:, :extra_act_dim] + jax.vmap(self.rad_to_extra)(radial_emb)
        alpha_raw = extra_all[:, extra_act_dim:] + jax.vmap(self.rad_to_alpha)(radial_emb)

        # Nonlinear local-frame value message
        msg_hidden = self.msg_act(x_two, extra_act)
        val_local = self.msg_val(msg_hidden)  # (E, C, 2, D)

        # EquiformerV3 smooth-cutoff multi-head attention logits
        alpha_heads = alpha_raw.reshape(n_edges, self.num_heads, self.alpha_dim)
        alpha_normed = jax.vmap(jax.vmap(self.alpha_norm))(alpha_heads)
        alpha_act = smooth_leaky_relu(alpha_normed, negative_slope=0.2)
        logits = jnp.einsum("eha,ha->eh", alpha_act, self.alpha_vec)  # (E, H)

        valid_env = self.envelope(edge_dist) * edge_mask.astype(v_norm.dtype)
        masked_logits = jnp.where(
            edge_mask[:, None], logits, jnp.asarray(-1e30, dtype=v_norm.dtype)
        )
        max_per_node = jax.ops.segment_max(masked_logits, edge_src, num_segments=n_nodes)
        exp_weights = valid_env[:, None] * jnp.exp(
            jnp.clip(logits - max_per_node[edge_src], -60.0, 0.0)
        )
        denom = jax.ops.segment_sum(exp_weights, edge_src, num_segments=n_nodes) + jnp.asarray(
            1e-12, dtype=v_norm.dtype
        )
        attn = exp_weights / denom[edge_src]  # (E, H)

        # Weight multi-head value messages and counter-rotate back to global crystal frame
        val_heads = val_local.reshape(n_edges, self.num_heads, self.head_dim, 2, d_sh)
        weighted_local = (val_heads * attn[:, :, None, None, None]).reshape(
            n_edges, self.c_model, 2, d_sh
        )
        weighted_global = rotate_to_global(bond_wigner_d, weighted_local)

        agg_nodes = jax.ops.segment_sum(weighted_global, edge_src, num_segments=n_nodes)
        out = self.out_proj(agg_nodes)
        return out * node_mask[:, None, None, None].astype(v_norm.dtype)


class ELCTBlock(eqx.Module):
    """Single DeepH-2 Equivariant Local-Coordinate Transformer block (`vertex` + `edge` update)."""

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
        activation_mode: ActivationMode = "strict",
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.v_norm1 = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)
        self.e_norm1 = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)
        self.attn = SO2MultiHeadVertexAttention(
            lmax=lmax,
            c_model=c_model,
            num_heads=num_heads,
            radial_dim=radial_dim,
            cutoff=cutoff,
            activation_mode=activation_mode,
            dtype=dtype,
            key=k1,
        )

        self.v_norm2 = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)
        self.v_ffn = GlobalVertexFFN(
            lmax=lmax,
            c_model=c_model,
            c_hidden=ffn_hidden,
            mode=activation_mode,
            dtype=dtype,
            key=k2,
        )

        self.v_norm3 = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)
        self.e_norm2 = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)
        self.e_ffn = LocalBondFFN(
            lmax=lmax,
            c_in=3 * c_model,
            c_hidden=ffn_hidden,
            c_out=c_model,
            radial_dim=radial_dim,
            mode=activation_mode,
            dtype=dtype,
            key=k3,
        )
        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)

    def __call__(
        self,
        v: Array,
        e: Array,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        radial_emb: Array,
        bond_wigner_d: Array,
        node_mask: Array,
        edge_mask: Array,
    ) -> tuple[Array, Array]:
        # 1. Vertex multi-head bond-aligned SO(2) attention + residual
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
        v = v + dv

        # 2. Vertex global equivariant FFN + residual
        v_mask_f = node_mask[:, None, None, None].astype(v.dtype)
        v = v + self.v_ffn(self.v_norm2(v)) * v_mask_f

        # 3. O(|E|) local-frame O(2) edge update using updated vertices (v_i, v_j, e_ij)
        v_n3 = self.v_norm3(v)
        e_n2 = self.e_norm2(e)
        edge_cat_global = jnp.concatenate([v_n3[edge_src], v_n3[edge_dst], e_n2], axis=1)
        edge_cat_local = rotate_to_local(bond_wigner_d, edge_cat_global)

        de_local = self.e_ffn(edge_cat_local, radial_emb)
        de_global = rotate_to_global(bond_wigner_d, de_local)
        valid_env = (self.envelope(edge_dist) * edge_mask.astype(v.dtype))[:, None, None, None]
        e = e + de_global * valid_env
        return v, e
