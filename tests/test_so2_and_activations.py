"""Unit tests for O2Linear, EquivariantMergeLayerNorm, smooth cutoff, and dual SwiGLU modes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from generative_h.activation import GlobalVertexFFN, PolynomialEnvelope
from generative_h.norm import EquivariantMergeLayerNorm
from generative_h.so2_ops import (
    O2Linear,
    compute_bond_wigner_d,
    rotate_to_global,
    rotate_to_local,
)
from generative_h.symmetry import physical_wigner_d

jax.config.update("jax_enable_x64", True)


def _apply_full_o3_to_feature(x: jnp.ndarray, lmax: int, o3_mat: jnp.ndarray) -> jnp.ndarray:
    """Transform `(..., C, 2, (lmax+1)**2)` by exact O(3) Wigner-D for sigma=+1 and sigma=-1."""
    ir_pos = " + ".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))
    ir_neg = " + ".join(f"{l}{'o' if l % 2 == 0 else 'e'}" for l in range(lmax + 1))
    d_pos = physical_wigner_d(ir_pos, o3_mat)
    d_neg = physical_wigner_d(ir_neg, o3_mat)
    x_pos = jnp.einsum("ij,...cj->...ci", d_pos, x[..., 0, :])
    x_neg = jnp.einsum("ij,...cj->...ci", d_neg, x[..., 1, :])
    return jnp.stack([x_pos, x_neg], axis=-2)


def test_o2_linear_full_o3_and_gauge_invariance() -> None:
    """Verify bond-frame O2Linear commutes with arbitrary 3D rotations and spatial inversion."""
    lmax = 3
    d_sh = (lmax + 1) ** 2
    key = jax.random.PRNGKey(101)
    k1, k2 = jax.random.split(key)

    layer = O2Linear(lmax=lmax, c_in=4, c_out=5, extra_m0_out=6, key=k1)
    x = jax.random.normal(k2, (3, 4, 2, d_sh), dtype=jnp.float64)
    bonds = jnp.array([[0.8, -0.9, 0.4], [-0.2, 0.1, 1.3], [0.0, 0.0, -1.5]], dtype=jnp.float64)

    def _forward(feat: jnp.ndarray, r_vecs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        wd = compute_bond_wigner_d(r_vecs, lmax)
        loc = rotate_to_local(wd, feat)
        y_loc, extra = layer(loc)
        return rotate_to_global(wd, y_loc), extra

    y_orig, s_orig = _forward(x, bonds)
    rot = Rotation.from_euler("zyx", [1.14, -0.71, 2.23]).as_matrix()

    for sign in (1.0, -1.0):
        o3_mat = jnp.asarray(sign * rot, dtype=jnp.float64)
        x_rot = _apply_full_o3_to_feature(x, lmax, o3_mat)
        bonds_rot = bonds @ o3_mat.T
        y_rot, s_rot = _forward(x_rot, bonds_rot)
        y_exp = _apply_full_o3_to_feature(y_orig, lmax, o3_mat)

        np.testing.assert_allclose(np.asarray(y_rot), np.asarray(y_exp), atol=1e-13)
        np.testing.assert_allclose(np.asarray(s_rot), np.asarray(s_orig), atol=1e-13)


def test_merged_layernorm_and_strict_vs_s2_activations() -> None:
    """Verify Merged LayerNorm, strict SwiGLU O(3) equivariance, and S^2 parity conservation."""
    lmax = 3
    d_sh = (lmax + 1) ** 2
    key = jax.random.PRNGKey(202)
    k1, k2, k3 = jax.random.split(key, 3)

    x = jax.random.normal(k1, (2, 6, 2, d_sh), dtype=jnp.float64)
    ln = EquivariantMergeLayerNorm(lmax=lmax, channels=6)
    ffn_strict = GlobalVertexFFN(lmax=lmax, c_model=6, c_hidden=8, mode="strict", key=k2)
    ffn_s2 = GlobalVertexFFN(lmax=lmax, c_model=6, c_hidden=8, mode="s2", key=k3)

    rot = Rotation.from_euler("zyx", [-0.63, 0.94, 0.48]).as_matrix()
    for sign in (1.0, -1.0):
        o3_mat = jnp.asarray(sign * rot, dtype=jnp.float64)
        x_rot = _apply_full_o3_to_feature(x, lmax, o3_mat)

        # Merged LayerNorm: exact O(3) equivariance
        np.testing.assert_allclose(
            np.asarray(ln(x_rot)),
            np.asarray(_apply_full_o3_to_feature(ln(x), lmax, o3_mat)),
            atol=1e-13,
        )

        # Strict mode FFN: exact continuous O(3) equivariance (<1e-13)
        np.testing.assert_allclose(
            np.asarray(ffn_strict(x_rot)),
            np.asarray(_apply_full_o3_to_feature(ffn_strict(x), lmax, o3_mat)),
            atol=1e-13,
        )

    # S^2 grid mode: exact spatial inversion (-I_3) parity conservation (<1e-13)
    inv_mat = -jnp.eye(3, dtype=jnp.float64)
    x_inv = _apply_full_o3_to_feature(x, lmax, inv_mat)
    np.testing.assert_allclose(
        np.asarray(ffn_s2(x_inv)),
        np.asarray(_apply_full_o3_to_feature(ffn_s2(x), lmax, inv_mat)),
        atol=1e-13,
    )

    # Smooth cutoff envelope vanishes smoothly at and beyond cutoff
    env = PolynomialEnvelope(cutoff=5.0, exponent=5)
    val_at_rc, grad_at_rc = jax.value_and_grad(lambda d: env(d))(jnp.array(4.999999))
    assert float(val_at_rc) < 1e-12
    assert abs(float(grad_at_rc)) < 1e-10
    assert float(env(jnp.array(5.0))) == 0.0
    assert float(env(jnp.array(6.2))) == 0.0
