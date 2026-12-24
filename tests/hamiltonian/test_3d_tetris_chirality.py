"""Automated 3D Tetris chirality & mirror-enantiomer Hamiltonian equivariance regression tests.

Benchmarks `GenerativeH`'s parity-complete local `O(2)` backbone (`arXiv:2608.16592`) and
channel-flexible `channels_by_l` (`eSCN`) on the classic 8-piece 3D Tetris suite
(Thomas et al., `arXiv:1802.08219`; Geiger & Smidt, `e3nn` `arXiv:2207.09453`):
  1. Right- and left-handed chiral screw tetrominoes (`chiral_1`, `chiral_2`) share identical
     pairwise distances and angles, yet produce strictly nonzero, equal-and-opposite global
     `0o` pseudoscalars (`s_R == -s_L` to `< 1e-13`) that remain invariant under `SO(3)`,
     while all 6 achiral pieces yield exact zero `0o` (`< 1e-12`).
  2. Full `s+p+d` `GenerativeHModel` Hamiltonian blocks on `chiral_1` and `chiral_2` transform
     into one another under mirror reflection `M_y = diag(1, -1, 1)` (`det = -1`) to `< 1e-12`,
     with chiral-odd matrix elements (`<p_y | H_00 | d_{xz}>`) flipping sign identically.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from generative_h.activation import RadialBesselMLP
from generative_h.elct import ELCTBlock
from generative_h.graph import CrystalStructure, PeriodicCrystalGraph, build_periodic_graph
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.so2_ops import (
    _active_cl_mask,
    _degree_index_map,
    _scalar_00_mask,
    compute_bond_wigner_d,
)
from generative_h.symmetry import physical_spherical_harmonics, physical_wigner_d

jax.config.update("jax_enable_x64", True)

TETRIS_SHAPES: dict[str, list[list[int]]] = {
    "chiral_1": [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]],
    "chiral_2": [[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, -1, 0]],
    "square": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
    "line": [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]],
    "corner": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "L": [[0, 0, 0], [0, 0, 1], [0, 0, 2], [1, 0, 0]],
    "T": [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 1]],
    "zigzag": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0]],
}


def _make_isolated_tetris_graph(
    coords: np.ndarray,
    *,
    cutoff: float = 3.5,
    box: np.ndarray | None = None,
) -> PeriodicCrystalGraph:
    lattice = np.eye(3, dtype=np.float64) * 20.0 if box is None else box
    centered = coords - np.mean(coords, axis=0, keepdims=True)
    struct = CrystalStructure(
        lattice=lattice,
        atomic_numbers=np.array([6, 6, 6, 6], dtype=np.int32),
        cart_coords=centered,
    )
    return build_periodic_graph(struct, cutoff=cutoff, species_table=(6,))


def test_3d_tetris_pseudoscalar_chirality_and_achiral_zeros() -> None:
    """Verify 3-layer channel-flexible ELCT excites opposite `0o` on chiral pair & 0 on achiral."""
    lmax = 2
    c_by_l = (12, 8, 4)
    c_max = max(c_by_l)
    d_sh = (lmax + 1) ** 2

    keys = jax.random.split(jax.random.PRNGKey(701), 6)
    v_emb = jax.random.normal(keys[0], (c_max,), dtype=jnp.float64) * 0.3
    rad_mlp = RadialBesselMLP(cutoff=3.5, num_basis=8, out_dim=12, dtype=jnp.float64, key=keys[1])
    edge_rad_to_l = jax.random.normal(keys[2], (12, c_max, lmax + 1), dtype=jnp.float64) * 0.3
    blocks = [
        ELCTBlock(
            lmax=lmax,
            c_model=c_max,
            num_heads=4,
            ffn_hidden=16,
            radial_dim=12,
            cutoff=3.5,
            channels_by_l=c_by_l,
            dtype=jnp.float64,
            key=keys[3 + i],
        )
        for i in range(3)
    ]

    @jax.jit
    def eval_pseudoscalar(g: PeriodicCrystalGraph) -> jax.Array:
        v = v_emb[None, :, None, None] * jnp.asarray(_scalar_00_mask(d_sh), dtype=jnp.float64)
        v = jnp.broadcast_to(v, (g.species_idx.shape[0], c_max, 2, d_sh))
        rad = rad_mlp(g.edge_dist)
        sh = physical_spherical_harmonics(lmax, g.edge_vec, normalize=True)
        rw = jnp.einsum("er,rcl->ecl", rad, edge_rad_to_l)
        e_pos = rw[:, :, _degree_index_map(lmax)] * sh[:, None, :]
        e = jnp.stack([e_pos, jnp.zeros_like(e_pos)], axis=2) * jnp.asarray(
            _active_cl_mask(c_by_l, lmax), dtype=jnp.float64
        )
        wd = compute_bond_wigner_d(g.edge_vec, lmax)
        for blk in blocks:
            v, e = blk(v, e, g.edge_src, g.edge_dst, g.edge_dist, rad, wd, g.node_mask, g.edge_mask)
        return jnp.sum(v[:, :, 1, 0], axis=0)  # (C_max,) global 0o pseudoscalar

    s0o_by_name = {
        name: np.asarray(
            eval_pseudoscalar(_make_isolated_tetris_graph(np.array(pts, dtype=np.float64)))
        )
        for name, pts in TETRIS_SHAPES.items()
    }

    # 1. Chiral enantiomers must excite a nonzero pseudoscalar with exact opposite signs
    assert np.linalg.norm(s0o_by_name["chiral_1"]) > 1e-4
    np.testing.assert_allclose(
        s0o_by_name["chiral_1"], -s0o_by_name["chiral_2"], atol=1e-13, rtol=1e-12
    )

    # 2. All 6 achiral shapes possess reflection symmetry so their 0o pseudoscalars must vanish
    for achiral_name in ("square", "line", "corner", "L", "T", "zigzag"):
        np.testing.assert_allclose(s0o_by_name[achiral_name], 0.0, atol=1e-12)

    # 3. Continuous 3D proper rotation SO(3) invariance of the chiral pseudoscalar
    rot = Rotation.from_euler("zyx", [1.13, -0.74, 2.05]).as_matrix()
    pts_r_rot = np.array(TETRIS_SHAPES["chiral_1"], dtype=np.float64) @ rot.T
    s0o_rot = np.asarray(
        eval_pseudoscalar(_make_isolated_tetris_graph(pts_r_rot, box=(np.eye(3) * 20.0) @ rot.T))
    )
    np.testing.assert_allclose(s0o_rot, s0o_by_name["chiral_1"], atol=1e-12, rtol=1e-12)


def test_3d_tetris_chiral_enantiomer_hamiltonian_mirror_reflection() -> None:
    """Verify full s+p+d GenerativeHModel maps right- to left-handed Tetris under mirror M_y."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 1, 2),  # 9 spatial orbitals: [s(0), py(1), pz(2), px(3), dxy..dx2-y2(4..8)]
        species_table=(6,),
        lmax=4,
        c_model=16,
        channels_by_l=(16, 12, 8, 8, 4),
        num_layers=3,
        num_heads=4,
        ffn_hidden=24,
        cutoff=4.0,
        activation_mode="strict",
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(702))

    chiral_r = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0]])
    m_y = np.diag([1.0, -1.0, 1.0])  # Mirror reflection across xz-plane (det = -1)
    chiral_l = chiral_r @ m_y.T  # Exact left-handed Tetris enantiomer

    box = np.eye(3, dtype=np.float64) * 20.0
    g_r = _make_isolated_tetris_graph(chiral_r, cutoff=cfg.cutoff, box=box)
    g_l = _make_isolated_tetris_graph(chiral_l, cutoff=cfg.cutoff, box=box @ m_y.T)

    on_r, off_r = model(g_r)
    on_l, off_l = model(g_l)

    d_mirror = np.asarray(physical_wigner_d("0e + 1o + 2e", jnp.asarray(m_y)))
    np.testing.assert_allclose(
        np.asarray(on_l),
        np.einsum("ab,nbc,dc->nad", d_mirror, np.asarray(on_r), d_mirror),
        atol=1e-12,
    )

    lut_r = {
        (
            int(g_r.edge_src[e]),
            int(g_r.edge_dst[e]),
            int(g_r.cell_shifts[e, 0]),
            int(g_r.cell_shifts[e, 1]),
            int(g_r.cell_shifts[e, 2]),
        ): e
        for e in range(g_r.edge_src.shape[0])
    }
    for e_l in range(g_l.edge_src.shape[0]):
        e_r = lut_r[
            (
                int(g_l.edge_src[e_l]),
                int(g_l.edge_dst[e_l]),
                int(g_l.cell_shifts[e_l, 0]),
                int(g_l.cell_shifts[e_l, 1]),
                int(g_l.cell_shifts[e_l, 2]),
            )
        ]
        np.testing.assert_allclose(
            np.asarray(off_l[e_l]),
            d_mirror @ np.asarray(off_r[e_r]) @ d_mirror.T,
            atol=1e-12,
        )

    # Under M_y (y -> -y), p_y (idx 1) has parity -1 while d_{xz} (idx 7) has parity +1,
    # so <p_y | H_00 | d_{xz}> must be nonzero and flip sign between right & left enantiomers!
    h_py_dxz_r = float(on_r[0, 1, 7])
    h_py_dxz_l = float(on_l[0, 1, 7])
    assert abs(h_py_dxz_r) > 1e-5
    np.testing.assert_allclose(h_py_dxz_l, -h_py_dxz_r, atol=1e-13)
