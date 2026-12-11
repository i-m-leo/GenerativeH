"""Magnetic basis expansions and exchange invariants combining mTACE (`arXiv:2608.16592v2`)
and xDeepH (`Nat. Comput. Sci. 2023`, Li He Dissertation Ch. 4).

Key physical properties:
  1. Atomic magnetic moments `m_i` transform as time-odd axial vectors (`1eO`):
       - Under spatial `Q in O(3)`: `m_i -> det(Q) Q m_i` (invariant under inversion `-I_3`).
       - Under time reversal `T`: `m_i -> -m_i`.
  2. Smoothness at zero magnetic moment (`m_i = 0`):
       - Radial magnitude uses shifted first-kind Chebyshev polynomials `T_n(1 - 2 min(u^2, 1)) - 1`
         on squared scaled moment `u^2 = ||m_i||^2 / m_cut^2` (polynomial in `(m_x, m_y, m_z)`,
         vanishing identically at `m_i = 0` with zero `sqrt` gradient singularity).
       - Angular representation uses regular solid harmonics `R^{(l)}(m_i) = ||m_i||^l Y^{(l)}(m_hat_i)`,
         homogeneous Cartesian polynomials smooth and vanishing at `m_i = 0` for `l >= 1`, with
         even spatial parity `p = +1` for all `l` and alternating time parity `t = (-1)^l`.
  3. Symmetry-distinct SOC vs. non-SOC magnetic representations:
       - With SOC (`G_SOC = O(3)_{space+spin} x Z_2^T`): full regular solid harmonics inject into
         even-`l` (`sector 0: 0ee, 2ee, ...`) and odd-`l` (`sector 3: 1eo, 3eo, ...`) channels.
       - Without SOC (`G_non-SOC = O(3)_space x SO(3)_spin x Z_2^T`): only `SO(3)_spin`-invariant
         inner products `[R^{(l)}(m_i) (x) R^{(l)}(m_j)]_{L=0}` enter the spatial backbone, while
         spin orientation enters exclusively through spin-1 exchange vectors at readout.
"""

from __future__ import annotations

import math

import e3nn_jax as e3nn
import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from generative_h.so2_ops import IrrepRep
from generative_h.symmetry import PHYS_TO_E3NN


class ChebyshevMagneticRadialBasis(eqx.Module):
    """Shifted Chebyshev polynomial basis `T_n(m_tilde) - 1` on squared scaled moment magnitude.

    Follows `arXiv:2608.16592v2` Appendix E (Eq. 37), shifted by `-1` so features vanish
    identically at `m_i = 0`, enabling seamless transfer from non-magnetic pretrained models.
    """

    mag_cutoff: float = eqx.field(static=True)
    num_basis: int = eqx.field(static=True)

    def __init__(self, mag_cutoff: float = 5.0, num_basis: int = 8) -> None:
        if mag_cutoff <= 0.0:
            raise ValueError(f"mag_cutoff must be positive, got {mag_cutoff}")
        if num_basis < 1:
            raise ValueError(f"num_basis must be >= 1, got {num_basis}")
        self.mag_cutoff = float(mag_cutoff)
        self.num_basis = int(num_basis)

    def __call__(self, mag_moments: Array) -> Array:
        """Map `(N, 3)` magnetic moments (in Bohr magnetons) -> `(N, num_basis)` `0ee` invariants."""
        dt = mag_moments.dtype
        inv_cut_sq = jnp.asarray(1.0 / (self.mag_cutoff * self.mag_cutoff), dtype=dt)
        u_sq = jnp.sum(mag_moments * mag_moments, axis=-1) * inv_cut_sq
        one = jnp.ones((), dtype=dt)
        two = jnp.asarray(2.0, dtype=dt)
        m_tilde = one - two * jnp.minimum(u_sq, one)  # in [-1, 1], equals +1 at m=0

        t_prev = jnp.ones_like(m_tilde)
        t_curr = m_tilde
        polys = [t_curr - one]
        for _ in range(2, self.num_basis + 1):
            t_next = two * m_tilde * t_curr - t_prev
            polys.append(t_next - one)
            t_prev, t_curr = t_curr, t_next
        return jnp.stack(polys, axis=-1)


def magnetic_regular_solid_harmonics(lmax_mag: int, mag_moments: Array) -> Array:
    """Evaluate regular solid harmonics `R^{(l)}(m_i) = ||m_i||^l Y^{(l)}(m_hat_i)` for `l=0..lmax_mag`.

    Evaluated directly as homogeneous Cartesian polynomials (`normalize=False`), avoiding any
    division by `||m_i||` so values and derivatives are `C^infty` smooth at `m_i = 0`.
    Returns shape `(..., (lmax_mag + 1)**2)` in physical `(y, z, x)` real SH order.
    """
    irreps_str = " + ".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax_mag + 1))
    c = jnp.asarray(PHYS_TO_E3NN, dtype=mag_moments.dtype)
    m_e3nn = jnp.einsum("ij,...j->...i", c, mag_moments)
    rsh = e3nn.spherical_harmonics(irreps_str, m_e3nn, normalize=False, normalization="component")
    return rsh.array.astype(mag_moments.dtype)


def non_soc_exchange_edge_invariants(
    lmax_mag: int,
    mag_moments: Array,
    edge_src: Array,
    edge_dst: Array,
) -> Array:
    """Compute `SO(3)_spin`-invariant edge inner products `bigoplus_{l=1}^{L_mag} [M_i^{(l)} x M_j^{(l)}]_{L=0}`.

    Implements `M_{ij}^{non-SOC}` from Eq. (16) of `arXiv:2608.16592v2`. Preserves relative-spin
    exchange correlations (`m_i . m_j`, `(m_i . m_j)^2`, ...) while remaining strictly invariant
    under independent global spin rotations `Q_s in SO(3)_spin`, spatial `O(3)_space`, and `T`.
    """
    rsh = magnetic_regular_solid_harmonics(lmax_mag, mag_moments)
    rsh_i = rsh[edge_src]
    rsh_j = rsh[edge_dst]
    invariants = []
    for l in range(1, lmax_mag + 1):
        sl = slice(l * l, (l + 1) * (l + 1))
        scale = jnp.asarray(1.0 / math.sqrt(2 * l + 1), dtype=mag_moments.dtype)
        dot_l = jnp.sum(rsh_i[:, sl] * rsh_j[:, sl], axis=-1) * scale
        invariants.append(dot_l)
    return jnp.stack(invariants, axis=-1)


def cartesian_moment_to_pauli_order(mag_moments: Array) -> Array:
    """Reorder Cartesian `(m_x, m_y, m_z)` -> physical `l_s = 1e` order `(m_y, m_z, m_x)` (`PHYS_TO_E3NN`)."""
    c = jnp.asarray(PHYS_TO_E3NN, dtype=mag_moments.dtype)
    return jnp.einsum("ij,...j->...i", c, mag_moments)


class MagneticNodeEdgeInjector(eqx.Module):
    """Project smooth magnetic node/edge attributes into `GenerativeHModel` equivariant streams.

    - In locked SOC magnetic mode (`spinful_soc=True`):
        * Projects Chebyshev radial invariants into `(sector=0 [0ee], l=0)` on nodes and edges.
        * Projects regular solid harmonics `R^{(l)}(m_i)` (`l >= 1`) into `sector=0` (`2ee, 4ee`)
          for even `l` and `sector=3` (`1eo, 3eo`, since `p=+1, t=-1 => q=p*(-1)^l=-1`) for odd `l`.
    - In decoupled non-SOC magnetic mode (`spinful_soc=False`):
        * Projects Chebyshev radial invariants onto nodes (`0ee`) and `M_{ij}^{non-SOC}` inner
          products + source/target Chebyshev modulation (Eq. 16-17) onto edge `radial_emb` (`0ee`).
    """

    lmax: int = eqx.field(static=True)
    lmax_mag: int = eqx.field(static=True)
    c_model: int = eqx.field(static=True)
    spinful_soc: bool = eqx.field(static=True)

    cheb_basis: ChebyshevMagneticRadialBasis
    node_rad_lin: eqx.nn.Linear
    edge_src_lin: eqx.nn.Linear
    edge_dst_lin: eqx.nn.Linear
    rsh_weights: Array | None  # (num_species, lmax_mag, c_model) for l=1..lmax_mag in SOC mode
    nonsoc_edge_lin: eqx.nn.Linear | None

    def __init__(
        self,
        num_species: int,
        lmax: int,
        c_model: int,
        radial_dim: int,
        *,
        lmax_mag: int = 2,
        num_mag_radial: int = 8,
        mag_cutoff: float = 5.0,
        spinful_soc: bool = False,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        self.lmax_mag = min(int(lmax_mag), int(lmax))
        self.c_model = int(c_model)
        self.spinful_soc = bool(spinful_soc)

        self.cheb_basis = ChebyshevMagneticRadialBasis(
            mag_cutoff=mag_cutoff, num_basis=num_mag_radial
        )
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)

        def _lin(in_d: int, out_d: int, use_bias: bool, sk: Array) -> eqx.nn.Linear:
            layer = eqx.nn.Linear(in_d, out_d, use_bias=use_bias, dtype=dtype, key=sk)
            return jax.tree_util.tree_map(
                lambda a: a.astype(dtype) if eqx.is_array(a) else a, layer
            )

        # Bias-free so zero magnetic moment produces exact zero perturbation!
        self.node_rad_lin = _lin(num_mag_radial, c_model, False, k1)
        self.edge_src_lin = _lin(num_mag_radial, radial_dim, False, k2)
        self.edge_dst_lin = _lin(num_mag_radial, radial_dim, False, k3)

        if spinful_soc:
            self.rsh_weights = jax.random.normal(
                k4, (num_species, self.lmax_mag, c_model), dtype=dtype
            ) / math.sqrt(max(self.lmax_mag, 1))
            self.nonsoc_edge_lin = None
        else:
            self.rsh_weights = None
            self.nonsoc_edge_lin = _lin(self.lmax_mag, radial_dim, False, k5)

    def __call__(
        self,
        v_init: IrrepRep,
        radial_emb: Array,
        mag_moments: Array,
        species_idx: Array,
        edge_src: Array,
        edge_dst: Array,
        node_mask: Array,
        edge_mask: Array,
    ) -> tuple[IrrepRep, Array]:
        """Inject smooth magnetic features into `(v_init, radial_emb)`."""
        is_tup = isinstance(v_init, tuple)
        dt = v_init[0].dtype if is_tup else v_init.dtype
        n_mask_f = node_mask.astype(dt)
        e_mask_f = edge_mask.astype(dt)
        masked_m = mag_moments * n_mask_f[:, None]

        # 1. Node Chebyshev magnitude features (vanish identically when m_i == 0)
        cheb_n = self.cheb_basis(masked_m) * n_mask_f[:, None]  # (N, N_mag)
        v_mag_0ee = (cheb_n @ self.node_rad_lin.weight.T) * n_mask_f[:, None]  # (N, C)

        # Multiplicative + additive source-target radial modulation (Eq. 17 of arXiv:2608.16592v2)
        m_src_rad = cheb_n[edge_src] @ self.edge_src_lin.weight.T
        m_dst_rad = cheb_n[edge_dst] @ self.edge_dst_lin.weight.T
        rad_delta = (m_src_rad + m_dst_rad + m_src_rad * m_dst_rad) * e_mask_f[:, None]

        if is_tup:
            v_out = list(v_init)
            c0 = v_out[0].shape[1]
            v_out[0] = v_out[0].at[:, :, 0, 0].add(v_mag_0ee[:, :c0])
            if self.spinful_soc and self.rsh_weights is not None:
                rsh = magnetic_regular_solid_harmonics(self.lmax_mag, masked_m)
                w_sp = self.rsh_weights[species_idx]
                for l in range(1, self.lmax_mag + 1):
                    sl = slice(l * l, (l + 1) * (l + 1))
                    target_sector = 0 if (l % 2 == 0) else 3
                    c_l = v_out[l].shape[1]
                    rsh_l = rsh[:, None, sl] * w_sp[:, l - 1, :c_l, None]
                    v_out[l] = v_out[l].at[:, :, target_sector, :].add(
                        rsh_l * n_mask_f[:, None, None]
                    )
            elif self.nonsoc_edge_lin is not None:
                ex_inv = non_soc_exchange_edge_invariants(self.lmax_mag, masked_m, edge_src, edge_dst)
                rad_delta = rad_delta + (ex_inv @ self.nonsoc_edge_lin.weight.T) * e_mask_f[:, None]
            return tuple(v_out), radial_emb + rad_delta * radial_emb

        d_sh = (self.lmax + 1) ** 2
        n_sectors = v_init.shape[2]
        v_delta = jnp.zeros_like(v_init)
        # Add onto (sector=0 [0ee], l=0, m=0)
        mask_s0_0 = jnp.zeros((1, 1, n_sectors, d_sh), dtype=dt).at[0, 0, 0, 0].set(1.0)
        v_delta = v_delta + v_mag_0ee[:, :, None, None] * mask_s0_0

        if self.spinful_soc and self.rsh_weights is not None:
            rsh = magnetic_regular_solid_harmonics(self.lmax_mag, masked_m)  # (N, (L_mag+1)^2)
            w_sp = self.rsh_weights[species_idx]  # (N, L_mag, C)
            for l in range(1, self.lmax_mag + 1):
                sl = slice(l * l, (l + 1) * (l + 1))
                # Even l -> 2ee, 4ee (sector 0); Odd l -> 1eo, 3eo (sector 3: t=-1, q=p*(-1)^l=-1)!
                target_sector = 0 if (l % 2 == 0) else 3
                rsh_l = rsh[:, None, sl] * w_sp[:, l - 1, :, None]  # (N, C, 2l+1)
                pad_d = jnp.pad(rsh_l, ((0, 0), (0, 0), (l * l, d_sh - (l + 1) * (l + 1))))
                sec_one_hot = (
                    jnp.zeros((1, 1, n_sectors, 1), dtype=dt).at[0, 0, target_sector, 0].set(1.0)
                )
                v_delta = (
                    v_delta + (pad_d[:, :, None, :] * n_mask_f[:, None, None, None]) * sec_one_hot
                )
        elif self.nonsoc_edge_lin is not None:
            ex_inv = non_soc_exchange_edge_invariants(self.lmax_mag, masked_m, edge_src, edge_dst)
            rad_delta = rad_delta + (ex_inv @ self.nonsoc_edge_lin.weight.T) * e_mask_f[:, None]

        return v_init + v_delta, radial_emb + rad_delta * radial_emb
