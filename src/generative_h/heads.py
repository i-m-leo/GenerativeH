"""Wigner-Eckart Clebsch-Gordan orbital matrix reconstruction heads with single-GEMM synthesis,
exact Hermiticity, heterogeneous multi-species basis support, and unified 4-regime spin/magnetic physics:

  1. Spinless non-magnetic (`spinful_soc=False, magnetic=False`):
       Real `(d_i, d_j)` blocks invariant under `O(3)_space x Z_2^T`.
  2. Non-magnetic with SOC (`spinful_soc=True, magnetic=False`, DeepH-E3):
       Complex `(2*d_i, 2*d_j)` blocks equivariant under `O(3)_{space+spin}` and strictly `T`-even
       (`T H T^{-1} = H`, guaranteeing exact Kramers degeneracy).
  3. Magnetic with SOC (`spinful_soc=True, magnetic=True`, xDeepH + mTACE `G_SOC`):
       Complex `(2*d_i, 2*d_j)` blocks equivariant under `O(3)_{space+spin} x Z_2^T`, combining
       `t = +1` (`sectors 0:2`) and bias-free `t = -1` (`sectors 2:4`) spinor projections.
  4. Magnetic without SOC (`spinful_soc=False, magnetic=True`, xDeepH Sec. 4.3 + mTACE `G_non-SOC`):
       Decoupled `O(3)_space x SO(3)_spin x Z_2^T` exchange head combining `0ee` charge blocks,
       local + neighbor Weiss-field on-site exchange, spin-polarized hopping (`m_src, m_dst`), and
       noncollinear spin-chirality hopping (`m_src x m_dst`, reducing strictly to real block-diagonal
       `diag(H_up, H_dn)` for collinear `z`-moments).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import e3nn_jax as e3nn
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from generative_h.activation import PolynomialEnvelope
from generative_h.magnetic import cartesian_moment_to_pauli_order
from generative_h.norm import EquivariantMergeLayerNorm
from generative_h.so2_ops import IrrepRep
from generative_h.symmetry import SpinorSOCConverter

Mapping_or_Array = Array | np.ndarray


@functools.cache
def _cached_cg(l1: int, l2: int, L: int) -> np.ndarray:
    return np.asarray(e3nn.clebsch_gordan(l1, l2, L), dtype=np.float64)


def _build_orbital_cg_tensors(
    shell_ls_row: Sequence[int],
    lmax: int,
    shell_ls_col: Sequence[int] | None = None,
    n_orb_pad: int | None = None,
) -> tuple[int, dict[tuple[int, int], np.ndarray]]:
    """Build orthonormal Clebsch-Gordan synthesis tensors per `(sigma_idx, L)` for `B_row (x) B_col`."""
    ls_col = shell_ls_row if shell_ls_col is None else shell_ls_col
    off_r = [0]
    for l in shell_ls_row:
        off_r.append(off_r[-1] + (2 * l + 1))
    n_row = off_r[-1]

    off_c = [0]
    for l in ls_col:
        off_c.append(off_c[-1] + (2 * l + 1))
    n_col = off_c[-1]

    n_pad = max(n_row, n_col) if n_orb_pad is None else int(n_orb_pad)

    buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    for a, l1 in enumerate(shell_ls_row):
        r0, r1 = off_r[a], off_r[a + 1]
        for b, l2 in enumerate(ls_col):
            c0, c1 = off_c[b], off_c[b + 1]
            for L in range(abs(l1 - l2), l1 + l2 + 1):
                if L > lmax:
                    raise ValueError(
                        f"Orbital pair ({l1}, {l2}) requires L={L}, exceeding network lmax={lmax}."
                    )
                sigma = (-1) ** (l1 + l2 + L)
                sigma_idx = 0 if sigma == 1 else 1
                cg_sub = _cached_cg(l1, l2, L)
                full = np.zeros((2 * L + 1, n_pad, n_pad), dtype=np.float64)
                full[:, r0:r1, c0:c1] = np.transpose(cg_sub, (2, 0, 1))
                buckets.setdefault((sigma_idx, L), []).append(full)

    cg_dict = {key: np.stack(mats, axis=0) for key, mats in buckets.items()}
    return n_pad, cg_dict


def _build_soc_ls1_cg_tensors(
    shell_ls_row: Sequence[int],
    lmax: int,
    shell_ls_col: Sequence[int] | None = None,
    n_orb_pad: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Build `(L_orb (x) 1e) -> L_tot` Clebsch-Gordan tensors for `l_s = 1e` SOC channels."""
    ls_col = shell_ls_row if shell_ls_col is None else shell_ls_col
    off_r = [0]
    for l in shell_ls_row:
        off_r.append(off_r[-1] + (2 * l + 1))
    n_row = off_r[-1]

    off_c = [0]
    for l in ls_col:
        off_c.append(off_c[-1] + (2 * l + 1))
    n_col = off_c[-1]
    n_pad = max(n_row, n_col) if n_orb_pad is None else int(n_orb_pad)

    buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    for a, l1 in enumerate(shell_ls_row):
        r0, r1 = off_r[a], off_r[a + 1]
        for b, l2 in enumerate(ls_col):
            c0, c1 = off_c[b], off_c[b + 1]
            for l_orb in range(abs(l1 - l2), l1 + l2 + 1):
                cg_orb = _cached_cg(l1, l2, l_orb)
                for l_tot in range(abs(l_orb - 1), l_orb + 2):
                    if l_tot > lmax:
                        raise ValueError(
                            f"SOC coupling ({l1}x{l2}->L_orb={l_orb}) x 1e requires L_tot={l_tot} > lmax={lmax}."
                        )
                    cg_spin = _cached_cg(l_orb, 1, l_tot)
                    coupled = np.einsum("ijm,mst->tsij", cg_orb, cg_spin)
                    full = np.zeros((2 * l_tot + 1, 3, n_pad, n_pad), dtype=np.float64)
                    full[:, :, r0:r1, c0:c1] = coupled
                    sigma = (-1) ** (l1 + l2 + l_tot)
                    sigma_idx = 0 if sigma == 1 else 1
                    buckets.setdefault((sigma_idx, l_tot), []).append(full)

    return {key: np.stack(mats, axis=0) for key, mats in buckets.items()}


@functools.cache
def _cached_flat_cg_spec(
    shell_ls_row: tuple[int, ...],
    shell_ls_col: tuple[int, ...],
    lmax: int,
    n_orb_pad: int,
    is_vector_spin: bool,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], np.ndarray, np.ndarray | None]:
    """Precompute and cache a single flattened `(K_tot, out_flat)` CG synthesis matrix."""
    if not is_vector_spin:
        _, cg_dict = _build_orbital_cg_tensors(
            shell_ls_row, lmax, shell_ls_col=shell_ls_col, n_orb_pad=n_orb_pad
        )
        out_flat = n_orb_pad * n_orb_pad
    else:
        cg_dict = _build_soc_ls1_cg_tensors(
            shell_ls_row, lmax, shell_ls_col=shell_ls_col, n_orb_pad=n_orb_pad
        )
        out_flat = 3 * n_orb_pad * n_orb_pad

    sorted_keys = tuple(sorted(cg_dict.keys()))
    mults = tuple(int(cg_dict[k].shape[0]) for k in sorted_keys)
    flat_blocks = [
        cg_dict[k].reshape(cg_dict[k].shape[0] * cg_dict[k].shape[1], out_flat) for k in sorted_keys
    ]
    cg_flat = np.concatenate(flat_blocks, axis=0) if flat_blocks else np.zeros((0, out_flat))
    cg_00 = cg_dict[(0, 0)][:, 0, :, :] if ((0, 0) in cg_dict and not is_vector_spin) else None
    return sorted_keys, mults, cg_flat, cg_00


class OrbitalTensorProjection(eqx.Module):
    """Fused single-GEMM equivariant linear projection to orbital matrix blocks."""

    shell_ls_row: tuple[int, ...] = eqx.field(static=True)
    shell_ls_col: tuple[int, ...] = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    n_orb: int = eqx.field(static=True)
    is_vector_spin: bool = eqx.field(static=True)
    time_odd: bool = eqx.field(static=True)
    active_keys: tuple[tuple[int, int], ...] = eqx.field(static=True)

    norm: EquivariantMergeLayerNorm
    weights: tuple[Array, ...]
    bias_0e: Array | None

    def __init__(
        self,
        shell_ls: Sequence[int],
        lmax: int,
        c_model: int,
        num_pair_types: int = 1,
        *,
        shell_ls_col: Sequence[int] | None = None,
        n_orb_pad: int | None = None,
        is_vector_spin: bool = False,
        allow_scalar_bias: bool = True,
        time_odd: bool = False,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        ls_r = tuple(int(x) for x in shell_ls)
        ls_c = ls_r if shell_ls_col is None else tuple(int(x) for x in shell_ls_col)
        n_r = sum(2 * l + 1 for l in ls_r)
        n_c = sum(2 * l + 1 for l in ls_c)
        n_orb = max(n_r, n_c) if n_orb_pad is None else int(n_orb_pad)

        self.shell_ls_row = ls_r
        self.shell_ls_col = ls_c
        self.lmax = int(lmax)
        self.n_orb = int(n_orb)
        self.is_vector_spin = bool(is_vector_spin)
        self.time_odd = bool(time_odd)
        # Disable centering/affine bias on time-odd streams so proj(-x) == -proj(x) identically!
        self.norm = EquivariantMergeLayerNorm(
            lmax, c_model, n_sectors=2, centering=not time_odd, dtype=dtype
        )

        sorted_keys, mults, _, _ = _cached_flat_cg_spec(
            ls_r, ls_c, self.lmax, self.n_orb, self.is_vector_spin
        )
        self.active_keys = sorted_keys

        subkeys = jax.random.split(key, max(len(sorted_keys), 1))
        std = 1.0 / math.sqrt(c_model)
        w_list = []
        bias_0e = None
        use_bias = allow_scalar_bias and (not time_odd)
        for idx, (k_pair, mult) in enumerate(zip(sorted_keys, mults, strict=True)):
            w = jax.random.normal(subkeys[idx], (num_pair_types, c_model, mult), dtype=dtype) * std
            w_list.append(w)
            if k_pair == (0, 0) and use_bias:
                bias_0e = jnp.zeros((num_pair_types, mult), dtype=dtype)

        self.weights = tuple(w_list)
        self.bias_0e = bias_0e

    @property
    def cg_tensors(self) -> tuple[Array, ...]:
        """Empty PyTree tuple (static CG matrices live in module cache, not trainable leaves)."""
        return ()

    def with_initialized_scalar_bias(
        self, mean_onsite_blocks: Mapping_or_Array
    ) -> OrbitalTensorProjection:
        """Return a copy with `bias_0e` initialized from exact O(3)-invariant L=0 traces."""
        if self.bias_0e is None or (0, 0) not in self.active_keys:
            return self
        _, _, _, cg_00_np = _cached_flat_cg_spec(
            self.shell_ls_row, self.shell_ls_col, self.lmax, self.n_orb, self.is_vector_spin
        )
        assert cg_00_np is not None
        cg_00 = jnp.asarray(cg_00_np, dtype=self.bias_0e.dtype)
        h_mean = jnp.asarray(mean_onsite_blocks, dtype=self.bias_0e.dtype)
        new_bias = jnp.einsum("mij,tij->tm", cg_00, h_mean)
        return eqx.tree_at(lambda m: m.bias_0e, self, new_bias)

    def __call__(self, x: IrrepRep, pair_type_idx: Array) -> Array:
        """Project `(B, C, 2, D)` or per-`l` `tuple` features + `(B,)` type indices -> orbital blocks."""
        x_n = self.norm(x)
        is_tup = isinstance(x_n, tuple)
        b_size = x_n[0].shape[0] if is_tup else x_n.shape[0]
        dtype = x_n[0].dtype if is_tup else x_n.dtype
        _, _, cg_flat_np, _ = _cached_flat_cg_spec(
            self.shell_ls_row, self.shell_ls_col, self.lmax, self.n_orb, self.is_vector_spin
        )

        coeff_chunks: list[Array] = []
        arange_b = jnp.arange(b_size, dtype=jnp.int32)
        for idx, (sigma_idx, L) in enumerate(self.active_keys):
            if is_tup:
                feat_l = x_n[L][:, :, sigma_idx, :]
                w_arr = self.weights[idx][:, : feat_l.shape[1], :]
            else:
                sl = slice(L * L, (L + 1) * (L + 1))
                feat_l = x_n[:, :, sigma_idx, sl]
                w_arr = self.weights[idx]
            if w_arr.shape[0] == 1:
                coeffs = jnp.einsum("bck,cm->bmk", feat_l, w_arr[0])
            else:
                coeffs = jnp.einsum("bck,tcm->btmk", feat_l, w_arr)[arange_b, pair_type_idx]
            if (sigma_idx, L) == (0, 0) and self.bias_0e is not None:
                b0 = (
                    self.bias_0e[0][None, :, None]
                    if self.bias_0e.shape[0] == 1
                    else self.bias_0e[pair_type_idx][:, :, None]
                )
                coeffs = coeffs + b0
            coeff_chunks.append(coeffs.reshape(b_size, -1))

        coeffs_flat = jnp.concatenate(coeff_chunks, axis=-1)
        cg_flat = jnp.asarray(cg_flat_np, dtype=dtype)
        out_flat = coeffs_flat @ cg_flat
        if not self.is_vector_spin:
            return out_flat.reshape(b_size, self.n_orb, self.n_orb)
        return out_flat.reshape(b_size, 3, self.n_orb, self.n_orb)


class HeterogeneousOrbitalProjection(eqx.Module):
    """Per-species-pair Wigner-Eckart projection for heterogeneous multi-element bases."""

    n_orb: int = eqx.field(static=True)
    is_vector_spin: bool = eqx.field(static=True)
    projections: tuple[OrbitalTensorProjection, ...]

    def __init__(
        self,
        pair_shells: Sequence[tuple[Sequence[int], Sequence[int]]],
        lmax: int,
        c_model: int,
        n_orb_pad: int,
        *,
        is_vector_spin: bool = False,
        allow_scalar_bias: bool = True,
        time_odd: bool = False,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.n_orb = int(n_orb_pad)
        self.is_vector_spin = bool(is_vector_spin)
        keys = jax.random.split(key, max(len(pair_shells), 1))
        self.projections = tuple(
            OrbitalTensorProjection(
                ls_r,
                lmax,
                c_model,
                num_pair_types=1,
                shell_ls_col=ls_c,
                n_orb_pad=n_orb_pad,
                is_vector_spin=is_vector_spin,
                allow_scalar_bias=allow_scalar_bias,
                time_odd=time_odd,
                dtype=dtype,
                key=keys[t],
            )
            for t, (ls_r, ls_c) in enumerate(pair_shells)
        )

    @property
    def cg_tensors(self) -> tuple[Array, ...]:
        return ()

    def with_initialized_scalar_bias(
        self, mean_onsite_blocks: Mapping_or_Array
    ) -> HeterogeneousOrbitalProjection:
        new_projs = tuple(
            proj.with_initialized_scalar_bias(mean_onsite_blocks[t : t + 1])
            for t, proj in enumerate(self.projections)
        )
        return eqx.tree_at(lambda m: m.projections, self, new_projs)

    def __call__(self, x: IrrepRep, pair_type_idx: Array) -> Array:
        is_tup = isinstance(x, tuple)
        b_size = x[0].shape[0] if is_tup else x.shape[0]
        dt = x[0].dtype if is_tup else x.dtype
        zeros_idx = jnp.zeros((b_size,), dtype=jnp.int32)
        if not self.is_vector_spin:
            out = jnp.zeros((b_size, self.n_orb, self.n_orb), dtype=dt)
            for t, proj in enumerate(self.projections):
                mask = (pair_type_idx == t).astype(dt)[:, None, None]
                out = out + proj(x, zeros_idx) * mask
            return out
        out = jnp.zeros((b_size, 3, self.n_orb, self.n_orb), dtype=dt)
        for t, proj in enumerate(self.projections):
            mask = (pair_type_idx == t).astype(dt)[:, None, None, None]
            out = out + proj(x, zeros_idx) * mask
        return out


OrbitalProjModule = OrbitalTensorProjection | HeterogeneousOrbitalProjection


def _compose_packed_spin_block(
    c0_even: Array,
    c1_even: Array | None,
    c0_odd: Array | None,
    c1_odd: Array | None,
    type_idx: Array,
    pair_spatial_dims: tuple[tuple[int, int], ...],
    d_max: int,
    is_hetero: bool,
) -> Array:
    """Compose `2 x 2` spin blocks packed into active `[:2*d_i, :2*d_j]` subblocks."""
    if not is_hetero:
        return SpinorSOCConverter.compose_spin_block(c0_even, c1_even, c0_odd, c1_odd)

    c_dtype = jnp.result_type(c0_even.dtype, jnp.complex64)
    b_size = c0_even.shape[0]
    out = jnp.zeros((b_size, 2 * d_max, 2 * d_max), dtype=c_dtype)
    for p_id, (dr, dc) in enumerate(pair_spatial_dims):
        sub_0e = c0_even[:, :dr, :dc]
        sub_1e = c1_even[:, :, :dr, :dc] if c1_even is not None else None
        sub_0o = c0_odd[:, :dr, :dc] if c0_odd is not None else None
        sub_1o = c1_odd[:, :, :dr, :dc] if c1_odd is not None else None
        blk = SpinorSOCConverter.compose_spin_block(sub_0e, sub_1e, sub_0o, sub_1o)
        padded = jnp.pad(blk, ((0, 0), (0, 2 * (d_max - dr)), (0, 2 * (d_max - dc))))
        mask = (type_idx == p_id).astype(c_dtype)[:, None, None]
        out = out + padded * mask
    return out


class WignerEckartHamiltonianHead(eqx.Module):
    """Wigner-Eckart output head reconstructing periodic on-site & off-site DFT Hamiltonians."""

    spinful_soc: bool = eqx.field(static=True)
    magnetic: bool = eqx.field(static=True)
    num_species: int = eqx.field(static=True)
    is_hetero: bool = eqx.field(static=True)
    d_max_spatial: int = eqx.field(static=True)
    onsite_spatial_dims: tuple[tuple[int, int], ...] = eqx.field(static=True)
    offsite_spatial_dims: tuple[tuple[int, int], ...] = eqx.field(static=True)

    onsite_ls0_even: OrbitalProjModule
    offsite_ls0_even: OrbitalProjModule

    # Locked SOC projections (Regimes 2 & 3: spinful_soc=True)
    onsite_ls1_even: OrbitalProjModule | None
    offsite_ls1_even: OrbitalProjModule | None
    onsite_ls0_odd: OrbitalProjModule | None
    offsite_ls0_odd: OrbitalProjModule | None
    onsite_ls1_odd: OrbitalProjModule | None
    offsite_ls1_odd: OrbitalProjModule | None

    # Decoupled O(3)_space x SO(3)_spin exchange projections (Regime 4: spinful_soc=False, magnetic=True)
    onsite_ex_self: OrbitalProjModule | None
    onsite_ex_weiss: OrbitalProjModule | None
    weiss_edge_weights: Array | None
    offsite_ex_src: OrbitalProjModule | None
    offsite_ex_dst: OrbitalProjModule | None
    offsite_ex_cross: OrbitalProjModule | None

    envelope: PolynomialEnvelope

    def __init__(
        self,
        shell_ls: Sequence[int],
        lmax: int,
        c_model: int,
        cutoff: float,
        *,
        num_species: int = 1,
        species_shell_ls: Sequence[Sequence[int]] | None = None,
        spinful_soc: bool = False,
        magnetic: bool = False,
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.spinful_soc = bool(spinful_soc)
        self.magnetic = bool(magnetic)
        self.num_species = int(num_species)
        num_pairs = num_species * num_species

        resolved_shells = (
            tuple(tuple(s) for s in species_shell_ls)
            if species_shell_ls is not None
            else (tuple(shell_ls),) * num_species
        )
        sp_dims = tuple(sum(2 * l + 1 for l in s) for s in resolved_shells)
        self.is_hetero = len(set(resolved_shells)) > 1
        self.d_max_spatial = max(sp_dims)
        self.onsite_spatial_dims = tuple((d, d) for d in sp_dims)
        self.offsite_spatial_dims = tuple((di, dj) for di in sp_dims for dj in sp_dims)

        onsite_pairs = [(s, s) for s in resolved_shells]
        offsite_pairs = [(si, sj) for si in resolved_shells for sj in resolved_shells]

        def _make_proj(
            is_onsite: bool,
            is_vec: bool,
            allow_bias: bool,
            time_odd: bool,
            subkey: Array,
        ) -> OrbitalProjModule:
            if not self.is_hetero:
                return OrbitalTensorProjection(
                    resolved_shells[0],
                    lmax,
                    c_model,
                    num_species if is_onsite else num_pairs,
                    is_vector_spin=is_vec,
                    allow_scalar_bias=allow_bias,
                    time_odd=time_odd,
                    dtype=dtype,
                    key=subkey,
                )
            return HeterogeneousOrbitalProjection(
                onsite_pairs if is_onsite else offsite_pairs,
                lmax,
                c_model,
                n_orb_pad=self.d_max_spatial,
                is_vector_spin=is_vec,
                allow_scalar_bias=allow_bias,
                time_odd=time_odd,
                dtype=dtype,
                key=subkey,
            )

        keys = jax.random.split(key, 14)
        self.onsite_ls0_even = _make_proj(True, False, True, False, keys[0])
        self.offsite_ls0_even = _make_proj(False, False, False, False, keys[1])

        if spinful_soc:
            self.onsite_ls1_even = _make_proj(True, True, False, False, keys[2])
            self.offsite_ls1_even = _make_proj(False, True, False, False, keys[3])
            if magnetic:
                self.onsite_ls0_odd = _make_proj(True, False, False, True, keys[4])
                self.offsite_ls0_odd = _make_proj(False, False, False, True, keys[5])
                self.onsite_ls1_odd = _make_proj(True, True, False, True, keys[6])
                self.offsite_ls1_odd = _make_proj(False, True, False, True, keys[7])
            else:
                self.onsite_ls0_odd = None
                self.offsite_ls0_odd = None
                self.onsite_ls1_odd = None
                self.offsite_ls1_odd = None
            self.onsite_ex_self = None
            self.onsite_ex_weiss = None
            self.weiss_edge_weights = None
            self.offsite_ex_src = None
            self.offsite_ex_dst = None
            self.offsite_ex_cross = None
        elif magnetic:
            self.onsite_ls1_even = None
            self.offsite_ls1_even = None
            self.onsite_ls0_odd = None
            self.offsite_ls0_odd = None
            self.onsite_ls1_odd = None
            self.offsite_ls1_odd = None

            self.onsite_ex_self = _make_proj(True, False, False, False, keys[8])
            self.onsite_ex_weiss = _make_proj(True, False, False, False, keys[9])
            self.weiss_edge_weights = jax.random.normal(
                keys[10], (c_model,), dtype=dtype
            ) / math.sqrt(c_model)
            self.offsite_ex_src = _make_proj(False, False, False, False, keys[11])
            self.offsite_ex_dst = _make_proj(False, False, False, False, keys[12])
            self.offsite_ex_cross = _make_proj(False, False, False, False, keys[13])
        else:
            self.onsite_ls1_even = None
            self.offsite_ls1_even = None
            self.onsite_ls0_odd = None
            self.offsite_ls0_odd = None
            self.onsite_ls1_odd = None
            self.offsite_ls1_odd = None
            self.onsite_ex_self = None
            self.onsite_ex_weiss = None
            self.weiss_edge_weights = None
            self.offsite_ex_src = None
            self.offsite_ex_dst = None
            self.offsite_ex_cross = None

        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)

    def __call__(
        self,
        v: IrrepRep,
        e: IrrepRep,
        species_idx: Array,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        conj_edge_index: Array,
        node_mask: Array,
        edge_mask: Array,
        magnetic_moments: Array | None = None,
    ) -> tuple[Array, Array]:
        """Reconstruct Hermitian `(H_onsite, H_offsite)` blocks across all 4 spin/magnetic regimes."""
        is_tup = isinstance(v, tuple)
        dtype = v[0].dtype if is_tup else v.dtype
        n_nodes = v[0].shape[0] if is_tup else v.shape[0]
        n_sec = v[0].shape[2] if is_tup else v.shape[2]

        pair_idx = species_idx[edge_src] * self.num_species + species_idx[edge_dst]
        env_1d = self.envelope(edge_dist) * edge_mask.astype(dtype)
        env = env_1d[:, None, None]
        n_mask_f = node_mask.astype(dtype)
        n_mask = n_mask_f[:, None, None]

        if is_tup:
            assert isinstance(e, tuple)
            v_te: IrrepRep = tuple(vl[:, :, :2, :] for vl in v)
            e_te: IrrepRep = tuple(el[:, :, :2, :] for el in e)
        else:
            assert not isinstance(e, tuple)
            v_te = v[:, :, :2, :]
            e_te = e[:, :, :2, :]

        # Regime 1: Spinless non-magnetic
        if not self.spinful_soc and not self.magnetic:
            h_on_raw = self.onsite_ls0_even(v_te, species_idx) * n_mask
            h_off_raw = self.offsite_ls0_even(e_te, pair_idx) * env

            h_onsite = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2))
            h_offsite = 0.5 * (h_off_raw + jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2))
            return h_onsite, h_offsite

        # Regime 4: Decoupled O(3)_space x SO(3)_spin x Z_2^T non-SOC magnetic exchange head
        if not self.spinful_soc and self.magnetic:
            assert (
                self.onsite_ex_self is not None
                and self.onsite_ex_weiss is not None
                and self.weiss_edge_weights is not None
                and self.offsite_ex_src is not None
                and self.offsite_ex_dst is not None
                and self.offsite_ex_cross is not None
            )
            mag = (
                jnp.zeros((n_nodes, 3), dtype=dtype)
                if magnetic_moments is None
                else magnetic_moments.astype(dtype) * n_mask_f[:, None]
            )
            m_pauli = cartesian_moment_to_pauli_order(mag)  # (N, 3) in (y, z, x) order

            # Neighbor-transferred Weiss field (allows proximity exchange on ligand atoms with m_i = 0)
            e_te_00 = e_te[0][:, :, 0, 0] if isinstance(e_te, tuple) else e_te[:, :, 0, 0]
            w_edge = (e_te_00 @ self.weiss_edge_weights[: e_te_00.shape[1]]) * env_1d
            m_weiss = (
                jax.ops.segment_sum(
                    w_edge[:, None] * m_pauli[edge_dst], edge_src, num_segments=n_nodes
                )
                * n_mask_f[:, None]
            )

            on_0e = self.onsite_ls0_even(v_te, species_idx)
            j_on_self = self.onsite_ex_self(v_te, species_idx)
            j_on_weiss = self.onsite_ex_weiss(v_te, species_idx)
            on_1o = (
                j_on_self[:, None, :, :] * m_pauli[:, :, None, None]
                + j_on_weiss[:, None, :, :] * m_weiss[:, :, None, None]
            )

            off_0e = self.offsite_ls0_even(e_te, pair_idx)
            j_off_src = self.offsite_ex_src(e_te, pair_idx)
            j_off_dst = self.offsite_ex_dst(e_te, pair_idx)
            off_1o = (
                j_off_src[:, None, :, :] * m_pauli[edge_src][:, :, None, None]
                + j_off_dst[:, None, :, :] * m_pauli[edge_dst][:, :, None, None]
            )

            # T-even noncollinear spin-chirality hopping (vanishes identically for collinear moments!)
            m_cross_pauli = cartesian_moment_to_pauli_order(jnp.cross(mag[edge_src], mag[edge_dst]))
            j_off_cross = self.offsite_ex_cross(e_te, pair_idx)
            off_1e = j_off_cross[:, None, :, :] * m_cross_pauli[:, :, None, None]

            h_on_c = (
                _compose_packed_spin_block(
                    on_0e,
                    None,
                    None,
                    on_1o,
                    species_idx,
                    self.onsite_spatial_dims,
                    self.d_max_spatial,
                    self.is_hetero,
                )
                * n_mask
            )
            h_off_c = (
                _compose_packed_spin_block(
                    off_0e,
                    off_1e,
                    None,
                    off_1o,
                    pair_idx,
                    self.offsite_spatial_dims,
                    self.d_max_spatial,
                    self.is_hetero,
                )
                * env
            )
            h_onsite = 0.5 * (h_on_c + jnp.conj(jnp.swapaxes(h_on_c, -1, -2)))
            h_offsite = 0.5 * (h_off_c + jnp.conj(jnp.swapaxes(h_off_c[conj_edge_index], -1, -2)))
            return h_onsite, h_offsite

        # Regimes 2 & 3: Spin-Orbit Coupling (non-magnetic 2-sector or locked magnetic 4-sector)
        assert self.onsite_ls1_even is not None and self.offsite_ls1_even is not None
        on_0e = self.onsite_ls0_even(v_te, species_idx)
        on_1e = self.onsite_ls1_even(v_te, species_idx)
        off_0e = self.offsite_ls0_even(e_te, pair_idx)
        off_1e = self.offsite_ls1_even(e_te, pair_idx)

        if self.magnetic and n_sec == 4:
            if is_tup:
                assert isinstance(e, tuple)
                v_to: IrrepRep = tuple(vl[:, :, 2:4, :] for vl in v)
                e_to: IrrepRep = tuple(el[:, :, 2:4, :] for el in e)
            else:
                assert not isinstance(e, tuple)
                v_to = v[:, :, 2:4, :]
                e_to = e[:, :, 2:4, :]
            on_0o = (
                self.onsite_ls0_odd(v_to, species_idx) if self.onsite_ls0_odd is not None else None
            )
            on_1o = (
                self.onsite_ls1_odd(v_to, species_idx) if self.onsite_ls1_odd is not None else None
            )
            off_0o = (
                self.offsite_ls0_odd(e_to, pair_idx) if self.offsite_ls0_odd is not None else None
            )
            off_1o = (
                self.offsite_ls1_odd(e_to, pair_idx) if self.offsite_ls1_odd is not None else None
            )
        else:
            on_0o = None
            on_1o = None
            off_0o = None
            off_1o = None

        h_on_c = (
            _compose_packed_spin_block(
                on_0e,
                on_1e,
                on_0o,
                on_1o,
                species_idx,
                self.onsite_spatial_dims,
                self.d_max_spatial,
                self.is_hetero,
            )
            * n_mask
        )
        h_off_c = (
            _compose_packed_spin_block(
                off_0e,
                off_1e,
                off_0o,
                off_1o,
                pair_idx,
                self.offsite_spatial_dims,
                self.d_max_spatial,
                self.is_hetero,
            )
            * env
        )

        h_onsite = 0.5 * (h_on_c + jnp.conj(jnp.swapaxes(h_on_c, -1, -2)))
        h_offsite = 0.5 * (h_off_c + jnp.conj(jnp.swapaxes(h_off_c[conj_edge_index], -1, -2)))
        return h_onsite, h_offsite
