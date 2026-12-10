"""Wigner-Eckart Clebsch-Gordan orbital matrix reconstruction heads with exact Hermiticity
and full Spin-Orbit Coupling (`SU(2) x O(3) x {I, T}`) complex extension support.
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
from generative_h.norm import EquivariantMergeLayerNorm
from generative_h.symmetry import SpinorSOCConverter


@functools.cache
def _cached_cg(l1: int, l2: int, L: int) -> np.ndarray:
    return np.asarray(e3nn.clebsch_gordan(l1, l2, L), dtype=np.float64)


def _build_orbital_cg_tensors(
    shell_ls_row: Sequence[int],
    lmax: int,
    shell_ls_col: Sequence[int] | None = None,
    n_orb_pad: int | None = None,
) -> tuple[int, dict[tuple[int, int], np.ndarray]]:
    """Build orthonormal Clebsch-Gordan synthesis tensors per `(sigma_idx, L)` for `B_row (x) B_col`.

    Supports both homogeneous (`shell_ls_col is None`) and heterogeneous multi-species pairs
    (`shell_ls_row != shell_ls_col`, e.g., Mo `s3p2d2` x S `s2p2d1` in DeepH-E3/DeepH-2).
    When `n_orb_pad` is provided, each exact `(n_row, n_col)` CG block is embedded in the
    top-left `[:n_row, :n_col]` of `(2L + 1, n_orb_pad, n_orb_pad)` with zero fake couplings.
    """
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
                cg_sub = np.asarray(
                    e3nn.clebsch_gordan(l1, l2, L), dtype=np.float64
                )  # (2l1+1, 2l2+1, 2L+1)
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


class OrbitalTensorProjection(eqx.Module):
    """Equivariant linear projection from `(..., C, 2, (lmax+1)**2)` to `(..., n_orb, n_orb)`
    (or `(..., 3, n_orb, n_orb)` for `l_s = 1e` SOC blocks) via precomputed CG tensors.
    """

    lmax: int = eqx.field(static=True)
    n_orb: int = eqx.field(static=True)
    is_vector_spin: bool = eqx.field(static=True)
    active_keys: tuple[tuple[int, int], ...] = eqx.field(static=True)

    norm: EquivariantMergeLayerNorm
    weights: tuple[Array, ...]  # per active (sigma_idx, L): (num_types, C, M_{sigma, L})
    bias_0e: Array | None  # (num_types, M_{0, 0}) only when (0, 0) in active_keys and allow_bias
    cg_tensors: tuple[
        Array, ...
    ]  # static-like frozen basis tensors stored as non-trainable via stop_gradient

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
        dtype: jnp.dtype = jnp.float64,
        key: Array,
    ) -> None:
        self.lmax = int(lmax)
        self.is_vector_spin = bool(is_vector_spin)
        self.norm = EquivariantMergeLayerNorm(lmax, c_model, dtype=dtype)

        if not is_vector_spin:
            n_orb, cg_dict = _build_orbital_cg_tensors(
                shell_ls, lmax, shell_ls_col=shell_ls_col, n_orb_pad=n_orb_pad
            )
        else:
            ls_c = shell_ls if shell_ls_col is None else shell_ls_col
            n_r = sum(2 * l + 1 for l in shell_ls)
            n_c = sum(2 * l + 1 for l in ls_c)
            n_orb = max(n_r, n_c) if n_orb_pad is None else int(n_orb_pad)
            cg_dict = _build_soc_ls1_cg_tensors(
                shell_ls, lmax, shell_ls_col=shell_ls_col, n_orb_pad=n_orb
            )
        self.n_orb = int(n_orb)

        sorted_keys = tuple(sorted(cg_dict.keys()))
        self.active_keys = sorted_keys

        subkeys = jax.random.split(key, max(len(sorted_keys), 1))
        std = 1.0 / math.sqrt(c_model)
        w_list = []
        cg_list = []
        bias_0e = None
        for idx, k_pair in enumerate(sorted_keys):
            cg_arr = cg_dict[k_pair]
            mult = cg_arr.shape[0]
            w = jax.random.normal(subkeys[idx], (num_pair_types, c_model, mult), dtype=dtype) * std
            w_list.append(w)
            cg_list.append(jnp.asarray(cg_arr, dtype=dtype))
            if k_pair == (0, 0) and allow_scalar_bias:
                bias_0e = jnp.zeros((num_pair_types, mult), dtype=dtype)

        self.weights = tuple(w_list)
        self.bias_0e = bias_0e
        self.cg_tensors = tuple(cg_list)

    def with_initialized_scalar_bias(
        self, mean_onsite_blocks: Mapping_or_Array
    ) -> OrbitalTensorProjection:
        """Return a copy with `bias_0e` initialized from exact O(3)-invariant L=0 traces.

        `mean_onsite_blocks` has shape `(num_pair_types, n_orb, n_orb)`. Because the CG basis
        is orthonormal (`sum_{i,j} CG[m,0,i,j] CG[m',0,i,j] = delta_{m,m'}`), the exact
        O(3)-invariant scalar projection is `b_0e[t, m] = sum_{i,j} CG[m, 0, i, j] * H_mean[t, i, j]`.
        """
        if self.bias_0e is None or (0, 0) not in self.active_keys:
            return self
        idx_00 = self.active_keys.index((0, 0))
        cg_00 = jax.lax.stop_gradient(self.cg_tensors[idx_00])[:, 0, :, :]  # (M_00, n_orb, n_orb)
        h_mean = jnp.asarray(mean_onsite_blocks, dtype=self.bias_0e.dtype)
        new_bias = jnp.einsum("mij,tij->tm", cg_00, h_mean)
        return eqx.tree_at(lambda m: m.bias_0e, self, new_bias)

    def __call__(self, x: Array, pair_type_idx: Array) -> Array:
        """Project `(B, C, 2, D)` features + `(B,)` integer type indices -> orbital blocks."""
        x_n = self.norm(x)
        b_size = x_n.shape[0]
        if not self.is_vector_spin:
            out = jnp.zeros((b_size, self.n_orb, self.n_orb), dtype=x.dtype)
        else:
            out = jnp.zeros((b_size, 3, self.n_orb, self.n_orb), dtype=x.dtype)

        for idx, (sigma_idx, L) in enumerate(self.active_keys):
            sl = slice(L * L, (L + 1) * (L + 1))
            feat_l = x_n[:, :, sigma_idx, sl]  # (B, C, 2L + 1)
            w_t = self.weights[idx][pair_type_idx]  # (B, C, M)
            coeffs = jnp.einsum("bcm,bck->bmk", w_t, feat_l)  # (B, M, 2L + 1)
            if (sigma_idx, L) == (0, 0) and self.bias_0e is not None:
                coeffs = coeffs + self.bias_0e[pair_type_idx][:, :, None]

            cg = jax.lax.stop_gradient(self.cg_tensors[idx])
            if not self.is_vector_spin:
                out = out + jnp.einsum("bmk,mkij->bij", coeffs, cg)
            else:
                out = out + jnp.einsum("bmk,mksij->bsij", coeffs, cg)
        return out


Mapping_or_Array = Array | np.ndarray


class HeterogeneousOrbitalProjection(eqx.Module):
    """DeepH-E3/DeepH-2-consistent per-species-pair Wigner-Eckart projection for heterogeneous bases.

    Each pair type `t` (e.g. Mo-Mo 19x19, Mo-S 19x13, S-Mo 13x19, S-S 13x13) owns its exact
    Clebsch-Gordan synthesis tensor `CG(ls_i, ls_j)` with zero fake padded orbital couplings,
    embedding outputs cleanly into the top-left `[:d_i, :d_j]` of `(B, D_max, D_max)`.
    """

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
                dtype=dtype,
                key=keys[t],
            )
            for t, (ls_r, ls_c) in enumerate(pair_shells)
        )

    @property
    def cg_tensors(self) -> tuple[Array, ...]:
        return tuple(t for proj in self.projections for t in proj.cg_tensors)

    def with_initialized_scalar_bias(
        self, mean_onsite_blocks: Mapping_or_Array
    ) -> HeterogeneousOrbitalProjection:
        new_projs = tuple(
            proj.with_initialized_scalar_bias(mean_onsite_blocks[t : t + 1])
            for t, proj in enumerate(self.projections)
        )
        return eqx.tree_at(lambda m: m.projections, self, new_projs)

    def __call__(self, x: Array, pair_type_idx: Array) -> Array:
        b_size = x.shape[0]
        zeros_idx = jnp.zeros((b_size,), dtype=jnp.int32)
        if not self.is_vector_spin:
            out = jnp.zeros((b_size, self.n_orb, self.n_orb), dtype=x.dtype)
            for t, proj in enumerate(self.projections):
                mask = (pair_type_idx == t).astype(x.dtype)[:, None, None]
                out = out + proj(x, zeros_idx) * mask
            return out
        out = jnp.zeros((b_size, 3, self.n_orb, self.n_orb), dtype=x.dtype)
        for t, proj in enumerate(self.projections):
            mask = (pair_type_idx == t).astype(x.dtype)[:, None, None, None]
            out = out + proj(x, zeros_idx) * mask
        return out


OrbitalProjModule = OrbitalTensorProjection | HeterogeneousOrbitalProjection


class WignerEckartHamiltonianHead(eqx.Module):
    """Wigner-Eckart output head reconstructing periodic on-site & off-site DFT Hamiltonians.

    Guarantees:
      1. Exact O(3) rotation + spatial inversion equivariance (`D(O) H D(O)^T`).
      2. Smooth `C^2` cutoff decay to `0` at `d_ij = cutoff`.
      3. Exact algebraic Hermiticity:
           `H_{ii}(0) = H_{ii}(0)^dagger` and `H_{ij}(R) = H_{ji}(-R)^dagger`.
      4. Supports both uniform and heterogeneous multi-species orbital bases (`species_shell_ls`).
      5. Optional Spin-Orbit Coupling (`spinful_soc=True`) reconstructing complex
         `2*N_orb x 2*N_orb` blocks with exact time-reversal invariance `T H T^{-1} = H`
         (when `magnetic=False`) or full magnetic TR-odd components (`magnetic=True`).
    """

    spinful_soc: bool = eqx.field(static=True)
    magnetic: bool = eqx.field(static=True)
    num_species: int = eqx.field(static=True)

    onsite_ls0_even: OrbitalProjModule
    offsite_ls0_even: OrbitalProjModule

    # Reserved SOC / magnetic projections (instantiated only when spinful_soc=True)
    onsite_ls1_even: OrbitalProjModule | None
    offsite_ls1_even: OrbitalProjModule | None
    onsite_ls0_odd: OrbitalProjModule | None
    offsite_ls0_odd: OrbitalProjModule | None
    onsite_ls1_odd: OrbitalProjModule | None
    offsite_ls1_odd: OrbitalProjModule | None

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
        is_hetero = len(set(resolved_shells)) > 1
        d_max = max(sum(2 * l + 1 for l in s) for s in resolved_shells)
        onsite_pairs = [(s, s) for s in resolved_shells]
        offsite_pairs = [(si, sj) for si in resolved_shells for sj in resolved_shells]

        def _make_proj(
            is_onsite: bool, is_vec: bool, allow_bias: bool, subkey: Array
        ) -> OrbitalProjModule:
            if not is_hetero:
                return OrbitalTensorProjection(
                    resolved_shells[0],
                    lmax,
                    c_model,
                    num_species if is_onsite else num_pairs,
                    is_vector_spin=is_vec,
                    allow_scalar_bias=allow_bias,
                    dtype=dtype,
                    key=subkey,
                )
            return HeterogeneousOrbitalProjection(
                onsite_pairs if is_onsite else offsite_pairs,
                lmax,
                c_model,
                n_orb_pad=d_max,
                is_vector_spin=is_vec,
                allow_scalar_bias=allow_bias,
                dtype=dtype,
                key=subkey,
            )

        keys = jax.random.split(key, 8)
        self.onsite_ls0_even = _make_proj(True, False, True, keys[0])
        self.offsite_ls0_even = _make_proj(False, False, False, keys[1])

        if spinful_soc:
            self.onsite_ls1_even = _make_proj(True, True, False, keys[2])
            self.offsite_ls1_even = _make_proj(False, True, False, keys[3])
            if magnetic:
                self.onsite_ls0_odd = _make_proj(True, False, False, keys[4])
                self.offsite_ls0_odd = _make_proj(False, False, False, keys[5])
                self.onsite_ls1_odd = _make_proj(True, True, False, keys[6])
                self.offsite_ls1_odd = _make_proj(False, True, False, keys[7])
            else:
                self.onsite_ls0_odd = None
                self.offsite_ls0_odd = None
                self.onsite_ls1_odd = None
                self.offsite_ls1_odd = None
        else:
            self.onsite_ls1_even = None
            self.offsite_ls1_even = None
            self.onsite_ls0_odd = None
            self.offsite_ls0_odd = None
            self.onsite_ls1_odd = None
            self.offsite_ls1_odd = None

        self.envelope = PolynomialEnvelope(cutoff=cutoff, exponent=5)

    def __call__(
        self,
        v: Array,
        e: Array,
        species_idx: Array,
        edge_src: Array,
        edge_dst: Array,
        edge_dist: Array,
        conj_edge_index: Array,
        node_mask: Array,
        edge_mask: Array,
    ) -> tuple[Array, Array]:
        """Reconstruct Hermitian `(H_onsite, H_offsite)` blocks."""
        pair_idx = species_idx[edge_src] * self.num_species + species_idx[edge_dst]
        env = (self.envelope(edge_dist) * edge_mask.astype(v.dtype))[:, None, None]
        n_mask = node_mask[:, None, None]

        if not self.spinful_soc:
            h_on_raw = self.onsite_ls0_even(v, species_idx) * n_mask.astype(v.dtype)
            h_off_raw = self.offsite_ls0_even(e, pair_idx) * env

            h_onsite = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2))
            h_offsite = 0.5 * (h_off_raw + jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2))
            return h_onsite, h_offsite

        # Spinful SOC complex path (2*N_orb x 2*N_orb)
        assert self.onsite_ls1_even is not None and self.offsite_ls1_even is not None
        on_0e = self.onsite_ls0_even(v, species_idx)
        on_1e = self.onsite_ls1_even(v, species_idx)
        off_0e = self.offsite_ls0_even(e, pair_idx)
        off_1e = self.offsite_ls1_even(e, pair_idx)

        on_0o = self.onsite_ls0_odd(v, species_idx) if self.onsite_ls0_odd is not None else None
        on_1o = self.onsite_ls1_odd(v, species_idx) if self.onsite_ls1_odd is not None else None
        off_0o = self.offsite_ls0_odd(e, pair_idx) if self.offsite_ls0_odd is not None else None
        off_1o = self.offsite_ls1_odd(e, pair_idx) if self.offsite_ls1_odd is not None else None

        h_on_c = SpinorSOCConverter.compose_spin_block(on_0e, on_1e, on_0o, on_1o) * n_mask
        h_off_c = SpinorSOCConverter.compose_spin_block(off_0e, off_1e, off_0o, off_1o) * env

        h_onsite = 0.5 * (h_on_c + jnp.conj(jnp.swapaxes(h_on_c, -1, -2)))
        h_offsite = 0.5 * (h_off_c + jnp.conj(jnp.swapaxes(h_off_c[conj_edge_index], -1, -2)))
        return h_onsite, h_offsite
