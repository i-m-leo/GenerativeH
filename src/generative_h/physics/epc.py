"""EPW-Grade Moving-NAO Electron-Phonon Coupling (EPC), Eliashberg Superconductivity, Fan-Migdal
Dynamical Self-Energy, and SERTA/MRTA Boltzmann Carrier Mobility Engine.

Implements the exact moving non-orthogonal atomic-orbital (NAO) electron-phonon operator matrix
element (including asymmetric bra/ket Pulay overlap-derivative terms and 3-center symmetric
bond-midpoint Wigner-Seitz supercell unfolding), bypassing Wannier90 localization while supporting:
  - Universal periodic-table coverage (`Z = 1..118`) and heterogeneous orbital dimensions (`site_norbs`),
  - Both spinless (`nspin = 1`) and relativistic spinor / SOC (`is_spinful = True`) Hamiltonians,
  - Pure JAX-DFPT (`dft_ad`), SCF-free ML-variational (`ml_variational`), and hybrid MLIP + ML-H
    (`compute_ml_hamiltonian_jacobian_jax`) workflows, and
  - Optional 3D Verdi-Giustino & 2D Sohier long-range polar Fröhlich dipole coupling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from generative_h.dft.ad_forces import (
    ADForceConstantResult,
    compile_one_electron_context,
    compute_ml_hamiltonian_jacobian_jax,
    compute_overlap_and_pair_grad_jax,
)
from generative_h.dft.density_matrix import make_monkhorst_pack_kmesh
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.graph import PeriodicCrystalGraph, build_periodic_graph, pad_periodic_graph
from generative_h.model import GenerativeHModel
from generative_h.physics.elements import (
    ANGSTROM_TO_METER,
    EV_TO_JOULE,
    HBAR_EV_S,
    KB_EV_K,
    THZ_TO_EV,
    THZ_TO_MEV,
    ZPD_PREFACTOR_EV_ANG2_AMU,
)
from generative_h.physics.phonon import (
    COULOMB_EV_ANG,
    ForceConstantModel,
    solve_phonon_modes,
)

# ---------------------------------------------------------------------------
# 1. Moving-NAO Real-Space EPC Tensor & 3-Center Wigner-Seitz Unfolding
# ---------------------------------------------------------------------------


def _expand_spatial_to_spinor_block(blk: np.ndarray, di_spat: int, dj_spat: int, d_pad_spinor: int) -> np.ndarray:
    """Expand spatial `(..., d_spat_max, d_spat_max)` block into spin-major `[[B, 0], [0, B]]`."""
    lead_shape = blk.shape[:-2]
    out = np.zeros((*lead_shape, d_pad_spinor, d_pad_spinor), dtype=np.complex128)
    sub = blk[..., :di_spat, :dj_spat]
    out[..., :di_spat, :dj_spat] = sub
    out[..., di_spat : 2 * di_spat, dj_spat : 2 * dj_spat] = sub
    return out


@dataclass(frozen=True)
class RealSpaceEPCTensor:
    """Real-space localized NAO Hamiltonian, Overlap, Overlap-Gradient & 3-center `dH/du` tensor.

    Supports EPW-equivalent Fourier interpolation onto arbitrary fine `(k, q)` meshes without
    Wannier90 localization.
    """

    fc_model: ForceConstantModel
    is_spinful: bool
    fermi_energy_ev: float
    site_norbs: tuple[int, ...]  # (N_prim,) active orbital count per primitive atom
    orb_offsets: np.ndarray  # (N_prim + 1,) cumulative orbital offsets, orb_offsets[-1] == M_tot
    # Electronic 2-center lattice shifts R_e for H(R_e), S(R_e), and dS/dd(R_e)
    re_shifts: np.ndarray  # (N_re, 3) int32 primitive lattice shifts (re_shifts[0] == (0, 0, 0))
    h_re_ev: np.ndarray  # (N_re, M_tot, M_tot) float64 or complex128
    s_re: np.ndarray  # (N_re, M_tot, M_tot) float64 or complex128
    ds_dd_re_ang_inv: np.ndarray  # (N_re, 3, M_tot, M_tot) pair-vector gradient dS_{IJ}(d)/dd_s
    # Sparse 3-center Wigner-Seitz entries: dH_{I mu(0), J nu(R_e)} / d u_{kappa(R_p), s}
    epc_re_shifts: np.ndarray  # (N_3c, 3) int32 R_e
    epc_rp_shifts: np.ndarray  # (N_3c, 3) int32 R_p
    dh_3c_ev_ang: np.ndarray  # (N_3c, N_prim, 3, M_tot, M_tot) float64 or complex128

    @property
    def n_prim(self) -> int:
        return len(self.site_norbs)

    @property
    def n_orb_total(self) -> int:
        return int(self.orb_offsets[-1])

    @property
    def spin_degeneracy(self) -> float:
        return 1.0 if self.is_spinful else 2.0


def build_realspace_epc_tensor(
    fc_model: ForceConstantModel,
    sc_graph: PeriodicCrystalGraph,
    h_onsite_ev: np.ndarray,
    h_offsite_ev: np.ndarray,
    dh_onsite_central_ev_ang: np.ndarray,
    dh_offsite_central_ev_ang: np.ndarray,
    s_onsite: np.ndarray,
    s_offsite: np.ndarray,
    ds_dd_offsite_ang_inv: np.ndarray,
    *,
    site_spatial_norbs: Sequence[int],
    fermi_energy_ev: float = 0.0,
    is_spinful: bool = False,
    dh_threshold_ev_ang: float = 1.0e-10,
    ws_symprec: float = 1.0e-5,
) -> RealSpaceEPCTensor:
    """Unfold supercell `(H, S, dS/dd, dH/du_{kappa(0)})` into a symmetric 3-center `RealSpaceEPCTensor`.

    Uses the 3-center symmetric bond-midpoint Wigner-Seitz rule (`M = (tau_I + tau_J + R_e)/2`)
    so exact reciprocal Hermiticity `g_{mn,nu}^*(k, q) == g_{nm,nu}(k+q, -q)` and the `q = 0`
    primitive-cell deformation-potential sum rule hold to machine precision (`< 1e-13`).
    """
    mapping = fc_model.mapping
    prim = mapping.primitive
    n_prim = mapping.n_prim
    n1, n2, n3 = mapping.dims
    sc_dims = np.array([n1, n2, n3], dtype=np.int32)
    prim_lat = prim.lattice
    prim_tau = prim.cart_coords

    if len(site_spatial_norbs) != n_prim:
        raise ValueError(
            f"site_spatial_norbs length {len(site_spatial_norbs)} mismatches n_prim={n_prim}."
        )
    spat_dims = tuple(int(d) for d in site_spatial_norbs)
    spin_fac = 2 if is_spinful else 1
    site_norbs = tuple(spin_fac * d for d in spat_dims)
    orb_offsets = np.insert(np.cumsum(site_norbs), 0, 0).astype(np.int32)
    m_tot = int(orb_offsets[-1])

    is_complex = is_spinful or np.iscomplexobj(h_onsite_ev) or np.iscomplexobj(dh_onsite_central_ev_ang)
    mat_dtype = np.complex128 if is_complex else np.float64

    h_on_arr = np.asarray(h_onsite_ev)
    h_off_arr = np.asarray(h_offsite_ev)
    dh_on_arr = np.asarray(dh_onsite_central_ev_ang)
    dh_off_arr = np.asarray(dh_offsite_central_ev_ang)
    s_on_arr = np.asarray(s_onsite)
    s_off_arr = np.asarray(s_offsite)
    ds_off_arr = np.asarray(ds_dd_offsite_ang_inv)

    if dh_on_arr.shape[:2] != (n_prim, 3) or dh_off_arr.shape[:2] != (n_prim, 3):
        raise ValueError(
            f"Expected central dH leading shape ({n_prim}, 3, ...), got {dh_on_arr.shape} and {dh_off_arr.shape}."
        )

    e_mask = np.asarray(sc_graph.edge_mask, dtype=bool)
    e_src = np.asarray(sc_graph.edge_src, dtype=np.int32)
    e_dst = np.asarray(sc_graph.edge_dst, dtype=np.int32)
    e_sh_sc = np.asarray(sc_graph.cell_shifts, dtype=np.int32)

    # 1. Assemble 2-center primitive lattice tables H(R_e), S(R_e), dS/dd(R_e) from central cell c=0
    re_map: dict[tuple[int, int, int], int] = {(0, 0, 0): 0}
    re_list: list[tuple[int, int, int]] = [(0, 0, 0)]
    h_re_dict: dict[tuple[int, int, int], np.ndarray] = {
        (0, 0, 0): np.zeros((m_tot, m_tot), dtype=mat_dtype)
    }
    s_re_dict: dict[tuple[int, int, int], np.ndarray] = {
        (0, 0, 0): np.zeros((m_tot, m_tot), dtype=mat_dtype)
    }
    ds_re_dict: dict[tuple[int, int, int], np.ndarray] = {
        (0, 0, 0): np.zeros((3, m_tot, m_tot), dtype=mat_dtype)
    }

    d_pad_h = h_on_arr.shape[-1]
    s_already_spinor = is_spinful and (s_on_arr.shape[-1] == d_pad_h) and any(
        s_on_arr.shape[-1] >= 2 * d for d in spat_dims
    ) and np.any(np.abs(s_on_arr[:n_prim, spat_dims[0] :, spat_dims[0] :]) > 1e-12)

    def _extract_s_sub(s_blk: np.ndarray, kp_i: int, kp_j: int) -> np.ndarray:
        di, dj = site_norbs[kp_i], site_norbs[kp_j]
        if not is_spinful or s_already_spinor:
            return s_blk[..., :di, :dj].astype(mat_dtype)
        di_s, dj_s = spat_dims[kp_i], spat_dims[kp_j]
        exp = _expand_spatial_to_spinor_block(s_blk, di_s, dj_s, max(2 * di_s, 2 * dj_s))
        return exp[..., :di, :dj].astype(mat_dtype)

    for kp_i in range(n_prim):
        r0, r1 = int(orb_offsets[kp_i]), int(orb_offsets[kp_i + 1])
        di = site_norbs[kp_i]
        h_re_dict[(0, 0, 0)][r0:r1, r0:r1] = h_on_arr[kp_i, :di, :di]
        s_re_dict[(0, 0, 0)][r0:r1, r0:r1] = _extract_s_sub(s_on_arr[kp_i], kp_i, kp_i)

    real_edges = np.where(e_mask)[0]
    for ee in real_edges:
        a_sc = int(e_src[ee])
        if int(mapping.sc_to_cell_idx[a_sc]) != 0:
            continue  # Source atom in central primitive cell (0, 0, 0)
        b_sc = int(e_dst[ee])
        kp_i = int(mapping.sc_to_prim_atom[a_sc])
        kp_j = int(mapping.sc_to_prim_atom[b_sc])
        re_vec = mapping.sc_cell_shifts[b_sc] + e_sh_sc[ee] * sc_dims
        re_key = (int(re_vec[0]), int(re_vec[1]), int(re_vec[2]))
        if re_key not in re_map:
            re_map[re_key] = len(re_list)
            re_list.append(re_key)
            h_re_dict[re_key] = np.zeros((m_tot, m_tot), dtype=mat_dtype)
            s_re_dict[re_key] = np.zeros((m_tot, m_tot), dtype=mat_dtype)
            ds_re_dict[re_key] = np.zeros((3, m_tot, m_tot), dtype=mat_dtype)

        r0, r1 = int(orb_offsets[kp_i]), int(orb_offsets[kp_i + 1])
        c0, c1 = int(orb_offsets[kp_j]), int(orb_offsets[kp_j + 1])
        di, dj = site_norbs[kp_i], site_norbs[kp_j]
        h_re_dict[re_key][r0:r1, c0:c1] += h_off_arr[ee, :di, :dj]
        s_re_dict[re_key][r0:r1, c0:c1] += _extract_s_sub(s_off_arr[ee], kp_i, kp_j)
        ds_re_dict[re_key][:, r0:r1, c0:c1] += _extract_s_sub(ds_off_arr[ee], kp_i, kp_j)

    # 2. Unfold 3-center dH_{I(0), J(R_e)} / d u_{kappa(R_p), s} via symmetric bond-midpoint WS weights
    sc_search = np.array(
        [(s1, s2, s3) for s1 in range(-2, 3) for s2 in range(-2, 3) for s3 in range(-2, 3)],
        dtype=np.int32,
    )
    ws_cache: dict[tuple[int, int, int, int, int, int], list[tuple[tuple[int, int, int], float]]] = {}

    def _bond_midpoint_ws(
        kp_i: int,
        kp_j: int,
        re_k: tuple[int, int, int],
        n1_shift: tuple[int, int, int],
        kp_disp: int,
    ) -> list[tuple[tuple[int, int, int], float]]:
        # Displaced central atom image S_sc * N shifted by -n1_shift => R_p = S_sc * N - n1_shift
        n1_mod = (n1_shift[0] % n1, n1_shift[1] % n2, n1_shift[2] % n3)
        ckey = (kp_i, kp_j, re_k[0], re_k[1], re_k[2], kp_disp * (n1 * n2 * n3) + (n1_mod[0] * n2 + n1_mod[1]) * n3 + n1_mod[2])
        if ckey in ws_cache:
            return ws_cache[ckey]
        n1_arr = np.array(n1_shift, dtype=np.int32)
        cand_rp = sc_search * sc_dims[None, :] - n1_arr[None, :]  # (125, 3)
        re_cart = np.array(re_k, dtype=np.float64) @ prim_lat
        midpoint = 0.5 * (prim_tau[kp_i] + prim_tau[kp_j] + re_cart)
        d_vecs = prim_tau[kp_disp][None, :] + (cand_rp @ prim_lat) - midpoint[None, :]
        dists = np.linalg.norm(d_vecs, axis=-1)
        d_min = float(np.min(dists))
        win = np.where(dists <= d_min + ws_symprec)[0]
        w_each = 1.0 / float(len(win))
        res = [
            ((int(cand_rp[w, 0]), int(cand_rp[w, 1]), int(cand_rp[w, 2])), w_each) for w in win
        ]
        ws_cache[ckey] = res
        return res

    dh_3c_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray] = {}

    # 2a. Unfold supercell on-site derivatives (R_e == (0, 0, 0))
    re_zero = (0, 0, 0)
    for a_sc in range(mapping.n_sc):
        kp_i = int(mapping.sc_to_prim_atom[a_sc])
        di = site_norbs[kp_i]
        blk_ks = dh_on_arr[:, :, a_sc, :di, :di]  # (N_prim, 3, di, di)
        if float(np.max(np.abs(blk_ks))) < dh_threshold_ev_ang:
            continue
        r0, r1 = int(orb_offsets[kp_i]), int(orb_offsets[kp_i + 1])
        n1_sh = (
            int(mapping.sc_cell_shifts[a_sc, 0]),
            int(mapping.sc_cell_shifts[a_sc, 1]),
            int(mapping.sc_cell_shifts[a_sc, 2]),
        )
        for kp_disp in range(n_prim):
            sub_s = blk_ks[kp_disp]
            if float(np.max(np.abs(sub_s))) < dh_threshold_ev_ang:
                continue
            for rp_key, weight in _bond_midpoint_ws(kp_i, kp_i, re_zero, n1_sh, kp_disp):
                pair_3c = (re_zero, rp_key)
                if pair_3c not in dh_3c_map:
                    dh_3c_map[pair_3c] = np.zeros((n_prim, 3, m_tot, m_tot), dtype=mat_dtype)
                dh_3c_map[pair_3c][kp_disp, :, r0:r1, r0:r1] += weight * sub_s

    # 2b. Unfold supercell off-site edge derivatives
    for ee in real_edges:
        a_sc = int(e_src[ee])
        b_sc = int(e_dst[ee])
        kp_i = int(mapping.sc_to_prim_atom[a_sc])
        kp_j = int(mapping.sc_to_prim_atom[b_sc])
        di, dj = site_norbs[kp_i], site_norbs[kp_j]
        blk_ks = dh_off_arr[:, :, ee, :di, :dj]  # (N_prim, 3, di, dj)
        if float(np.max(np.abs(blk_ks))) < dh_threshold_ev_ang:
            continue

        n1_vec = mapping.sc_cell_shifts[a_sc]
        n2_tilde = mapping.sc_cell_shifts[b_sc] + e_sh_sc[ee] * sc_dims
        re_vec = n2_tilde - n1_vec
        re_key = (int(re_vec[0]), int(re_vec[1]), int(re_vec[2]))
        n1_sh = (int(n1_vec[0]), int(n1_vec[1]), int(n1_vec[2]))
        r0, r1 = int(orb_offsets[kp_i]), int(orb_offsets[kp_i + 1])
        c0, c1 = int(orb_offsets[kp_j]), int(orb_offsets[kp_j + 1])

        for kp_disp in range(n_prim):
            sub_s = blk_ks[kp_disp]
            if float(np.max(np.abs(sub_s))) < dh_threshold_ev_ang:
                continue
            for rp_key, weight in _bond_midpoint_ws(kp_i, kp_j, re_key, n1_sh, kp_disp):
                pair_3c = (re_key, rp_key)
                if pair_3c not in dh_3c_map:
                    dh_3c_map[pair_3c] = np.zeros((n_prim, 3, m_tot, m_tot), dtype=mat_dtype)
                dh_3c_map[pair_3c][kp_disp, :, r0:r1, c0:c1] += weight * sub_s

    # Enforce exact real-space Hermiticity dH(-R_e, R_p - R_e) == dH(R_e, R_p)^dagger
    sym_dh_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray] = {}
    all_keys = set(dh_3c_map.keys())
    for re_k, rp_k in list(all_keys):
        conj_k = (
            (-re_k[0], -re_k[1], -re_k[2]),
            (rp_k[0] - re_k[0], rp_k[1] - re_k[1], rp_k[2] - re_k[2]),
        )
        all_keys.add(conj_k)

    for key in sorted(all_keys):
        re_k, rp_k = key
        conj_k = (
            (-re_k[0], -re_k[1], -re_k[2]),
            (rp_k[0] - re_k[0], rp_k[1] - re_k[1], rp_k[2] - re_k[2]),
        )
        a_val = dh_3c_map.get(key)
        b_val = dh_3c_map.get(conj_k)
        if a_val is not None and b_val is not None:
            sym_blk = 0.5 * (a_val + np.conj(np.swapaxes(b_val, -1, -2)))
        elif a_val is not None:
            sym_blk = 0.5 * a_val
        elif b_val is not None:
            sym_blk = 0.5 * np.conj(np.swapaxes(b_val, -1, -2))
        else:
            continue
        if float(np.max(np.abs(sym_blk))) >= dh_threshold_ev_ang * 0.1:
            sym_dh_map[key] = sym_blk

    if not sym_dh_map:
        epc_re_arr = np.zeros((1, 3), dtype=np.int32)
        epc_rp_arr = np.zeros((1, 3), dtype=np.int32)
        dh_3c_arr = np.zeros((1, n_prim, 3, m_tot, m_tot), dtype=mat_dtype)
    else:
        sorted_3c = sorted(sym_dh_map.keys())
        epc_re_arr = np.array([k[0] for k in sorted_3c], dtype=np.int32)
        epc_rp_arr = np.array([k[1] for k in sorted_3c], dtype=np.int32)
        dh_3c_arr = np.stack([sym_dh_map[k] for k in sorted_3c], axis=0)

    return RealSpaceEPCTensor(
        fc_model=fc_model,
        is_spinful=is_spinful,
        fermi_energy_ev=float(fermi_energy_ev),
        site_norbs=site_norbs,
        orb_offsets=orb_offsets,
        re_shifts=np.array(re_list, dtype=np.int32),
        h_re_ev=np.stack([h_re_dict[k] for k in re_list], axis=0),
        s_re=np.stack([s_re_dict[k] for k in re_list], axis=0),
        ds_dd_re_ang_inv=np.stack([ds_re_dict[k] for k in re_list], axis=0),
        epc_re_shifts=epc_re_arr,
        epc_rp_shifts=epc_rp_arr,
        dh_3c_ev_ang=dh_3c_arr,
    )


def build_epc_tensor_from_ad_result(
    fc_model: ForceConstantModel,
    sc_graph: PeriodicCrystalGraph,
    ad_result: ADForceConstantResult,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    *,
    is_spinful: bool = False,
) -> RealSpaceEPCTensor:
    """Construct `RealSpaceEPCTensor` directly from `compute_dft_ad_ifc_and_dh_jax` or `compute_ml_variational_ifc_and_dh_jax`."""
    prim_z = fc_model.mapping.primitive.atomic_numbers
    spat_dims = [basis_map[int(z)].num_orbitals for z in prim_z]
    return build_realspace_epc_tensor(
        fc_model=fc_model,
        sc_graph=sc_graph,
        h_onsite_ev=ad_result.h_onsite_ev,
        h_offsite_ev=ad_result.h_offsite_ev,
        dh_onsite_central_ev_ang=ad_result.dh_onsite_ev_ang,
        dh_offsite_central_ev_ang=ad_result.dh_offsite_ev_ang,
        s_onsite=ad_result.s_onsite,
        s_offsite=ad_result.s_offsite,
        ds_dd_offsite_ang_inv=ad_result.ds_dd_offsite_ang_inv,
        site_spatial_norbs=spat_dims,
        fermi_energy_ev=ad_result.fermi_energy_ev,
        is_spinful=is_spinful,
    )


def build_epc_tensor_from_ml_model(
    fc_model: ForceConstantModel,
    model: GenerativeHModel,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    fermi_energy_ev: float | None = None,
    cutoff_angstrom: float | None = None,
    jvp_batch_size: int = 6,
) -> RealSpaceEPCTensor:
    """Grid-free hybrid builder: combines `fc_model` (MLIP/Phonopy/DFT IFCs) with `GenerativeHModel` AD `dH/dR` and exact NAO `dS/dd`."""
    mapping = fc_model.mapping
    rcut = float(model.config.cutoff if cutoff_angstrom is None else cutoff_angstrom)
    raw_sc_g = build_periodic_graph(
        mapping.supercell, cutoff=rcut, species_table=model.config.species_table
    )
    p_sc_g = pad_periodic_graph(
        raw_sc_g, mapping.n_sc + 1, int(raw_sc_g.edge_src.shape[0]) + 1, rcut
    )
    hon, hoff, dhon, dhoff, _ = compute_ml_hamiltonian_jacobian_jax(
        model,
        mapping.supercell,
        p_sc_g,
        cutoff_angstrom=rcut,
        selected_atom_indices=mapping.central_atom_indices,
        jvp_batch_size=jvp_batch_size,
    )
    one_e_ctx = compile_one_electron_context(mapping.supercell, p_sc_g, basis_map, upf_map)
    s_on, s_off, ds_dd = compute_overlap_and_pair_grad_jax(
        one_e_ctx,
        jnp.asarray(mapping.supercell.cart_coords, dtype=jnp.float64),
        jnp.asarray(mapping.supercell.lattice, dtype=jnp.float64),
    )
    prim_z = mapping.primitive.atomic_numbers
    spat_dims = [basis_map[int(z)].num_orbitals for z in prim_z]
    e_f = mapping.primitive.fermi_energy_ev if fermi_energy_ev is None else float(fermi_energy_ev)

    return build_realspace_epc_tensor(
        fc_model=fc_model,
        sc_graph=p_sc_g,
        h_onsite_ev=hon,
        h_offsite_ev=hoff,
        dh_onsite_central_ev_ang=dhon,
        dh_offsite_central_ev_ang=dhoff,
        s_onsite=np.asarray(s_on),
        s_offsite=np.asarray(s_off),
        ds_dd_offsite_ang_inv=np.asarray(ds_dd),
        site_spatial_norbs=spat_dims,
        fermi_energy_ev=e_f,
        is_spinful=model.config.is_spinful_output,
    )


# ---------------------------------------------------------------------------
# 2. Bloch Electronic Solver, NAO-Fourier EPC Matrix Elements & Fröhlich Coupling
# ---------------------------------------------------------------------------


def _solve_electronic_states(
    epc: RealSpaceEPCTensor,
    k_frac: np.ndarray,
    *,
    compute_velocities: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Solve `H(k) C(k) = E(k) S(k) C(k)` returning `(eigvals_ev, eigvecs_ao, ds_k, v_band_ev_ang)`.

    `ds_k` has shape `(N_k, 3, M_tot, M_tot)` representing `D^{(S)}_s(k) = sum_R exp(+i k.R) dS(R)/dd_s`,
    which is anti-Hermitian (`D^{(S)}_s(k)^dagger == -D^{(S)}_s(k)`).
    """
    k_arr = np.atleast_2d(np.asarray(k_frac, dtype=np.float64))
    n_k = k_arr.shape[0]
    m_tot = epc.n_orb_total
    n_re = epc.re_shifts.shape[0]

    phases = np.exp(2.0j * np.pi * (k_arr @ epc.re_shifts.T))  # (N_k, N_re)
    hk = (phases @ epc.h_re_ev.reshape(n_re, -1)).reshape(n_k, m_tot, m_tot)
    sk = (phases @ epc.s_re.reshape(n_re, -1)).reshape(n_k, m_tot, m_tot)
    hk = 0.5 * (hk + np.conj(np.swapaxes(hk, -1, -2)))
    sk = 0.5 * (sk + np.conj(np.swapaxes(sk, -1, -2)))

    dsk = (phases @ epc.ds_dd_re_ang_inv.reshape(n_re, -1)).reshape(n_k, 3, m_tot, m_tot)
    # Enforce exact anti-Hermiticity of D^{(S)}_s(k)
    dsk = 0.5 * (dsk - np.conj(np.swapaxes(dsk, -1, -2)))

    try:
        chol_l = np.linalg.cholesky(sk)
        l_inv = np.linalg.inv(chol_l)
        l_inv_dag = np.conj(np.swapaxes(l_inv, -1, -2))
        h_ortho = l_inv @ hk @ l_inv_dag
        h_ortho = 0.5 * (h_ortho + np.conj(np.swapaxes(h_ortho, -1, -2)))
        eigvals, u_ortho = np.linalg.eigh(h_ortho)
        eigvecs = l_inv_dag @ u_ortho
    except np.linalg.LinAlgError:
        eigvals = np.zeros((n_k, m_tot), dtype=np.float64)
        eigvecs = np.zeros((n_k, m_tot, m_tot), dtype=np.complex128)
        for ik in range(n_k):
            w, v = eigh(hk[ik], sk[ik])
            eigvals[ik] = w
            eigvecs[ik] = v

    if not compute_velocities:
        return eigvals, eigvecs, dsk, None

    r_cart = epc.re_shifts @ epc.fc_model.mapping.primitive.lattice  # (N_re, 3) in Angstrom
    dh_dk = 1.0j * np.einsum("kr,rd,rab->kdab", phases, r_cart, epc.h_re_ev)
    ds_dk = 1.0j * np.einsum("kr,rd,rab->kdab", phases, r_cart, epc.s_re)
    # Band velocity dE_{nk}/dk_cart = Re[ C_n^dag (dH/dk - E_{nk} dS/dk) C_n ] in eV * Angstrom
    v_h = np.real(np.einsum("kan,kdab,kbn->knd", np.conj(eigvecs), dh_dk, eigvecs))
    v_s = np.real(np.einsum("kan,kdab,kbn->knd", np.conj(eigvecs), ds_dk, eigvecs))
    v_ev_ang = v_h - eigvals[:, :, None] * v_s
    return eigvals, eigvecs, dsk, v_ev_ang


def _compute_frohlich_long_range_g(
    epc: RealSpaceEPCTensor,
    k_frac: np.ndarray,
    q_frac_single: np.ndarray,
    c_k: np.ndarray,
    c_kq: np.ndarray,
    freqs_q_thz: np.ndarray,
    e_q_modes: np.ndarray,
    band_indices: np.ndarray,
    acoustic_cutoff_thz: float,
) -> np.ndarray:
    """Compute Verdi-Giustino (3D) or Sohier (2D) polar Fröhlich dipole EPC matrix `g^L_{mn,nu}(k, q)` in eV."""
    nac = epc.fc_model.polar_nac
    n_k = k_frac.shape[0]
    n_b = len(band_indices)
    n_modes = len(freqs_q_thz)
    out = np.zeros((n_k, n_b, n_b, n_modes), dtype=np.complex128)
    if nac is None:
        return out

    prim = epc.fc_model.mapping.primitive
    rlv = prim.reciprocal_lattice
    tau = prim.cart_coords
    masses = epc.fc_model.masses_amu
    n_prim = epc.n_prim
    born = np.asarray(nac.born_charges_e, dtype=np.float64)
    eps_inf = np.asarray(nac.dielectric_inf, dtype=np.float64)
    lam = float(nac.ewald_lambda_ang_inv)

    omega = abs(float(np.linalg.det(prim.lattice)))
    area_2d = float(np.linalg.norm(np.cross(prim.lattice[0], prim.lattice[1])))
    r_eff_2d = (
        float(nac.screening_length_2d_ang)
        if nac.screening_length_2d_ang is not None
        else 0.5 * (0.5 * (eps_inf[0, 0] + eps_inf[1, 1]) - 1.0) * (omega / max(area_2d, 1e-12))
    )

    q_folded = ((q_frac_single + 0.5) % 1.0) - 0.5
    g_range = range(-2, 3)
    g_list = (
        [(g1, g2, 0) for g1 in g_range for g2 in g_range]
        if nac.dimensionality == "2d"
        else [(g1, g2, g3) for g1 in g_range for g2 in g_range for g3 in g_range]
    )

    # Zero-point displacement amplitudes l_{kappa, nu} = sqrt(hbar / (2 M_kappa omega_{q,nu})) in Angstrom
    valid_nu = freqs_q_thz > acoustic_cutoff_thz
    hw_ev = np.where(valid_nu, freqs_q_thz * THZ_TO_EV, 1.0)
    zpd_kn = np.where(
        valid_nu[None, :],
        np.sqrt(ZPD_PREFACTOR_EV_ANG2_AMU / (masses[:, None] * hw_ev[None, :])),
        0.0,
    )  # (N_prim, N_modes)
    e_ka_nu = e_q_modes.reshape(n_prim, 3, n_modes)

    # Midpoint coordinates (tau_I + tau_J) / 2 expanded to orbital space
    orb_tau = np.zeros((epc.n_orb_total, 3), dtype=np.float64)
    for kp in range(n_prim):
        r0, r1 = int(epc.orb_offsets[kp]), int(epc.orb_offsets[kp + 1])
        orb_tau[r0:r1] = tau[kp]

    c_k_sub = c_k[:, :, band_indices]  # (N_k, M_tot, N_b)
    c_kq_sub = c_kq[:, :, band_indices]

    for g_sh in g_list:
        g_arr = np.array(g_sh, dtype=np.float64)
        k_vec = (q_folded + g_arr) @ rlv
        if nac.dimensionality == "2d":
            k_vec = np.array([k_vec[0], k_vec[1], 0.0], dtype=np.float64)
        k_norm = float(np.linalg.norm(k_vec))
        if k_norm < 1.0e-9 or k_norm > 4.5 * lam:
            continue

        if nac.dimensionality == "2d":
            kernel = (
                (2.0 * math.pi * COULOMB_EV_ANG / max(area_2d, 1e-12))
                * math.exp(-(k_norm * k_norm) / (4.0 * lam * lam))
                / (k_norm * (1.0 + r_eff_2d * k_norm))
            )
        else:
            eps_k = float(k_vec @ eps_inf @ k_vec)
            if abs(eps_k) < 1.0e-15:
                continue
            kernel = (4.0 * math.pi * COULOMB_EV_ANG / omega) * (
                math.exp(-(k_norm * k_norm) / (4.0 * lam * lam)) / eps_k
            )

        # Phonon dipole coupling amplitude per mode nu
        kz_ka = np.einsum("g,kga->ka", k_vec, born)  # (N_prim, 3)
        tau_ph = np.exp(-1.0j * (tau @ k_vec))  # (N_prim,)
        mode_amp = 1.0j * kernel * np.einsum(
            "k,kn,ka,kan->n", tau_ph, zpd_kn, kz_ka, e_ka_nu
        )  # (N_modes,)

        # Electronic overlap form factor <psi_{m, k+q} | exp(i K . r) | psi_{n, k}>
        mid_phase = np.exp(0.5j * ((orb_tau[:, None, :] + orb_tau[None, :, :]) @ k_vec))  # (M, M)
        k_mid = k_frac + 0.5 * (q_folded + g_arr)[None, :]  # (N_k, 3)
        ph_re = np.exp(2.0j * np.pi * (k_mid @ epc.re_shifts.T))  # (N_k, N_re)
        s_form = np.einsum("kr,rab->kab", ph_re, epc.s_re) * mid_phase[None, :, :]
        m_mat = np.einsum("kam,kab,kbn->kmn", np.conj(c_kq_sub), s_form, c_k_sub)  # (N_k, N_b, N_b)
        out += m_mat[:, :, :, None] * mode_amp[None, None, None, :]

    return out


def gauge_invariant_epc_norm(
    g_matrix_ev: np.ndarray,
    eigvals_k_ev: np.ndarray,
    eigvals_kq_ev: np.ndarray,
    freqs_q_thz: np.ndarray,
    *,
    elec_deg_tol_ev: float = 1.0e-4,
    phon_deg_tol_thz: float = 1.0e-3,
) -> np.ndarray:
    """Compute gauge-invariant `|g_{mn,nu}|_avg` (in eV) averaged across degenerate band & phonon subspaces."""
    g2 = np.abs(g_matrix_ev) ** 2  # (..., N_b_final, N_b_init, N_modes)
    orig_shape = g2.shape
    n_bf, n_bi, n_nu = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    flat_g2 = g2.reshape(-1, n_bf, n_bi, n_nu).copy()
    ek_flat = eigvals_k_ev.reshape(-1, n_bi)
    ekq_flat = eigvals_kq_ev.reshape(-1, n_bf)
    fq_in = (
        freqs_q_thz[:, None, :]
        if (freqs_q_thz.ndim == 2 and g2.ndim == 5)
        else freqs_q_thz
    )
    fq_flat = np.broadcast_to(fq_in, (*g2.shape[:-3], n_nu)).reshape(-1, n_nu)

    for idx in range(flat_g2.shape[0]):
        mat = flat_g2[idx]
        # Average over degenerate initial electronic states n
        i = 0
        while i < n_bi:
            j = i + 1
            while j < n_bi and abs(ek_flat[idx, j] - ek_flat[idx, i]) < elec_deg_tol_ev:
                j += 1
            if j > i + 1:
                mat[:, i:j, :] = np.mean(mat[:, i:j, :], axis=1, keepdims=True)
            i = j
        # Average over degenerate final electronic states m
        i = 0
        while i < n_bf:
            j = i + 1
            while j < n_bf and abs(ekq_flat[idx, j] - ekq_flat[idx, i]) < elec_deg_tol_ev:
                j += 1
            if j > i + 1:
                mat[i:j, :, :] = np.mean(mat[i:j, :, :], axis=0, keepdims=True)
            i = j
        # Average over degenerate phonon modes nu
        i = 0
        while i < n_nu:
            j = i + 1
            while j < n_nu and abs(fq_flat[idx, j] - fq_flat[idx, i]) < phon_deg_tol_thz:
                j += 1
            if j > i + 1:
                mat[:, :, i:j] = np.mean(mat[:, :, i:j], axis=2, keepdims=True)
            i = j
        flat_g2[idx] = mat

    return np.sqrt(np.maximum(flat_g2.reshape(orig_shape), 0.0))


@dataclass
class EPCMatrixResult:
    """Computed moving-NAO Electron-Phonon Coupling matrix elements `g_{mn,nu}(k, q)`."""

    k_frac: np.ndarray  # (N_k, 3)
    q_frac: np.ndarray  # (N_q, 3)
    band_indices: np.ndarray  # (N_b,) int32
    eigvals_k_ev: np.ndarray  # (N_k, N_b)
    eigvals_kq_ev: np.ndarray  # (N_q, N_k, N_b)
    phonon_freqs_thz: np.ndarray  # (N_q, 3*N_prim)
    phonon_freqs_mev: np.ndarray  # (N_q, 3*N_prim)
    g_matrix_ev: np.ndarray  # (N_q, N_k, N_b_final(m), N_b_init(n), 3*N_prim) complex128
    g_abs_gauge_inv_mev: np.ndarray  # (N_q, N_k, N_b_final, N_b_init, 3*N_prim) float64 in meV


def compute_epc_matrix_elements(
    epc: RealSpaceEPCTensor,
    k_frac: np.ndarray,
    q_frac: np.ndarray,
    *,
    band_indices: Sequence[int] | None = None,
    include_pulay_overlap: bool = True,
    include_polar_frohlich: bool = True,
    acoustic_cutoff_thz: float = 0.03,
    compute_gauge_inv: bool = True,
) -> EPCMatrixResult:
    """Evaluate `g_{mn,nu}(k, q)` (in eV) for arbitrary `(k_frac, q_frac)` grids or paths.

    Implements the complete moving-NAO operator matrix element:
      `g_{mn,nu}(k, q) = sum_{kappa, s} sqrt(hbar / (2 M_kappa omega_{q,nu})) e_{kappa s, nu}(q)`
      `  * C_m^dagger(k+q) [ d_{kappa,s} H(k, q) + E_{n,k} P_kappa D^{(S)}_s(k) - E_{m,k+q} D^{(S)}_s(k+q) P_kappa ] C_n(k)`
      `  + g^{Frohlich}_{mn,nu}(k, q)`.
    """
    k_arr = np.atleast_2d(np.asarray(k_frac, dtype=np.float64))
    q_arr = np.atleast_2d(np.asarray(q_frac, dtype=np.float64))
    n_k = k_arr.shape[0]
    n_q = q_arr.shape[0]
    m_tot = epc.n_orb_total
    n_prim = epc.n_prim
    n_modes = 3 * n_prim

    b_idx = (
        np.arange(m_tot, dtype=np.int32)
        if band_indices is None
        else np.asarray(band_indices, dtype=np.int32)
    )
    n_b = len(b_idx)

    # 1. Solve initial electronic states at k
    ek_all, ck_all, dsk_all, _ = _solve_electronic_states(epc, k_arr, compute_velocities=False)
    ek_sub = ek_all[:, b_idx]  # (N_k, N_b)
    ck_sub = ck_all[:, :, b_idx]  # (N_k, M_tot, N_b)

    # Group 3-center entries by unique electronic lattice shift R_e so the R_p Fourier sum is
    # reduced per unique R_e BEFORE the (N_k, N_re_u) @ (N_re_u, ...) BLAS matrix multiplication.
    if len(epc.epc_re_shifts) > 0:
        uniq_re, re_inv = np.unique(epc.epc_re_shifts, axis=0, return_inverse=True)
        n_re_u = uniq_re.shape[0]
        ph_re_u = np.exp(2.0j * np.pi * (k_arr @ uniq_re.T))  # (N_k, N_re_u)
        dh_3c_flat = np.ascontiguousarray(
            epc.dh_3c_ev_ang.reshape(len(epc.epc_re_shifts), -1)
        )  # (N_3c, N_modes * M^2)
    else:
        n_re_u = 0
        re_inv = np.zeros((0,), dtype=np.int64)
        ph_re_u = np.zeros((n_k, 0), dtype=np.complex128)
        dh_3c_flat = np.zeros((0, n_modes * m_tot * m_tot), dtype=np.complex128)

    f_thz, e_modes, _ = solve_phonon_modes(
        epc.fc_model, q_arr, gauge="cell", compute_velocities=False
    )
    masses = epc.fc_model.masses_amu

    ekq_sub_all = np.zeros((n_q, n_k, n_b), dtype=np.float64)
    g_all = np.zeros((n_q, n_k, n_b, n_b, n_modes), dtype=np.complex128)

    # Precompute D^{(S)}_s(k) C_n(k) for the ket Pulay term via BLAS matmul
    dsk_ck = (
        np.matmul(dsk_all, ck_sub[:, None, :, :]) if include_pulay_overlap else None
    )  # (N_k, 3, M_tot, N_b)

    # Commensurate k-grid lookup: when k + q (mod 1) lies on k_arr, reuse (ek, ck, dsk) in O(1)!
    k_key_scale = 1_000_000_000
    k_mod_int = np.round((k_arr % 1.0) * k_key_scale).astype(np.int64) % k_key_scale
    k_lookup: dict[tuple[int, int, int], int] = {
        (int(row[0]), int(row[1]), int(row[2])): idx for idx, row in enumerate(k_mod_int)
    }

    for iq in range(n_q):
        q_vec = q_arr[iq]
        kq_arr = k_arr + q_vec[None, :]
        kq_mod_int = np.round((kq_arr % 1.0) * k_key_scale).astype(np.int64) % k_key_scale
        perm_list = [k_lookup.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in kq_mod_int]
        if all(p >= 0 for p in perm_list):
            perm = np.asarray(perm_list, dtype=np.int64)
            ekq_full = ek_all[perm]
            ckq_full = ck_all[perm]
            dskq_full = dsk_all[perm]
        else:
            ekq_full, ckq_full, dskq_full, _ = _solve_electronic_states(
                epc, kq_arr, compute_velocities=False
            )
        ekq_sub = ekq_full[:, b_idx]  # (N_k, N_b)
        ckq_sub = ckq_full[:, :, b_idx]  # (N_k, M_tot, N_b)
        ekq_sub_all[iq] = ekq_sub

        # Zero-point phonon displacement vector u_{kappa, s, nu}(q) = sqrt(hbar / (2 M_k w_{q,nu})) * e_{k,s,nu}(q)
        valid_nu = f_thz[iq] > float(acoustic_cutoff_thz)
        hw_ev = np.where(valid_nu, f_thz[iq] * THZ_TO_EV, 1.0)
        zpd_kn = np.where(
            valid_nu[None, :],
            np.sqrt(ZPD_PREFACTOR_EV_ANG2_AMU / (masses[:, None] * hw_ev[None, :])),
            0.0,
        )  # (N_prim, N_modes)
        u_ks_nu = e_modes[iq].reshape(n_prim, 3, n_modes) * zpd_kn[:, None, :]  # (N_prim, 3, N_modes)

        # Term 1: Hamiltonian derivative dH(k, q) contracted with phonon displacement u_{k,s,nu}(q)
        if n_re_u > 0:
            ph_rp = np.exp(2.0j * np.pi * (epc.epc_rp_shifts @ q_vec))  # (N_3c,)
            # Reduce over R_p for each unique R_e -> (N_re_u, N_modes, M, M)
            w_grp = np.zeros((n_re_u, len(ph_rp)), dtype=np.complex128)
            w_grp[re_inv, np.arange(len(ph_rp))] = ph_rp
            dh_re_ks = (w_grp @ dh_3c_flat).reshape(n_re_u, n_modes, m_tot * m_tot)
            # Contract atomic displacements (kappa, s) -> phonon modes nu BEFORE k-transform!
            u_flat = u_ks_nu.reshape(n_modes, n_modes)  # (ks, nu)
            dh_re_nu = np.einsum("rqa,qv->rva", dh_re_ks, u_flat).reshape(n_re_u, -1)
            # Single BLAS zgemm over k-points: (N_k, N_re_u) @ (N_re_u, N_modes * M * M)
            dh_k_nu = (ph_re_u @ dh_re_nu).reshape(n_k, n_modes, m_tot, m_tot)
            # Batched BLAS projection into active band subspace (N_b << M_tot)
            tmp = np.matmul(dh_k_nu, ck_sub[:, None, :, :])  # (N_k, N_modes, M, N_b)
            g_iq = np.matmul(
                np.conj(ckq_sub).swapaxes(-1, -2)[:, None, :, :], tmp
            ).transpose(0, 2, 3, 1)  # (N_k, N_b_m, N_b_n, N_modes)
        else:
            g_iq = np.zeros((n_k, n_b, n_b, n_modes), dtype=np.complex128)

        # Term 2: Exact asymmetric moving-NAO Pulay overlap derivative
        # +E_{n,k} C_m^dag(k+q) P_kappa D^{(S)}_s(k) C_n(k) - E_{m,k+q} C_m^dag(k+q) D^{(S)}_s(k+q) P_kappa C_n(k)
        if include_pulay_overlap and dsk_ck is not None:
            ckq_dag = np.conj(ckq_sub).swapaxes(-1, -2)  # (N_k, N_b, M_tot)
            ckq_dskq = np.matmul(ckq_dag[:, None, :, :], dskq_full)  # (N_k, 3, N_b, M_tot)
            g_pulay = np.zeros_like(g_iq)
            for kp in range(n_prim):
                r0, r1 = int(epc.orb_offsets[kp]), int(epc.orb_offsets[kp + 1])
                ket_term = (
                    np.matmul(ckq_dag[:, None, :, r0:r1], dsk_ck[:, :, r0:r1, :])
                    * ek_sub[:, None, None, :]
                )
                bra_term = (
                    np.matmul(ckq_dskq[:, :, :, r0:r1], ck_sub[:, None, r0:r1, :])
                    * ekq_sub[:, None, :, None]
                )
                pulay_kp = ket_term - bra_term  # (N_k, 3, N_b, N_b)
                g_pulay += np.einsum("ksmn,sv->kmnv", pulay_kp, u_ks_nu[kp])
            g_iq = g_iq + g_pulay

        # Term 3: Long-range polar Fröhlich dipole EPC (3D Verdi-Giustino / 2D Sohier)
        if include_polar_frohlich and epc.fc_model.polar_nac is not None:
            g_iq = g_iq + _compute_frohlich_long_range_g(
                epc,
                k_arr,
                q_vec,
                ck_all,
                ckq_full,
                f_thz[iq],
                e_modes[iq],
                b_idx,
                float(acoustic_cutoff_thz),
            )

        # Zero out strictly imaginary/zero acoustic modes below cutoff
        g_iq[:, :, :, ~valid_nu] = 0.0
        g_all[iq] = g_iq

    if compute_gauge_inv:
        g_avg_ev = gauge_invariant_epc_norm(
            g_all,
            np.broadcast_to(ek_sub[None, :, :], (n_q, n_k, n_b)),
            ekq_sub_all,
            f_thz,
        )
    else:
        g_avg_ev = np.abs(g_all)

    return EPCMatrixResult(
        k_frac=k_arr,
        q_frac=q_arr,
        band_indices=b_idx,
        eigvals_k_ev=ek_sub,
        eigvals_kq_ev=ekq_sub_all,
        phonon_freqs_thz=f_thz,
        phonon_freqs_mev=f_thz * THZ_TO_MEV,
        g_matrix_ev=g_all,
        g_abs_gauge_inv_mev=g_avg_ev * 1.0e3,
    )


# ---------------------------------------------------------------------------
# 3. EPW Observables: Eliashberg alpha^2F / Tc, Fan-Migdal Self-Energy & SERTA/MRTA Mobility
# ---------------------------------------------------------------------------


@dataclass
class SuperconductivityResult:
    """Allen phonon linewidths, Eliashberg `alpha^2 F(omega)`, EPC `lambda`, and Allen-Dynes `T_c`."""

    fermi_energy_ev: float
    dos_ef_per_spin_ev_inv: float  # N_sigma(E_F) in states / (eV * spin * cell)
    q_frac: np.ndarray  # (N_q, 3)
    q_weights: np.ndarray  # (N_q,)
    phonon_freqs_mev: np.ndarray  # (N_q, 3*N_prim)
    linewidth_fwhm_mev: np.ndarray  # (N_q, 3*N_prim) Allen FWHM Gamma_{q,nu} in meV
    mode_lambda: np.ndarray  # (N_q, 3*N_prim) lambda_{q,nu}
    freq_grid_mev: np.ndarray  # (N_w,)
    alpha2_f: np.ndarray  # (N_w,) dimensionless Eliashberg spectral function
    cumulative_lambda: np.ndarray  # (N_w,) lambda(omega)
    lambda_total: float
    omega_log_mev: float
    omega_log_k: float
    omega_2_mev: float
    mu_star: float
    tc_mcmillan_k: float
    tc_allen_dynes_k: float


def compute_eliashberg_and_superconductivity(
    epc: RealSpaceEPCTensor,
    *,
    kmesh: tuple[int, int, int] = (12, 12, 1),
    qmesh: tuple[int, int, int] = (6, 6, 1),
    fermi_energy_ev: float | None = None,
    elec_smearing_ev: float = 0.15,
    phon_smearing_mev: float = 1.5,
    fsthick_ev: float = 1.2,
    mu_star: float = 0.10,
    num_freq_points: int = 300,
    acoustic_cutoff_thz: float = 0.05,
) -> SuperconductivityResult:
    """Compute mode linewidths `Gamma_{q,nu}`, Eliashberg `alpha^2 F(omega)`, `lambda`, and Allen-Dynes `T_c`.

    Uses time-reversal reduction on `qmesh` and exact Fermi-surface `(k, k+q)` double-delta
    window filtering + streaming accumulation, enabling dense EPW-grade 3D meshes (`24^3..48^3`)
    with minimal memory and high throughput.
    """
    e_f = epc.fermi_energy_ev if fermi_energy_ev is None else float(fermi_energy_ev)
    k_frac, k_weights = make_monkhorst_pack_kmesh(
        kmesh[0], kmesh[1], kmesh[2], time_reversal_reduce=False
    )
    q_frac, q_weights = make_monkhorst_pack_kmesh(
        qmesh[0], qmesh[1], qmesh[2], time_reversal_reduce=True
    )

    ek_full, ck_full, dsk_full, _ = _solve_electronic_states(epc, k_frac, compute_velocities=False)
    sig_e = float(elec_smearing_ev)
    inv_sqrt2pi_sig = 1.0 / (math.sqrt(2.0 * math.pi) * sig_e)
    delta_ek_all = np.exp(-0.5 * ((ek_full - e_f) / sig_e) ** 2) * inv_sqrt2pi_sig

    # Total spin-resolved DOS divided by 2 for is_spinful=True gives per-spin N_sigma(E_F)
    spin_div = 2.0 if epc.is_spinful else 1.0
    dos_per_spin = float(np.sum(k_weights[:, None] * delta_ek_all)) / spin_div

    # Select active bands within Fermi-surface window |E - E_F| <= fsthick_ev + 3.5 * sig_e
    win = float(fsthick_ev) + 3.5 * sig_e
    active_bands = np.where(np.any(np.abs(ek_full - e_f) <= win, axis=0))[0]
    if len(active_bands) == 0:
        active_bands = np.arange(epc.n_orb_total, dtype=np.int32)

    ek_sub = ek_full[:, active_bands]  # (N_k, N_b)
    ck_sub = ck_full[:, :, active_bands]  # (N_k, M_tot, N_b)
    d_ek_sub = delta_ek_all[:, active_bands]  # (N_k, N_b)
    # A k-point contributes to the double-delta integral only if |E_{nk} - E_F| <= 6.5 * sig_e
    fs_k_mask = np.any(np.abs(ek_sub - e_f) <= 6.5 * sig_e, axis=1)

    n_q = q_frac.shape[0]
    m_tot = epc.n_orb_total
    n_prim = epc.n_prim
    n_modes = 3 * n_prim

    f_thz, e_modes, _ = solve_phonon_modes(
        epc.fc_model, q_frac, gauge="cell", compute_velocities=False
    )
    masses = epc.fc_model.masses_amu

    if len(epc.epc_re_shifts) > 0:
        uniq_re, re_inv = np.unique(epc.epc_re_shifts, axis=0, return_inverse=True)
        n_re_u = uniq_re.shape[0]
        dh_3c_flat = np.ascontiguousarray(
            epc.dh_3c_ev_ang.reshape(len(epc.epc_re_shifts), -1)
        )
    else:
        uniq_re = np.zeros((0, 3), dtype=np.int32)
        re_inv = np.zeros((0,), dtype=np.int64)
        n_re_u = 0
        dh_3c_flat = np.zeros((0, n_modes * m_tot * m_tot), dtype=np.complex128)

    # Precompute D^{(S)}_s(k) C_n(k) ONLY for Fermi-surface k-points!
    fs_k_idx_all = np.where(fs_k_mask)[0]
    dsk_ck_fs_map: dict[int, int] = {int(ki): pos for pos, ki in enumerate(fs_k_idx_all)}
    if len(fs_k_idx_all) > 0:
        dsk_ck_fs = np.matmul(dsk_full[fs_k_idx_all], ck_sub[fs_k_idx_all, None, :, :])
        ph_re_fs = (
            np.exp(2.0j * np.pi * (k_frac[fs_k_idx_all] @ uniq_re.T))
            if n_re_u > 0
            else np.zeros((len(fs_k_idx_all), 0), dtype=np.complex128)
        )
    else:
        dsk_ck_fs = np.zeros((0, 3, m_tot, len(active_bands)), dtype=np.complex128)
        ph_re_fs = np.zeros((0, n_re_u), dtype=np.complex128)

    # Commensurate k-grid lookup for O(1) k + q resolution
    k_key_scale = 1_000_000_000
    k_mod_int = np.round((k_frac % 1.0) * k_key_scale).astype(np.int64) % k_key_scale
    k_lookup: dict[tuple[int, int, int], int] = {
        (int(row[0]), int(row[1]), int(row[2])): idx for idx, row in enumerate(k_mod_int)
    }

    double_delta_qn = np.zeros((n_q, n_modes), dtype=np.float64)
    k_fs_arr = k_frac[fs_k_idx_all]

    for iq in range(n_q):
        if len(fs_k_idx_all) == 0:
            continue
        valid_nu = f_thz[iq] > float(acoustic_cutoff_thz)
        if not np.any(valid_nu):
            continue

        q_vec = q_frac[iq]
        kq_fs = k_fs_arr + q_vec[None, :]
        kq_mod_int = np.round((kq_fs % 1.0) * k_key_scale).astype(np.int64) % k_key_scale
        perm_list = [k_lookup.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in kq_mod_int]
        if all(p >= 0 for p in perm_list):
            perm_arr = np.asarray(perm_list, dtype=np.int64)
            pair_active = fs_k_mask[perm_arr]
            if not np.any(pair_active):
                continue
            loc_pos = np.where(pair_active)[0]
            k_act = fs_k_idx_all[loc_pos]
            kq_act = perm_arr[loc_pos]
            ekq_sub_a = ek_sub[kq_act]
            ckq_sub_a = ck_sub[kq_act]
            dskq_full_a = dsk_full[kq_act]
            ckq_full_a = ck_full[kq_act]
            d_ekq_a = d_ek_sub[kq_act]
        else:
            ekq_f, ckq_f, dskq_f, _ = _solve_electronic_states(epc, kq_fs, compute_velocities=False)
            ekq_s = ekq_f[:, active_bands]
            pair_active = np.any(np.abs(ekq_s - e_f) <= 6.5 * sig_e, axis=1)
            if not np.any(pair_active):
                continue
            loc_pos = np.where(pair_active)[0]
            k_act = fs_k_idx_all[loc_pos]
            ekq_sub_a = ekq_s[loc_pos]
            ckq_sub_a = ckq_f[loc_pos][:, :, active_bands]
            dskq_full_a = dskq_f[loc_pos]
            ckq_full_a = ckq_f[loc_pos]
            d_ekq_a = np.exp(-0.5 * ((ekq_sub_a - e_f) / sig_e) ** 2) * inv_sqrt2pi_sig

        n_act = len(k_act)
        ek_sub_a = ek_sub[k_act]
        ck_sub_a = ck_sub[k_act]
        d_ek_a = d_ek_sub[k_act]
        kw_a = k_weights[k_act]

        hw_ev_q = np.where(valid_nu, f_thz[iq] * THZ_TO_EV, 1.0)
        zpd_kn = np.where(
            valid_nu[None, :],
            np.sqrt(ZPD_PREFACTOR_EV_ANG2_AMU / (masses[:, None] * hw_ev_q[None, :])),
            0.0,
        )
        u_ks_nu = e_modes[iq].reshape(n_prim, 3, n_modes) * zpd_kn[:, None, :]

        # Term 1: Hamiltonian derivative dH(k, q) contracted on active Fermi-surface pairs only
        if n_re_u > 0:
            ph_rp = np.exp(2.0j * np.pi * (epc.epc_rp_shifts @ q_vec))
            w_grp = np.zeros((n_re_u, len(ph_rp)), dtype=np.complex128)
            w_grp[re_inv, np.arange(len(ph_rp))] = ph_rp
            dh_re_ks = (w_grp @ dh_3c_flat).reshape(n_re_u, n_modes, m_tot * m_tot)
            dh_re_nu = np.einsum("rqa,qv->rva", dh_re_ks, u_ks_nu.reshape(n_modes, n_modes)).reshape(
                n_re_u, -1
            )
            dh_k_nu = (ph_re_fs[loc_pos] @ dh_re_nu).reshape(n_act, n_modes, m_tot, m_tot)
            tmp = np.matmul(dh_k_nu, ck_sub_a[:, None, :, :])
            g_iq = np.matmul(
                np.conj(ckq_sub_a).swapaxes(-1, -2)[:, None, :, :], tmp
            ).transpose(0, 2, 3, 1)
        else:
            g_iq = np.zeros((n_act, len(active_bands), len(active_bands), n_modes), dtype=np.complex128)

        # Term 2: Moving-NAO Pulay overlap derivative
        ckq_dag_a = np.conj(ckq_sub_a).swapaxes(-1, -2)
        ckq_dskq_a = np.matmul(ckq_dag_a[:, None, :, :], dskq_full_a)
        dsk_ck_a = dsk_ck_fs[loc_pos]
        g_pulay = np.zeros_like(g_iq)
        for kp in range(n_prim):
            r0, r1 = int(epc.orb_offsets[kp]), int(epc.orb_offsets[kp + 1])
            ket_term = (
                np.matmul(ckq_dag_a[:, None, :, r0:r1], dsk_ck_a[:, :, r0:r1, :])
                * ek_sub_a[:, None, None, :]
            )
            bra_term = (
                np.matmul(ckq_dskq_a[:, :, :, r0:r1], ck_sub_a[:, None, r0:r1, :])
                * ekq_sub_a[:, None, :, None]
            )
            g_pulay += np.einsum("ksmn,sv->kmnv", ket_term - bra_term, u_ks_nu[kp])
        g_iq = g_iq + g_pulay

        # Term 3: Optional polar Fröhlich dipole EPC
        if epc.fc_model.polar_nac is not None:
            g_iq = g_iq + _compute_frohlich_long_range_g(
                epc,
                k_frac[k_act],
                q_vec,
                ck_full[k_act],
                ckq_full_a,
                f_thz[iq],
                e_modes[iq],
                active_bands,
                float(acoustic_cutoff_thz),
            )

        g_iq[:, :, :, ~valid_nu] = 0.0
        g2_iq = np.abs(g_iq) ** 2
        double_delta_qn[iq] = (
            np.einsum("k,km,kn,kmnv->v", kw_a, d_ekq_a, d_ek_a, g2_iq) / spin_div
        )

    del dsk_ck_fs_map
    hw_mev = f_thz * THZ_TO_MEV
    hw_ev = hw_mev * 1.0e-3
    valid_qnu = f_thz > float(acoustic_cutoff_thz)

    # Allen FWHM Gamma_{q,nu} = 2 * pi * hw_{q,nu} * W_{q,nu} (in meV)
    gamma_fwhm_mev = np.where(valid_qnu, 2.0 * math.pi * hw_mev * double_delta_qn, 0.0)

    safe_dos = max(dos_per_spin, 1.0e-12)
    safe_hw_ev = np.where(valid_qnu, hw_ev, 1.0)
    mode_lam = np.where(
        valid_qnu & (dos_per_spin > 1.0e-10),
        (2.0 * double_delta_qn) / (safe_dos * safe_hw_ev),
        0.0,
    )

    w_max = max(5.0, float(np.max(hw_mev)) + 4.0 * float(phon_smearing_mev))
    w_grid_mev = np.linspace(0.05, w_max, int(num_freq_points), dtype=np.float64)
    sig_ph_mev = float(phon_smearing_mev)
    sig_ph_ev = sig_ph_mev * 1.0e-3

    # alpha^2 F(omega) = (1 / N_sigma(E_F)) sum_{q,nu} w_q W_{q,nu} delta(hw - hw_{q,nu}) [delta in eV^-1 -> dimensionless!]
    ph_gauss_ev_inv = np.exp(-0.5 * ((w_grid_mev[None, None, :] - hw_mev[:, :, None]) / sig_ph_mev) ** 2) / (
        math.sqrt(2.0 * math.pi) * sig_ph_ev
    )
    ph_gauss_ev_inv = np.where(valid_qnu[:, :, None], ph_gauss_ev_inv, 0.0)
    alpha2_f = (
        np.einsum("q,qv,qvw->w", q_weights, double_delta_qn, ph_gauss_ev_inv) / safe_dos
        if dos_per_spin > 1.0e-10
        else np.zeros_like(w_grid_mev)
    )

    integrand_lam = 2.0 * alpha2_f / w_grid_mev
    dw = float(w_grid_mev[1] - w_grid_mev[0]) if len(w_grid_mev) > 1 else 1.0
    cum_lam = np.cumsum(integrand_lam) * dw
    if len(cum_lam) > 1:
        cum_lam = cum_lam - 0.5 * dw * (integrand_lam[0] + integrand_lam)

    lam_tot = float(np.sum(q_weights[:, None] * mode_lam))
    if lam_tot > 1.0e-8 and float(np.trapezoid(integrand_lam, w_grid_mev)) > 1.0e-8:
        lam_int = float(np.trapezoid(integrand_lam, w_grid_mev))
        w_log_mev = math.exp(
            float(np.trapezoid(integrand_lam * np.log(w_grid_mev), w_grid_mev)) / lam_int
        )
        w_2_mev = math.sqrt(
            max(0.0, float(np.trapezoid(2.0 * alpha2_f * w_grid_mev, w_grid_mev)) / lam_int)
        )
    else:
        w_log_mev = 0.0
        w_2_mev = 0.0

    w_log_k = (w_log_mev * 1.0e-3) / KB_EV_K
    denom = lam_tot - float(mu_star) * (1.0 + 0.62 * lam_tot)
    if denom > 1.0e-6 and w_log_k > 0.0:
        exp_fac = math.exp(-1.04 * (1.0 + lam_tot) / denom)
        tc_mcm = (w_log_k / 1.20) * exp_fac
        f1 = (1.0 + (lam_tot / (2.46 * (1.0 + 3.8 * float(mu_star)))) ** 1.5) ** (1.0 / 3.0)
        ratio_w = (w_2_mev / w_log_mev) if w_log_mev > 1.0e-12 else 1.0
        f2 = 1.0 + ((ratio_w - 1.0) * lam_tot * lam_tot) / (
            lam_tot * lam_tot + (1.82 * (1.0 + 6.3 * float(mu_star)) * ratio_w) ** 2
        )
        tc_ad = f1 * f2 * tc_mcm
    else:
        tc_mcm = 0.0
        tc_ad = 0.0

    return SuperconductivityResult(
        fermi_energy_ev=e_f,
        dos_ef_per_spin_ev_inv=dos_per_spin,
        q_frac=q_frac,
        q_weights=q_weights,
        phonon_freqs_mev=hw_mev,
        linewidth_fwhm_mev=gamma_fwhm_mev,
        mode_lambda=mode_lam,
        freq_grid_mev=w_grid_mev,
        alpha2_f=alpha2_f,
        cumulative_lambda=cum_lam,
        lambda_total=lam_tot,
        omega_log_mev=w_log_mev,
        omega_log_k=w_log_k,
        omega_2_mev=w_2_mev,
        mu_star=float(mu_star),
        tc_mcmillan_k=tc_mcm,
        tc_allen_dynes_k=tc_ad,
    )


@dataclass
class ElectronSelfEnergyResult:
    """On-shell Fan-Migdal electron-phonon self-energy `Sigma_{nk}(E_{nk}, T)`, lifetimes & Z-factors."""

    temperature_k: float
    k_frac: np.ndarray  # (N_k, 3)
    band_indices: np.ndarray  # (N_b,)
    eigvals_ev: np.ndarray  # (N_k, N_b)
    re_sigma_ev: np.ndarray  # (N_k, N_b) Re Sigma^{FM}_{nk}(E_{nk}, T) in eV
    im_sigma_ev: np.ndarray  # (N_k, N_b) Im Sigma^{FM}_{nk}(E_{nk}, T) in eV (<= 0)
    scattering_rate_ps_inv: np.ndarray  # (N_k, N_b) tau_{nk}^{-1} = -2 Im Sigma / hbar in ps^{-1}
    lifetime_fs: np.ndarray  # (N_k, N_b) tau_{nk} in femtoseconds
    quasiparticle_z: np.ndarray  # (N_k, N_b) Z_{nk} = (1 - d Re Sigma / d omega)^{-1} in (0, 1]


def compute_electron_self_energy(
    epc: RealSpaceEPCTensor,
    k_frac: np.ndarray,
    *,
    qmesh: tuple[int, int, int] = (8, 8, 1),
    band_indices: Sequence[int] | None = None,
    temperature_k: float = 300.0,
    broadening_ev: float = 0.025,
    fermi_energy_ev: float | None = None,
    acoustic_cutoff_thz: float = 0.03,
) -> ElectronSelfEnergyResult:
    """Evaluate complex Fan-Migdal self-energy `Sigma^{FM}_{nk}(E_{nk}, T)`, relaxation rates & `Z_{nk}`."""
    e_f = epc.fermi_energy_ev if fermi_energy_ev is None else float(fermi_energy_ev)
    q_frac, q_weights = make_monkhorst_pack_kmesh(
        qmesh[0], qmesh[1], qmesh[2], time_reversal_reduce=False
    )
    epc_res = compute_epc_matrix_elements(
        epc,
        k_frac,
        q_frac,
        band_indices=band_indices,
        acoustic_cutoff_thz=acoustic_cutoff_thz,
        compute_gauge_inv=False,
    )

    ek = epc_res.eigvals_k_ev  # (N_k, N_b)
    ekq = epc_res.eigvals_kq_ev  # (N_q, N_k, N_b)
    hw_ev = epc_res.phonon_freqs_mev * 1.0e-3  # (N_q, N_modes)
    valid_ph = epc_res.phonon_freqs_thz > float(acoustic_cutoff_thz)
    g2 = np.abs(epc_res.g_matrix_ev) ** 2  # (N_q, N_k, N_b_m, N_b_n, N_modes)

    temp = float(temperature_k)
    if temp <= 1.0e-4:
        n_bose = np.zeros_like(hw_ev)
        f_kq = (ekq < e_f).astype(np.float64)
    else:
        kt = KB_EV_K * temp
        x_ph = np.clip(np.where(valid_ph, hw_ev, 1.0) / kt, 1.0e-10, 500.0)
        n_bose = np.where(valid_ph, 1.0 / np.expm1(x_ph), 0.0)
        x_el = np.clip((ekq - e_f) / kt, -500.0, 500.0)
        f_kq = 1.0 / (1.0 + np.exp(x_el))

    eta = float(broadening_ev)
    n_q = len(q_weights)
    n_k, n_b = ek.shape
    sigma_tot = np.zeros((n_k, n_b), dtype=np.complex128)
    dsigma_dw_re = np.zeros((n_k, n_b), dtype=np.float64)

    for iq in range(n_q):
        wq = float(q_weights[iq])
        # Shapes: ek (N_k, 1_m, N_b_n, 1_v), ekq[iq] (N_k, N_b_m, 1_n, 1_v), hw (1_k, 1_m, 1_n, N_v)
        w_n = ek[:, None, :, None]
        e_m = ekq[iq, :, :, None, None]
        hw_v = hw_ev[iq, None, None, None, :]
        nb_v = n_bose[iq, None, None, None, :]
        fm = f_kq[iq, :, :, None, None]
        v_mask = valid_ph[iq, None, None, None, :].astype(np.float64)

        den_abs = (w_n - e_m + hw_v) + 1.0j * eta
        den_emi = (w_n - e_m - hw_v) + 1.0j * eta

        w_abs = (nb_v + fm) * v_mask
        w_emi = (nb_v + 1.0 - fm) * v_mask

        kern = w_abs / den_abs + w_emi / den_emi
        sigma_tot += wq * np.sum(g2[iq] * kern, axis=(1, 3))

        # d Re[1 / (dx + i eta)] / dw = -(dx^2 - eta^2) / (dx^2 + eta^2)^2 = -Re[1 / (dx + i eta)^2]
        dkern_re = -np.real(w_abs / (den_abs * den_abs) + w_emi / (den_emi * den_emi))
        dsigma_dw_re += wq * np.sum(g2[iq] * dkern_re, axis=(1, 3))

    re_sig = np.real(sigma_tot)
    im_sig = np.minimum(0.0, np.imag(sigma_tot))
    # tau^{-1} = -2 Im Sigma / hbar; in ps^{-1}: (eV / (eV * s)) * 1e-12 s/ps
    rate_s_inv = (-2.0 * im_sig) / HBAR_EV_S
    rate_ps_inv = rate_s_inv * 1.0e-12
    lifetime_fs = np.where(rate_s_inv > 1.0e3, 1.0e15 / np.maximum(rate_s_inv, 1.0e3), np.inf)
    qp_z = 1.0 / np.maximum(1.0 - dsigma_dw_re, 1.0e-3)

    return ElectronSelfEnergyResult(
        temperature_k=temp,
        k_frac=epc_res.k_frac,
        band_indices=epc_res.band_indices,
        eigvals_ev=ek,
        re_sigma_ev=re_sig,
        im_sigma_ev=im_sig,
        scattering_rate_ps_inv=rate_ps_inv,
        lifetime_fs=lifetime_fs,
        quasiparticle_z=np.clip(qp_z, 0.0, 1.5),
    )


@dataclass
class CarrierTransportResult:
    """Intrinsic phonon-limited SERTA & MRTA Boltzmann carrier mobility and electrical conductivity."""

    temperatures_k: np.ndarray  # (N_T,)
    chemical_potential_ev: float
    carrier_type: Literal["electron", "hole", "ambipolar"]
    carrier_density_per_cell: np.ndarray  # (N_T,)
    carrier_density_cm3: np.ndarray  # (N_T,)
    mobility_serta_cm2_v_s: np.ndarray  # (N_T, 3, 3)
    mobility_mrta_cm2_v_s: np.ndarray  # (N_T, 3, 3)
    conductivity_serta_s_m: np.ndarray  # (N_T, 3, 3) in S/m
    conductivity_mrta_s_m: np.ndarray  # (N_T, 3, 3) in S/m


def compute_carrier_mobility_serta(
    epc: RealSpaceEPCTensor,
    *,
    kmesh: tuple[int, int, int] = (12, 12, 1),
    qmesh: tuple[int, int, int] = (6, 6, 1),
    temperatures_k: Sequence[float] | np.ndarray = (300.0,),
    chemical_potential_ev: float | None = None,
    carrier_type: Literal["electron", "hole", "ambipolar"] = "ambipolar",
    band_indices: Sequence[int] | None = None,
    delta_smearing_ev: float = 0.035,
    min_scattering_rate_s_inv: float = 1.0e8,
    acoustic_cutoff_thz: float = 0.03,
) -> CarrierTransportResult:
    """Compute phonon-limited SERTA and MRTA carrier mobility tensors `mu_{ab}(T)` (`cm^2 / (V*s)`).

    Includes exact non-orthogonal overlap velocity `-E_{nk} dS(k)/dk` and MRTA momentum-relaxation
    geometric factor `(1 - v_{nk} . v_{m,k+q} / |v_{nk}|^2)`.
    """
    mu_ev = epc.fermi_energy_ev if chemical_potential_ev is None else float(chemical_potential_ev)
    k_frac, k_weights = make_monkhorst_pack_kmesh(
        kmesh[0], kmesh[1], kmesh[2], time_reversal_reduce=False
    )
    q_frac, q_weights = make_monkhorst_pack_kmesh(
        qmesh[0], qmesh[1], qmesh[2], time_reversal_reduce=False
    )

    ek_all, _, _, v_all_ev_ang = _solve_electronic_states(epc, k_frac, compute_velocities=True)
    assert v_all_ev_ang is not None

    b_idx = (
        np.arange(epc.n_orb_total, dtype=np.int32)
        if band_indices is None
        else np.asarray(band_indices, dtype=np.int32)
    )
    ek = ek_all[:, b_idx]  # (N_k, N_b)
    vk_ev_ang = v_all_ev_ang[:, b_idx, :]  # (N_k, N_b, 3)
    # Velocity in cm/s: 1 Angstrom = 1e-8 cm
    vk_cm_s = (vk_ev_ang * 1.0e-8) / HBAR_EV_S
    vk_m_s = (vk_ev_ang * ANGSTROM_TO_METER) / HBAR_EV_S
    vk_norm2 = np.sum(vk_ev_ang * vk_ev_ang, axis=-1)  # (N_k, N_b)

    epc_res = compute_epc_matrix_elements(
        epc,
        k_frac,
        q_frac,
        band_indices=b_idx,
        acoustic_cutoff_thz=acoustic_cutoff_thz,
        compute_gauge_inv=False,
    )
    g2 = np.abs(epc_res.g_matrix_ev) ** 2  # (N_q, N_k, N_b_m, N_b_n, N_modes)
    ekq = epc_res.eigvals_kq_ev
    hw_ev = epc_res.phonon_freqs_mev * 1.0e-3
    valid_ph = epc_res.phonon_freqs_thz > float(acoustic_cutoff_thz)

    # Precompute velocities at k + q for MRTA geometric factor (1 - v_{nk} . v_{m,k+q} / |v_{nk}|^2)
    n_q, n_k, n_b = ekq.shape
    mrta_factor = np.ones((n_q, n_k, n_b, n_b), dtype=np.float64)
    for iq in range(n_q):
        _, _, _, vkq_ev_ang = _solve_electronic_states(
            epc, k_frac + q_frac[iq][None, :], compute_velocities=True
        )
        assert vkq_ev_ang is not None
        vkq_sub = vkq_ev_ang[:, b_idx, :]  # (N_k, N_b_m, 3)
        v_dot = np.einsum("knd,kmd->kmn", vk_ev_ang, vkq_sub)  # (N_k, N_b_m, N_b_n)
        cos_proj = np.where(
            vk_norm2[:, None, :] > 1.0e-16,
            v_dot / np.maximum(vk_norm2[:, None, :], 1.0e-16),
            0.0,
        )
        mrta_factor[iq] = np.clip(1.0 - cos_proj, 0.0, 2.0)

    sig = float(delta_smearing_ev)
    inv_sqrt2pi_sig = 1.0 / (math.sqrt(2.0 * math.pi) * sig)
    temps = np.asarray(temperatures_k, dtype=np.float64)
    n_t = len(temps)

    omega_ang3 = abs(float(np.linalg.det(epc.fc_model.mapping.primitive.lattice)))
    omega_cm3 = omega_ang3 * 1.0e-24
    omega_m3 = omega_ang3 * 1.0e-30
    g_s = epc.spin_degeneracy

    n_cell_arr = np.zeros((n_t,), dtype=np.float64)
    n_cm3_arr = np.zeros((n_t,), dtype=np.float64)
    mu_serta = np.zeros((n_t, 3, 3), dtype=np.float64)
    mu_mrta = np.zeros((n_t, 3, 3), dtype=np.float64)
    cond_serta = np.zeros((n_t, 3, 3), dtype=np.float64)
    cond_mrta = np.zeros((n_t, 3, 3), dtype=np.float64)

    for it, temp in enumerate(temps):
        kt = max(KB_EV_K * float(temp), 1.0e-4)
        x_k = np.clip((ek - mu_ev) / kt, -500.0, 500.0)
        f_k = 1.0 / (1.0 + np.exp(x_k))
        minus_df_de = f_k * (1.0 - f_k) / kt  # (N_k, N_b) in eV^{-1}

        x_ph = np.clip(np.where(valid_ph, hw_ev, 1.0) / kt, 1.0e-10, 500.0)
        n_bose = np.where(valid_ph, 1.0 / np.expm1(x_ph), 0.0)
        f_kq = 1.0 / (1.0 + np.exp(np.clip((ekq - mu_ev) / kt, -500.0, 500.0)))

        rate_serta = np.zeros((n_k, n_b), dtype=np.float64)
        rate_mrta = np.zeros((n_k, n_b), dtype=np.float64)
        pref_2pi_hbar = (2.0 * math.pi) / HBAR_EV_S

        for iq in range(n_q):
            wq = float(q_weights[iq])
            e_n = ek[:, None, :, None]
            e_m = ekq[iq, :, :, None, None]
            hw_v = hw_ev[iq, None, None, None, :]
            nb_v = n_bose[iq, None, None, None, :]
            fm = f_kq[iq, :, :, None, None]
            vm = valid_ph[iq, None, None, None, :].astype(np.float64)

            d_emi = inv_sqrt2pi_sig * np.exp(-0.5 * ((e_n - e_m - hw_v) / sig) ** 2)
            d_abs = inv_sqrt2pi_sig * np.exp(-0.5 * ((e_n - e_m + hw_v) / sig) ** 2)
            trans = vm * ((nb_v + 1.0 - fm) * d_emi + (nb_v + fm) * d_abs)

            w_mn = pref_2pi_hbar * wq * np.sum(g2[iq] * trans, axis=-1)  # (N_k, N_b_m, N_b_n)
            rate_serta += np.sum(w_mn, axis=1)
            rate_mrta += np.sum(w_mn * mrta_factor[iq], axis=1)

        tau_serta = 1.0 / np.maximum(rate_serta, float(min_scattering_rate_s_inv))
        tau_mrta = 1.0 / np.maximum(rate_mrta, float(min_scattering_rate_s_inv))

        if carrier_type == "electron":
            mask = ek >= mu_ev
            occ_carrier = np.where(mask, f_k, 0.0)
        elif carrier_type == "hole":
            mask = ek < mu_ev
            occ_carrier = np.where(mask, 1.0 - f_k, 0.0)
        else:
            mask = np.ones_like(ek, dtype=bool)
            occ_carrier = np.where(ek >= mu_ev, f_k, 1.0 - f_k)

        df_masked = np.where(mask, minus_df_de, 0.0)
        n_carriers_cell = float(g_s * np.sum(k_weights[:, None] * occ_carrier))
        n_cell_arr[it] = n_carriers_cell
        n_cm3_arr[it] = n_carriers_cell / omega_cm3

        # Conductivity sigma_{ab} = (e^2 * g_s / Omega_m3) sum_k w_k sum_n (-df/dE [J^-1]) v_a [m/s] v_b [m/s] tau [s]
        # Note: (-df/dE [eV^-1]) / EV_TO_JOULE = (-df/dE [J^-1]), and e^2 = EV_TO_JOULE^2 => factor EV_TO_JOULE!
        cond_pref = (EV_TO_JOULE * g_s) / omega_m3
        cond_serta[it] = cond_pref * np.einsum(
            "k,kn,kna,knb,kn->ab", k_weights, df_masked, vk_m_s, vk_m_s, tau_serta
        )
        cond_mrta[it] = cond_pref * np.einsum(
            "k,kn,kna,knb,kn->ab", k_weights, df_masked, vk_m_s, vk_m_s, tau_mrta
        )

        # Mobility mu_{ab} [cm^2 / (V * s)]:
        # For metals / Dirac semimetals where (-df/dE) integrates to DOS(E_F) rather than n_c / kT,
        # normalize by max(n_carriers_cell, g_s * kT * sum(-df/dE)) or standard SERTA carrier density n_carriers_cell!
        denom_carrier = max(n_carriers_cell, 1.0e-18)
        mu_serta[it] = (
            g_s
            * np.einsum("k,kn,kna,knb,kn->ab", k_weights, df_masked, vk_cm_s, vk_cm_s, tau_serta)
            / denom_carrier
        )
        mu_mrta[it] = (
            g_s
            * np.einsum("k,kn,kna,knb,kn->ab", k_weights, df_masked, vk_cm_s, vk_cm_s, tau_mrta)
            / denom_carrier
        )

    return CarrierTransportResult(
        temperatures_k=temps,
        chemical_potential_ev=mu_ev,
        carrier_type=carrier_type,
        carrier_density_per_cell=n_cell_arr,
        carrier_density_cm3=n_cm3_arr,
        mobility_serta_cm2_v_s=mu_serta,
        mobility_mrta_cm2_v_s=mu_mrta,
        conductivity_serta_s_m=cond_serta,
        conductivity_mrta_s_m=cond_mrta,
    )


def plot_epc_summary(
    sc_result: SuperconductivityResult,
    self_energy: ElectronSelfEnergyResult | None,
    output_path: str | Path,
    *,
    title: str = "GenerativeH Electron-Phonon Coupling & Eliashberg Summary",
) -> Path:
    """Render a multi-panel Eliashberg `alpha^2 F(omega)` + `lambda(omega)` + scattering-rate figure."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ncols = 2 if self_energy is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.0), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax_el = axes[0] if ncols == 2 else axes
    ax_el.set_facecolor("#FAFBFD")

    ax_el.plot(
        sc_result.freq_grid_mev,
        sc_result.alpha2_f,
        color="#1B365D",
        linewidth=1.9,
        label=r"$\alpha^2 F(\omega)$",
    )
    ax_el.fill_between(
        sc_result.freq_grid_mev, 0.0, sc_result.alpha2_f, color="#1B365D", alpha=0.12
    )
    ax_el.set_xlabel("Phonon Energy (meV)", fontsize=11, fontweight="bold")
    ax_el.set_ylabel(r"Eliashberg $\alpha^2 F(\omega)$", fontsize=11, fontweight="bold", color="#1B365D")

    ax_lam = ax_el.twinx()
    ax_lam.plot(
        sc_result.freq_grid_mev,
        sc_result.cumulative_lambda,
        color="#E05A47",
        linestyle="--",
        linewidth=1.8,
        label=r"Cumulative $\lambda(\omega)$",
    )
    ax_lam.set_ylabel(r"Cumulative $\lambda(\omega)$", fontsize=11, fontweight="bold", color="#E05A47")
    ax_el.set_title(
        rf"$\lambda = {sc_result.lambda_total:.3f}$, $\omega_{{\log}} = {sc_result.omega_log_mev:.2f}$ meV, "
        rf"$T_c^{{\mathrm{{AD}}}} = {sc_result.tc_allen_dynes_k:.2f}$ K",
        fontsize=10.5,
        fontweight="bold",
    )

    if ncols == 2 and self_energy is not None:
        ax_se = axes[1]
        ax_se.set_facecolor("#FAFBFD")
        e_rel = (self_energy.eigvals_ev - sc_result.fermi_energy_ev).ravel()
        rates = self_energy.scattering_rate_ps_inv.ravel()
        ax_se.scatter(e_rel, rates, s=16.0, color="#2A9D8F", alpha=0.78)
        ax_se.axvline(0.0, color="#7A869A", linestyle=":", linewidth=1.0)
        ax_se.set_xlabel(r"Electronic Energy $E - E_{\mathrm{F}}$ (eV)", fontsize=11, fontweight="bold")
        ax_se.set_ylabel(r"Scattering Rate $\tau_{n\mathbf{k}}^{-1}$ ($\mathrm{ps}^{-1}$)", fontsize=11, fontweight="bold")
        ax_se.set_title(
            f"Fan-Migdal e-ph Scattering ({self_energy.temperature_k:.0f} K)",
            fontsize=10.8,
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_file, dpi=240)
    plt.close(fig)
    return out_file
