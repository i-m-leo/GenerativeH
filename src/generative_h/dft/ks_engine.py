"""Pure-JAX 3D-FFT Periodic Numerical Atomic Orbital (NAO) Kohn-Sham DFT Engine.

Evaluates the exact periodic Kohn-Sham energy functional:
    `E_KS[rho] = Tr(rho (T + V_NL)) + E_loc[n] + E_Hartree[n] + E_xc[n] + E_II`
and obtains the reconstructed sparse real-space Kohn-Sham Hamiltonian blocks
`H_tilde[rho] = dE_KS / d(rho)` directly via `jax.value_and_grad`, supporting both:
  1. `"dense"` precomputed orbital grid contexts (`PeriodicKSContext`) for small reference cells, and
  2. `"otf"` block-wise On-The-Fly orbital evaluation (`PeriodicOTFContext`) eliminating the
     `(N_img * D, N_act)` dense orbital tensor in preparation, forward, and backward passes (`R1-R3`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline
from scipy.special import erf

from generative_h.dft.density_matrix import (
    SmearingType,
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    build_valid_orbital_indices,
    make_monkhorst_pack_kmesh,
    normalize_smearing_type,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.geometry_io import DFTBackend, validate_dft_backend_options
from generative_h.dft.integrals import (
    compute_ewald_ion_energy_ev,
    real_ylm_quantum,
)
from generative_h.dft.orb_upf import (
    NormConservingUPF,
    NumericalOrbitalBasis,
    validate_pp_orb_maps,
)
from generative_h.dft.otf_blocks import (
    _JIT_OTF_FOCK_TENSORS,
    EnergyBreakdown,
    OTFBlockConfig,
    PeriodicOTFContext,
    RunSharedCache,
    build_single_otf_ks_context,
    evaluate_otf_energy_and_fock_tensors,
    evaluate_otf_grid_density_jax,
    ks_grid_potential_terms_ev,
    ks_hartree_and_xc_ev,
    ks_hartree_and_xc_spin_ev,
)
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    enumerate_lattice_translations,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV


class PeriodicKSContext(eqx.Module):
    """Precomputed dense-grid JAX PyTree tensors for a periodic crystal structure (`backend='dense'`)."""

    name: str = eqx.field(static=True)
    atomic_numbers_tuple: tuple[int, ...] = eqx.field(static=True)
    fermi_energy_ref_ev: float = eqx.field(static=True)
    lattice_angstrom: Array
    cart_coords_angstrom: Array
    graph: PeriodicCrystalGraph
    n_real_atoms: int = eqx.field(static=True)
    d_orb: int = eqx.field(static=True)
    n_electrons: float = eqx.field(static=True)
    e_ewald_ev: Array
    omega_bohr3: Array
    dv_bohr3: Array
    grid_shape: tuple[int, int, int] = eqx.field(static=True)
    n_img_pad: int = eqx.field(static=True)
    s_onsite: Array
    s_offsite: Array
    h1e_onsite_ev: Array
    h1e_offsite_ev: Array
    k_frac: Array
    k_weights: Array
    phases_fwd: Array
    chol_inv_sk: Array
    valid_orb_indices: Array
    psi_grid: Array
    vloc_active_ha: Array
    active_grid_idx: Array
    active_point_mask: Array
    g_cart_masked: Array
    coulomb_kernel: Array
    on_pair_img: Array
    on_pair_atom: Array
    off_pair_img1: Array
    off_pair_img2: Array
    off_pair_edge: Array
    rho_core_full_bohr3: Array | None = None

    @property
    def structure(self) -> CrystalStructure:
        return CrystalStructure(
            lattice=np.asarray(self.lattice_angstrom, dtype=np.float64),
            atomic_numbers=np.asarray(self.atomic_numbers_tuple, dtype=np.int32),
            cart_coords=np.asarray(self.cart_coords_angstrom, dtype=np.float64),
            fermi_energy_ev=self.fermi_energy_ref_ev,
        )


AnyKSContext = PeriodicKSContext | PeriodicOTFContext


@dataclass
class SCFResult:
    """Result of a standalone pure-JAX NAO Kohn-Sham SCF calculation."""

    converged: bool
    iterations: int
    total_energy_ev: float
    electronic_energy_ev: float
    ewald_energy_ev: float
    fermi_energy_ev: float
    max_fock_residual_ev: float
    h_onsite_ev: np.ndarray
    h_offsite_ev: np.ndarray
    rho_onsite: np.ndarray
    rho_offsite: np.ndarray
    spin_polarized: bool = False
    total_magnetization: float | None = None
    atomic_magnetic_moments: np.ndarray | None = None


def _select_k_bucket(n_k: int, multiple: int = 64) -> int:
    """Round reciprocal half-space vector count up to a static XLA-friendly bucket size."""
    m = max(1, int(multiple))
    return max(m, int(math.ceil(max(1, int(n_k)) / float(m))) * m)


def _pad_periodic_graph_fast_np(
    graph: PeriodicCrystalGraph,
    max_nodes: int,
    max_edges: int,
    cutoff: float,
    *,
    lr_k_cutoff: float | None = None,
    max_k: int | None = None,
) -> PeriodicCrystalGraph:
    """Pad `PeriodicCrystalGraph` in pure NumPy before `jnp.asarray` to avoid eager XLA `jnp.pad` compiles."""
    z_np = np.asarray(graph.atomic_numbers, dtype=np.int32)
    sp_np = np.asarray(graph.species_idx, dtype=np.int32)
    mag_np = np.asarray(graph.magnetic_moments, dtype=np.float64)
    src_np = np.asarray(graph.edge_src, dtype=np.int32)
    dst_np = np.asarray(graph.edge_dst, dtype=np.int32)
    sh_np = np.asarray(graph.cell_shifts, dtype=np.int32)
    vec_np = np.asarray(graph.edge_vec, dtype=np.float64)
    dist_np = np.asarray(graph.edge_dist, dtype=np.float64)
    conj_np = np.asarray(graph.conj_edge_index, dtype=np.int32)
    nm_np = np.asarray(graph.node_mask, dtype=bool)
    em_np = np.asarray(graph.edge_mask, dtype=bool)

    n_real = len(z_np)
    e_real = len(src_np)
    dn = max_nodes - n_real
    de = max_edges - e_real
    dummy_node = n_real if dn > 0 else 0

    lat_arr: Array | None = None
    coords_arr: Array | None = None
    k_miller_arr: Array | None = None
    k_mask_arr: Array | None = None
    if lr_k_cutoff is not None:
        from generative_h.long_range import enumerate_reciprocal_half_space

        if graph.lattice is None or graph.cart_coords is None:
            raise ValueError("`lr_k_cutoff` requires `graph.lattice` and `graph.cart_coords`.")
        lat_np = np.asarray(graph.lattice, dtype=np.float64)
        coords_np = np.asarray(graph.cart_coords, dtype=np.float64)
        lat_arr = jnp.asarray(lat_np, dtype=jnp.float64)
        coords_arr = jnp.asarray(
            np.pad(coords_np, ((0, dn), (0, 0)), constant_values=0.0), dtype=jnp.float64
        )
        km_raw = enumerate_reciprocal_half_space(lat_np, float(lr_k_cutoff))
        n_k = int(km_raw.shape[0])
        k_pad = _select_k_bucket(n_k) if max_k is None else max(int(max_k), n_k, 1)
        km_pad = np.zeros((k_pad, 3), dtype=np.int32)
        k_mask_np = np.zeros((k_pad,), dtype=bool)
        if n_k > 0:
            km_pad[:n_k] = km_raw
            k_mask_np[:n_k] = True
        k_miller_arr = jnp.asarray(km_pad, dtype=jnp.int32)
        k_mask_arr = jnp.asarray(k_mask_np, dtype=bool)

    d_vec = np.broadcast_to(np.array([0.0, 0.0, cutoff + 1.0], dtype=np.float64), (de, 3))
    return PeriodicCrystalGraph(
        atomic_numbers=jnp.asarray(np.pad(z_np, (0, dn), constant_values=int(z_np[0]))),
        species_idx=jnp.asarray(np.pad(sp_np, (0, dn), constant_values=0)),
        magnetic_moments=jnp.asarray(np.pad(mag_np, ((0, dn), (0, 0)), constant_values=0.0)),
        edge_src=jnp.asarray(np.pad(src_np, (0, de), constant_values=dummy_node)),
        edge_dst=jnp.asarray(np.pad(dst_np, (0, de), constant_values=dummy_node)),
        cell_shifts=jnp.asarray(np.pad(sh_np, ((0, de), (0, 0)), constant_values=0)),
        edge_vec=jnp.asarray(np.concatenate([vec_np, d_vec], axis=0)),
        edge_dist=jnp.asarray(np.concatenate([dist_np, np.full((de,), cutoff + 1.0)], axis=0)),
        conj_edge_index=jnp.asarray(
            np.concatenate([conj_np, np.arange(e_real, max_edges, dtype=np.int32)], axis=0)
        ),
        node_mask=jnp.asarray(np.pad(nm_np, (0, dn), constant_values=False)),
        edge_mask=jnp.asarray(np.pad(em_np, (0, de), constant_values=False)),
        lattice=lat_arr,
        cart_coords=coords_arr,
        k_miller=k_miller_arr,
        k_mask=k_mask_arr,
    )


def _next_5smooth(target: int) -> int:
    """Return the smallest `{2, 3, 5}`-smooth integer `>= max(1, target)` via exact integer math."""
    t = int(target)
    if t <= 1:
        return 1
    best = 1 << (t - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            if p35 >= t:
                best = p35
                break
            rem = (t + p35 - 1) // p35
            cand = p35 << (rem - 1).bit_length()
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def _next_smooth_fft_len(min_len: int, multiple: int = 2) -> int:
    """Return the smallest `{2, 3, 5}`-smooth multiple of `multiple` that is `>= max(12, min_len)`."""
    m = max(1, int(multiple))
    req = max(12, int(min_len))
    q_min = (req + m - 1) // m
    return m * _next_5smooth(q_min)


def _choose_fft_grid_shape(
    lat_bohr: np.ndarray,
    ecut_rho_ry: float,
) -> tuple[int, int, int]:
    """Choose `{2, 3, 5}`-smooth even FFT grid dimensions `(N1, N2, N3)` satisfying `G_inscribed^2 >= ecut_rho_ry`."""
    g_target = math.sqrt(float(ecut_rho_ry))
    dims: list[int] = []
    for axis in range(3):
        a_norm = float(np.linalg.norm(lat_bohr[axis]))
        raw_n = int(math.ceil(g_target * a_norm / math.pi)) + 2
        dims.append(_next_smooth_fft_len(raw_n, multiple=2))
    return (dims[0], dims[1], dims[2])


def _compute_local_pseudopotential_and_nlcc_grid_ha(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Compute spherical-cutoff `V_loc(r)` (Ha), optional NLCC `rho_core(r)`, `G_cart`, and Coulomb kernel."""
    n1, n2, n3 = grid_shape
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    omega = abs(float(np.linalg.det(lat_bohr)))

    b_vecs = 2.0 * math.pi * np.linalg.inv(lat_bohr).T
    gg1, gg2, gg3 = np.meshgrid(
        np.fft.fftfreq(n1) * n1,
        np.fft.fftfreq(n2) * n2,
        np.fft.fftfreq(n3) * n3,
        indexing="ij",
    )
    g_cart = np.stack([gg1, gg2, gg3], axis=-1) @ b_vecs
    g2_norm = np.sum(g_cart**2, axis=-1)

    g_inscribed = min(
        ((n1 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[0])),
        ((n2 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[1])),
        ((n3 - 1) * math.pi) / float(np.linalg.norm(lat_bohr[2])),
    )
    sph_mask = g2_norm < (g_inscribed**2)

    uniq_g, g_inv = np.unique(np.round(np.sqrt(g2_norm).ravel(), 10), return_inverse=True)
    species_arr = np.asarray(structure.atomic_numbers, dtype=np.int32)
    uniq_z = sorted(set(int(z) for z in species_arr.tolist()))
    g_flat = g_cart.reshape(-1, 3)

    alpha_ew = 1.0
    vloc_g_tot = np.zeros((n1, n2, n3), dtype=np.complex128)
    has_any_nlcc = any(upf_map[z].has_nlcc and upf_map[z].rho_core_bohr3 is not None for z in uniq_z)
    rho_core_g_tot = np.zeros((n1, n2, n3), dtype=np.complex128) if has_any_nlcc else None

    for z in uniq_z:
        upf = upf_map[z]
        r_u = upf.r_grid_bohr
        rab_u = upf.rab_bohr
        v_ha = upf.v_local_ha
        zv = upf.z_valence

        v_sr = v_ha + zv * erf(alpha_ew * r_u) / np.maximum(r_u, 1e-30)
        if r_u[0] < 1e-15:
            v_sr[0] = v_ha[0] + zv * (2.0 * alpha_ew / math.sqrt(math.pi))

        form_u = np.zeros_like(uniq_g)
        zero_m = uniq_g < 1e-12
        if np.any(zero_m):
            v_diff = v_ha + zv / np.maximum(r_u, 1e-30)
            if r_u[0] < 1e-15:
                v_diff[0] = v_ha[0]
            form_u[zero_m] = (4.0 * math.pi / omega) * float(np.sum((r_u**2) * v_diff * rab_u))
        nz_idx = np.where((~zero_m) & (uniq_g < g_inscribed + 1e-9))[0]
        if len(nz_idx) > 0:
            sr_cut = int(np.searchsorted(r_u, 12.0)) + 1
            r_sr = r_u[:sr_cut]
            w_sr = (r_sr**2) * v_sr[:sr_cut] * rab_u[:sr_cut]
            gv_nz = uniq_g[nz_idx]
            gr = gv_nz[:, None] * r_sr[None, :]
            sinc = np.where(gr > 1e-30, np.sin(gr) / np.maximum(gr, 1e-30), 1.0)
            sr_part = (4.0 * math.pi / omega) * (sinc @ w_sr)
            lr_part = -(4.0 * math.pi * zv / (omega * gv_nz * gv_nz)) * np.exp(
                -(gv_nz * gv_nz) / (4.0 * alpha_ew * alpha_ew)
            )
            form_u[nz_idx] = sr_part + lr_part

        form_3d = form_u[g_inv].reshape(n1, n2, n3)
        pos_z = coords_bohr[species_arr == z]
        sf_flat = np.zeros((g_flat.shape[0],), dtype=np.complex128)
        for a0 in range(0, len(pos_z), 32):
            sf_flat += np.sum(np.exp(-1.0j * (g_flat @ pos_z[a0 : a0 + 32].T)), axis=-1)
        sf_z = sf_flat.reshape(n1, n2, n3)
        vloc_g_tot += form_3d * sf_z

        if rho_core_g_tot is not None and upf.has_nlcc and upf.rho_core_bohr3 is not None:
            rc_vals = upf.rho_core_bohr3
            nz_core = np.where(rc_vals > 1e-16)[0]
            core_cut = int(nz_core[-1]) + 1 if len(nz_core) > 0 else 0
            form_c = np.zeros_like(uniq_g)
            if core_cut > 0:
                r_c = r_u[:core_cut]
                w_c = (r_c**2) * rc_vals[:core_cut] * rab_u[:core_cut]
                if np.any(zero_m):
                    form_c[zero_m] = (4.0 * math.pi / omega) * float(np.sum(w_c))
                if len(nz_idx) > 0:
                    gv_nz = uniq_g[nz_idx]
                    gr_c = gv_nz[:, None] * r_c[None, :]
                    sinc_c = np.where(gr_c > 1e-30, np.sin(gr_c) / np.maximum(gr_c, 1e-30), 1.0)
                    form_c[nz_idx] = (4.0 * math.pi / omega) * (sinc_c @ w_c)
            rho_core_g_tot += form_c[g_inv].reshape(n1, n2, n3) * sf_z

    vloc_r = np.real(np.fft.ifftn(vloc_g_tot * sph_mask) * (n1 * n2 * n3))
    rho_core_r = (
        np.maximum(0.0, np.real(np.fft.ifftn(rho_core_g_tot * sph_mask) * (n1 * n2 * n3)))
        if rho_core_g_tot is not None
        else None
    )
    g_cart_masked = g_cart * sph_mask[..., None]
    coulomb_kernel = np.where(
        (g2_norm > 1e-12) & sph_mask, 4.0 * math.pi / np.maximum(g2_norm, 1e-30), 0.0
    )
    return vloc_r, rho_core_r, g_cart_masked, coulomb_kernel, sph_mask


def _compute_local_pseudopotential_grid_ha(
    structure: CrystalStructure,
    upf_map: Mapping[int, NormConservingUPF],
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute spherical-cutoff `V_loc(r)` (Ha), masked `G_cart`, and `4*pi / G^2` Coulomb kernel."""
    vloc_r, _, g_cart_masked, coulomb_kernel, sph_mask = (
        _compute_local_pseudopotential_and_nlcc_grid_ha(structure, upf_map, grid_shape)
    )
    return vloc_r, g_cart_masked, coulomb_kernel, sph_mask


def _build_dense_psi_grid_blocks(
    structure: CrystalStructure,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    splines_by_z: Mapping[int, list[CubicSpline]],
    frac_grid: np.ndarray,
    d_max: int,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[np.ndarray]]:
    """Construct full active-grid NAO blocks for `backend='dense'` (never called in `backend='otf'`)."""
    n_real = len(structure.atomic_numbers)
    lat_bohr = structure.lattice / BOHR_TO_ANGSTROM
    coords_bohr = structure.cart_coords / BOHR_TO_ANGSTROM
    cart_grid = frac_grid @ lat_bohr

    max_rc = max(basis_map[int(z)].rcut_bohr for z in structure.atomic_numbers)
    inv_lat_bohr = np.linalg.inv(lat_bohr)
    atom_frac = (coords_bohr @ inv_lat_bohr) % 1.0
    perp_heights = 1.0 / np.linalg.norm(inv_lat_bohr, axis=0)
    active_bool = np.ones((len(frac_grid),), dtype=bool)
    for ax_i in range(3):
        if perp_heights[ax_i] > 2.0 * max_rc + 0.5:
            df = np.abs(
                ((frac_grid[:, ax_i : ax_i + 1] - atom_frac[None, :, ax_i] + 0.5) % 1.0) - 0.5
            )
            min_perp_d = np.min(df, axis=1) * perp_heights[ax_i]
            active_bool &= min_perp_d <= (max_rc + 0.05)
    act_idx = np.where(active_bool)[0]
    act_pts = cart_grid[act_idx]
    act_min = act_pts.min(axis=0)
    act_max = act_pts.max(axis=0)

    cell_diag = float(np.linalg.norm(np.abs(lat_bohr).sum(axis=0)))
    img_shifts = enumerate_lattice_translations(lat_bohr, max_rc + cell_diag + 0.5)
    img_atoms: list[tuple[int, int, int, int]] = []
    psi_blocks: list[np.ndarray] = []

    for sh in img_shifts:
        sh_cart = sh @ lat_bohr
        for ia in range(n_real):
            z_ia = int(structure.atomic_numbers[ia])
            bas = basis_map[z_ia]
            rc_ia = bas.rcut_bohr
            center = coords_bohr[ia] + sh_cart
            if np.any(center < act_min - rc_ia) or np.any(center > act_max + rc_ia):
                continue
            disp = act_pts - center[None, :]
            dists = np.linalg.norm(disp, axis=-1)
            if float(np.min(dists)) >= rc_ia:
                continue
            inside = dists < rc_ia
            psi_img = np.zeros((d_max, len(act_pts)), dtype=np.float64)
            d_in = dists[inside]
            ylm_in = real_ylm_quantum(bas.lmax, disp[inside])
            offs = bas.shell_offsets
            for ish, sh_rad in enumerate(bas.shells):
                s0, s1 = offs[ish], offs[ish + 1]
                l_s = sh_rad.l
                r_val = np.where(
                    d_in < 1e-12,
                    sh_rad.values[0] if l_s == 0 else 0.0,
                    splines_by_z[z_ia][ish](d_in),
                )
                psi_img[s0:s1, inside] = (
                    r_val[:, None] * ylm_in[:, l_s * l_s : (l_s + 1) * (l_s + 1)]
                ).T
            img_atoms.append((ia, int(sh[0]), int(sh[1]), int(sh[2])))
            psi_blocks.append(psi_img)

    return act_idx, img_atoms, psi_blocks


def build_periodic_ks_contexts(
    items: Sequence[tuple[str, CrystalStructure, PeriodicCrystalGraph]],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    cutoff_angstrom: float = 8.7,
    ecut_rho_ry: float = 135.0,
    base_kmesh: tuple[int, int, int] = (9, 9, 1),
    reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
    backend: DFTBackend = "dense",
    otf_block_config: OTFBlockConfig | None = None,
    species_table: Sequence[int] | None = None,
    shared_cache: RunSharedCache | None = None,
    verify_pp_orb_match: bool = True,
    lr_k_cutoff: float | None = None,
    net_charge: float | None = None,
) -> list[AnyKSContext]:
    """Precompute bucket-aligned periodic Kohn-Sham contexts (`backend='dense'` or `'otf'`)."""
    resolved_backend = validate_dft_backend_options(backend, xc_functional="PBE", dtype=jnp.float64)
    if not items:
        return []

    if reference_lattice_norms_angstrom is None:
        min_norms = [
            min(float(np.linalg.norm(st.lattice[ax])) for _, st, _ in items) for ax in range(3)
        ]
        ref_norms = (min_norms[0], min_norms[1], min_norms[2])
    else:
        ref_norms = reference_lattice_norms_angstrom

    by_n_atoms: dict[int, list[int]] = {}
    for idx, (_, st, _) in enumerate(items):
        by_n_atoms.setdefault(len(st.atomic_numbers), []).append(idx)

    uniq_z_all = sorted({int(z) for _, st, _ in items for z in st.atomic_numbers})
    if verify_pp_orb_match:
        validate_pp_orb_maps(basis_map, upf_map, species=uniq_z_all)
    sp_tuple = tuple(uniq_z_all) if species_table is None else tuple(int(z) for z in species_table)

    if resolved_backend == "otf":
        otf_results: list[PeriodicOTFContext | None] = [None] * len(items)
        base_bcfg = OTFBlockConfig() if otf_block_config is None else otf_block_config
        for n_real, group_indices in sorted(by_n_atoms.items()):
            max_nodes_pad = n_real + 1
            max_edges_pad = (
                max(int(np.sum(np.asarray(items[i][2].edge_mask))) for i in group_indices) + 1
            )
            max_lat_bohr = np.zeros((3, 3), dtype=np.float64)
            for ax in range(3):
                max_len = max(
                    float(np.linalg.norm(items[i][1].lattice[ax])) for i in group_indices
                )
                max_lat_bohr[ax, ax] = max_len / BOHR_TO_ANGSTROM
            grid_shape = _choose_fft_grid_shape(max_lat_bohr, ecut_rho_ry)

            rep_lat = items[group_indices[0]][1].lattice
            scale_1 = max(1, int(round(float(np.linalg.norm(rep_lat[0])) / ref_norms[0])))
            scale_2 = max(1, int(round(float(np.linalg.norm(rep_lat[1])) / ref_norms[1])))
            scale_3 = max(1, int(round(float(np.linalg.norm(rep_lat[2])) / ref_norms[2])))
            nk1 = max(1, int(math.ceil(base_kmesh[0] / scale_1)))
            nk2 = max(1, int(math.ceil(base_kmesh[1] / scale_2)))
            nk3 = max(1, int(math.ceil(base_kmesh[2] / scale_3)))

            max_k_pad: int | None = None
            if lr_k_cutoff is not None:
                from generative_h.long_range import enumerate_reciprocal_half_space

                max_k_raw = max(
                    int(enumerate_reciprocal_half_space(items[i][1].lattice, lr_k_cutoff).shape[0])
                    for i in group_indices
                )
                max_k_pad = _select_k_bucket(max_k_raw)

            # Build per-structure OTF contexts directly without ever touching dense psi_grid
            group_ctxs = [
                build_single_otf_ks_context(
                    items[i][0],
                    items[i][1],
                    basis_map,
                    upf_map,
                    raw_graph=items[i][2],
                    species_table=sp_tuple,
                    cutoff_angstrom=cutoff_angstrom,
                    ecut_rho_ry=ecut_rho_ry,
                    kmesh=(nk1, nk2, nk3),
                    max_nodes_pad=max_nodes_pad,
                    max_edges_pad=max_edges_pad,
                    grid_shape_override=grid_shape,
                    block_cfg=base_bcfg,
                    shared_cache=shared_cache,
                    verify_pp_orb_match=verify_pp_orb_match,
                    lr_k_cutoff=lr_k_cutoff,
                    max_k_pad=max_k_pad,
                    net_charge=net_charge,
                )
                for i in group_indices
            ]
            # Align block count across the group if multiple structures share the bucket
            if len(group_ctxs) > 1 and len({c.n_blocks_pad for c in group_ctxs}) > 1:
                max_b = max(c.n_blocks_pad for c in group_ctxs)
                max_pts_c = max(c.pts_cap for c in group_ctxs)
                max_img_c = max(c.img_cap for c in group_ctxs)
                aligned_cfg = replace(
                    base_bcfg,
                    point_bucket_caps=(max_pts_c,),
                    image_bucket_caps=(max_img_c,),
                    block_count_buckets=(max_b,),
                )
                group_ctxs = [
                    build_single_otf_ks_context(
                        items[i][0],
                        items[i][1],
                        basis_map,
                        upf_map,
                        raw_graph=items[i][2],
                        species_table=sp_tuple,
                        cutoff_angstrom=cutoff_angstrom,
                        ecut_rho_ry=ecut_rho_ry,
                        kmesh=(nk1, nk2, nk3),
                        max_nodes_pad=max_nodes_pad,
                        max_edges_pad=max_edges_pad,
                        grid_shape_override=grid_shape,
                        block_cfg=aligned_cfg,
                        shared_cache=shared_cache,
                        verify_pp_orb_match=verify_pp_orb_match,
                        lr_k_cutoff=lr_k_cutoff,
                        max_k_pad=max_k_pad,
                        net_charge=net_charge,
                    )
                    for i in group_indices
                ]
            for pos, i in enumerate(group_indices):
                otf_results[i] = group_ctxs[pos]
        return [r for r in otf_results if r is not None]

    d_max = max(basis_map[z].num_orbitals for z in uniq_z_all)
    splines_by_z = {
        z: [
            CubicSpline(basis_map[z].r_grid_bohr, sh.values, extrapolate=False)
            for sh in basis_map[z].shells
        ]
        for z in uniq_z_all
    }

    results: list[PeriodicKSContext | None] = [None] * len(items)

    for n_real, group_indices in sorted(by_n_atoms.items()):
        max_nodes_pad = n_real + 1
        max_edges_pad = (
            max(int(np.sum(np.asarray(items[i][2].edge_mask))) for i in group_indices) + 1
        )

        max_lat_bohr = np.zeros((3, 3), dtype=np.float64)
        for ax in range(3):
            max_len = max(float(np.linalg.norm(items[i][1].lattice[ax])) for i in group_indices)
            max_lat_bohr[ax, ax] = max_len / BOHR_TO_ANGSTROM
        grid_shape = _choose_fft_grid_shape(max_lat_bohr, ecut_rho_ry)
        n1, n2, n3 = grid_shape

        rep_lat = items[group_indices[0]][1].lattice
        scale_1 = max(1, int(round(float(np.linalg.norm(rep_lat[0])) / ref_norms[0])))
        scale_2 = max(1, int(round(float(np.linalg.norm(rep_lat[1])) / ref_norms[1])))
        scale_3 = max(1, int(round(float(np.linalg.norm(rep_lat[2])) / ref_norms[2])))
        nk1 = max(1, int(math.ceil(base_kmesh[0] / scale_1)))
        nk2 = max(1, int(math.ceil(base_kmesh[1] / scale_2)))
        nk3 = max(1, int(math.ceil(base_kmesh[2] / scale_3)))
        k_frac_np, k_weights_np = make_monkhorst_pack_kmesh(
            nk1, nk2, nk3, time_reversal_reduce=True
        )

        ff1, ff2, ff3 = np.meshgrid(
            np.arange(n1) / n1, np.arange(n2) / n2, np.arange(n3) / n3, indexing="ij"
        )
        frac_grid = np.stack([ff1, ff2, ff3], axis=-1).reshape(-1, 3)

        max_k_pad_d: int | None = None
        if lr_k_cutoff is not None:
            from generative_h.long_range import enumerate_reciprocal_half_space

            max_k_raw_d = max(
                int(enumerate_reciprocal_half_space(items[i][1].lattice, lr_k_cutoff).shape[0])
                for i in group_indices
            )
            max_k_pad_d = _select_k_bucket(max_k_raw_d)

        raw_entries = []
        for idx in group_indices:
            name, st, raw_graph = items[idx]
            p_graph = _pad_periodic_graph_fast_np(
                raw_graph,
                max_nodes_pad,
                max_edges_pad,
                cutoff_angstrom,
                lr_k_cutoff=lr_k_cutoff,
                max_k=max_k_pad_d,
            )
            from generative_h.dft.ad_forces import (
                assemble_bloch_overlap_chol_inv_np,
                compute_one_electron_matrices_cached_np,
            )

            s_on, s_off, h1_on, h1_off = compute_one_electron_matrices_cached_np(
                st, p_graph, basis_map, upf_map
            )
            if lr_k_cutoff is not None:
                p_graph = eqx.tree_at(
                    lambda g: (g.s_onsite, g.s_offsite),
                    p_graph,
                    (jnp.asarray(s_on, dtype=jnp.float64), jnp.asarray(s_off, dtype=jnp.float64)),
                    is_leaf=lambda x: x is None,
                )
            e_ewald = compute_ewald_ion_energy_ev(st, upf_map)

            lat_bohr = st.lattice / BOHR_TO_ANGSTROM
            omega = abs(float(np.linalg.det(lat_bohr)))
            dv = omega / (n1 * n2 * n3)

            act_idx, img_atoms, psi_blocks = _build_dense_psi_grid_blocks(
                st, basis_map, splines_by_z, frac_grid, d_max
            )

            vloc_r, rho_core_r, g_cart_m, coul_k, _ = (
                _compute_local_pseudopotential_and_nlcc_grid_ha(st, upf_map, grid_shape)
            )

            from generative_h.dft.otf_blocks import _lookup_periodic_graph_edges_np

            n_imgs = len(img_atoms)
            if n_imgs > 0:
                img_arr = np.asarray(img_atoms, dtype=np.int32)
                img_ia = img_arr[:, 0]
                img_sh = img_arr[:, 1:4]
                m1_grid, m2_grid = np.meshgrid(
                    np.arange(n_imgs, dtype=np.int32),
                    np.arange(n_imgs, dtype=np.int32),
                    indexing="ij",
                )
                m1_f = m1_grid.ravel()
                m2_f = m2_grid.ravel()
                ia_f = img_ia[m1_f]
                ja_f = img_ia[m2_f]
                dq_f = img_sh[m2_f] - img_sh[m1_f]
                is_on_f = (
                    (ia_f == ja_f)
                    & (dq_f[:, 0] == 0)
                    & (dq_f[:, 1] == 0)
                    & (dq_f[:, 2] == 0)
                )
                on_m = m1_f[is_on_f].tolist()
                on_ia = ia_f[is_on_f].tolist()
                off_cand = np.nonzero(~is_on_f)[0]
                if len(off_cand) > 0:
                    ee_f = _lookup_periodic_graph_edges_np(
                        p_graph, ia_f[off_cand], ja_f[off_cand], dq_f[off_cand]
                    )
                    hit_f = ee_f >= 0
                    hit_sel = off_cand[hit_f]
                    off_m1 = m1_f[hit_sel].tolist()
                    off_m2 = m2_f[hit_sel].tolist()
                    off_ee = ee_f[hit_f].tolist()
                else:
                    off_m1, off_m2, off_ee = [], [], []
            else:
                on_m, on_ia, off_m1, off_m2, off_ee = [], [], [], [], []

            raw_entries.append(
                (
                    idx,
                    name,
                    st,
                    p_graph,
                    s_on,
                    s_off,
                    h1_on,
                    h1_off,
                    e_ewald,
                    omega,
                    dv,
                    act_idx,
                    psi_blocks,
                    vloc_r,
                    rho_core_r,
                    g_cart_m,
                    coul_k,
                    on_m,
                    on_ia,
                    off_m1,
                    off_m2,
                    off_ee,
                )
            )

        max_img_pad = max(len(x[12]) for x in raw_entries) + 1
        max_act_pad = max(len(x[11]) for x in raw_entries)
        max_on_pad = max(len(x[17]) for x in raw_entries)
        max_off_pad = max(len(x[19]) for x in raw_entries)
        sentinel_img = max_img_pad - 1

        while raw_entries:
            entry = raw_entries.pop(0)
            (
                idx,
                name,
                st,
                p_graph,
                s_on,
                s_off,
                h1_on,
                h1_off,
                e_ewald,
                omega,
                dv,
                act_idx,
                psi_blocks,
                vloc_r,
                rho_core_r,
                g_cart_m,
                coul_k,
                on_m,
                on_ia,
                off_m1,
                off_m2,
                off_ee,
            ) = entry

            n_act = len(act_idx)
            psi_pad = np.zeros((max_img_pad, d_max, max_act_pad), dtype=np.float64)
            for im_i, blk in enumerate(psi_blocks):
                psi_pad[im_i, :, :n_act] = blk
            psi_flat = psi_pad.reshape(max_img_pad * d_max, max_act_pad)

            if n_act < n1 * n2 * n3:
                unused_set = np.ones((n1 * n2 * n3,), dtype=bool)
                unused_set[act_idx] = False
                dummy_g = int(np.argmax(unused_set))
            else:
                dummy_g = 0
            act_idx_pad = np.full((max_act_pad,), dummy_g, dtype=np.int32)
            act_idx_pad[:n_act] = act_idx.astype(np.int32)

            pt_mask = np.zeros((max_act_pad,), dtype=np.float64)
            pt_mask[:n_act] = 1.0

            vloc_act_pad = np.zeros((max_act_pad,), dtype=np.float64)
            vloc_act_pad[:n_act] = vloc_r.ravel()[act_idx]

            on_m_pad = np.full((max_on_pad,), sentinel_img, dtype=np.int32)
            on_ia_pad = np.zeros((max_on_pad,), dtype=np.int32)
            on_m_pad[: len(on_m)] = on_m
            on_ia_pad[: len(on_ia)] = on_ia

            off_m1_pad = np.full((max_off_pad,), sentinel_img, dtype=np.int32)
            off_m2_pad = np.full((max_off_pad,), sentinel_img, dtype=np.int32)
            off_ee_pad = np.zeros((max_off_pad,), dtype=np.int32)
            off_m1_pad[: len(off_m1)] = off_m1
            off_m2_pad[: len(off_m2)] = off_m2
            off_ee_pad[: len(off_ee)] = off_ee

            src_e = np.asarray(p_graph.edge_src)
            dst_e = np.asarray(p_graph.edge_dst)
            emask_e = np.asarray(p_graph.edge_mask, dtype=bool)
            shifts_np = np.asarray(p_graph.cell_shifts, dtype=np.float64)
            phases_fwd_np = np.exp(2.0j * np.pi * (k_frac_np @ shifts_np.T))
            valid_orb_idx_np = build_valid_orbital_indices(st.atomic_numbers, basis_map, d_max)
            chol_inv_np = assemble_bloch_overlap_chol_inv_np(
                s_on, s_off, phases_fwd_np, src_e, dst_e, emask_e, valid_orb_idx_np, n_real, d_max
            )
            phases_fwd_j = jnp.asarray(phases_fwd_np, dtype=jnp.complex128)
            chol_inv_j = jnp.asarray(chol_inv_np, dtype=jnp.complex128)

            z_ion_tot = sum(float(upf_map[int(z)].z_valence) for z in st.atomic_numbers)
            q_net = float(st.net_charge if net_charge is None else net_charge)
            n_elec = z_ion_tot - q_net
            max_elec_cap = 2.0 * float(valid_orb_idx_np.shape[0])
            if not (0.0 < n_elec <= max_elec_cap):
                raise ValueError(
                    f"Invalid net_charge={q_net} for {name}: yields n_electrons={n_elec} "
                    f"(neutral Z_ion={z_ion_tot}, basis capacity={max_elec_cap})."
                )

            results[idx] = PeriodicKSContext(
                name=name,
                atomic_numbers_tuple=tuple(int(z) for z in st.atomic_numbers),
                fermi_energy_ref_ev=float(st.fermi_energy_ev),
                lattice_angstrom=jnp.asarray(st.lattice, dtype=jnp.float64),
                cart_coords_angstrom=jnp.asarray(st.cart_coords, dtype=jnp.float64),
                graph=p_graph,
                n_real_atoms=n_real,
                d_orb=d_max,
                n_electrons=n_elec,
                e_ewald_ev=jnp.asarray(e_ewald, dtype=jnp.float64),
                omega_bohr3=jnp.asarray(omega, dtype=jnp.float64),
                dv_bohr3=jnp.asarray(dv, dtype=jnp.float64),
                grid_shape=grid_shape,
                n_img_pad=max_img_pad,
                s_onsite=jnp.asarray(s_on, dtype=jnp.float64),
                s_offsite=jnp.asarray(s_off, dtype=jnp.float64),
                h1e_onsite_ev=jnp.asarray(h1_on, dtype=jnp.float64),
                h1e_offsite_ev=jnp.asarray(h1_off, dtype=jnp.float64),
                k_frac=jnp.asarray(k_frac_np, dtype=jnp.float64),
                k_weights=jnp.asarray(k_weights_np, dtype=jnp.float64),
                phases_fwd=phases_fwd_j,
                chol_inv_sk=chol_inv_j,
                valid_orb_indices=jnp.asarray(valid_orb_idx_np, dtype=jnp.int32),
                psi_grid=jnp.asarray(psi_flat, dtype=jnp.float64),
                vloc_active_ha=jnp.asarray(vloc_act_pad, dtype=jnp.float64),
                active_grid_idx=jnp.asarray(act_idx_pad, dtype=jnp.int32),
                active_point_mask=jnp.asarray(pt_mask, dtype=jnp.float64),
                g_cart_masked=jnp.asarray(g_cart_m, dtype=jnp.float64),
                coulomb_kernel=jnp.asarray(coul_k, dtype=jnp.float64),
                on_pair_img=jnp.asarray(on_m_pad, dtype=jnp.int32),
                on_pair_atom=jnp.asarray(on_ia_pad, dtype=jnp.int32),
                off_pair_img1=jnp.asarray(off_m1_pad, dtype=jnp.int32),
                off_pair_img2=jnp.asarray(off_m2_pad, dtype=jnp.int32),
                off_pair_edge=jnp.asarray(off_ee_pad, dtype=jnp.int32),
                rho_core_full_bohr3=(
                    None if rho_core_r is None else jnp.asarray(rho_core_r, dtype=jnp.float64)
                ),
            )

    return [r for r in results if r is not None]


def evaluate_dense_grid_density_jax(
    rho_onsite: Array,
    rho_offsite: Array,
    psi_grid: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    on_pair_img: Array,
    on_pair_atom: Array,
    off_pair_img1: Array,
    off_pair_img2: Array,
    off_pair_edge: Array,
    n_img_pad: int,
    d_orb: int,
    grid_shape: tuple[int, int, int],
) -> tuple[Array, Array]:
    """Compute `(n_act, n_full)` for `backend='dense'`."""
    n1, n2, n3 = grid_shape
    n_grid_tot = n1 * n2 * n3

    p_blocks = jnp.zeros((n_img_pad, n_img_pad, d_orb, d_orb), dtype=rho_onsite.dtype)
    p_blocks = p_blocks.at[on_pair_img, on_pair_img].set(rho_onsite[on_pair_atom])
    p_blocks = p_blocks.at[off_pair_img1, off_pair_img2].set(rho_offsite[off_pair_edge])
    p_mat = p_blocks.transpose(0, 2, 1, 3).reshape(n_img_pad * d_orb, n_img_pad * d_orb)

    n_act = jnp.sum(psi_grid * (p_mat @ psi_grid), axis=0) * active_point_mask
    n_full = (
        jnp.zeros((n_grid_tot,), dtype=rho_onsite.dtype)
        .at[active_grid_idx]
        .add(n_act)
        .reshape(n1, n2, n3)
    )
    return n_act, n_full


def evaluate_ks_grid_density(
    ctx: AnyKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
) -> Array:
    """Return 3D scalar electron density `n_full(r)` (`(N1, N2, N3)`) for either `dense` or `otf` context."""
    if isinstance(ctx, PeriodicOTFContext):
        validate_dft_backend_options("otf", xc_functional="PBE", dtype=rho_onsite.dtype)
        return evaluate_otf_grid_density_jax(
            rho_onsite,
            rho_offsite,
            ctx.lattice_bohr,
            ctx.blk_grid_idx,
            ctx.blk_point_mask,
            ctx.blk_img_centers_bohr,
            ctx.blk_img_sp_idx,
            ctx.blk_img_valid,
            ctx.blk_pair_is_onsite,
            ctx.blk_pair_is_offsite,
            ctx.blk_pair_idx,
            ctx.basis_table,
            ctx.grid_shape,
        )

    _, n_full = evaluate_dense_grid_density_jax(
        rho_onsite,
        rho_offsite,
        ctx.psi_grid,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.on_pair_img,
        ctx.on_pair_atom,
        ctx.off_pair_img1,
        ctx.off_pair_img2,
        ctx.off_pair_edge,
        ctx.n_img_pad,
        ctx.d_orb,
        ctx.grid_shape,
    )
    return n_full


def evaluate_ks_energy_breakdown(
    ctx: AnyKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
) -> EnergyBreakdown:
    """Compute diagnostic term-by-term Kohn-Sham energy breakdown in eV (`1e`, `loc`, `Hartree`, `XC`, `Ewald`)."""
    if isinstance(ctx, PeriodicOTFContext):
        validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite.dtype)
        e_1e = float(jnp.sum(rho_onsite * ctx.h1e_onsite_ev) + jnp.sum(rho_offsite * ctx.h1e_offsite_ev))
        n_full = evaluate_ks_grid_density(ctx, rho_onsite, rho_offsite)
        e_loc, e_h, e_xc = ks_grid_potential_terms_ev(
            n_full,
            ctx.vloc_full_ha,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            xc_functional,
            rho_core_full=ctx.rho_core_full_bohr3,
        )
        e_loc_f, e_h_f, e_xc_f = float(e_loc), float(e_h), float(e_xc)
    else:
        validate_dft_backend_options("dense", xc_functional=xc_functional, dtype=rho_onsite.dtype)
        e_1e = float(jnp.sum(rho_onsite * ctx.h1e_onsite_ev) + jnp.sum(rho_offsite * ctx.h1e_offsite_ev))
        n_act, n_full = evaluate_dense_grid_density_jax(
            rho_onsite,
            rho_offsite,
            ctx.psi_grid,
            ctx.active_grid_idx,
            ctx.active_point_mask,
            ctx.on_pair_img,
            ctx.on_pair_atom,
            ctx.off_pair_img1,
            ctx.off_pair_img2,
            ctx.off_pair_edge,
            ctx.n_img_pad,
            ctx.d_orb,
            ctx.grid_shape,
        )
        e_loc_f = float(ctx.dv_bohr3 * jnp.sum(n_act * ctx.vloc_active_ha) * HARTREE_TO_EV)
        e_h, e_xc = ks_hartree_and_xc_ev(
            n_full,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            xc_functional,
            rho_core_full=ctx.rho_core_full_bohr3,
        )
        e_h_f, e_xc_f = float(e_h), float(e_xc)

    e_ew = float(ctx.e_ewald_ev)
    e_el = e_1e + e_loc_f + e_h_f + e_xc_f
    return EnergyBreakdown(
        e_1e_ev=e_1e,
        e_loc_ev=e_loc_f,
        e_hartree_ev=e_h_f,
        e_xc_ev=e_xc_f,
        e_ewald_ev=e_ew,
        e_electronic_ev=e_el,
        e_total_ev=e_el + e_ew,
    )


def ks_electronic_energy_ev_core(
    rho_pair: tuple[Array, Array],
    psi_grid: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    on_pair_img: Array,
    on_pair_atom: Array,
    off_pair_img1: Array,
    off_pair_img2: Array,
    off_pair_edge: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    n_img_pad: int,
    d_orb: int,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> Array:
    """Pure-JAX electronic Kohn-Sham energy `E_elec[rho]` in eV (`backend='dense'`, excluding `E_II`)."""
    rho_on, rho_off = rho_pair
    e_1e_ev = jnp.sum(rho_on * h1e_onsite_ev) + jnp.sum(rho_off * h1e_offsite_ev)

    n_act, n_full = evaluate_dense_grid_density_jax(
        rho_on,
        rho_off,
        psi_grid,
        active_grid_idx,
        active_point_mask,
        on_pair_img,
        on_pair_atom,
        off_pair_img1,
        off_pair_img2,
        off_pair_edge,
        n_img_pad,
        d_orb,
        grid_shape,
    )
    e_loc_ev = dv_bohr3 * jnp.sum(n_act * vloc_active_ha) * HARTREE_TO_EV
    e_hartree_ev, e_xc_ev = ks_hartree_and_xc_ev(
        n_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_1e_ev + e_loc_ev + e_hartree_ev + e_xc_ev


_KS_VAL_AND_GRAD = jax.value_and_grad(ks_electronic_energy_ev_core, argnums=0)


def _dense_pot_energy_ev(
    n_act: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName,
    rho_core_full: Array | None,
) -> Array:
    n1, n2, n3 = grid_shape
    n_full = (
        jnp.zeros((n1 * n2 * n3,), dtype=n_act.dtype)
        .at[active_grid_idx]
        .add(n_act)
        .reshape(n1, n2, n3)
    )
    e_loc_ev = dv_bohr3 * jnp.sum(n_act * vloc_active_ha) * HARTREE_TO_EV
    e_h_ev, e_xc_ev = ks_hartree_and_xc_ev(
        n_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_loc_ev + e_h_ev + e_xc_ev


_DENSE_POT_VAL_AND_GRAD = jax.value_and_grad(_dense_pot_energy_ev, argnums=0)


def evaluate_ks_energy_and_fock_tensors(
    rho_onsite: Array,
    rho_offsite: Array,
    psi_grid: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    on_pair_img: Array,
    on_pair_atom: Array,
    off_pair_img1: Array,
    off_pair_img2: Array,
    off_pair_edge: Array,
    node_mask: Array,
    edge_mask: Array,
    conj_edge_index: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    e_ewald_ev: Array,
    n_img_pad: int,
    d_orb: int,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Zero-contention analytical dense-grid Kohn-Sham energy & Fock evaluator."""
    e_1e_ev = jnp.sum(rho_onsite * h1e_onsite_ev) + jnp.sum(rho_offsite * h1e_offsite_ev)
    n_act, _ = evaluate_dense_grid_density_jax(
        rho_onsite,
        rho_offsite,
        psi_grid,
        active_grid_idx,
        active_point_mask,
        on_pair_img,
        on_pair_atom,
        off_pair_img1,
        off_pair_img2,
        off_pair_edge,
        n_img_pad,
        d_orb,
        grid_shape,
    )
    e_pot_ev, v_act_ev = _DENSE_POT_VAL_AND_GRAD(
        n_act,
        vloc_active_ha,
        active_grid_idx,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        grid_shape,
        xc_functional,
        rho_core_full,
    )
    v_masked = v_act_ev * active_point_mask
    # Single GPU GEMM: (n_img*D, N_act) @ (N_act, n_img*D) -> (n_img, D, n_img, D)
    h_mat = ((psi_grid * v_masked[None, :]) @ psi_grid.T).reshape(
        n_img_pad, d_orb, n_img_pad, d_orb
    ).transpose(0, 2, 1, 3)

    # Zero-contention projection onto only the valid on-site / off-site pair lists
    h_on_raw = h1e_onsite_ev.at[on_pair_atom].add(h_mat[on_pair_img, on_pair_img])
    h_off_raw = h1e_offsite_ev.at[off_pair_edge].add(h_mat[off_pair_img1, off_pair_img2])

    node_m = node_mask[:, None, None].astype(h_on_raw.dtype)
    edge_m = edge_mask[:, None, None].astype(h_off_raw.dtype)

    h_on = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2)) * node_m
    h_off_conj = jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2)
    h_off = 0.5 * (h_off_raw + h_off_conj) * edge_m
    return e_1e_ev + e_pot_ev + e_ewald_ev, h_on, h_off


_JIT_FOCK_TENSORS = jax.jit(
    evaluate_ks_energy_and_fock_tensors,
    static_argnames=("n_img_pad", "d_orb", "grid_shape", "xc_functional"),
)


def _dense_pot_energy_spin_ev(
    n_act_pair: tuple[Array, Array],
    vloc_active_ha: Array,
    active_grid_idx: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName,
    rho_core_full: Array | None,
) -> Array:
    n_up_act, n_dn_act = n_act_pair
    n1, n2, n3 = grid_shape
    n_tot_g = n1 * n2 * n3
    n_up_full = (
        jnp.zeros((n_tot_g,), dtype=n_up_act.dtype)
        .at[active_grid_idx]
        .add(n_up_act)
        .reshape(n1, n2, n3)
    )
    n_dn_full = (
        jnp.zeros((n_tot_g,), dtype=n_dn_act.dtype)
        .at[active_grid_idx]
        .add(n_dn_act)
        .reshape(n1, n2, n3)
    )
    e_loc_ev = dv_bohr3 * jnp.sum((n_up_act + n_dn_act) * vloc_active_ha) * HARTREE_TO_EV
    e_h_ev, e_xc_ev = ks_hartree_and_xc_spin_ev(
        n_up_full,
        n_dn_full,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        xc_functional,
        rho_core_full=rho_core_full,
    )
    return e_loc_ev + e_h_ev + e_xc_ev


_DENSE_POT_SPIN_VAL_AND_GRAD = jax.value_and_grad(_dense_pot_energy_spin_ev, argnums=0)


def evaluate_ks_energy_and_fock_spin_tensors(
    rho_onsite_spin: Array,  # (2, N_nodes_pad, D, D)
    rho_offsite_spin: Array,  # (2, N_edges_pad, D, D)
    psi_grid: Array,
    h1e_onsite_ev: Array,
    h1e_offsite_ev: Array,
    vloc_active_ha: Array,
    active_grid_idx: Array,
    active_point_mask: Array,
    g_cart_masked: Array,
    coulomb_kernel: Array,
    on_pair_img: Array,
    on_pair_atom: Array,
    off_pair_img1: Array,
    off_pair_img2: Array,
    off_pair_edge: Array,
    node_mask: Array,
    edge_mask: Array,
    conj_edge_index: Array,
    omega_bohr3: Array,
    dv_bohr3: Array,
    e_ewald_ev: Array,
    n_img_pad: int,
    d_orb: int,
    grid_shape: tuple[int, int, int],
    xc_functional: XCFunctionalName = "PBE",
    rho_core_full: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Collinear spin-polarized dense-grid Kohn-Sham energy & Fock evaluator."""
    rho_on_tot = rho_onsite_spin[0] + rho_onsite_spin[1]
    rho_off_tot = rho_offsite_spin[0] + rho_offsite_spin[1]
    e_1e_ev = jnp.sum(rho_on_tot * h1e_onsite_ev) + jnp.sum(rho_off_tot * h1e_offsite_ev)

    n_up_act, _ = evaluate_dense_grid_density_jax(
        rho_onsite_spin[0],
        rho_offsite_spin[0],
        psi_grid,
        active_grid_idx,
        active_point_mask,
        on_pair_img,
        on_pair_atom,
        off_pair_img1,
        off_pair_img2,
        off_pair_edge,
        n_img_pad,
        d_orb,
        grid_shape,
    )
    n_dn_act, _ = evaluate_dense_grid_density_jax(
        rho_onsite_spin[1],
        rho_offsite_spin[1],
        psi_grid,
        active_grid_idx,
        active_point_mask,
        on_pair_img,
        on_pair_atom,
        off_pair_img1,
        off_pair_img2,
        off_pair_edge,
        n_img_pad,
        d_orb,
        grid_shape,
    )
    e_pot_ev, (v_up_act, v_dn_act) = _DENSE_POT_SPIN_VAL_AND_GRAD(
        (n_up_act, n_dn_act),
        vloc_active_ha,
        active_grid_idx,
        g_cart_masked,
        coulomb_kernel,
        omega_bohr3,
        dv_bohr3,
        grid_shape,
        xc_functional,
        rho_core_full,
    )
    node_m = node_mask[:, None, None].astype(h1e_onsite_ev.dtype)
    edge_m = edge_mask[:, None, None].astype(h1e_offsite_ev.dtype)

    def _proj_spin_dense(v_act: Array) -> tuple[Array, Array]:
        v_masked = v_act * active_point_mask
        h_mat = (
            ((psi_grid * v_masked[None, :]) @ psi_grid.T)
            .reshape(n_img_pad, d_orb, n_img_pad, d_orb)
            .transpose(0, 2, 1, 3)
        )
        h_on_raw = h1e_onsite_ev.at[on_pair_atom].add(h_mat[on_pair_img, on_pair_img])
        h_off_raw = h1e_offsite_ev.at[off_pair_edge].add(h_mat[off_pair_img1, off_pair_img2])
        h_on = 0.5 * (h_on_raw + jnp.swapaxes(h_on_raw, -1, -2)) * node_m
        h_off_conj = jnp.swapaxes(h_off_raw[conj_edge_index], -1, -2)
        h_off = 0.5 * (h_off_raw + h_off_conj) * edge_m
        return h_on, h_off

    h_on_up, h_off_up = _proj_spin_dense(v_up_act)
    h_on_dn, h_off_dn = _proj_spin_dense(v_dn_act)
    return (
        e_1e_ev + e_pot_ev + e_ewald_ev,
        jnp.stack([h_on_up, h_on_dn], axis=0),
        jnp.stack([h_off_up, h_off_dn], axis=0),
    )


def evaluate_ks_energy_and_fock_jax(
    ctx: AnyKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    """Return `(e_total_ev, h_tilde_onsite_ev, h_tilde_offsite_ev)` for `dense` or `otf` `ctx`."""
    if isinstance(ctx, PeriodicOTFContext):
        validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite.dtype)
        return evaluate_otf_energy_and_fock_tensors(
            rho_onsite,
            rho_offsite,
            ctx.lattice_bohr,
            ctx.h1e_onsite_ev,
            ctx.h1e_offsite_ev,
            ctx.vloc_full_ha,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            ctx.blk_grid_idx,
            ctx.blk_point_mask,
            ctx.blk_img_centers_bohr,
            ctx.blk_img_sp_idx,
            ctx.blk_img_valid,
            ctx.blk_pair_is_onsite,
            ctx.blk_pair_is_offsite,
            ctx.blk_pair_idx,
            ctx.basis_table,
            ctx.graph.node_mask,
            ctx.graph.edge_mask,
            ctx.graph.conj_edge_index,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
            ctx.grid_shape,
            xc_functional,
            ctx.rho_core_full_bohr3,
        )

    validate_dft_backend_options("dense", xc_functional=xc_functional, dtype=rho_onsite.dtype)
    return evaluate_ks_energy_and_fock_tensors(
        rho_onsite,
        rho_offsite,
        ctx.psi_grid,
        ctx.h1e_onsite_ev,
        ctx.h1e_offsite_ev,
        ctx.vloc_active_ha,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.g_cart_masked,
        ctx.coulomb_kernel,
        ctx.on_pair_img,
        ctx.on_pair_atom,
        ctx.off_pair_img1,
        ctx.off_pair_img2,
        ctx.off_pair_edge,
        ctx.graph.node_mask,
        ctx.graph.edge_mask,
        ctx.graph.conj_edge_index,
        jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
        ctx.n_img_pad,
        ctx.d_orb,
        ctx.grid_shape,
        xc_functional,
        ctx.rho_core_full_bohr3,
    )


def evaluate_ks_energy_and_fock_jit(
    ctx: AnyKSContext,
    rho_onsite: Array,
    rho_offsite: Array,
    *,
    xc_functional: XCFunctionalName = "PBE",
) -> tuple[Array, Array, Array]:
    """Single-compiled XLA execution of `evaluate_ks_energy_and_fock_jax` for `dense` or `otf` `ctx`."""
    if isinstance(ctx, PeriodicOTFContext):
        validate_dft_backend_options("otf", xc_functional=xc_functional, dtype=rho_onsite.dtype)
        return _JIT_OTF_FOCK_TENSORS(
            rho_onsite,
            rho_offsite,
            ctx.lattice_bohr,
            ctx.h1e_onsite_ev,
            ctx.h1e_offsite_ev,
            ctx.vloc_full_ha,
            ctx.g_cart_masked,
            ctx.coulomb_kernel,
            ctx.blk_grid_idx,
            ctx.blk_point_mask,
            ctx.blk_img_centers_bohr,
            ctx.blk_img_sp_idx,
            ctx.blk_img_valid,
            ctx.blk_pair_is_onsite,
            ctx.blk_pair_is_offsite,
            ctx.blk_pair_idx,
            ctx.basis_table,
            ctx.graph.node_mask,
            ctx.graph.edge_mask,
            ctx.graph.conj_edge_index,
            jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
            jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
            ctx.grid_shape,
            xc_functional,
            ctx.rho_core_full_bohr3,
        )

    validate_dft_backend_options("dense", xc_functional=xc_functional, dtype=rho_onsite.dtype)
    return _JIT_FOCK_TENSORS(
        rho_onsite,
        rho_offsite,
        ctx.psi_grid,
        ctx.h1e_onsite_ev,
        ctx.h1e_offsite_ev,
        ctx.vloc_active_ha,
        ctx.active_grid_idx,
        ctx.active_point_mask,
        ctx.g_cart_masked,
        ctx.coulomb_kernel,
        ctx.on_pair_img,
        ctx.on_pair_atom,
        ctx.off_pair_img1,
        ctx.off_pair_img2,
        ctx.off_pair_edge,
        ctx.graph.node_mask,
        ctx.graph.edge_mask,
        ctx.graph.conj_edge_index,
        jnp.asarray(ctx.omega_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.dv_bohr3, dtype=jnp.float64),
        jnp.asarray(ctx.e_ewald_ev, dtype=jnp.float64),
        ctx.n_img_pad,
        ctx.d_orb,
        ctx.grid_shape,
        xc_functional,
        ctx.rho_core_full_bohr3,
    )


@partial(
    jax.jit,
    static_argnames=("n_real_atoms", "n_nodes_pad", "n_electrons", "smearing_ev", "d_orb", "smearing_type"),
)
def _jit_diag_density_step(
    h_on: Array,
    h_off: Array,
    phases_fwd: Array,
    chol_inv_sk: Array,
    k_weights: Array,
    edge_src: Array,
    edge_dst: Array,
    edge_mask: Array,
    n_real_atoms: int,
    n_nodes_pad: int,
    n_electrons: float,
    smearing_ev: float,
    valid_orb_indices: Array | None = None,
    d_orb: int | None = None,
    smearing_type: SmearingType = "fd",
) -> tuple[Array, Array, Array, Array]:
    hk = assemble_bloch_jax(
        h_on,
        h_off,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        edge_mask=edge_mask,
        valid_orb_indices=valid_orb_indices,
    )
    rk, minus_ts, mu = solve_bloch_density_matrix_jax(
        hk,
        chol_inv_sk,
        k_weights,
        n_electrons=n_electrons,
        smearing_ev=smearing_ev,
        smearing_type=smearing_type,
    )
    r_on, r_off = bloch_to_real_space_density_jax(
        rk,
        k_weights,
        phases_fwd,
        edge_src,
        edge_dst,
        n_real_atoms,
        n_nodes_pad,
        edge_mask=edge_mask,
        d_orb=d_orb,
        valid_orb_indices=valid_orb_indices,
    )
    return r_on, r_off, minus_ts, mu


_MADELUNG_SUBSHELLS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (5, 0),
    (4, 2),
    (5, 1),
    (6, 0),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (5, 3),
    (6, 2),
    (7, 1),
)

# Ground-state s->d / f->d exceptions from pure Madelung filling: Z -> {subshell: delta_e}
_AUFBAU_EXCEPTIONS: dict[int, dict[tuple[int, int], int]] = {
    24: {(4, 0): -1, (3, 2): +1},  # Cr: 3d5 4s1
    29: {(4, 0): -1, (3, 2): +1},  # Cu: 3d10 4s1
    41: {(5, 0): -1, (4, 2): +1},  # Nb: 4d4 5s1
    42: {(5, 0): -1, (4, 2): +1},  # Mo: 4d5 5s1
    44: {(5, 0): -1, (4, 2): +1},  # Ru: 4d7 5s1
    45: {(5, 0): -1, (4, 2): +1},  # Rh: 4d8 5s1
    46: {(5, 0): -2, (4, 2): +2},  # Pd: 4d10 5s0
    47: {(5, 0): -1, (4, 2): +1},  # Ag: 4d10 5s1
    57: {(4, 3): -1, (5, 2): +1},  # La: 5d1 6s2
    58: {(4, 3): -1, (5, 2): +1},  # Ce: 4f1 5d1 6s2
    64: {(4, 3): -1, (5, 2): +1},  # Gd: 4f7 5d1 6s2
    78: {(6, 0): -1, (5, 2): +1},  # Pt: 5d9 6s1
    79: {(6, 0): -1, (5, 2): +1},  # Au: 5d10 6s1
    89: {(5, 3): -1, (6, 2): +1},  # Ac: 6d1 7s2
    90: {(5, 3): -2, (6, 2): +2},  # Th: 6d2 7s2
    91: {(5, 3): -1, (6, 2): +1},  # Pa: 5f2 6d1 7s2
    92: {(5, 3): -1, (6, 2): +1},  # U:  5f3 6d1 7s2
    93: {(5, 3): -1, (6, 2): +1},  # Np: 5f4 6d1 7s2
    96: {(5, 3): -1, (6, 2): +1},  # Cm: 5f7 6d1 7s2
}


def _neutral_valence_occupations_by_l(atomic_number: int, z_valence: float) -> dict[int, list[float]]:
    """Return ordered per-`l` valence+semicore shell electron counts `[occ_zeta0, occ_zeta1, ...]`.

    Constructs the neutral ground-state atomic configuration for `atomic_number`, strips the
    `n_core = atomic_number - round(z_valence)` innermost core electrons in principal-shell
    `(n, l)` order, and groups the remaining valence/semicore shells by angular momentum `l`.
    """
    occ: dict[tuple[int, int], float] = {}
    rem_z = float(atomic_number)
    for n, l in _MADELUNG_SUBSHELLS:
        if rem_z <= 0.0:
            break
        cap = float(2 * (2 * l + 1))
        take = min(rem_z, cap)
        occ[(n, l)] = take
        rem_z -= take
    for sub, delta in _AUFBAU_EXCEPTIONS.get(int(atomic_number), {}).items():
        occ[sub] = occ.get(sub, 0.0) + float(delta)

    # Strip core shells in principal-shell order (1s, 2s, 2p, 3s, 3p, 3d, 4s, ...)
    n_core = max(0.0, float(atomic_number) - float(z_valence))
    for n, l in sorted(occ.keys()):
        if n_core <= 1e-12:
            break
        val = occ[(n, l)]
        if val <= 0.0:
            continue
        strip = min(val, n_core)
        occ[(n, l)] = val - strip
        n_core -= strip

    by_l: dict[int, list[float]] = {}
    for n, l in sorted(occ.keys()):
        if occ[(n, l)] > 1e-12:
            by_l.setdefault(l, []).append(float(occ[(n, l)]))
    return by_l


def build_label_free_atomic_density(
    ctx: AnyKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
) -> tuple[Array, Array]:
    """Construct a 100% label-free initial superposition-of-atomic-orbitals density matrix `rho^(0)`.

    Uses Aufbau-aware periodic-table valence+semicore shell filling so light main-group atoms,
    semicore alkali/alkaline-earth/transition metals (e.g. Li, Na, Mo, Zn), and heavy elements
    populate physically appropriate `(l, zeta)` shells while strictly conserving `z_valence`.
    """
    n_pad = int(ctx.s_onsite.shape[0])
    e_pad = int(ctx.s_offsite.shape[0])
    rho_on = np.zeros((n_pad, ctx.d_orb, ctx.d_orb), dtype=np.float64)
    rho_off = np.zeros((e_pad, ctx.d_orb, ctx.d_orb), dtype=np.float64)
    z_tuple = ctx.atomic_numbers_tuple

    for ia in range(ctx.n_real_atoms):
        z = int(z_tuple[ia])
        bas = basis_map[z]
        zv = float(upf_map[z].z_valence)
        offs = bas.shell_offsets
        shell_occ = np.zeros((len(bas.shells),), dtype=np.float64)

        by_l = _neutral_valence_occupations_by_l(z, zv)
        shells_by_l: dict[int, list[int]] = {}
        for ish, sh in enumerate(bas.shells):
            shells_by_l.setdefault(sh.l, []).append(ish)

        assigned = 0.0
        for l_val, occ_list in sorted(by_l.items()):
            avail = shells_by_l.get(l_val, [])
            cap_l = float(2 * (2 * l_val + 1))
            for z_idx, e_val in enumerate(occ_list):
                if z_idx < len(avail):
                    ish = avail[z_idx]
                    take = min(e_val, cap_l - shell_occ[ish])
                    shell_occ[ish] += take
                    assigned += take

        # Conservation fallback: distribute any residual electrons across remaining basis capacity
        rem = zv - assigned
        if rem > 1e-12:
            for ish, sh in enumerate(bas.shells):
                if rem <= 1e-12:
                    break
                cap_sh = float(2 * (2 * sh.l + 1))
                free_cap = cap_sh - shell_occ[ish]
                if free_cap > 1e-12:
                    take = min(rem, free_cap)
                    shell_occ[ish] += take
                    rem -= take

        for ish, sh in enumerate(bas.shells):
            if shell_occ[ish] <= 0.0:
                continue
            deg = 2 * sh.l + 1
            occ_per_orb = float(shell_occ[ish]) / float(deg)
            for m_idx in range(offs[ish], offs[ish + 1]):
                rho_on[ia, m_idx, m_idx] = occ_per_orb

    z_ion_tot = sum(float(upf_map[int(z_tuple[ia])].z_valence) for ia in range(ctx.n_real_atoms))
    n_elec_target = getattr(ctx, "n_electrons", None)
    if (
        n_elec_target is not None
        and z_ion_tot > 0.0
        and abs(float(n_elec_target) - z_ion_tot) > 1e-9
    ):
        rho_on = rho_on * (float(n_elec_target) / z_ion_tot)

    return jnp.asarray(rho_on), jnp.asarray(rho_off)


def build_label_free_atomic_density_spin(
    ctx: AnyKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    initial_magnetic_moments: np.ndarray | Sequence[float] | None = None,
) -> tuple[Array, Array]:
    """Construct collinear spin-polarized initial atomic density `(rho_on_spin, rho_off_spin)`.

    Shapes are `(2, N_nodes_pad, D, D)` and `(2, N_edges_pad, D, D)` (`0 = up`, `1 = down`).
    When `initial_magnetic_moments` is given (either `(N_real,)` scalars or `(N_real, 3)` vectors),
    splits open-shell atomic occupations to match the requested collinear moments while strictly
    conserving `ctx.n_electrons`. When `None`, applies Hund-like open-shell symmetry breaking.
    """
    n_pad = int(ctx.s_onsite.shape[0])
    e_pad = int(ctx.s_offsite.shape[0])
    rho_on = np.zeros((2, n_pad, ctx.d_orb, ctx.d_orb), dtype=np.float64)
    rho_off = np.zeros((2, e_pad, ctx.d_orb, ctx.d_orb), dtype=np.float64)
    z_tuple = ctx.atomic_numbers_tuple

    target_m = np.zeros((ctx.n_real_atoms,), dtype=np.float64)
    use_auto_hund = initial_magnetic_moments is None
    if initial_magnetic_moments is not None:
        m_arr = np.asarray(initial_magnetic_moments, dtype=np.float64)
        if m_arr.ndim == 2 and m_arr.shape[1] == 3:
            # Collinear projection: use m_z if nonzero, otherwise signed norm
            norm_m = np.linalg.norm(m_arr, axis=-1)
            mz = m_arr[:, 2]
            target_m = np.where(np.abs(mz) > 1e-12, np.sign(mz) * norm_m, norm_m)
        else:
            target_m = m_arr.reshape(-1)[: ctx.n_real_atoms]

    for ia in range(ctx.n_real_atoms):
        z = int(z_tuple[ia])
        bas = basis_map[z]
        zv = float(upf_map[z].z_valence)
        offs = bas.shell_offsets
        shell_occ = np.zeros((len(bas.shells),), dtype=np.float64)

        by_l = _neutral_valence_occupations_by_l(z, zv)
        shells_by_l: dict[int, list[int]] = {}
        for ish, sh in enumerate(bas.shells):
            shells_by_l.setdefault(sh.l, []).append(ish)

        assigned = 0.0
        for l_val, occ_list in sorted(by_l.items()):
            avail = shells_by_l.get(l_val, [])
            cap_l = float(2 * (2 * l_val + 1))
            for z_idx, e_val in enumerate(occ_list):
                if z_idx < len(avail):
                    ish = avail[z_idx]
                    take = min(e_val, cap_l - shell_occ[ish])
                    shell_occ[ish] += take
                    assigned += take

        rem = zv - assigned
        if rem > 1e-12:
            for ish, sh in enumerate(bas.shells):
                if rem <= 1e-12:
                    break
                cap_sh = float(2 * (2 * sh.l + 1))
                free_cap = cap_sh - shell_occ[ish]
                if free_cap > 1e-12:
                    take = min(rem, free_cap)
                    shell_occ[ish] += take
                    rem -= take

        # Prioritize highest-l partially filled shells for spin polarization (e.g. 3d/4f before s)
        shell_order = sorted(
            range(len(bas.shells)),
            key=lambda i: (bas.shells[i].l, min(shell_occ[i], 2 * (2 * bas.shells[i].l + 1) - shell_occ[i])),
            reverse=True,
        )
        if use_auto_hund:
            # Hund's rule estimate on partially filled shells (capped at 2.5 mu_B for smooth SCF)
            m_rem = 0.0
            for ish in shell_order:
                cap_sh = float(2 * (2 * bas.shells[ish].l + 1))
                occ_i = shell_occ[ish]
                if 1e-6 < occ_i < cap_sh - 1e-6:
                    m_rem += min(occ_i, cap_sh - occ_i)
            m_rem = min(m_rem, 2.5)
        else:
            m_rem = float(target_m[ia])

        shell_up = 0.5 * shell_occ.copy()
        shell_dn = 0.5 * shell_occ.copy()
        for ish in shell_order:
            if abs(m_rem) <= 1e-12:
                break
            deg = float(2 * bas.shells[ish].l + 1)
            occ_i = shell_occ[ish]
            max_pol = min(occ_i, 2.0 * deg - occ_i)
            if max_pol <= 1e-12:
                continue
            take_m = math.copysign(min(abs(m_rem), max_pol), m_rem)
            shell_up[ish] = 0.5 * (occ_i + take_m)
            shell_dn[ish] = 0.5 * (occ_i - take_m)
            m_rem -= take_m

        for ish, sh in enumerate(bas.shells):
            deg = float(2 * sh.l + 1)
            if shell_up[ish] > 0.0:
                occ_u = float(shell_up[ish]) / deg
                for m_idx in range(offs[ish], offs[ish + 1]):
                    rho_on[0, ia, m_idx, m_idx] = occ_u
            if shell_dn[ish] > 0.0:
                occ_d = float(shell_dn[ish]) / deg
                for m_idx in range(offs[ish], offs[ish + 1]):
                    rho_on[1, ia, m_idx, m_idx] = occ_d

    z_ion_tot = sum(float(upf_map[int(z_tuple[ia])].z_valence) for ia in range(ctx.n_real_atoms))
    n_elec_target = getattr(ctx, "n_electrons", None)
    if (
        n_elec_target is not None
        and z_ion_tot > 0.0
        and abs(float(n_elec_target) - z_ion_tot) > 1e-9
    ):
        rho_on = rho_on * (float(n_elec_target) / z_ion_tot)

    return jnp.asarray(rho_on), jnp.asarray(rho_off)


def run_nao_scf(
    ctx: AnyKSContext,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    xc_functional: XCFunctionalName = "PBE",
    smearing_ev: float = 0.02,
    smearing_type: SmearingType = "fd",
    max_iter: int = 45,
    mix_beta: float = 0.35,
    diis_history: int = 6,
    tol_fock_ev: float = 1e-4,
    device_loop: bool = True,
    eigensolver: str = "auto",
    cache_phi_max_gb: float = 8.0,
) -> SCFResult:
    """Standalone Pulay-DIIS periodic NAO Kohn-Sham SCF solver supporting both `dense` and `otf` contexts.

    When `device_loop=True` (default), executes the entire SCF fixed-point iteration on device
    via `run_nao_scf_fast_jax` (`jax.lax.while_loop` + on-device Pulay-DIIS + OTF `Phi` block
    caching) with zero per-iteration host-device synchronization.
    """
    sm_type = normalize_smearing_type(smearing_type)
    backend_name: DFTBackend = "otf" if isinstance(ctx, PeriodicOTFContext) else "dense"
    validate_dft_backend_options(backend_name, xc_functional=xc_functional, dtype=jnp.float64)

    if device_loop:
        from generative_h.dft.gpu_eigensolver import run_nao_scf_fast_jax

        return run_nao_scf_fast_jax(
            ctx,
            basis_map,
            upf_map,
            xc_functional=xc_functional,
            smearing_ev=smearing_ev,
            smearing_type=sm_type,
            max_iter=max_iter,
            mix_beta=mix_beta,
            diis_history=diis_history,
            tol_fock_ev=tol_fock_ev,
            eigensolver=eigensolver,  # type: ignore[arg-type]
            cache_phi_max_gb=cache_phi_max_gb,
        )

    rho_on, rho_off = build_label_free_atomic_density(ctx, basis_map, upf_map)
    n_nodes_pad = int(ctx.s_onsite.shape[0])

    e_tot, h_on, h_off = evaluate_ks_energy_and_fock_jit(
        ctx, rho_on, rho_off, xc_functional=xc_functional
    )
    h_hist: list[np.ndarray] = []
    res_hist: list[np.ndarray] = []
    converged = False
    max_res = float("inf")
    mu_val = 0.0

    def _pack(a_on: Array, a_off: Array) -> np.ndarray:
        return np.concatenate([np.asarray(a_on).ravel(), np.asarray(a_off).ravel()])

    def _unpack(vec: np.ndarray) -> tuple[Array, Array]:
        n_on = int(np.prod(rho_on.shape))
        return (
            jnp.asarray(vec[:n_on].reshape(rho_on.shape)),
            jnp.asarray(vec[n_on:].reshape(rho_off.shape)),
        )

    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        rho_on_out, rho_off_out, _, mu_j = _jit_diag_density_step(
            h_on,
            h_off,
            ctx.phases_fwd,
            ctx.chol_inv_sk,
            ctx.k_weights,
            ctx.graph.edge_src,
            ctx.graph.edge_dst,
            ctx.graph.edge_mask,
            ctx.n_real_atoms,
            n_nodes_pad,
            ctx.n_electrons,
            smearing_ev,
            ctx.valid_orb_indices,
            ctx.d_orb,
            sm_type,
        )
        mu_val = float(mu_j)
        e_tot, h_on_new, h_off_new = evaluate_ks_energy_and_fock_jit(
            ctx, rho_on_out, rho_off_out, xc_functional=xc_functional
        )

        v_in = _pack(h_on, h_off)
        v_out = _pack(h_on_new, h_off_new)
        res = v_out - v_in
        max_res = float(np.max(np.abs(res)))
        rho_on, rho_off = rho_on_out, rho_off_out

        if max_res < tol_fock_ev:
            h_on, h_off = h_on_new, h_off_new
            converged = True
            break

        h_hist.append(v_out)
        res_hist.append(res)
        if len(h_hist) > diis_history:
            h_hist.pop(0)
            res_hist.pop(0)

        if len(h_hist) >= 2:
            m = len(res_hist)
            b_mat = np.full((m + 1, m + 1), -1.0, dtype=np.float64)
            b_mat[-1, -1] = 0.0
            for i in range(m):
                for j in range(i, m):
                    val = float(np.dot(res_hist[i], res_hist[j]))
                    b_mat[i, j] = val
                    b_mat[j, i] = val
            rhs = np.zeros((m + 1,), dtype=np.float64)
            rhs[-1] = -1.0
            try:
                coeffs = np.linalg.solve(b_mat + 1e-14 * np.eye(m + 1), rhs)[:m]
                v_diis = sum(c * h_vec for c, h_vec in zip(coeffs, h_hist, strict=True))
                r_diis = sum(c * r_vec for c, r_vec in zip(coeffs, res_hist, strict=True))
                v_next = v_diis - (1.0 - mix_beta) * r_diis
            except np.linalg.LinAlgError:
                v_next = (1.0 - mix_beta) * v_in + mix_beta * v_out
        else:
            v_next = (1.0 - mix_beta) * v_in + mix_beta * v_out

        h_on, h_off = _unpack(v_next)

    return SCFResult(
        converged=converged,
        iterations=it_done,
        total_energy_ev=float(e_tot),
        electronic_energy_ev=float(e_tot) - float(ctx.e_ewald_ev),
        ewald_energy_ev=float(ctx.e_ewald_ev),
        fermi_energy_ev=mu_val,
        max_fock_residual_ev=max_res,
        h_onsite_ev=np.asarray(h_on),
        h_offsite_ev=np.asarray(h_off),
        rho_onsite=np.asarray(rho_on),
        rho_offsite=np.asarray(rho_off),
    )
