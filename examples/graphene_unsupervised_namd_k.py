"""End-to-End GenerativeH Workflow: Zero-SCF Unsupervised ML-Hamiltonian -> Phonons/EPC -> NAMD_k.

Reproduces hot-electron momentum-space quantum dynamics in monolayer graphene
(Zheng et al., *Nature Computational Science* 3, 532-541, 2023, Fig. 1) without
any DFT-SCF labels, Wannier90, or PERTURBO:

  1. Strict PP-ORB validation & `ISIF=3` 2D cell relaxation (`relax_structure_jax`).
  2. Zero-aliasing `6x6x1` (72-atom, L = 14.8 A > r_cut = 8.72 A) perturbation pool
     and pure-unsupervised variational Kohn-Sham training (`train_unsupervised_dft`).
  3. SCF-free ML-AD force constants & `dH/dR` (`compute_ml_variational_ifc_and_dh_jax`)
     -> moving-NAO `RealSpaceEPCTensor` (`build_epc_tensor_from_ad_result`).
  4. Dense `150x150x1` Dirac-cone `NAMD_k` (`method="fssh_epc"`, incoherent 1.0 eV
     K-valley ring, 300 K, 2.0 ps) + 4-panel Fig. 1 reproduction (`_plot_paper_fig1`).

Usage:
  PYTHONPATH=src python3 examples/graphene_unsupervised_namd_k.py \\
      --pp-orb-dir data/pp_orb --output-dir outputs/graphene_namd_k
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.spatial import Voronoi

from generative_h.dft.ad_forces import (
    build_differentiable_ks_context,
    compute_ml_variational_ifc_and_dh_jax,
)
from generative_h.dft.ks_engine import build_periodic_ks_contexts
from generative_h.dft.orb_upf import discover_pp_orb_maps, recommended_cutoff_angstrom
from generative_h.dft.otf_blocks import OTFBlockConfig, RunSharedCache
from generative_h.dft.relax import relax_structure_jax
from generative_h.dft.unsupervised import UnsupervisedDFTConfig, train_unsupervised_dft
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics import (
    THZ_TO_MEV,
    MomentumSpaceNAMDConfig,
    build_epc_tensor_from_ad_result,
    build_force_constant_model,
    build_momentum_space_namd_system,
    build_supercell,
    compute_epc_matrix_elements,
    compute_phonon_band_structure,
    compute_valley_populations,
    run_momentum_space_namd,
)
from generative_h.physics.epc import _solve_electronic_states

jax.config.update("jax_enable_x64", True)

RY_TO_EV = 13.605693122994


def make_graphene_prim(a_ang: float = 2.465, z_ang: float = 12.0) -> CrystalStructure:
    """Create 2-atom hexagonal primitive cell of monolayer graphene."""
    lat = np.array(
        [
            [a_ang, 0.0, 0.0],
            [-0.5 * a_ang, 0.5 * math.sqrt(3.0) * a_ang, 0.0],
            [0.0, 0.0, z_ang],
        ],
        dtype=np.float64,
    )
    frac = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.5], [2.0 / 3.0, 1.0 / 3.0, 0.5]], dtype=np.float64)
    return CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=frac @ lat,
    )


def build_graphene_6x6x1_pool(prim: CrystalStructure) -> list[tuple[str, CrystalStructure]]:
    """Build 8 zero-aliasing `6x6x1` (72-atom) graphene configs for unsupervised training."""
    sc6_map = build_supercell(prim, (6, 6, 1))
    sc6 = sc6_map.supercell
    lat = np.asarray(sc6.lattice, dtype=np.float64)
    base = np.asarray(sc6.cart_coords, dtype=np.float64)
    zs = np.asarray(sc6.atomic_numbers, dtype=np.int32)
    n_at = len(zs)
    prim_sub = sc6_map.sc_to_prim_atom
    cell_sh = sc6_map.sc_cell_shifts

    def _mk(disp: np.ndarray) -> CrystalStructure:
        d = disp - disp.mean(axis=0, keepdims=True)
        return CrystalStructure(lattice=lat.copy(), atomic_numbers=zs.copy(), cart_coords=(base + d).copy())

    configs: list[tuple[str, CrystalStructure]] = [("g6_eq", _mk(np.zeros_like(base)))]

    # Coherent Gamma-E2g in-plane optical mode (25 mA)
    d_e2g = np.zeros_like(base)
    d_e2g[prim_sub == 0, 0] = +0.025
    d_e2g[prim_sub == 1, 0] = -0.025
    configs.append(("g6_fph_G_E2g_25mA", _mk(d_e2g)))

    # Coherent K-A1' Kekule optical mode (30 mA)
    q_k = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    d_a1p = np.zeros_like(base)
    for ia in range(n_at):
        ph = 2.0 * math.pi * float(np.dot(q_k, cell_sh[ia]))
        sign_a = 1.0 if prim_sub[ia] == 0 else -1.0
        d_a1p[ia, 0] = sign_a * 0.030 * math.cos(ph)
        d_a1p[ia, 1] = 0.030 * math.sin(ph)
    configs.append(("g6_fph_K_A1p_30mA", _mk(d_a1p)))

    # Coherent Gamma-ZO out-of-plane optical mode (30 mA)
    d_zo = np.zeros_like(base)
    d_zo[prim_sub == 0, 2] = +0.030
    d_zo[prim_sub == 1, 2] = -0.030
    configs.append(("g6_fph_G_ZO_30mA", _mk(d_zo)))

    # 4 multi-amplitude 3D rattles breaking all residual symmetries
    for idx, (s_xy, s_z, seed) in enumerate(
        [(0.015, 0.020, 201), (0.025, 0.030, 202), (0.035, 0.040, 203), (0.050, 0.055, 204)]
    ):
        rng = np.random.default_rng(seed)
        d = np.zeros_like(base)
        d[:, :2] = rng.normal(0.0, s_xy, size=(n_at, 2))
        d[:, 2] = rng.normal(0.0, s_z, size=(n_at,))
        configs.append((f"g6_rattle_{idx + 1:02d}_{int(round(s_xy * 1000))}mA", _mk(d)))

    return configs


def select_k_valley_ring(
    system,
    rlv: np.ndarray,
    e_dirac: float,
    *,
    e_target_ev: float = 1.00,
    n_ring: int = 18,
) -> list[int]:
    """Select the symmetric K-valley ring of conduction states near `E - E_D ≈ e_target_ev`."""
    k_center = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    kp_center = np.array([2.0 / 3.0, -1.0 / 3.0, 0.0], dtype=np.float64)
    shifts = np.array([(i, j, 0) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)

    def _d2(center):
        df = ((system.state_k_frac - center[None, :] + 0.5) % 1.0) - 0.5
        best = np.full(system.n_states, np.inf)
        for sh in shifts:
            dc = (df + sh[None, :]) @ rlv
            best = np.minimum(best, np.sum(dc**2, axis=-1))
        return best

    in_k = _d2(k_center) < _d2(kp_center)
    e_rel = system.state_energies_ev - e_dirac
    k_cand = np.where(in_k)[0]
    order = np.argsort(np.abs(e_rel[k_cand] - e_target_ev))
    e_cut = abs(float(e_rel[k_cand[order[min(n_ring - 1, len(order) - 1)]]] - e_target_ev)) + 2.0e-3
    ring = k_cand[np.abs(e_rel[k_cand] - e_target_ev) <= e_cut]
    return [int(x) for x in ring]


# ---------------------------------------------------------------------------
# Internal Plotting Helpers (prefixed with `_`)
# ---------------------------------------------------------------------------


def _make_paper_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "paper_hot",
        [
            (0.00, "#ffffff"),
            (0.15, "#fff7a8"),
            (0.40, "#ffb300"),
            (0.68, "#e53935"),
            (0.88, "#8e0000"),
            (1.00, "#1a0000"),
        ],
    )


def _bz_geometry_flat_top(rlv: np.ndarray, k_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate 2D 1st BZ so M is at top and `k_pt` sits at upper-left (120 deg)."""
    g_pts = np.array(
        [((i * rlv[0] + j * rlv[1])[:2]) for i in range(-2, 3) for j in range(-2, 3)],
        dtype=np.float64,
    )
    vor = Voronoi(g_pts)
    origin_idx = int(np.argmin(np.sum(g_pts**2, axis=1)))
    verts = vor.vertices[vor.regions[vor.point_region[origin_idx]]]
    verts = verts[np.argsort(np.arctan2(verts[:, 1], verts[:, 0]))]

    m0 = 0.5 * (verts[0] + verts[1])
    theta = 0.5 * math.pi - math.atan2(m0[1], m0[0])
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    verts_rot = verts @ rot.T
    verts_rot = verts_rot[np.argsort(np.arctan2(verts_rot[:, 1], verts_rot[:, 0]))]
    bz_poly = np.vstack([verts_rot, verts_rot[0]])
    k_corner_r = float(np.max(np.linalg.norm(bz_poly, axis=1)))

    shifts = np.array([(i, j, 0) for i in range(-2, 3) for j in range(-2, 3)], dtype=np.float64)
    k_imgs = (((k_pt[None, :] % 1.0) + shifts) @ rlv)[:, :2] @ rot.T
    on_bz = np.abs(np.linalg.norm(k_imgs, axis=1) - k_corner_r) < 0.05
    ang = np.degrees(np.arctan2(k_imgs[on_bz, 1], k_imgs[on_bz, 0])) % 360.0
    if np.min(np.abs(ang - 60.0)) < np.min(np.abs(ang - 120.0)):
        rot = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64) @ rot
        bz_poly[:, 0] *= -1.0
    return rot, bz_poly


def _fold_all_bz_corners(
    k_frac: np.ndarray, rlv: np.ndarray, rot: np.ndarray, k_rad_lim: float
) -> tuple[np.ndarray, np.ndarray]:
    shifts = np.array([(i, j, 0) for i in range(-2, 3) for j in range(-2, 3)], dtype=np.float64)
    k_mod = k_frac % 1.0
    all_xy, all_src = [], []
    for sh in shifts:
        xy = ((k_mod + sh[None, :]) @ rlv)[:, :2] @ rot.T
        keep = np.linalg.norm(xy, axis=1) <= k_rad_lim
        if np.any(keep):
            all_xy.append(xy[keep])
            all_src.append(np.where(keep)[0])
    return np.vstack(all_xy), np.concatenate(all_src)


def _plot_paper_fig1(
    res,
    epc,
    e_dirac: float,
    rlv: np.ndarray,
    k_pt: np.ndarray,
    kp_pt: np.ndarray,
    out_png: Path,
    subtitle: str,
) -> dict:
    """Plot 4-panel Zheng et al. (2023) Fig. 1 layout (band snapshots, BZ, K/K', spectrogram)."""
    cmap = _make_paper_cmap()
    rot, bz_poly = _bz_geometry_flat_top(rlv, k_pt)
    k_corner_r = float(np.max(np.linalg.norm(bz_poly, axis=1)))

    m_pt = 0.5 * (k_pt + kp_pt)
    pts_path = [0.65 * k_pt, k_pt, m_pt, kp_pt, 0.65 * kp_pt]
    labels_path = ["S", "K", "M", "K'", "S'"]

    seg_n = 50
    path_frac, path_dist, tick_pos = [], [0.0], [0.0]
    for seg in range(len(pts_path) - 1):
        p0, p1 = pts_path[seg], pts_path[seg + 1]
        seg_len = float(np.linalg.norm((p1 - p0) @ rlv))
        for j in range(seg_n):
            path_frac.append(p0 + (j / seg_n) * (p1 - p0))
            if seg > 0 or j > 0:
                path_dist.append(tick_pos[-1] + (j / seg_n) * seg_len)
        tick_pos.append(tick_pos[-1] + seg_len)
    path_frac.append(pts_path[-1])
    path_dist.append(tick_pos[-1])

    ek_path, _, _, _ = _solve_electronic_states(epc, np.asarray(path_frac), compute_velocities=False)
    e_pi_star = ek_path[:, 4] - e_dirac
    path_dist_arr = np.asarray(path_dist, dtype=np.float64)

    shifts = np.array([(i, j, 0) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)
    k_to_m = (m_pt - k_pt) @ rlv
    k_to_m /= np.linalg.norm(k_to_m)
    kp_to_m = (m_pt - kp_pt) @ rlv
    kp_to_m /= np.linalg.norm(kp_to_m)

    def _nearest_disp(center):
        df = ((res.state_k_frac - center[None, :] + 0.5) % 1.0) - 0.5
        best_d2 = np.full(len(res.state_k_frac), np.inf)
        best_vec = np.zeros((len(res.state_k_frac), 3))
        for sh in shifts:
            dc = (df + sh[None, :]) @ rlv
            d2 = np.sum(dc**2, axis=-1)
            better = d2 < best_d2
            best_d2 = np.where(better, d2, best_d2)
            best_vec = np.where(better[:, None], dc, best_vec)
        return np.sqrt(best_d2), best_vec

    dk_r, dk_vec = _nearest_disp(k_pt)
    dkp_r, dkp_vec = _nearest_disp(kp_pt)
    x_panel_a = np.where(
        dk_r < dkp_r,
        tick_pos[1] + np.where(np.dot(dk_vec, k_to_m) >= 0.0, dk_r, -dk_r),
        tick_pos[3] + np.where(np.dot(dkp_vec, kp_to_m) >= 0.0, -dkp_r, dkp_r),
    )
    e_states_rel = res.state_energies_ev - e_dirac
    bz_xy, bz_src = _fold_all_bz_corners(res.state_k_frac, rlv, rot, k_corner_r * 1.22)

    v_pops, _ = compute_valley_populations(res, rlv, {"K": tuple(k_pt), "K'": tuple(kp_pt)})
    pol = v_pops["K"] - v_pops["K'"]
    m_fit = (pol > 0.15) & (res.times_fs > 0.0)
    tau_k_ps = (
        1.0
        / max(
            float(
                np.dot(res.times_fs[m_fit], -np.log(pol[m_fit]))
                / np.dot(res.times_fs[m_fit], res.times_fs[m_fit])
            ),
            1e-12,
        )
        / 1000.0
        if np.sum(m_fit) >= 2
        else float("nan")
    )

    snap_ps = [0.0, 0.25, 0.5, 1.0, 2.0]
    fig = plt.figure(figsize=(13.5, 9.2), facecolor="white")
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.35, 1.05, 1.30], hspace=0.32)
    norm_log = LogNorm(vmin=1.0e-4, vmax=1.0)

    # Panel (a)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.10)
    for col, t_ps in enumerate(snap_ps):
        ax = fig.add_subplot(gs_a[0, col])
        idx = int(np.argmin(np.abs(res.times_fs - t_ps * 1000.0)))
        p_t = res.sh_populations[idx]
        ax.plot(path_dist_arr, e_pi_star, color="#bdbdbd", lw=1.2, zorder=1)
        for tk in tick_pos[1:4]:
            ax.axvline(tk, color="#9e9e9e", ls="--", lw=0.8, zorder=0)
        vis = p_t >= 1.0e-4
        if np.any(vis):
            ord_v = np.argsort(p_t[vis])
            ax.scatter(
                x_panel_a[vis][ord_v],
                e_states_rel[vis][ord_v],
                c=p_t[vis][ord_v],
                cmap=cmap,
                norm=norm_log,
                s=38.0,
                alpha=0.88,
                edgecolors="none",
                zorder=3,
            )
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(labels_path, fontsize=10)
        ax.set_xlim(tick_pos[0], tick_pos[-1])
        ax.set_ylim(-0.08, 1.65)
        ax.set_title(f"{t_ps:g} ps", fontsize=11, pad=5)
        if col == 0:
            ax.set_ylabel("Energy (eV)", fontsize=11)
            ax.text(-0.34, 1.08, "a", transform=ax.transAxes, fontsize=15, fontweight="bold")
        else:
            ax.set_yticklabels([])

    # Panel (b)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], wspace=0.06)
    k_lim = k_corner_r * 1.28
    for col, t_ps in enumerate(snap_ps):
        ax = fig.add_subplot(gs_b[0, col])
        idx = int(np.argmin(np.abs(res.times_fs - t_ps * 1000.0)))
        p_t = res.sh_populations[idx][bz_src]
        ax.plot(bz_poly[:, 0], bz_poly[:, 1], color="#222222", lw=1.2, zorder=1)
        vis = p_t >= 1.0e-4
        if np.any(vis):
            ord_v = np.argsort(p_t[vis])
            ax.scatter(
                bz_xy[vis][ord_v, 0],
                bz_xy[vis][ord_v, 1],
                c=p_t[vis][ord_v],
                cmap=cmap,
                norm=norm_log,
                s=22.0,
                alpha=0.92,
                edgecolors="none",
                zorder=3,
            )
        if col == 0:
            m_xy = np.array([0.0, float(np.max(bz_poly[:, 1]))])
            top_v = bz_poly[bz_poly[:, 1] > 0.5 * k_corner_r]
            k_ul, kp_ur = top_v[np.argmin(top_v[:, 0])], top_v[np.argmax(top_v[:, 0])]
            for pt in [k_ul, m_xy, kp_ur]:
                ax.plot([0.0, pt[0]], [0.0, pt[1]], color="#333333", lw=0.9, zorder=2)
            ax.scatter([0.65 * k_ul[0], 0.65 * kp_ur[0]], [0.65 * k_ul[1], 0.65 * kp_ur[1]], color="#111", s=12, zorder=4)
            ax.text(k_ul[0] * 1.28, k_ul[1] * 1.04, "K", fontsize=10, ha="right", va="center")
            ax.text(kp_ur[0] * 1.24, kp_ur[1] * 1.04, "K'", fontsize=10, ha="left", va="center")
            ax.text(0.0, m_xy[1] * 1.15, "M", fontsize=10, ha="center", va="bottom")
            ax.text(0.0, -0.18 * k_corner_r, r"$\Gamma$", fontsize=10, ha="center", va="top")
            ax.text(0.65 * k_ul[0] - 0.14, 0.65 * k_ul[1] - 0.28, "S", fontsize=9, ha="right")
            ax.text(0.65 * kp_ur[0] + 0.14, 0.65 * kp_ur[1] - 0.28, "S'", fontsize=9, ha="left")
            ax.text(-0.22, 1.02, "b", transform=ax.transAxes, fontsize=15, fontweight="bold")
        ax.set_aspect("equal", "box")
        ax.set_xlim(-k_lim, k_lim)
        ax.set_ylim(-k_lim, k_lim)
        ax.axis("off")

    # Panel (c) & (d)
    gs_cd = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.30)
    ax_c = fig.add_subplot(gs_cd[0, 0])
    t_ps_arr = res.times_fs / 1000.0
    ax_c.plot(t_ps_arr, v_pops["K"], color="#d32f2f", lw=1.9, label="K")
    ax_c.plot(t_ps_arr, v_pops["K'"], color="#1e40af", lw=1.9, label="K'")
    ax_c.set_xlim(0.0, 2.0)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_xlabel("Time (ps)", fontsize=11)
    ax_c.set_ylabel("Population", fontsize=11)
    ax_c.legend(loc="upper right", frameon=False, ncol=2, fontsize=10.5)
    ax_c.text(-0.15, 1.04, "c", transform=ax_c.transAxes, fontsize=15, fontweight="bold")

    ax_d = fig.add_subplot(gs_cd[0, 1])
    e_grid = np.linspace(-0.04, 1.08, 180)
    kernel = np.exp(-0.5 * ((e_grid[:, None] - e_states_rel[None, :]) / 0.014) ** 2)
    pop_map = np.clip(kernel @ res.sh_populations.T, 1.0e-6, 1.0)
    mesh = ax_d.pcolormesh(t_ps_arr, e_grid, pop_map, cmap=cmap, norm=norm_log, shading="auto")
    ax_d.plot(t_ps_arr, res.mean_energy_sh_ev - e_dirac, color="#1e3a8a", lw=2.0)
    ax_d.set_xlim(0.0, 2.0)
    ax_d.set_ylim(-0.05, 1.08)
    ax_d.set_xlabel("Time (ps)", fontsize=11)
    ax_d.set_ylabel("Energy (eV)", fontsize=11)
    ax_d.text(-0.15, 1.04, "d", transform=ax_d.transAxes, fontsize=15, fontweight="bold")

    cax = ax_d.inset_axes([0.46, 0.80, 0.48, 0.10])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[1e-4, 1e-2, 1e0])
    cb.ax.tick_params(labelsize=9)
    cb.set_label("Electron population", fontsize=10, labelpad=3)

    fig.suptitle(subtitle, fontsize=12.5, fontweight="bold", y=0.985)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "tau_K_ps": round(tau_k_ps, 4),
        "p_K_025ps": round(float(v_pops["K"][int(np.argmin(np.abs(res.times_fs - 250.0)))]), 4),
        "e_start_ev": round(float(res.mean_energy_sh_ev[0] - e_dirac), 4),
        "e_025ps_ev": round(float(res.mean_energy_sh_ev[int(np.argmin(np.abs(res.times_fs - 250.0)))] - e_dirac), 4),
        "e_200ps_ev": round(float(res.mean_energy_sh_ev[-1] - e_dirac), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised ML-H -> EPC -> NAMD_k graphene workflow.")
    parser.add_argument("--pp-orb-dir", type=Path, default=Path("data/pp_orb"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/graphene_namd_k"))
    parser.add_argument("--ecut-ry", type=float, default=100.0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--namd-kmesh", type=int, default=150)
    parser.add_argument("--n-phonon-traj", type=int, default=64)
    parser.add_argument("--n-sh-per-phonon", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    smearing_ev = 0.02 * RY_TO_EV  # MP1 0.02 Ry

    # 1. Strict PP <-> ORB validation & ISIF=3 2D cell relaxation
    basis_map, upf_map = discover_pp_orb_maps(args.pp_orb_dir, required_species=(6,), verify_pp_orb_match=True)
    rcut = recommended_cutoff_angstrom(basis_map, species=(6,))
    rel = relax_structure_jax(
        make_graphene_prim(2.465),
        basis_map,
        upf_map,
        mode="dft",
        isif=3,
        relax_axes=(True, True, False),
        relax_shear=False,
        cutoff_angstrom=rcut,
        ecut_rho_ry=args.ecut_ry,
        kmesh=(18, 18, 1),
        smearing_ev=smearing_ev,
        smearing_type="mp1",
        fmax_ev_ang=1.0e-4,
        smax_gpa=0.02,
        verbose=True,
        verify_pp_orb_match=True,
    )
    a0 = float(np.linalg.norm(rel.structure.lattice[0]))
    prim_eq = make_graphene_prim(a0)
    print(f"[1/4 Relax] a0 = {a0:.6f} A (d_CC = {a0 / math.sqrt(3.0):.6f} A)")

    # 2. Pure-unsupervised variational KS training on 8 zero-aliasing 6x6x1 configs (ZERO SCF labels)
    train_pool = build_graphene_6x6x1_pool(prim_eq)
    items = [(n, st, build_periodic_graph(st, cutoff=rcut, species_table=(6,))) for n, st in train_pool]
    train_ctxs = build_periodic_ks_contexts(
        items,
        basis_map,
        upf_map,
        cutoff_angstrom=rcut,
        ecut_rho_ry=args.ecut_ry,
        base_kmesh=(3, 3, 1),
        backend="otf",
        otf_block_config=OTFBlockConfig(target_block_points=512),
        species_table=(6,),
        shared_cache=RunSharedCache(),
        verify_pp_orb_match=True,
    )
    m_cfg = GenerativeHConfig(
        shell_ls=basis_map[6].shell_ls,
        species_table=(6,),
        lmax=4,
        channels_by_l=(32, 24, 16, 8, 4),
        num_layers=2,
        num_heads=4,
        ffn_hidden=64,
        num_radial_basis=24,
        radial_dim=48,
        cutoff=rcut,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(42))
    u_cfg = UnsupervisedDFTConfig(
        loss_mode="generalized_variational",
        xc_functional="PBE",
        smearing_ev=smearing_ev,
        smearing_type="mp1",
        variational_weight=0.03,
        fock_weight=1.0,
        ortho_kspace_weight=0.30,
        lowdin_reg_eps=0.25,
        inner_steps=6,
        target_mix_beta=0.6,
        huber_delta=0.02,
        mae_loss_weight=0.35,
        onsite_loss_weight=1.0,
        epochs=args.epochs,
        learning_rate=1.2e-3,
        min_learning_rate=2.0e-5,
        weight_decay=1.0e-4,
        grad_clip_norm=1.0,
        warmup_epochs=4,
        init_from_atomic_fock=True,
        checkpoint_path=args.output_dir / "graphene_ml_unsupervised.eqx",
        log_every=5,
        seed=42,
    )
    model, _ = train_unsupervised_dft(model, train_ctxs, basis_map, upf_map, config=u_cfg, verbose=True)
    print("[2/4 Unsupervised ML] Training complete.")

    # 3. SCF-free ML-AD IFCs, phonons, and moving-NAO RealSpaceEPCTensor
    sc6_map = build_supercell(prim_eq, (6, 6, 1))
    raw_g6 = build_periodic_graph(sc6_map.supercell, cutoff=rcut, species_table=(6,))
    dctx6 = build_differentiable_ks_context(
        "graphene_6x6x1_eq",
        sc6_map.supercell,
        raw_g6,
        basis_map,
        upf_map,
        species_table=(6,),
        cutoff_angstrom=rcut,
        ecut_rho_ry=args.ecut_ry,
        kmesh=(3, 3, 1),
    )
    ad_ml = compute_ml_variational_ifc_and_dh_jax(
        dctx6,
        model,
        selected_atom_indices=[0, 1],
        smearing_ev=smearing_ev,
        smearing_type="mp1",
        include_fock_residual_correction=False,
        use_symmetry=True,
    )
    fc_ml = build_force_constant_model(sc6_map, ad_ml.ifc_selected_ev_ang2)
    ph_ml = compute_phonon_band_structure(fc_ml, points_per_segment=60)
    epc_ml = build_epc_tensor_from_ad_result(fc_ml, dctx6.graph, ad_ml, basis_map)

    epc_chk = compute_epc_matrix_elements(
        epc_ml,
        np.array([[1.0 / 3.0, 1.0 / 3.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]]),
        band_indices=[3, 4],
    )
    e_dirac = 0.5 * float(epc_chk.eigvals_k_ev[0, 0] + epc_chk.eigvals_k_ev[0, 1])
    print(
        f"[3/4 ML-AD] min(omega)={float(ph_ml.frequencies_thz.min() * THZ_TO_MEV):.2f} meV | "
        f"E_Dirac={e_dirac:.4f} eV"
    )

    # 4. Dense NAMD_k (Zheng et al. 2023 Fig. 1 reproduction)
    sys_namd = build_momentum_space_namd_system(
        epc_ml,
        kmesh=(args.namd_kmesh, args.namd_kmesh, 1),
        band_indices=[4],
        energy_window_ev=(e_dirac - 0.01, e_dirac + 1.06),
        fermi_energy_ev=e_dirac,
        include_pulay_overlap=True,
        include_diagonal_eph=True,
        acoustic_cutoff_thz=0.15,
    )
    k_pt = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    kp_pt = np.array([2.0 / 3.0, -1.0 / 3.0, 0.0], dtype=np.float64)
    ring_idx = select_k_valley_ring(sys_namd, prim_eq.reciprocal_lattice, e_dirac, e_target_ev=1.00, n_ring=18)

    res = run_momentum_space_namd(
        sys_namd,
        initial_state_indices=ring_idx,
        initial_ensemble_mode="incoherent",
        config=MomentumSpaceNAMDConfig(
            temperature_k=300.0,
            dt_fs=1.0,
            n_steps=2000,
            n_substeps=6,
            method="fssh_epc",
            decoherence="none",
            phonon_amplitude_mode="harmonic_zpe",
            n_phonon_trajectories=args.n_phonon_traj,
            n_sh_per_phonon=args.n_sh_per_phonon,
            enforce_detailed_balance=True,
            seed=42,
        ),
    )

    fig_path = args.output_dir / "graphene_fig1_reproduction.png"
    metrics = _plot_paper_fig1(
        res,
        epc_ml,
        e_dirac,
        prim_eq.reciprocal_lattice,
        k_pt,
        kp_pt,
        fig_path,
        f"{args.namd_kmesh}x{args.namd_kmesh}x1 Graphene (Zero-SCF Unsupervised ML-AD, FSSH-EPC, 300 K)",
    )
    metrics["total_wall_s"] = round(time.perf_counter() - t0, 2)
    with open(args.output_dir / "namd_k_summary.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[4/4 NAMD_k] Done: {metrics} -> {fig_path}")


if __name__ == "__main__":
    main()
