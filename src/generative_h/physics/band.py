"""Periodic Bloch Fourier transformation and generalized Hermitian eigensolver
`H(k) v_{nk} = E_{nk} S(k) v_{nk}` for crystal band structures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import Array
from scipy.linalg import eigh

from generative_h.graph import CrystalStructure, PeriodicCrystalGraph


@dataclass
class BandPathResult:
    """Computed periodic crystal band structure along a high-symmetry k-path."""

    k_frac: np.ndarray  # (N_k, 3) fractional k-coordinates
    k_dist: np.ndarray  # (N_k,) cumulative Cartesian k-path distance in A^-1 / (2*pi)
    tick_positions: np.ndarray  # (N_ticks,) k_dist positions of high-symmetry points
    tick_labels: list[str]  # (N_ticks,) high-symmetry symbols (e.g. ['Γ', 'M', 'K', 'Γ'])
    eigenvalues_ev: np.ndarray  # (N_k, N_bands) band energies in eV (shifted by fermi_energy_ev)
    fermi_energy_ev: float


def make_kpath(
    structure: CrystalStructure,
    high_sym_points: Sequence[tuple[str, Sequence[float]]],
    points_per_segment: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Generate fractional k-points and cumulative reciprocal distances along a path.

    Parameters
    ----------
    structure:
        Crystal structure providing `reciprocal_lattice` `[b1; b2; b3]`.
    high_sym_points:
        Ordered waypoints `[("Γ", (0, 0, 0)), ("M", (0.5, 0, 0)), ("K", (1/3, 1/3, 0)), ...]`.
    points_per_segment:
        Number of k-points sampled per segment.
    """
    if len(high_sym_points) < 2:
        raise ValueError("At least two high-symmetry k-points are required to form a path.")

    rlv = structure.reciprocal_lattice
    k_list: list[np.ndarray] = []
    k_dist_list: list[float] = []
    tick_positions: list[float] = [0.0]
    tick_labels: list[str] = [high_sym_points[0][0]]

    cum_dist = 0.0
    for seg_idx in range(len(high_sym_points) - 1):
        _, k_start_raw = high_sym_points[seg_idx]
        lbl_end, k_end_raw = high_sym_points[seg_idx + 1]
        k_start = np.asarray(k_start_raw, dtype=np.float64)
        k_end = np.asarray(k_end_raw, dtype=np.float64)

        include_start = seg_idx == 0
        t_vals = np.linspace(0.0, 1.0, points_per_segment)
        if not include_start:
            t_vals = t_vals[1:]

        prev_k = k_start
        for t in t_vals:
            curr_k = k_start + t * (k_end - k_start)
            dk_cart = (curr_k - prev_k) @ rlv
            cum_dist += float(np.linalg.norm(dk_cart)) / (2.0 * np.pi)
            k_list.append(curr_k)
            k_dist_list.append(cum_dist)
            prev_k = curr_k

        tick_positions.append(cum_dist)
        tick_labels.append(lbl_end)

    return (
        np.stack(k_list, axis=0),
        np.array(k_dist_list, dtype=np.float64),
        np.array(tick_positions, dtype=np.float64),
        tick_labels,
    )


def assemble_bloch_matrices(
    k_frac: np.ndarray,
    graph: PeriodicCrystalGraph,
    h_onsite: np.ndarray,
    h_offsite: np.ndarray,
    s_onsite: np.ndarray,
    s_offsite: np.ndarray,
    *,
    site_norbs: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble Bloch k-space matrices `(H(k), S(k))` for `k_frac` of shape `(N_k, 3)`.

    Uses the standard crystal Bloch convention:
        `H_{ia, jb}(k) = delta_{ij} H_{ii}(0) + sum_R exp(+i 2*pi k_frac . R) H_{ij}(R)`.
    Supports both uniform orbital counts and heterogeneous per-atom orbital counts (`site_norbs`).
    """
    n_real = int(np.sum(np.asarray(graph.node_mask)))
    e_mask = np.asarray(graph.edge_mask)
    src = np.asarray(graph.edge_src)[e_mask]
    dst = np.asarray(graph.edge_dst)[e_mask]
    shifts = np.asarray(graph.cell_shifts)[e_mask]

    h_on = np.asarray(h_onsite)[:n_real]
    s_on = np.asarray(s_onsite)[:n_real]
    h_off = np.asarray(h_offsite)[e_mask]
    s_off = np.asarray(s_offsite)[e_mask]

    d_orb = h_on.shape[-1]
    dims = [d_orb] * n_real if site_norbs is None else [int(x) for x in site_norbs[:n_real]]
    offsets = np.insert(np.cumsum(dims), 0, 0)
    n_tot = int(offsets[-1])
    n_k = k_frac.shape[0]

    hk_all = np.zeros((n_k, n_tot, n_tot), dtype=np.complex128)
    sk_all = np.zeros((n_k, n_tot, n_tot), dtype=np.complex128)

    # Place R = 0 on-site blocks along the block diagonal
    for ia in range(n_real):
        di = dims[ia]
        r0, r1 = int(offsets[ia]), int(offsets[ia + 1])
        hk_all[:, r0:r1, r0:r1] = h_on[ia, :di, :di][None, :, :]
        sk_all[:, r0:r1, r0:r1] = s_on[ia, :di, :di][None, :, :]

    # Vectorized Bloch phase accumulation over all (i, j) pairs
    phases = np.exp(2.0j * np.pi * (k_frac @ shifts.T))  # (N_k, E_real)
    for ia in range(n_real):
        di = dims[ia]
        r0, r1 = int(offsets[ia]), int(offsets[ia + 1])
        for ja in range(n_real):
            dj = dims[ja]
            c0, c1 = int(offsets[ja]), int(offsets[ja + 1])
            pair_sel = (src == ia) & (dst == ja)
            if not np.any(pair_sel):
                continue
            ph_sub = phases[:, pair_sel]  # (N_k, E_ij)
            hk_all[:, r0:r1, c0:c1] += np.einsum("ke,eab->kab", ph_sub, h_off[pair_sel, :di, :dj])
            sk_all[:, r0:r1, c0:c1] += np.einsum("ke,eab->kab", ph_sub, s_off[pair_sel, :di, :dj])

    # Enforce numerical Hermiticity at machine precision (1e-16) before eigh
    hk_all = 0.5 * (hk_all + np.conj(np.swapaxes(hk_all, -1, -2)))
    sk_all = 0.5 * (sk_all + np.conj(np.swapaxes(sk_all, -1, -2)))
    return hk_all, sk_all


def compute_band_structure(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    h_onsite: np.ndarray | Array,
    h_offsite: np.ndarray | Array,
    s_onsite: np.ndarray | Array,
    s_offsite: np.ndarray | Array,
    *,
    high_sym_points: Sequence[tuple[str, Sequence[float]]] = (
        ("Γ", (0.0, 0.0, 0.0)),
        ("M", (0.5, 0.0, 0.0)),
        ("K", (1.0 / 3.0, 1.0 / 3.0, 0.0)),
        ("Γ", (0.0, 0.0, 0.0)),
    ),
    points_per_segment: int = 60,
    fermi_energy_ev: float | None = None,
    site_norbs: Sequence[int] | None = None,
) -> BandPathResult:
    """Solve `H(k) v_{nk} = E_{nk} S(k) v_{nk}` along a high-symmetry crystal k-path."""
    k_frac, k_dist, tick_pos, tick_lbls = make_kpath(
        structure, high_sym_points, points_per_segment=points_per_segment
    )
    hk_all, sk_all = assemble_bloch_matrices(
        k_frac,
        graph,
        np.asarray(h_onsite),
        np.asarray(h_offsite),
        np.asarray(s_onsite),
        np.asarray(s_offsite),
        site_norbs=site_norbs,
    )

    e_fermi = structure.fermi_energy_ev if fermi_energy_ev is None else float(fermi_energy_ev)
    n_k, n_tot, _ = hk_all.shape
    eigvals = np.zeros((n_k, n_tot), dtype=np.float64)
    for ik in range(n_k):
        eigvals[ik] = eigh(hk_all[ik], sk_all[ik], eigvals_only=True) - e_fermi

    return BandPathResult(
        k_frac=k_frac,
        k_dist=k_dist,
        tick_positions=tick_pos,
        tick_labels=tick_lbls,
        eigenvalues_ev=eigvals,
        fermi_energy_ev=e_fermi,
    )


def solve_bloch_bands_jax(hk: Array, sk: Array) -> Array:
    """Differentiable JAX generalized Hermitian eigensolver via Cholesky whitening.

    Solves `H(k) v = E(k) S(k) v` for batched `(N_k, M, M)` Hermitian matrices with positive-
    definite overlap `S(k) = L L^dagger` by transforming to `L^{-1} H(k) L^{-dagger}`,
    enabling end-to-end band-resolved automatic differentiation (Sun Minghui Thesis Ch. 3-4).
    """

    def _solve_single(h_mat: Array, s_mat: Array) -> Array:
        chol = jnp.linalg.cholesky(s_mat)
        # L^{-1} H
        lhs = jax.scipy.linalg.solve_triangular(chol, h_mat, lower=True)
        # (L^{-1} H) L^{-dagger} = (L^{-1} (L^{-1} H)^dagger)^dagger
        h_ortho = jax.scipy.linalg.solve_triangular(chol, jnp.conj(lhs.T), lower=True)
        h_ortho = 0.5 * (h_ortho + jnp.conj(h_ortho.T))
        return jnp.linalg.eigvalsh(h_ortho)

    return jax.vmap(_solve_single)(hk, sk)


def plot_band_comparison(
    dft_band: BandPathResult,
    pred_band: BandPathResult,
    output_path: str | Path,
    *,
    energy_window: tuple[float, float] = (-20.0, 12.0),
    dirac_zoom_window: tuple[float, float] = (-3.5, 3.5),
    title: str = "Periodic Monolayer Graphene Band Structure: ABACUS DFT vs. GenerativeH",
    subtitle_metrics: str = "",
) -> Path:
    """Render a publication-grade two-panel band comparison (full spectrum + Dirac cone zoom)."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#2C3539",
            "axes.linewidth": 1.0,
        }
    )
    fig, (ax_main, ax_zoom) = plt.subplots(
        1, 2, figsize=(12.2, 5.4), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    dft_color = "#1B365D"  # Deep Navy for ABACUS DFT reference
    pred_color = "#E05A47"  # Warm Vermilion dashed for GenerativeH prediction

    for ax in (ax_main, ax_zoom):
        ax.set_facecolor("#FAFBFD")
        ax.axhline(0.0, color="#7A869A", linestyle=":", linewidth=1.0, zorder=1)
        for xpos in dft_band.tick_positions[1:-1]:
            ax.axvline(xpos, color="#D5DCE6", linestyle="-", linewidth=0.9, zorder=1)

        n_bands = dft_band.eigenvalues_ev.shape[1]
        for ib in range(n_bands):
            lbl_dft = "ABACUS v3.10 DFT (2s2p1d)" if ib == 0 else None
            lbl_pred = "GenerativeH Prediction" if ib == 0 else None
            ax.plot(
                dft_band.k_dist,
                dft_band.eigenvalues_ev[:, ib],
                color=dft_color,
                linewidth=1.9,
                alpha=0.92,
                label=lbl_dft,
                zorder=2,
            )
            ax.plot(
                pred_band.k_dist,
                pred_band.eigenvalues_ev[:, ib],
                color=pred_color,
                linestyle="--",
                linewidth=1.6,
                dashes=(3.5, 2.2),
                label=lbl_pred,
                zorder=3,
            )

        ax.set_xlim(dft_band.k_dist[0], dft_band.k_dist[-1])
        ax.set_xticks(dft_band.tick_positions)
        ax.set_xticklabels(dft_band.tick_labels, fontsize=11, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10)

    ax_main.set_ylim(*energy_window)
    ax_main.set_ylabel(r"Energy $E - E_{\mathrm{F}}$ (eV)", fontsize=11, fontweight="bold")
    ax_main.set_title(
        "Full Valence & Low-Energy Conduction Bands", fontsize=11.5, fontweight="bold", pad=8
    )
    ax_main.legend(
        loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D5DCE6", fontsize=9.5
    )

    # Zoom panel centered around the K-point Dirac cone!
    k_idx_tick = dft_band.tick_labels.index("K") if "K" in dft_band.tick_labels else 2
    k_pos = dft_band.tick_positions[k_idx_tick]
    span = 0.24 * (dft_band.k_dist[-1] - dft_band.k_dist[0])
    ax_zoom.set_xlim(max(0.0, k_pos - span), min(dft_band.k_dist[-1], k_pos + span))
    ax_zoom.set_ylim(*dirac_zoom_window)
    ax_zoom.set_ylabel(r"Energy $E - E_{\mathrm{F}}$ (eV)", fontsize=10.5)
    ax_zoom.set_title(
        r"Dirac Cone Zoom Around $K = (\frac{1}{3}, \frac{1}{3}, 0)$",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )

    # Annotate exact Dirac-point gap at K
    k_sample_idx = int(np.argmin(np.abs(pred_band.k_dist - k_pos)))
    pred_dirac_gap_mev = (
        abs(pred_band.eigenvalues_ev[k_sample_idx, 4] - pred_band.eigenvalues_ev[k_sample_idx, 3])
        * 1e3
    )
    ax_zoom.annotate(
        f"Dirac point $K$\nPredicted splitting: {pred_dirac_gap_mev:.4f} meV",
        xy=(k_pos, pred_band.eigenvalues_ev[k_sample_idx, 3]),
        xytext=(k_pos - 0.82 * span, dirac_zoom_window[1] * 0.62),
        fontsize=9.2,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFFFFF",
            "edgecolor": "#1B365D",
            "alpha": 0.94,
        },
        arrowprops={"arrowstyle": "->", "color": "#1B365D", "lw": 1.1},
    )

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    if subtitle_metrics:
        fig.text(0.5, 0.915, subtitle_metrics, ha="center", fontsize=10.0, color="#3E4C59")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    else:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))

    fig.savefig(out_file, dpi=240)
    plt.close(fig)
    return out_file
