"""Example & benchmark script: Physics-informed unsupervised Kohn-Sham DFT training of
`GenerativeHModel` on `data/graphene_abacus_16` using the pure-JAX periodic NAO DFT engine.

Supports:
  1. Explicit `--backend {dense,otf}` selection (`dense` default preserved for backward compatibility),
  2. Pure from-scratch 100% label-free training (`--regime scratch`, zero DFT `H` labels used),
  3. Unsupervised fine-tuning from a checkpoint or low-data warm-start (`--regime finetune`),
  4. Dynamic mask-based node/edge statistics (`node_mask` / `edge_mask`) with zero hardcoded
     2-atom or 180-edge assumptions (`R1`), and
  5. `--dry-run` pre-flight validation (`T4`).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from generative_h.dft import (
    OTFBlockConfig,
    StaticCacheConfig,
    UnsupervisedDFTConfig,
    UnsupervisedLossMode,
    build_periodic_ks_contexts,
    evaluate_against_oracle_samples,
    format_dry_run_report,
    inspect_streaming_dataset_dry_run,
    parse_abacus_orb,
    parse_upf_v2,
    run_nao_scf,
    train_unsupervised_dft,
    validate_dft_backend_options,
)
from generative_h.io.abacus import load_deeph_hdf5
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import (
    BandPathResult,
    assemble_bloch_matrices,
    compute_band_structure,
    plot_band_comparison,
)
from generative_h.train import TrainConfig, train_generative_h

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unsupervised Differentiable NAO-DFT Training for GenerativeH on Graphene"
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("data/graphene_abacus_16"))
    p.add_argument("--orb-path", type=Path, default=Path("data/pp_orb/C_gga_8au_100Ry_2s2p1d.orb"))
    p.add_argument("--upf-path", type=Path, default=Path("data/pp_orb/C_ONCV_PBE-1.0.upf"))
    p.add_argument(
        "--backend",
        choices=("dense", "otf"),
        default="dense",
        help="DFT grid orbital evaluation backend ('dense' default, or 'otf' block-wise on-the-fly).",
    )
    p.add_argument("--target-block-points", type=int, default=1024)
    p.add_argument("--dry-run", action="store_true", help="Validate splits/buckets and exit cleanly.")
    p.add_argument(
        "--loss-mode",
        choices=("generalized_variational", "full_scf_residual", "both"),
        default="generalized_variational",
    )
    p.add_argument(
        "--regime",
        choices=("scratch", "finetune", "both"),
        default="both",
        help="Run from-scratch label-free training, pretrained fine-tuning, or both.",
    )
    p.add_argument(
        "--include-supercells",
        action="store_true",
        help="Include supercells in addition to primitive cells.",
    )
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--finetune-epochs", type=int, default=120)
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional existing `.eqx` checkpoint for unsupervised fine-tuning.",
    )
    p.add_argument("--pretrain-train-subset", type=int, default=2)
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--ecut-rho-ry", type=float, default=140.0)
    p.add_argument("--kmesh", type=int, nargs=3, default=(12, 12, 1))
    p.add_argument("--smearing-ev", type=float, default=0.03)

    p.add_argument("--activation-mode", choices=("strict", "s2"), default="strict")
    p.add_argument("--c-model", type=int, default=36)
    p.add_argument(
        "--channels-by-l",
        type=str,
        default=None,
        help="Comma-separated channel widths for l=0..4 (e.g. '64,32,16,8,4' or '128,64,32,16,8').",
    )
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=64)
    p.add_argument("--radial-dim", type=int, default=48)
    p.add_argument("--num-radial-basis", type=int, default=24)

    p.add_argument("--learning-rate", type=float, default=1.8e-3)
    p.add_argument("--finetune-lr", type=float, default=3.5e-4)
    p.add_argument("--variational-weight", type=float, default=0.03)
    p.add_argument("--fock-weight", type=float, default=1.0)
    p.add_argument("--ortho-kspace-weight", type=float, default=0.25)
    p.add_argument("--lowdin-reg-eps", type=float, default=0.25)
    p.add_argument("--project-constant-shift", action="store_true")
    p.add_argument("--inner-steps", type=int, default=6)
    p.add_argument("--target-mix-beta", type=float, default=0.6)
    p.add_argument("--onsite-loss-weight", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/unsupervised_graphene"))
    return p


def _eval_band_and_dirac_metrics(
    model: GenerativeHModel,
    test_ctx,
    test_eq,
    dft_band: BandPathResult,
) -> tuple[BandPathResult, float, float, float]:
    """Return `(pred_band, valence_band_mae_mev, low_energy_band_mae_mev, dirac_gap_mev)` via masks."""
    pred_on_eq, pred_off_eq = model(test_ctx.graph)
    node_mask = np.asarray(test_ctx.graph.node_mask, dtype=bool)
    edge_mask = np.asarray(test_ctx.graph.edge_mask, dtype=bool)
    n_at = int(np.sum(node_mask))

    p_on_np = np.asarray(pred_on_eq)[node_mask]
    p_off_np = np.asarray(pred_off_eq)[edge_mask]
    s_on_np = np.asarray(test_ctx.s_onsite)[node_mask]
    s_off_np = np.asarray(test_ctx.s_offsite)[edge_mask]

    k_dirac = np.array([[1.0 / 3.0, 1.0 / 3.0, 0.0]])
    hk_k, sk_k = assemble_bloch_matrices(
        k_dirac, test_eq.graph, p_on_np, p_off_np, s_on_np, s_off_np
    )
    ev_k = eigh(hk_k[0], sk_k[0], eigvals_only=True)
    occ_idx = 2 * n_at - 1
    ef_pred = float(0.5 * (ev_k[occ_idx] + ev_k[occ_idx + 1]))
    dirac_gap_mev = float(abs(ev_k[occ_idx + 1] - ev_k[occ_idx]) * 1e3)

    pred_band = compute_band_structure(
        test_eq.structure,
        test_eq.graph,
        p_on_np,
        p_off_np,
        s_on_np,
        s_off_np,
        fermi_energy_ev=ef_pred,
    )
    n_val = 2 * n_at
    val_mae_mev = float(
        np.mean(np.abs(pred_band.eigenvalues_ev[:, :n_val] - dft_band.eigenvalues_ev[:, :n_val]))
        * 1e3
    )
    n_low = min(pred_band.eigenvalues_ev.shape[1], n_val + max(2, n_at))
    low_mae_mev = float(
        np.mean(np.abs(pred_band.eigenvalues_ev[:, :n_low] - dft_band.eigenvalues_ev[:, :n_low]))
        * 1e3
    )
    return pred_band, val_mae_mev, low_mae_mev, dirac_gap_mev


def _render_four_panel_summary(
    dft_band: BandPathResult,
    scratch_band: BandPathResult | None,
    scratch_label: str,
    finetune_band: BandPathResult | None,
    finetune_label: str,
    summary_report: dict,
    n_real_atoms: int,
    out_path: Path,
) -> Path:
    """Render a publication-grade 3-panel summary figure (Full Bands, Dirac Cone Zoom, Matrix vs Band MAE)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#2C3539",
            "axes.linewidth": 1.0,
        }
    )
    fig, (ax_full, ax_zoom, ax_bar) = plt.subplots(
        1, 3, figsize=(15.5, 5.3), dpi=240, gridspec_kw={"width_ratios": [1.28, 1.02, 1.05]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    c_dft = "#1B365D"
    c_scr = "#00897B"
    c_ft = "#E05A47"

    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("#FAFBFD")
        ax.axhline(0.0, color="#7A869A", linestyle=":", linewidth=1.0, zorder=1)
        for xpos in dft_band.tick_positions[1:-1]:
            ax.axvline(xpos, color="#D5DCE6", linestyle="-", linewidth=0.9, zorder=1)

        n_bands = dft_band.eigenvalues_ev.shape[1]
        for ib in range(n_bands):
            ax.plot(
                dft_band.k_dist,
                dft_band.eigenvalues_ev[:, ib],
                color=c_dft,
                linewidth=2.0,
                alpha=0.92,
                label="ABACUS v3.10 DFT (2s2p1d)" if ib == 0 else None,
                zorder=2,
            )
            if scratch_band is not None:
                ax.plot(
                    scratch_band.k_dist,
                    scratch_band.eigenvalues_ev[:, ib],
                    color=c_scr,
                    linestyle="-.",
                    linewidth=1.55,
                    label=scratch_label if ib == 0 else None,
                    zorder=3,
                )
            if finetune_band is not None:
                ax.plot(
                    finetune_band.k_dist,
                    finetune_band.eigenvalues_ev[:, ib],
                    color=c_ft,
                    linestyle="--",
                    linewidth=1.55,
                    dashes=(3.4, 2.0),
                    label=finetune_label if ib == 0 else None,
                    zorder=4,
                )

        ax.set_xlim(dft_band.k_dist[0], dft_band.k_dist[-1])
        ax.set_xticks(dft_band.tick_positions)
        ax.set_xticklabels(dft_band.tick_labels, fontsize=10.5, fontweight="bold")

    ax_full.set_ylim(-20.0, 12.0)
    ax_full.set_ylabel(r"Energy $E - E_{\mathrm{F}}$ (eV)", fontsize=11, fontweight="bold")
    ax_full.set_title("Monolayer Graphene Band Structure", fontsize=11.5, fontweight="bold", pad=8)
    ax_full.legend(
        loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D5DCE6", fontsize=8.5
    )

    k_idx = dft_band.tick_labels.index("K") if "K" in dft_band.tick_labels else 2
    k_pos = dft_band.tick_positions[k_idx]
    span = 0.22 * (dft_band.k_dist[-1] - dft_band.k_dist[0])
    ax_zoom.set_xlim(max(0.0, k_pos - span), min(dft_band.k_dist[-1], k_pos + span))
    ax_zoom.set_ylim(-3.4, 3.4)
    ax_zoom.set_ylabel(r"Energy $E - E_{\mathrm{F}}$ (eV)", fontsize=10.5)
    ax_zoom.set_title(
        r"Dirac Cone Zoom at $K = (\frac{1}{3}, \frac{1}{3}, 0)$",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )

    occ_idx = 2 * n_real_atoms - 1
    ann_lines = ["$K$-point Dirac splitting:"]
    if scratch_band is not None:
        k_s = int(np.argmin(np.abs(scratch_band.k_dist - k_pos)))
        g_s = (
            abs(
                scratch_band.eigenvalues_ev[k_s, occ_idx + 1]
                - scratch_band.eigenvalues_ev[k_s, occ_idx]
            )
            * 1e3
        )
        ann_lines.append(f"• Scratch (0 labels): {g_s:.4f} meV")
    if finetune_band is not None:
        k_f = int(np.argmin(np.abs(finetune_band.k_dist - k_pos)))
        g_f = (
            abs(
                finetune_band.eigenvalues_ev[k_f, occ_idx + 1]
                - finetune_band.eigenvalues_ev[k_f, occ_idx]
            )
            * 1e3
        )
        ann_lines.append(f"• Fine-Tuned: {g_f:.4f} meV")

    ax_zoom.text(
        0.04,
        0.95,
        "\n".join(ann_lines),
        transform=ax_zoom.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFFFFF",
            "edgecolor": "#1B365D",
            "alpha": 0.94,
        },
    )

    ax_bar.set_facecolor("#FAFBFD")
    bar_specs = [
        ("Scratch\nGen-Var", "scratch_generalized_variational"),
        ("Scratch\nFull-SCF", "scratch_full_scf_residual"),
        ("2-Shot\nPretrain", "few_shot_supervised_baseline"),
        ("Fine-Tune\nGen-Var", "finetune_generalized_variational"),
        ("Fine-Tune\nFull-SCF", "finetune_full_scf_residual"),
    ]
    labels, mat_vals, band_vals = [], [], []
    for lbl, key in bar_specs:
        if key not in summary_report:
            continue
        entry = summary_report[key]
        labels.append(lbl)
        mat_vals.append(float(entry["test_abacus_overall_mae_mev"]))
        band_vals.append(float(entry["test_low_energy_band_mae_mev"]))

    x_pos = np.arange(len(labels))
    w = 0.36
    b1 = ax_bar.bar(
        x_pos - w / 2,
        mat_vals,
        width=w,
        color="#2B5B84",
        edgecolor="#1B365D",
        linewidth=0.8,
        label="Matrix MAE (meV)",
    )
    b2 = ax_bar.bar(
        x_pos + w / 2,
        band_vals,
        width=w,
        color="#E05A47",
        edgecolor="#8E2B1E",
        linewidth=0.8,
        label="Band Spectrum MAE (meV)",
    )
    ax_bar.set_yscale("log")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=8.2, fontweight="bold")
    ax_bar.set_ylabel("Error vs. ABACUS DFT (meV, log scale)", fontsize=10.0, fontweight="bold")
    ax_bar.set_title("Matrix vs. Band MAE (Ghost-State Filter)", fontsize=11.5, fontweight="bold", pad=8)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.45, color="#B0BEC5")
    ax_bar.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#D5DCE6", fontsize=8.2
    )
    all_v = mat_vals + band_vals
    if all_v:
        ax_bar.set_ylim(min(all_v) * 0.45, max(all_v) * 4.5)
    for rect, v in [*zip(b1, mat_vals, strict=True), *zip(b2, band_vals, strict=True)]:
        lbl_txt = f"{v / 1e3:.0f}k" if v >= 9999.0 else (f"{v:.0f}" if v >= 100.0 else f"{v:.2f}")
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            v * 1.12,
            lbl_txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1F2933",
        )

    fig.suptitle(
        "Pure-JAX Differentiable NAO-DFT × GenerativeH: Unsupervised Monolayer Graphene Benchmark",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    orb = parse_abacus_orb(args.orb_path)
    upf = parse_upf_v2(args.upf_path)
    basis_map = {6: orb}
    upf_map = {6: upf}

    modes: list[UnsupervisedLossMode] = (
        ["generalized_variational", "full_scf_residual"]
        if args.loss_mode == "both"
        else [args.loss_mode]  # type: ignore[list-item]
    )
    for m_check in modes:
        validate_dft_backend_options(
            args.backend, xc_functional="PBE", loss_mode=m_check, dtype=jnp.float64
        )

    otf_bcfg = OTFBlockConfig(target_block_points=args.target_block_points)
    if args.dry_run:
        summary = inspect_streaming_dataset_dry_run(
            args.dataset_dir,
            basis_map,
            upf_map,
            backend=args.backend,
            loss_mode=modes[0],
            xc_functional="PBE",
            cutoff_angstrom=8.7,
            ecut_rho_ry=args.ecut_rho_ry,
            kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
            reference_lattice_norms_angstrom=(2.46, 2.46, 15.0),
            otf_block_config=otf_bcfg,
            static_cache_config=StaticCacheConfig(),
        )
        print(format_dry_run_report(summary), flush=True)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"JAX backend: {jax.default_backend()} | devices: {jax.devices()} | DFT backend: {args.backend}",
        flush=True,
    )

    summary_file = args.output_dir / "benchmark_summary.json"
    summary_report: dict[str, dict] = (
        json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    )

    splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
    all_train = [load_deeph_hdf5(args.dataset_dir / name, cutoff=8.7) for name in splits["train"]]
    val_samples = [load_deeph_hdf5(args.dataset_dir / name, cutoff=8.7) for name in splits["val"]]
    test_eq = load_deeph_hdf5(args.dataset_dir / splits["test"][0], cutoff=8.7)
    test_rot = load_deeph_hdf5(args.dataset_dir / splits["test"][1], cutoff=8.7)

    min_train_atoms = min(s.structure.num_atoms for s in all_train)
    train_pool = (
        all_train
        if args.include_supercells
        else [s for s in all_train if s.structure.num_atoms == min_train_atoms]
    )

    print(
        f"=== 1. Building Pure-JAX Periodic NAO KS Contexts (backend={args.backend}, "
        f"N_train={len(train_pool)}, ecut_rho={args.ecut_rho_ry} Ry, kmesh={tuple(args.kmesh)}) ===",
        flush=True,
    )
    all_items = [
        (s.name, s.structure, s.graph)
        for s in [*train_pool, *val_samples, test_eq, test_rot]
    ]
    all_ctxs = build_periodic_ks_contexts(
        all_items,
        basis_map,
        upf_map,
        cutoff_angstrom=8.7,
        ecut_rho_ry=args.ecut_rho_ry,
        base_kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        reference_lattice_norms_angstrom=(2.46, 2.46, 15.0),
        backend=args.backend,
        otf_block_config=otf_bcfg,
    )
    n_tr = len(train_pool)
    n_va = len(val_samples)
    train_ctxs = all_ctxs[:n_tr]
    val_ctxs = all_ctxs[n_tr : n_tr + n_va]
    test_ctx = all_ctxs[-2]
    test_rot_ctx = all_ctxs[-1]

    scf_eq = run_nao_scf(test_ctx, basis_map, upf_map, smearing_ev=0.02, tol_fock_ev=1e-4)
    eq_node_mask = np.asarray(test_ctx.graph.node_mask, dtype=bool)
    eq_edge_mask = np.asarray(test_ctx.graph.edge_mask, dtype=bool)
    diff_on = np.abs(scf_eq.h_onsite_ev[eq_node_mask] - test_eq.h_onsite).ravel()
    diff_off = np.abs(scf_eq.h_offsite_ev[eq_edge_mask] - test_eq.h_offsite).ravel()
    scf_on_mae = float(np.mean(diff_on) * 1e3)
    scf_off_mae = float(np.mean(diff_off) * 1e3)
    scf_all_mae = float(np.mean(np.concatenate([diff_on, diff_off])) * 1e3)
    print(
        f"Standalone JAX-NAO-DFT SCF on {test_eq.name}: converged={scf_eq.converged} ({scf_eq.iterations} iters), "
        f"E_tot={scf_eq.total_energy_ev:.6f} eV | vs ABACUS Overall MAE={scf_all_mae:.3f} meV "
        f"(Onsite={scf_on_mae:.3f} meV, Offsite={scf_off_mae:.3f} meV)",
        flush=True,
    )
    summary_report["standalone_jax_nao_scf"] = {
        "backend": args.backend,
        "converged": scf_eq.converged,
        "iterations": scf_eq.iterations,
        "total_energy_ev": scf_eq.total_energy_ev,
        "abacus_overall_mae_mev": scf_all_mae,
        "abacus_onsite_mae_mev": scf_on_mae,
        "abacus_offsite_mae_mev": scf_off_mae,
    }

    s_on_np = np.asarray(test_ctx.s_onsite)[eq_node_mask]
    s_off_np = np.asarray(test_ctx.s_offsite)[eq_edge_mask]
    dft_band = compute_band_structure(
        test_eq.structure,
        test_eq.graph,
        test_eq.h_onsite,
        test_eq.h_offsite,
        s_on_np,
        s_off_np,
    )

    val_oracle = [
        (c.graph, s.h_onsite, s.h_offsite) for c, s in zip(val_ctxs, val_samples, strict=True)
    ]
    test_oracle = [(test_ctx.graph, test_eq.h_onsite, test_eq.h_offsite)]
    test_rot_oracle = [(test_rot_ctx.graph, test_rot.h_onsite, test_rot.h_offsite)]

    channels_tuple = (
        tuple(int(x.strip()) for x in args.channels_by_l.split(",") if x.strip())
        if args.channels_by_l
        else None
    )
    m_cfg = GenerativeHConfig(
        shell_ls=orb.shell_ls,
        species_table=(6,),
        lmax=4,
        c_model=args.c_model,
        channels_by_l=channels_tuple,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        radial_dim=args.radial_dim,
        num_radial_basis=args.num_radial_basis,
        activation_mode=args.activation_mode,
        cutoff=8.7,
    )

    def _record_eval(tag: str, model_eval: GenerativeHModel, hist_list=None) -> None:
        on_m, off_m, all_m = evaluate_against_oracle_samples(model_eval, test_oracle)
        _, _, aligned_m = evaluate_against_oracle_samples(
            model_eval, test_oracle, align_constant_potential_shift=(s_on_np, s_off_np)
        )
        _, _, rot_m = evaluate_against_oracle_samples(model_eval, test_rot_oracle)
        p_band, val_mae, low_mae, d_gap = _eval_band_and_dirac_metrics(
            model_eval, test_ctx, test_eq, dft_band
        )
        plot_band_comparison(
            dft_band,
            p_band,
            args.output_dir / f"bands_{tag}.png",
            subtitle_metrics=(
                f"{tag} | Matrix MAE: {all_m:.2f} meV (Aligned {aligned_m:.2f}) | "
                f"Valence Band MAE: {val_mae:.2f} meV | K-Dirac Gap: {d_gap:.4f} meV"
            ),
        )
        print(
            f"-> [{tag}] Test Equilibrium Matrix MAE = {all_m:.3f} meV (Aligned={aligned_m:.3f}, "
            f"on={on_m:.2f}, off={off_m:.2f}) | Rotated3D MAE = {rot_m:.3f} meV | "
            f"Valence Band MAE = {val_mae:.2f} meV | Low Band MAE = {low_mae:.2f} meV | "
            f"Dirac gap = {d_gap:.4f} meV",
            flush=True,
        )
        rec = {
            "test_abacus_overall_mae_mev": all_m,
            "test_abacus_aligned_mae_mev": aligned_m,
            "test_abacus_onsite_mae_mev": on_m,
            "test_abacus_offsite_mae_mev": off_m,
            "test_rotated3d_overall_mae_mev": rot_m,
            "test_valence4_band_mae_mev": val_mae,
            "test_low_energy_band_mae_mev": low_mae,
            "test_dirac_gap_mev": d_gap,
        }
        if hist_list:
            rec["initial_scf_residual_mae_mev"] = hist_list[0].scf_overall_mae_mev
            rec["final_scf_residual_mae_mev"] = hist_list[-1].scf_overall_mae_mev
            rec["final_lowdin_bloch_rms_mev"] = hist_list[-1].ortho_kspace_mae_mev
            rec["final_energy_ev_per_atom"] = hist_list[-1].mean_total_energy_ev_per_atom
        summary_report[tag] = rec
        summary_file.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")

    if args.regime in ("scratch", "both"):
        for l_mode in modes:
            print(f"\n=== 2A. From-Scratch 100% Label-Free Training ({l_mode}) ===", flush=True)
            init_m = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(42))
            ckpt_p = args.output_dir / f"scratch_{l_mode}.eqx"
            u_cfg = UnsupervisedDFTConfig(
                loss_mode=l_mode,
                smearing_ev=args.smearing_ev,
                variational_weight=args.variational_weight,
                fock_weight=args.fock_weight,
                ortho_kspace_weight=args.ortho_kspace_weight,
                lowdin_reg_eps=args.lowdin_reg_eps,
                project_constant_shift=args.project_constant_shift,
                inner_steps=args.inner_steps,
                target_mix_beta=args.target_mix_beta,
                onsite_loss_weight=args.onsite_loss_weight,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                init_from_atomic_fock=True,
                checkpoint_path=ckpt_p,
                log_every=args.log_every,
            )
            trained_m, hist = train_unsupervised_dft(
                init_m, train_ctxs, basis_map, upf_map, u_cfg, val_oracle=val_oracle
            )
            _record_eval(f"scratch_{l_mode}", trained_m, hist)
            gc.collect()
            jax.clear_caches()

    if args.regime in ("finetune", "both"):
        tmpl = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(108))
        if args.init_checkpoint is not None:
            print(f"\n=== 2B. Loading Pretrained Checkpoint {args.init_checkpoint} ===", flush=True)
            pre_m = eqx.tree_deserialise_leaves(args.init_checkpoint, tmpl)
        else:
            print(
                f"\n=== 2B. Few-Shot Supervised Pretraining ({args.pretrain_train_subset} structures) -> Unsupervised Fine-Tuning ===",
                flush=True,
            )
            train_prim_only = [s for s in all_train if s.structure.num_atoms == min_train_atoms]
            sup_cfg = TrainConfig(
                epochs=args.pretrain_epochs,
                batch_size=1,
                learning_rate=2.8e-3,
                onsite_loss_weight=1.0,
                log_every=max(1, args.pretrain_epochs // 4),
            )
            pre_m, _ = train_generative_h(
                tmpl, train_prim_only[: args.pretrain_train_subset], val_samples, sup_cfg
            )
            eqx.tree_serialise_leaves(args.output_dir / "pretrained_few_shot.eqx", pre_m)
        _record_eval("few_shot_supervised_baseline", pre_m)
        gc.collect()
        jax.clear_caches()

        for l_mode in modes:
            print(
                f"\n--- Unsupervised Fine-Tuning on {len(train_ctxs)} Unlabeled Structures ({l_mode}) ---",
                flush=True,
            )
            ckpt_p = args.output_dir / f"finetune_{l_mode}.eqx"
            ft_cfg = UnsupervisedDFTConfig(
                loss_mode=l_mode,
                smearing_ev=args.smearing_ev,
                variational_weight=args.variational_weight,
                fock_weight=args.fock_weight,
                ortho_kspace_weight=args.ortho_kspace_weight,
                lowdin_reg_eps=args.lowdin_reg_eps,
                project_constant_shift=args.project_constant_shift,
                inner_steps=args.inner_steps,
                target_mix_beta=args.target_mix_beta,
                onsite_loss_weight=args.onsite_loss_weight,
                epochs=args.finetune_epochs,
                learning_rate=args.finetune_lr,
                init_from_atomic_fock=False,
                checkpoint_path=ckpt_p,
                log_every=args.log_every,
            )
            ft_m, ft_hist = train_unsupervised_dft(
                pre_m, train_ctxs, basis_map, upf_map, ft_cfg, val_oracle=val_oracle
            )
            _record_eval(f"finetune_{l_mode}", ft_m, ft_hist)
            gc.collect()
            jax.clear_caches()

    template_m = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(0))
    best_scr_band: BandPathResult | None = None
    best_scr_lbl = ""
    best_scr_bmae = float("inf")
    for l_mode in ("generalized_variational", "full_scf_residual"):
        cp = args.output_dir / f"scratch_{l_mode}.eqx"
        key = f"scratch_{l_mode}"
        if cp.exists() and key in summary_report:
            bmae = float(summary_report[key]["test_low_energy_band_mae_mev"])
            mae = float(summary_report[key]["test_abacus_overall_mae_mev"])
            if bmae < best_scr_bmae:
                best_scr_bmae = bmae
                loaded_m = eqx.tree_deserialise_leaves(cp, template_m)
                best_scr_band, _, _, _ = _eval_band_and_dirac_metrics(
                    loaded_m, test_ctx, test_eq, dft_band
                )
                short_m = "Gen-Var" if l_mode == "generalized_variational" else "Full-SCF"
                best_scr_lbl = f"Scratch 0-Label ({short_m}: {mae:.2f} meV)"

    best_ft_band: BandPathResult | None = None
    best_ft_lbl = ""
    best_ft_bmae = float("inf")
    for l_mode in ("generalized_variational", "full_scf_residual"):
        cp = args.output_dir / f"finetune_{l_mode}.eqx"
        key = f"finetune_{l_mode}"
        if cp.exists() and key in summary_report:
            bmae = float(summary_report[key]["test_low_energy_band_mae_mev"])
            mae = float(summary_report[key]["test_abacus_overall_mae_mev"])
            if bmae < best_ft_bmae:
                best_ft_bmae = bmae
                loaded_m = eqx.tree_deserialise_leaves(cp, template_m)
                best_ft_band, _, _, _ = _eval_band_and_dirac_metrics(
                    loaded_m, test_ctx, test_eq, dft_band
                )
                short_m = "Gen-Var" if l_mode == "generalized_variational" else "Full-SCF"
                best_ft_lbl = f"Fine-Tuned ({short_m}: {mae:.2f} meV, Band {bmae:.1f} meV)"

    fig_p = _render_four_panel_summary(
        dft_band,
        best_scr_band,
        best_scr_lbl,
        best_ft_band,
        best_ft_lbl,
        summary_report,
        int(np.sum(eq_node_mask)),
        args.output_dir / "unsupervised_graphene_bands.png",
    )
    summary_report["band_figure"] = str(fig_p)
    summary_file.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary & figure to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
