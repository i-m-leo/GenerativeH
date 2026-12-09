"""CLI & end-to-end training script for `GenerativeH` on periodic ABACUS / DeepH datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from generative_h.io.abacus import load_sample_auto
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import compute_band_structure, plot_band_comparison
from generative_h.train import TrainConfig, evaluate_samples, train_generative_h

# Enable x64 capability in JAX and full IEEE matmul precision so training defaults to
# strict float64 (protecting high-symmetry k-space band degeneracies such as Dirac cones),
# while optional float32 avoids TF32 mantissa truncation on Ampere/Hopper GPUs.
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def _default_dataset_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "data" / "graphene_abacus_16"
    if repo_candidate.exists():
        return repo_candidate
    return Path("data/graphene_abacus_16")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GenerativeH (SO(2)/O(2) Equivariant Hamiltonian Transformer) and plot bands."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_default_dataset_dir(),
        help="Path to dataset directory containing splits.json and ABACUS or DeepH-HDF5 subfolders.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float64", "float32"],
        default="float64",
        help="Training tensor precision: 'float64' (default, protects exact k-space degeneracies) or 'float32'.",
    )
    parser.add_argument("--activation-mode", choices=["strict", "s2"], default="strict")
    parser.add_argument("--c-model", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-hidden", type=int, default=48)
    parser.add_argument("--cutoff", type=float, default=8.7)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--lr", type=float, default=2.8e-3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/graphene_run"),
        help="Directory for band comparison plot, evaluation JSON, and trained Equinox checkpoint.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    dtype = jnp.float32 if args.dtype == "float32" else jnp.float64
    args.output_dir.mkdir(parents=True, exist_ok=True)

    devices = jax.devices()
    print(f"JAX backend: {jax.default_backend()} | devices: {devices} | train dtype: {args.dtype}")

    splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
    train_samples = [
        load_sample_auto(args.dataset_dir / name, cutoff=args.cutoff, dtype=dtype)
        for name in splits["train"]
    ]
    val_samples = [
        load_sample_auto(args.dataset_dir / name, cutoff=args.cutoff, dtype=dtype)
        for name in splits["val"]
    ]
    test_samples = [
        load_sample_auto(args.dataset_dir / name, cutoff=args.cutoff, dtype=dtype)
        for name in splits["test"]
    ]
    print(
        f"Loaded {len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test crystals."
    )

    # Infer species & orbital shells directly from the dataset
    first = train_samples[0]
    species_table = tuple(sorted(first.element_orbitals.keys()))
    shell_ls = first.element_orbitals[species_table[0]]
    lmax = 2 * max(shell_ls) + (1 if first.spinful else 0)

    model_cfg = GenerativeHConfig(
        shell_ls=shell_ls,
        species_table=species_table,
        lmax=lmax,
        c_model=args.c_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        cutoff=args.cutoff,
        activation_mode=args.activation_mode,
        spinful_soc=first.spinful,
    )
    model = GenerativeHModel(model_cfg, dtype=dtype, key=jax.random.PRNGKey(2026))

    all_leaves = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )
    frozen_cg = sum(
        t.size
        for proj in (model.head.onsite_ls0_even, model.head.offsite_ls0_even)
        for t in proj.cg_tensors
    )
    trainable_params = all_leaves - frozen_cg
    print(
        f"GenerativeHModel initialized (mode={args.activation_mode!r}, "
        f"lmax={lmax}, trainable_params={trainable_params:,})."
    )

    train_cfg = TrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        log_every=args.log_every,
    )
    trained_model, history = train_generative_h(model, train_samples, val_samples, train_cfg)

    ckpt_path = args.output_dir / "best_model.eqx"
    eqx.tree_serialise_leaves(ckpt_path, trained_model)

    test_metrics = evaluate_samples(trained_model, test_samples)
    eq_sample = test_samples[0]
    eq_metrics = evaluate_samples(trained_model, [eq_sample])

    pred_on_eq, pred_off_eq = trained_model(eq_sample.graph)
    dft_band = compute_band_structure(
        eq_sample.structure,
        eq_sample.graph,
        eq_sample.h_onsite,
        eq_sample.h_offsite,
        eq_sample.s_onsite,
        eq_sample.s_offsite,
        points_per_segment=61,
    )
    pred_band = compute_band_structure(
        eq_sample.structure,
        eq_sample.graph,
        np.asarray(pred_on_eq, dtype=np.float64),
        np.asarray(pred_off_eq, dtype=np.float64),
        eq_sample.s_onsite,
        eq_sample.s_offsite,
        points_per_segment=61,
    )

    band_mae_6_mev = float(
        np.mean(np.abs(pred_band.eigenvalues_ev[:, :6] - dft_band.eigenvalues_ev[:, :6])) * 1e3
    )
    k_pos = pred_band.tick_positions[2]
    k_idx = int(np.argmin(np.abs(pred_band.k_dist - k_pos)))
    dirac_gap_pred_mev = float(
        abs(pred_band.eigenvalues_ev[k_idx, 4] - pred_band.eigenvalues_ev[k_idx, 3]) * 1e3
    )

    plot_path = args.output_dir / "graphene_band_comparison.png"
    subtitle = (
        f"Held-out Equilibrium Graphene | H MAE: {eq_metrics.overall_mae_mev:.2f} meV "
        f"(On-site: {eq_metrics.onsite_mae_mev:.2f} meV, Off-site: {eq_metrics.offsite_mae_mev:.2f} meV) | "
        f"Valence+π* Band MAE: {band_mae_6_mev:.2f} meV"
    )
    plot_band_comparison(
        dft_band=dft_band,
        pred_band=pred_band,
        output_path=plot_path,
        title="Periodic Monolayer Graphene Band Structure: ABACUS DFT vs. GenerativeH",
        subtitle_metrics=subtitle,
    )

    summary = {
        "backend": jax.default_backend(),
        "dtype": args.dtype,
        "activation_mode": args.activation_mode,
        "trainable_params": trainable_params,
        "epochs": args.epochs,
        "test_overall_mae_mev": test_metrics.overall_mae_mev,
        "test_overall_rmse_mev": test_metrics.overall_rmse_mev,
        "equilibrium_h_mae_mev": eq_metrics.overall_mae_mev,
        "equilibrium_band_mae_6bands_mev": band_mae_6_mev,
        "equilibrium_dirac_splitting_mev": dirac_gap_pred_mev,
        "checkpoint": str(ckpt_path),
        "band_plot": str(plot_path),
        "history_tail": history[-3:],
    }
    metrics_path = args.output_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GenerativeH Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
