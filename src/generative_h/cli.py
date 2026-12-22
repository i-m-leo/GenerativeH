"""CLI & end-to-end training script for `GenerativeH` on periodic ABACUS / DeepH datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from generative_h.io.abacus import AbacusSample, load_sample_auto
from generative_h.io.openmx import (
    openmx_species_cutoffs_angstrom,
    recommended_openmx_cutoff,
)
from generative_h.io.shards import ShardedHamiltonianDataset
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import compute_band_structure, plot_band_comparison
from generative_h.train import (
    TrainConfig,
    compute_shape_buckets,
    evaluate_samples,
    evaluate_species_pairs,
    load_model_checkpoint,
    predict_sample,
    save_model_checkpoint,
    train_generative_h,
    train_generative_h_streaming,
)

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def _default_dataset_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "data" / "graphene_abacus_16"
    if repo_candidate.exists():
        return repo_candidate
    return Path("data/graphene_abacus_16")


def _infer_global_species_table(
    dataset_dir: Path, sample_names: list[str]
) -> tuple[int, ...] | None:
    """Scan DeepH `info.json` files (when present) to build a consistent global `species_table`."""
    species: set[int] = set()
    found_info = False
    for name in sample_names:
        info_path = dataset_dir / name / "info.json"
        if info_path.exists():
            found_info = True
            info = json.loads(info_path.read_text(encoding="utf-8"))
            species.update(int(k) for k in info["elements_orbital_map"].keys())
            species.update(int(z) for z in info.get("atomic_numbers", []))
    return tuple(sorted(species)) if (found_info and species) else None


def _infer_spin_and_magnetic_flags(
    samples: list[AbacusSample],
    soc_arg: str,
    mag_arg: str,
) -> tuple[bool, bool]:
    """Resolve `(spinful_soc, magnetic)` across `nspin=1, 2, 4` datasets or explicit CLI flags."""
    has_mag = any(
        s.structure.magnetic_moments is not None
        and np.any(np.abs(s.structure.magnetic_moments) > 1e-8)
        for s in samples
    )
    has_imag = any(
        np.any(np.abs(np.imag(s.h_onsite)) > 1e-10) or np.any(np.abs(np.imag(s.h_offsite)) > 1e-10)
        for s in samples
    )
    is_spinful_data = samples[0].spinful

    if mag_arg == "auto":
        magnetic = has_mag
    else:
        magnetic = mag_arg == "true"

    if soc_arg == "auto":
        # Collinear nspin=2 datasets have spinful=True, magnetic=True, and purely real blocks
        if not is_spinful_data:
            spinful_soc = False
        elif magnetic and not has_imag:
            spinful_soc = False
        else:
            spinful_soc = True
    else:
        spinful_soc = soc_arg == "true"

    return spinful_soc, magnetic


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GenerativeH (O(2) x Z_2^T Equivariant Hamiltonian Transformer) and evaluate."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_default_dataset_dir(),
        help="Path to dataset directory containing splits.json (or sharded manifest.json) and ABACUS/OpenMX/DeepH subfolders.",
    )
    parser.add_argument(
        "--universal-basis",
        action="store_true",
        help="Enable O(S) universal super-basis orbital projection for multi-element periodic-table training.",
    )
    parser.add_argument(
        "--openmx-pbe19-cutoffs",
        action="store_true",
        help="Use per-species OpenMX PBE19 PAO cutoff radii r_c(Z_i)+r_c(Z_j) during periodic graph construction.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float64", "float32"],
        default="float64",
        help="Training tensor precision: 'float64' (default, protects exact k-space degeneracies) or 'float32'.",
    )
    parser.add_argument("--activation-mode", choices=["strict", "s2"], default="strict")
    parser.add_argument("--c-model", type=int, default=32)
    parser.add_argument(
        "--channels-by-l",
        type=str,
        default=None,
        help="Optional comma-separated channel widths per degree l=0..lmax (e.g. '64,32,16,8,4').",
    )
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-hidden", type=int, default=48)
    parser.add_argument(
        "--lmax", type=int, default=None, help="Override lmax (default: 2*max_l [+1 if SOC])."
    )
    parser.add_argument("--num-radial-basis", type=int, default=24)
    parser.add_argument("--radial-dim", type=int, default=48)
    parser.add_argument("--cutoff", type=float, default=8.7)

    # Spin-Orbit Coupling & Magnetism flags
    parser.add_argument(
        "--spinful-soc",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable locked O(3)_{space+spin} spin-orbit coupling ('auto' detects nspin=4 vs nspin=1/2).",
    )
    parser.add_argument(
        "--magnetic",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable time-reversal-graded magnetic moment conditioning ('auto' detects non-zero moments).",
    )
    parser.add_argument("--lmax-mag", type=int, default=2)
    parser.add_argument("--num-mag-radial", type=int, default=8)
    parser.add_argument("--mag-cutoff", type=float, default=5.0)

    # Long-range reciprocal-space multipole Ewald electrostatics flags
    parser.add_argument(
        "--long-range",
        action="store_true",
        help="Enable reciprocal-space multipole (monopole + dipole) Ewald electrostatic Hamiltonian correction.",
    )
    parser.add_argument(
        "--lr-k-cutoff",
        type=float,
        default=2.5,
        help="Reciprocal-space spherical wavevector cutoff G_c in Angstrom^{-1} (default: 2.5).",
    )
    parser.add_argument(
        "--lr-init-sigma",
        type=float,
        default=2.0,
        help="Initial Gaussian smearing width sigma in Angstrom for reciprocal Ewald summation (default: 2.0).",
    )
    parser.add_argument(
        "--lr-multipoles",
        choices=["both", "monopole", "dipole"],
        default="both",
        help="Active latent multipole sources in the long-range head: 'both' (0eE + 1oE), 'monopole', or 'dipole'.",
    )

    # Optimization & scheduling hyperparameters
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Mini-batch size for parallel jax.vmap execution within each static shape bucket.",
    )
    parser.add_argument("--lr", type=float, default=2.8e-3)
    parser.add_argument("--min-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--mae-loss-weight", type=float, default=0.35)
    parser.add_argument(
        "--onsite-loss-weight",
        type=float,
        default=0.0,
        help="Explicit weight for balanced on-site vs off-site loss (>0 enables separate mean balance).",
    )
    parser.add_argument(
        "--soc-loss-weight",
        type=float,
        default=0.0,
        help="Additional scale-balanced weight on l_s=1 SOC channels when spinful_soc=True.",
    )
    parser.add_argument(
        "--spectral-loss-weight",
        type=float,
        default=0.0,
        help="Weight on Löwdin-whitened Bloch k-space RMS spectral residual (suppresses ill-conditioned ghost states).",
    )
    parser.add_argument(
        "--spectral-num-kpoints",
        type=int,
        default=3,
        help="Number of k-points per step for Löwdin-whitened k-space loss (default: 3, always includes Gamma).",
    )
    parser.add_argument(
        "--spectral-s-floor",
        type=float,
        default=1.0e-4,
        help="Minimum overlap eigenvalue floor in S(k)^{-1/2} whitening (default: 1e-4).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps for sharded streaming training.",
    )
    parser.add_argument(
        "--refine-float64-epochs",
        type=int,
        default=0,
        help="Optional Stage-2 float64 refinement epochs after float32 streaming pretraining.",
    )
    parser.add_argument(
        "--gauge-align-overlap",
        action="store_true",
        help="Remove optimal uniform energy shift c_H * S in loss & evaluation (DeepH-Polar / UniTB gauge invariance).",
    )
    parser.add_argument("--scheduler", choices=["cosine", "plateau"], default="cosine")
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-min-rel-delta", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--num-buckets", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)

    # Transfer learning & evaluation
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional pretrained Equinox `.eqx` checkpoint to fine-tune (full-parameter transfer learning).",
    )
    parser.add_argument(
        "--skip-band-plot",
        action="store_true",
        help="Skip built-in band plot generation (useful for large supercells evaluated by external scripts).",
    )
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
    print(
        f"JAX backend: {jax.default_backend()} | devices: {devices} | train dtype: {args.dtype}",
        flush=True,
    )

    is_sharded = (args.dataset_dir / "manifest.json").exists()
    sharded_ds: ShardedHamiltonianDataset | None = None

    if is_sharded:
        sharded_ds = ShardedHamiltonianDataset(args.dataset_dir)
        species_table = sharded_ds.manifest.species_table
        species_shell_ls = sharded_ds.manifest.species_shell_ls
        shell_ls = species_shell_ls[0]
        is_hetero = len(set(species_shell_ls)) > 1
        cutoff = sharded_ds.manifest.cutoff
        sample_probe = [
            sharded_ds.load_sample(i, dtype=dtype)
            for i in sharded_ds.split_indices("train")[: min(8, len(sharded_ds))]
        ]
        spinful_soc, magnetic = _infer_spin_and_magnetic_flags(
            sample_probe, args.spinful_soc, args.magnetic
        )
        train_samples = []
        val_samples = [
            sharded_ds.load_sample(i, dtype=dtype) for i in sharded_ds.split_indices("val")
        ]
        test_samples = [
            sharded_ds.load_sample(i, dtype=dtype) for i in sharded_ds.split_indices("test")
        ]
        print(
            f"Opened sharded dataset {args.dataset_dir} "
            f"(train={len(sharded_ds.split_indices('train'))}, val={len(val_samples)}, "
            f"test={len(test_samples)}, species={species_table}).",
            flush=True,
        )
    else:
        splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
        val_key = "val" if "val" in splits else "validation"
        train_names = list(splits["train"])
        val_names = list(splits.get(val_key, []))
        test_names = list(splits.get("test", []))

        global_species = _infer_global_species_table(
            args.dataset_dir, train_names + val_names + test_names
        )
        sp_cutoffs = (
            openmx_species_cutoffs_angstrom(global_species)
            if (args.openmx_pbe19_cutoffs and global_species is not None)
            else None
        )
        cutoff = (
            max(args.cutoff, recommended_openmx_cutoff(global_species))
            if (args.openmx_pbe19_cutoffs and global_species is not None)
            else args.cutoff
        )

        train_samples = [
            load_sample_auto(
                args.dataset_dir / name,
                cutoff=cutoff,
                species_table=global_species,
                species_cutoffs=sp_cutoffs,
                dtype=dtype,
            )
            for name in train_names
        ]
        val_samples = [
            load_sample_auto(
                args.dataset_dir / name,
                cutoff=cutoff,
                species_table=global_species,
                species_cutoffs=sp_cutoffs,
                dtype=dtype,
            )
            for name in val_names
        ]
        test_samples = [
            load_sample_auto(
                args.dataset_dir / name,
                cutoff=cutoff,
                species_table=global_species,
                species_cutoffs=sp_cutoffs,
                dtype=dtype,
            )
            for name in test_names
        ]
        print(
            f"Loaded {len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test crystals.",
            flush=True,
        )

        all_elem_orbs: dict[int, tuple[int, ...]] = {}
        for s in train_samples + val_samples + test_samples:
            for z, ls in s.element_orbitals.items():
                all_elem_orbs[int(z)] = tuple(ls)
        species_table = (
            global_species if global_species is not None else tuple(sorted(all_elem_orbs.keys()))
        )
        species_shell_ls = tuple(all_elem_orbs[z] for z in species_table)
        shell_ls = species_shell_ls[0]
        is_hetero = len(set(species_shell_ls)) > 1
        spinful_soc, magnetic = _infer_spin_and_magnetic_flags(
            train_samples, args.spinful_soc, args.magnetic
        )

    use_universal_basis = bool(args.universal_basis or is_sharded)

    lr_use_monopole = args.lr_multipoles in ("both", "monopole")
    lr_use_dipole = args.lr_multipoles in ("both", "dipole")

    max_l_orb = max(l for shells in species_shell_ls for l in shells)
    min_lmax = max(
        2 * max_l_orb + (1 if spinful_soc else 0),
        1 if (args.long_range and lr_use_dipole) else 0,
    )
    lmax = min_lmax if args.lmax is None else int(args.lmax)

    channels_by_l = (
        tuple(int(x.strip()) for x in args.channels_by_l.split(",") if x.strip())
        if args.channels_by_l
        else None
    )
    model_cfg = GenerativeHConfig(
        shell_ls=shell_ls,
        species_table=species_table,
        species_shell_ls=species_shell_ls if (is_hetero or use_universal_basis) else None,
        universal_basis=use_universal_basis,
        lmax=lmax,
        c_model=max(channels_by_l) if channels_by_l is not None else args.c_model,
        channels_by_l=channels_by_l,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        num_radial_basis=args.num_radial_basis,
        radial_dim=args.radial_dim,
        cutoff=cutoff,
        activation_mode=args.activation_mode,
        spinful_soc=spinful_soc,
        magnetic=magnetic,
        lmax_mag=args.lmax_mag,
        num_mag_radial=args.num_mag_radial,
        mag_cutoff=args.mag_cutoff,
        long_range=args.long_range,
        lr_k_cutoff=args.lr_k_cutoff,
        lr_init_sigma=args.lr_init_sigma,
        lr_use_monopole=lr_use_monopole,
        lr_use_dipole=lr_use_dipole,
    )
    model = GenerativeHModel(model_cfg, dtype=dtype, key=jax.random.PRNGKey(2026 + args.seed))

    if args.init_checkpoint is not None:
        if args.init_checkpoint.with_suffix(".config.json").exists():
            model = load_model_checkpoint(args.init_checkpoint, dtype=dtype)
        else:
            model = eqx.tree_deserialise_leaves(args.init_checkpoint, model)
        print(
            f"Loaded pretrained weights from {args.init_checkpoint} (target dtype={args.dtype})",
            flush=True,
        )

    trainable_params = sum(
        x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )
    print(
        f"GenerativeHModel initialized (species={species_table}, shells={shell_ls}, "
        f"soc={spinful_soc}, magnetic={magnetic}, long_range={args.long_range}, "
        f"sectors={model_cfg.n_sectors}, mode={args.activation_mode!r}, lmax={lmax}, "
        f"c_model={model_cfg.resolved_c_model}, channels_by_l={model_cfg.resolved_channels_by_l}, "
        f"layers={args.num_layers}, trainable_params={trainable_params:,}).",
        flush=True,
    )

    ckpt_path = args.output_dir / "best_model.eqx"
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        huber_delta=args.huber_delta,
        mae_loss_weight=args.mae_loss_weight,
        onsite_loss_weight=args.onsite_loss_weight,
        soc_loss_weight=args.soc_loss_weight,
        spectral_loss_weight=args.spectral_loss_weight,
        spectral_num_kpoints=args.spectral_num_kpoints,
        spectral_s_floor=args.spectral_s_floor,
        gauge_align_overlap=args.gauge_align_overlap,
        scheduler=args.scheduler,
        lr_factor=args.lr_factor,
        lr_patience=args.lr_patience,
        lr_min_rel_delta=args.lr_min_rel_delta,
        warmup_epochs=args.warmup_epochs,
        num_buckets=args.num_buckets,
        init_onsite_bias=(args.init_checkpoint is None),
        checkpoint_path=ckpt_path,
        log_every=args.log_every,
        seed=args.seed,
    )
    if sharded_ds is not None:
        trained_model, history = train_generative_h_streaming(
            model,
            sharded_ds,
            train_cfg,
            grad_accum_steps=args.grad_accum_steps,
            refine_float64_epochs=args.refine_float64_epochs,
        )
        sharded_ds.close()
    else:
        trained_model, history = train_generative_h(model, train_samples, val_samples, train_cfg)
    save_model_checkpoint(trained_model, ckpt_path)

    @eqx.filter_jit
    def _jit_eval(m: GenerativeHModel, g):
        return m(g)

    eval_pool_all = list(train_samples) + list(val_samples) + list(test_samples)
    eval_buckets = compute_shape_buckets(
        eval_pool_all,
        num_buckets=args.num_buckets,
    ) if eval_pool_all else None

    val_metrics = (
        evaluate_samples(
            trained_model,
            val_samples,
            jit_eval_fn=_jit_eval,
            buckets=eval_buckets,
            gauge_align_overlap=args.gauge_align_overlap,
        )
        if val_samples
        else None
    )
    test_metrics = (
        evaluate_samples(
            trained_model,
            test_samples,
            jit_eval_fn=_jit_eval,
            buckets=eval_buckets,
            gauge_align_overlap=args.gauge_align_overlap,
        )
        if test_samples
        else val_metrics
    )
    test_pair_metrics = (
        evaluate_species_pairs(
            trained_model, test_samples, jit_eval_fn=_jit_eval, buckets=eval_buckets
        )
        if test_samples
        else {}
    )
    val_pair_metrics = (
        evaluate_species_pairs(
            trained_model, val_samples, jit_eval_fn=_jit_eval, buckets=eval_buckets
        )
        if val_samples
        else {}
    )

    summary: dict = {
        "backend": jax.default_backend(),
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "species_table": list(species_table),
        "shell_ls": list(shell_ls),
        "species_shell_ls": [list(s) for s in species_shell_ls],
        "spinful_soc": spinful_soc,
        "magnetic": magnetic,
        "long_range": args.long_range,
        "lr_k_cutoff": args.lr_k_cutoff,
        "lr_init_sigma": args.lr_init_sigma,
        "lr_multipoles": args.lr_multipoles,
        "gauge_align_overlap": args.gauge_align_overlap,
        "n_sectors": model_cfg.n_sectors,
        "activation_mode": args.activation_mode,
        "c_model": model_cfg.resolved_c_model,
        "channels_by_l": list(model_cfg.resolved_channels_by_l),
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "ffn_hidden": args.ffn_hidden,
        "lmax": lmax,
        "num_radial_basis": args.num_radial_basis,
        "radial_dim": args.radial_dim,
        "cutoff": args.cutoff,
        "scheduler": args.scheduler,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "onsite_loss_weight": args.onsite_loss_weight,
        "trainable_params": trainable_params,
        "epochs": args.epochs,
        "checkpoint": str(ckpt_path),
    }

    if val_metrics is not None:
        summary.update(
            {
                "val_overall_mae_mev": val_metrics.overall_mae_mev,
                "val_onsite_mae_mev": val_metrics.onsite_mae_mev,
                "val_offsite_mae_mev": val_metrics.offsite_mae_mev,
                "val_overall_rmse_mev": val_metrics.overall_rmse_mev,
                "val_max_error_mev": val_metrics.max_error_mev,
                "val_species_pairs": val_pair_metrics,
            }
        )
    if test_metrics is not None:
        summary.update(
            {
                "test_overall_mae_mev": test_metrics.overall_mae_mev,
                "test_onsite_mae_mev": test_metrics.onsite_mae_mev,
                "test_offsite_mae_mev": test_metrics.offsite_mae_mev,
                "test_overall_rmse_mev": test_metrics.overall_rmse_mev,
                "test_max_error_mev": test_metrics.max_error_mev,
                "test_species_pairs": test_pair_metrics,
            }
        )

    is_graphene_benchmark = (
        not args.skip_band_plot
        and bool(test_samples)
        and species_table == (6,)
        and test_samples[0].structure.num_atoms == 2
        and not test_samples[0].spinful
    )
    if is_graphene_benchmark:
        eq_sample = test_samples[0]
        eq_metrics = evaluate_samples(
            trained_model, [eq_sample], jit_eval_fn=_jit_eval, buckets=eval_buckets
        )
        pred_on_eq, pred_off_eq = predict_sample(
            trained_model, eq_sample, jit_eval_fn=_jit_eval, buckets=eval_buckets
        )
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
        summary.update(
            {
                "equilibrium_h_mae_mev": eq_metrics.overall_mae_mev,
                "equilibrium_band_mae_6bands_mev": band_mae_6_mev,
                "equilibrium_dirac_splitting_mev": dirac_gap_pred_mev,
                "band_plot": str(plot_path),
            }
        )

    summary["history"] = history
    metrics_path = args.output_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GenerativeH Evaluation Summary ===", flush=True)
    summary_print = {k: v for k, v in summary.items() if k != "history"}
    summary_print["history_tail"] = history[-3:]
    print(json.dumps(summary_print, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
