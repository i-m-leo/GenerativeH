"""Geometry-only streaming unsupervised Kohn-Sham DFT entrypoint for Bilayer / Twisted Bilayer
Graphene (`R1-R4`, `T4`).

Production defaults (Section 1):
  - Backend: `otf` (block-wise On-The-Fly NAO evaluation; `dense` retained for small-cell comparison)
  - Exchange-Correlation: `PBE`, `float64` / `complex128`
  - Density FFT cutoff: `140.0` Ry, Graph cutoff: `8.7` Å, Fermi-Dirac smearing: `0.025` eV
  - 64-atom supercell Monkhorst-Pack k-mesh: `3 x 3 x 1`
  - Carbon NAO basis: `data/pp_orb/C_gga_8au_100Ry_2s2p1d.orb`
  - Carbon ONCV UPF:  `data/pp_orb/C_ONCV_PBE-1.0.upf`
  - Geometry-only input: reads ONLY `lattice_angstrom`, `atomic_numbers`, `cart_coords_angstrom`
    from per-structure `info.json` listed in `splits.json` (`train` only for init & target refresh;
    zero dependency on `.h5`, Fermi energy, or pretrained weights).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp

from generative_h.dft import (
    OTFBlockConfig,
    StaticCacheConfig,
    UnsupervisedDFTConfig,
    format_dry_run_report,
    inspect_streaming_dataset_dry_run,
    load_geometry_dataset,
    parse_abacus_orb,
    parse_upf_v2,
    train_unsupervised_dft_streaming,
    validate_dft_backend_options,
)
from generative_h.model import GenerativeHConfig, GenerativeHModel

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Streaming OTF Unsupervised Differentiable NAO-DFT Trainer for Bilayer Graphene"
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/bilayer_graphene"),
        help="Dataset root containing splits.json and <structure_id>/info.json.",
    )
    p.add_argument(
        "--orb-path",
        type=Path,
        default=Path("data/pp_orb/C_gga_8au_100Ry_2s2p1d.orb"),
    )
    p.add_argument(
        "--upf-path",
        type=Path,
        default=Path("data/pp_orb/C_ONCV_PBE-1.0.upf"),
    )
    p.add_argument(
        "--backend",
        choices=("otf", "dense"),
        default="otf",
        help="Orbital evaluation backend ('otf' block-wise on-the-fly or 'dense').",
    )
    p.add_argument(
        "--xc-functional",
        choices=("PBE", "LDA"),
        default="PBE",
        help="Exchange-correlation functional (OTF requires 'PBE').",
    )
    p.add_argument(
        "--loss-mode",
        choices=("generalized_variational", "full_scf_residual"),
        default="generalized_variational",
        help="Unsupervised DFT loss formulation (OTF requires 'generalized_variational').",
    )
    p.add_argument(
        "--precision",
        choices=("float64", "float32"),
        default="float64",
        help="Floating-point precision (OTF requires 'float64' / complex128).",
    )

    # Physical & grid defaults (Section 1)
    p.add_argument("--ecut-rho-ry", type=float, default=140.0)
    p.add_argument("--cutoff", type=float, default=8.7)
    p.add_argument("--smearing-ev", type=float, default=0.025)
    p.add_argument(
        "--kmesh",
        type=int,
        nargs=3,
        default=(3, 3, 1),
        help="Supercell Monkhorst-Pack k-mesh (default 3 3 1 for 64-atom bilayer supercells).",
    )

    # Spatial block partitioning & 4-tier cache budgets (R2, R4)
    p.add_argument("--target-block-points", type=int, default=2048)
    p.add_argument("--max-image-cap", type=int, default=None)
    p.add_argument("--block-pad-multiple", type=int, default=1)
    p.add_argument("--static-ram-entries", type=int, default=8)
    p.add_argument("--static-ram-mb", type=float, default=512.0)
    p.add_argument("--disk-cache-dir", type=Path, default=None)
    p.add_argument("--static-disk-entries", type=int, default=256)
    p.add_argument("--static-disk-mb", type=float, default=8192.0)
    p.add_argument("--prefetch-depth", type=int, choices=(0, 1), default=0)

    # Model architecture
    p.add_argument("--activation-mode", choices=("strict", "s2"), default="strict")
    p.add_argument("--c-model", type=int, default=64)
    p.add_argument(
        "--channels-by-l",
        type=str,
        default="128,64,32,16,8",
        help="Comma-separated channel widths for l=0..4 (pass '' to use uniform --c-model).",
    )
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=128)
    p.add_argument("--radial-dim", type=int, default=64)
    p.add_argument("--num-radial-basis", type=int, default=32)

    # Two-loop damped unsupervised optimization
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--inner-steps", type=int, default=4)
    p.add_argument("--target-mix-beta", type=float, default=0.6)
    p.add_argument("--learning-rate", type=float, default=1.2e-3)
    p.add_argument("--min-learning-rate", type=float, default=2.0e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--variational-weight", type=float, default=0.03)
    p.add_argument("--fock-weight", type=float, default=1.0)
    p.add_argument("--ortho-kspace-weight", type=float, default=0.25)
    p.add_argument("--lowdin-reg-eps", type=float, default=0.25)
    p.add_argument("--onsite-loss-weight", type=float, default=1.0)
    p.add_argument("--project-constant-shift", action="store_true")
    p.add_argument("--no-atomic-fock-init", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)

    # Output, separate inference weights vs full resume checkpoint, and dry-run
    p.add_argument("--output-dir", type=Path, default=Path("outputs/bilayer_otf_dft"))
    p.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Path for best pure-inference `.eqx` weights (defaults to <output-dir>/best_model.eqx).",
    )
    p.add_argument(
        "--save-resume",
        type=Path,
        default=None,
        help="Optional path to save end-of-epoch full training resume archive.",
    )
    p.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional path to resume training from a saved resume archive.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate options, splits, geometries, buckets, and cache budgets then exit cleanly.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    target_dtype = jnp.float64 if args.precision == "float64" else jnp.float32

    # Fail fast before allocating any large arrays on invalid backend/mode/precision combinations (R1)
    resolved_backend = validate_dft_backend_options(
        args.backend,
        xc_functional=args.xc_functional,
        loss_mode=args.loss_mode,
        dtype=target_dtype,
    )

    orb = parse_abacus_orb(args.orb_path)
    upf = parse_upf_v2(args.upf_path)
    basis_map = {6: orb}
    upf_map = {6: upf}

    otf_bcfg = OTFBlockConfig(
        target_block_points=args.target_block_points,
        max_image_cap=args.max_image_cap,
        block_pad_multiple=args.block_pad_multiple,
    )
    cache_cfg = StaticCacheConfig(
        max_ram_entries=args.static_ram_entries,
        max_ram_bytes=int(args.static_ram_mb * 1024 * 1024),
        disk_cache_dir=args.disk_cache_dir,
        max_disk_entries=args.static_disk_entries,
        max_disk_bytes=int(args.static_disk_mb * 1024 * 1024),
        prefetch_depth=args.prefetch_depth,
    )
    kmesh_tuple = (int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2]))

    if args.dry_run:
        summary = inspect_streaming_dataset_dry_run(
            args.dataset_dir,
            basis_map,
            upf_map,
            backend=resolved_backend,
            loss_mode=args.loss_mode,
            xc_functional=args.xc_functional,
            dtype=target_dtype,
            species_table=(6,),
            cutoff_angstrom=args.cutoff,
            ecut_rho_ry=args.ecut_rho_ry,
            kmesh=kmesh_tuple,
            otf_block_config=otf_bcfg,
            static_cache_config=cache_cfg,
        )
        print(format_dry_run_report(summary), flush=True)
        return 0

    dataset = load_geometry_dataset(args.dataset_dir, require_non_empty_train=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = (
        args.checkpoint_path
        if args.checkpoint_path is not None
        else (args.output_dir / "best_model.eqx")
    )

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
        cutoff=args.cutoff,
    )
    init_model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(args.seed))

    u_cfg = UnsupervisedDFTConfig(
        loss_mode=args.loss_mode,  # type: ignore[arg-type]
        xc_functional=args.xc_functional,  # type: ignore[arg-type]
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
        min_learning_rate=args.min_learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        warmup_epochs=args.warmup_epochs,
        init_from_atomic_fock=not args.no_atomic_fock_init,
        checkpoint_path=best_weights_path,
        log_every=args.log_every,
        seed=args.seed,
    )

    print(
        f"Starting streaming {resolved_backend.upper()} DFT training on {len(dataset.train_ids)} "
        f"train structures (val={len(dataset.val_ids)}, test={len(dataset.test_ids)}, "
        f"ecut_rho={args.ecut_rho_ry} Ry, cutoff={args.cutoff} A, kmesh={kmesh_tuple}, "
        f"smearing={args.smearing_ev} eV) | devices={jax.devices()}",
        flush=True,
    )

    _, history, static_cache = train_unsupervised_dft_streaming(
        init_model,
        dataset,
        basis_map,
        upf_map,
        u_cfg,
        backend=resolved_backend,
        cutoff_angstrom=args.cutoff,
        ecut_rho_ry=args.ecut_rho_ry,
        kmesh=kmesh_tuple,
        otf_block_config=otf_bcfg,
        static_cache_config=cache_cfg,
        resume_from=args.resume_from,
        save_resume_path=args.save_resume,
    )

    metrics_out = {
        "backend": resolved_backend,
        "train_ids": list(dataset.train_ids),
        "best_weights_path": str(best_weights_path),
        "resume_path": str(args.save_resume) if args.save_resume is not None else None,
        "cache_stats": {
            **asdict(static_cache.stats),
            "hit_rate": static_cache.stats.hit_rate,
            "peak_live_outer_contexts": static_cache.tracker.peak_live_count,
        },
        "history": [asdict(h) for h in history],
    }
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics_out, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
