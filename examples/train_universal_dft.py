"""Universal geometry-only streaming unsupervised Kohn-Sham DFT entrypoint for arbitrary
single-element, heterogeneous multi-element, and multi-material periodic crystals.

Key capabilities:
  - Auto-discovers `.orb` / `.upf` (v2.0.1, including NLCC) from `--pp-orb-dir` or explicit paths.
  - Infers `species_table`, per-species `species_shell_ls`, canonical `super_basis_shells`,
    minimum required equivariant `lmax >= 2 * max_l_orb`, and safe `--cutoff auto` from `.orb` radii.
  - Uses `UniversalOrbitalProjection` + `O(S)` factorized edge conditioning (`--universal-basis`)
    so parameter count and XLA compile time stay `O(S)` even across dozens of elements.
  - Uses compact valid-orbital Bloch diagonalization (`M_valid = sum_i d_i`), per-structure OTF
    basis width `d_struct <= d_model`, and Aufbau-aware semicore atomic initialization `rho^(0)`.
  - Uses stabilized `v6` unsupervised defaults (`prediction_anchored`, `bootstrap_atomic_fock`,
    `variational_weight=0.0`, `spectral_band_weight=0.15`, `select_best_by="scf_residual"`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from generative_h.dft import (
    OTFBlockConfig,
    StaticCacheConfig,
    UnsupervisedDFTConfig,
    discover_pp_orb_maps,
    format_dry_run_report,
    inspect_streaming_dataset_dry_run,
    load_geometry_dataset,
    parse_abacus_orb,
    parse_upf_v2,
    recommended_cutoff_angstrom,
    train_unsupervised_dft_streaming,
    validate_dft_backend_options,
)
from generative_h.heads import compute_super_basis_shells
from generative_h.model import GenerativeHConfig, GenerativeHModel

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _resolve_channels_for_lmax(raw_csv: str, lmax: int) -> tuple[int, ...] | None:
    if not raw_csv.strip():
        return None
    vals = list(_parse_int_csv(raw_csv))
    if len(vals) < lmax + 1:
        # Extend higher angular degrees smoothly (halving down to floor 4)
        while len(vals) < lmax + 1:
            vals.append(max(4, vals[-1] // 2))
    elif len(vals) > lmax + 1:
        vals = vals[: lmax + 1]
    return tuple(vals)


def _infer_dataset_species(dataset_dir: Path) -> tuple[int, ...]:
    ds = load_geometry_dataset(dataset_dir, require_non_empty_train=True)
    zs: set[int] = set()
    for split_name in ("train", "val", "test"):
        for rec in ds.iter_records(split_name):  # type: ignore[arg-type]
            for z in rec.structure.atomic_numbers:
                zs.add(int(z))
    if not zs:
        raise ValueError(f"No atoms found in dataset {dataset_dir}.")
    return tuple(sorted(zs))


def _load_pp_orb_assets(
    args: argparse.Namespace,
    required_species: tuple[int, ...],
):
    if args.orb_paths or args.upf_paths:
        if not (args.orb_paths and args.upf_paths):
            raise ValueError("Provide both --orb-paths and --upf-paths when overriding --pp-orb-dir.")
        basis_map = {}
        for p in args.orb_paths:
            bas = parse_abacus_orb(p)
            basis_map[int(bas.atomic_number)] = bas
        upf_map = {}
        for p in args.upf_paths:
            upf = parse_upf_v2(p)
            upf_map[int(upf.atomic_number)] = upf
        missing_orb = sorted(set(required_species) - set(basis_map.keys()))
        missing_upf = sorted(set(required_species) - set(upf_map.keys()))
        if missing_orb or missing_upf:
            raise FileNotFoundError(
                f"Explicit PP/ORB paths missing .orb for Z={missing_orb}, .upf for Z={missing_upf}."
            )
        return basis_map, upf_map
    return discover_pp_orb_maps(args.pp_orb_dir, required_species=required_species)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Universal Multi-Material Streaming OTF Unsupervised Differentiable NAO-DFT Trainer"
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset root containing splits.json and <structure_id>/info.json.",
    )
    p.add_argument(
        "--pp-orb-dir",
        type=Path,
        default=Path("data/pp_orb"),
        help="Directory containing ABACUS .orb and UPF v2 .upf files (auto-discovered by element Z).",
    )
    p.add_argument(
        "--orb-paths",
        type=Path,
        nargs="+",
        default=None,
        help="Optional explicit list of .orb files overriding --pp-orb-dir.",
    )
    p.add_argument(
        "--upf-paths",
        type=Path,
        nargs="+",
        default=None,
        help="Optional explicit list of .upf files overriding --pp-orb-dir.",
    )
    p.add_argument(
        "--species-table",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit sorted atomic numbers Z (defaults to all elements observed in dataset).",
    )
    p.add_argument(
        "--universal-basis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable universal super-basis shared CG head + O(S) factorized edge conditioning.",
    )
    p.add_argument(
        "--super-basis-shells",
        type=str,
        default=None,
        help="Optional comma-separated super-basis l values (e.g. '0,0,0,0,1,1,1,2,2,3' for 4s3p2d1f).",
    )
    p.add_argument("--backend", choices=("otf", "dense"), default="otf")
    p.add_argument("--xc-functional", choices=("PBE", "LDA"), default="PBE")
    p.add_argument(
        "--loss-mode",
        choices=("generalized_variational", "full_scf_residual"),
        default="generalized_variational",
    )
    p.add_argument("--precision", choices=("float64", "float32"), default="float64")

    # Physical & grid defaults
    p.add_argument("--ecut-rho-ry", type=float, default=140.0)
    p.add_argument(
        "--cutoff",
        type=str,
        default="auto",
        help="Graph cutoff in Angstroms, or 'auto' (= 2 * max(rcut_orb) + 0.25 A).",
    )
    p.add_argument("--smearing-ev", type=float, default=0.025)
    p.add_argument("--kmesh", type=int, nargs=3, default=(3, 3, 1))

    # Spatial block partitioning & 4-tier cache budgets
    p.add_argument("--target-block-points", type=int, default=2048)
    p.add_argument("--max-image-cap", type=int, default=None)
    p.add_argument("--block-pad-multiple", type=int, default=64)
    p.add_argument("--grid-multiple", type=int, default=2)
    p.add_argument("--static-ram-entries", type=int, default=8)
    p.add_argument("--static-ram-mb", type=float, default=512.0)
    p.add_argument("--disk-cache-dir", type=Path, default=None)
    p.add_argument("--static-disk-entries", type=int, default=256)
    p.add_argument("--static-disk-mb", type=float, default=8192.0)
    p.add_argument("--prefetch-depth", type=int, choices=(0, 1), default=0)

    # Model architecture
    p.add_argument("--activation-mode", choices=("strict", "s2"), default="strict")
    p.add_argument("--lmax", type=int, default=None, help="Defaults to max(4, 2 * max_l_orb).")
    p.add_argument("--c-model", type=int, default=64)
    p.add_argument(
        "--channels-by-l",
        type=str,
        default="128,64,32,16,8,4,4",
        help="Comma-separated channel widths for l=0..lmax (auto-truncated/extended; '' uses --c-model).",
    )
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=128)
    p.add_argument("--radial-dim", type=int, default=64)
    p.add_argument("--num-radial-basis", type=int, default=32)

    # Long-range reciprocal-space multipole Ewald electrostatics
    p.add_argument(
        "--long-range",
        action="store_true",
        help="Enable reciprocal-space multipole Ewald electrostatic Hamiltonian correction.",
    )
    p.add_argument("--lr-k-cutoff", type=float, default=2.5)
    p.add_argument("--lr-init-sigma", type=float, default=2.0)
    p.add_argument(
        "--lr-multipoles",
        choices=("both", "monopole", "dipole"),
        default="both",
    )

    # Stabilized v6 unsupervised optimization defaults
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--stop-after-epoch", type=int, default=None)
    p.add_argument("--max-train-structures", type=int, default=None)
    p.add_argument("--inner-steps", type=int, default=2)
    p.add_argument("--target-mix-beta", type=float, default=0.25)
    p.add_argument(
        "--target-mixing-mode",
        choices=("prediction_anchored", "ema"),
        default="prediction_anchored",
    )
    p.add_argument(
        "--bootstrap-atomic-fock",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--bootstrap-epochs", type=int, default=2)
    p.add_argument(
        "--select-best-by",
        choices=("scf_residual", "ortho_kspace"),
        default="scf_residual",
    )
    p.add_argument("--energy-gate-ev-per-atom", type=float, default=2.0)
    p.add_argument("--divergence-factor", type=float, default=3.0)
    p.add_argument("--learning-rate", type=float, default=1.0e-3)
    p.add_argument("--min-learning-rate", type=float, default=2.0e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--variational-weight", type=float, default=0.0)
    p.add_argument("--fock-weight", type=float, default=1.0)
    p.add_argument("--ortho-kspace-weight", type=float, default=0.25)
    p.add_argument("--spectral-band-weight", type=float, default=0.15)
    p.add_argument("--spectral-extra-bands", type=int, default=8)
    p.add_argument("--lowdin-reg-eps", type=float, default=0.25)
    p.add_argument("--cache-lowdin-reg-eps", type=float, default=None)
    p.add_argument("--onsite-loss-weight", type=float, default=1.0)
    p.add_argument("--project-constant-shift", action="store_true")
    p.add_argument("--no-atomic-fock-init", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=1)

    # Outputs & checkpointing
    p.add_argument("--output-dir", type=Path, default=Path("outputs/universal_otf_dft"))
    p.add_argument("--checkpoint-path", type=Path, default=None)
    p.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Optional warm-start .eqx weights file (fresh optimizer & schedule, e.g. for Stage-2 polish).",
    )
    p.add_argument("--save-resume", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.grid_multiple < 2 or args.grid_multiple % 2:
        raise ValueError("--grid-multiple must be even and at least 2")
    if args.stop_after_epoch is not None:
        if not 1 <= args.stop_after_epoch <= args.epochs:
            raise ValueError("--stop-after-epoch must be within the training schedule")
        if args.stop_after_epoch < args.epochs and args.save_resume is None:
            raise ValueError("Intermediate stops require --save-resume")

    target_dtype = jnp.float64 if args.precision == "float64" else jnp.float32
    resolved_backend = validate_dft_backend_options(
        args.backend,
        xc_functional=args.xc_functional,
        loss_mode=args.loss_mode,
        dtype=target_dtype,
    )

    observed_species = _infer_dataset_species(args.dataset_dir)
    species_table = (
        tuple(sorted({int(z) for z in args.species_table}))
        if args.species_table is not None
        else observed_species
    )
    missing_from_table = sorted(set(observed_species) - set(species_table))
    if missing_from_table:
        raise ValueError(
            f"Dataset contains elements Z={missing_from_table} absent from --species-table={species_table}."
        )

    basis_map, upf_map = _load_pp_orb_assets(args, species_table)
    species_shell_ls = tuple(basis_map[z].shell_ls for z in species_table)
    super_shells = (
        _parse_int_csv(args.super_basis_shells)
        if args.super_basis_shells is not None
        else compute_super_basis_shells(species_shell_ls)
    )
    max_l_orb = max(max(s) for s in (*species_shell_ls, super_shells))
    min_lmax = 2 * max_l_orb
    lmax = max(4, min_lmax) if args.lmax is None else int(args.lmax)
    if lmax < min_lmax:
        raise ValueError(f"--lmax={lmax} is smaller than required {min_lmax} for max orbital l={max_l_orb}.")

    if str(args.cutoff).strip().lower() == "auto":
        cutoff_ang = recommended_cutoff_angstrom(basis_map, species=species_table)
    else:
        cutoff_ang = float(args.cutoff)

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
        grid_multiple=args.grid_multiple,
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
            species_table=species_table,
            cutoff_angstrom=cutoff_ang,
            ecut_rho_ry=args.ecut_rho_ry,
            kmesh=kmesh_tuple,
            otf_block_config=otf_bcfg,
            static_cache_config=cache_cfg,
        )
        print(format_dry_run_report(summary), flush=True)
        print(
            f"species_table: {species_table} | universal_basis={args.universal_basis} | "
            f"super_basis_shells={super_shells} | lmax={lmax} | cutoff={cutoff_ang} A",
            flush=True,
        )
        return 0

    dataset = load_geometry_dataset(args.dataset_dir, require_non_empty_train=True)
    if args.max_train_structures is not None:
        if args.max_train_structures < 1:
            raise ValueError("--max-train-structures must be >= 1")
        train_source = [dataset.get_record(sid) for sid in dataset.train_ids[: args.max_train_structures]]
        active_train_ids = list(dataset.train_ids[: args.max_train_structures])
    else:
        train_source = dataset
        active_train_ids = list(dataset.train_ids)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = (
        args.checkpoint_path
        if args.checkpoint_path is not None
        else (args.output_dir / "best_model.eqx")
    )

    channels_tuple = _resolve_channels_for_lmax(args.channels_by_l, lmax)
    lr_use_monopole = args.lr_multipoles in ("both", "monopole")
    lr_use_dipole = args.lr_multipoles in ("both", "dipole")
    m_cfg = GenerativeHConfig(
        shell_ls=species_shell_ls[0],
        species_table=species_table,
        species_shell_ls=species_shell_ls,
        universal_basis=bool(args.universal_basis),
        super_basis_shells=super_shells if args.universal_basis else None,
        lmax=lmax,
        c_model=args.c_model,
        channels_by_l=channels_tuple,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        radial_dim=args.radial_dim,
        num_radial_basis=args.num_radial_basis,
        activation_mode=args.activation_mode,
        cutoff=cutoff_ang,
        long_range=bool(args.long_range),
        lr_k_cutoff=float(args.lr_k_cutoff),
        lr_init_sigma=float(args.lr_init_sigma),
        lr_use_monopole=lr_use_monopole,
        lr_use_dipole=lr_use_dipole,
    )
    init_model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(args.seed))
    if args.init_weights is not None:
        if args.resume_from is not None:
            raise ValueError("Specify at most one of --init-weights and --resume-from.")
        init_model = eqx.tree_deserialise_leaves(args.init_weights, init_model)
        print(f"Loaded warm-start weights from {args.init_weights}", flush=True)

    u_cfg = UnsupervisedDFTConfig(
        loss_mode=args.loss_mode,  # type: ignore[arg-type]
        xc_functional=args.xc_functional,  # type: ignore[arg-type]
        smearing_ev=args.smearing_ev,
        variational_weight=args.variational_weight,
        fock_weight=args.fock_weight,
        ortho_kspace_weight=args.ortho_kspace_weight,
        spectral_band_weight=args.spectral_band_weight,
        spectral_extra_bands=args.spectral_extra_bands,
        lowdin_reg_eps=args.lowdin_reg_eps,
        project_constant_shift=args.project_constant_shift,
        inner_steps=args.inner_steps,
        target_mix_beta=args.target_mix_beta,
        target_mixing_mode=args.target_mixing_mode,
        bootstrap_from_atomic_fock=bool(args.bootstrap_atomic_fock),
        bootstrap_epochs=max(1, int(args.bootstrap_epochs)),
        select_best_by=args.select_best_by,
        energy_gate_ev_per_atom=max(0.0, float(args.energy_gate_ev_per_atom)),
        divergence_factor=(
            args.divergence_factor if args.divergence_factor and args.divergence_factor > 1.0 else None
        ),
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

    nlcc_species = [z for z in species_table if upf_map[z].has_nlcc]
    print(
        f"Starting universal streaming {resolved_backend.upper()} DFT training | "
        f"species={species_table} (d_orbs={[basis_map[z].num_orbitals for z in species_table]}, "
        f"nlcc={nlcc_species}) | universal_basis={args.universal_basis} | "
        f"super_shells={super_shells} | lmax={lmax} | channels={channels_tuple} | "
        f"train={len(active_train_ids)}, val={len(dataset.val_ids)}, test={len(dataset.test_ids)} | "
        f"cutoff={cutoff_ang} A, ecut_rho={args.ecut_rho_ry} Ry, kmesh={kmesh_tuple} | "
        f"devices={jax.devices()}",
        flush=True,
    )

    run_summary: dict[str, object] = {}
    _, history, static_cache = train_unsupervised_dft_streaming(
        init_model,
        train_source,
        basis_map,
        upf_map,
        u_cfg,
        backend=resolved_backend,
        cutoff_angstrom=cutoff_ang,
        ecut_rho_ry=args.ecut_rho_ry,
        kmesh=kmesh_tuple,
        otf_block_config=otf_bcfg,
        static_cache_config=cache_cfg,
        resume_from=args.resume_from,
        save_resume_path=args.save_resume,
        stop_after_epoch=args.stop_after_epoch,
        cache_lowdin_reg_eps=args.cache_lowdin_reg_eps,
        run_summary=run_summary,
    )

    metrics_out = {
        "backend": resolved_backend,
        "model_config": asdict(m_cfg),
        "species_elements": {int(z): basis_map[z].element for z in species_table},
        "species_num_orbitals": {int(z): basis_map[z].num_orbitals for z in species_table},
        "nlcc_species": nlcc_species,
        "resolved_cutoff_angstrom": cutoff_ang,
        "arguments": {
            k: ([str(x) for x in v] if isinstance(v, list) else (str(v) if isinstance(v, Path) else v))
            for k, v in vars(args).items()
        },
        "device": jax.devices()[0].device_kind,
        "completed_epochs": run_summary.get("completed_epoch", len(history)),
        "last_resumable_epoch": run_summary.get("last_resumable_epoch"),
        "optimizer_steps": run_summary.get(
            "global_step", len(history) * len(active_train_ids) * max(1, args.inner_steps)
        ),
        "best_epoch": run_summary.get("best_epoch"),
        "best_metric_mev": run_summary.get("best_metric"),
        "best_energy_ev_per_atom": run_summary.get("best_energy_ev_per_atom"),
        "best_selection_tag": run_summary.get("best_selection_tag"),
        "termination_status": run_summary.get("termination_status"),
        "early_stop_reason": run_summary.get("early_stop_reason"),
        "train_ids": active_train_ids,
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
        json.dumps(metrics_out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
