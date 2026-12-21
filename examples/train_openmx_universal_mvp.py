"""Universal multi-material OpenMX Hamiltonian MVP pipeline for `GenerativeH`.

Demonstrates the complete end-to-end OpenMX universal workflow:
  1. Multi-source OpenMX dataset ingestion (supporting `.scfout`, OpenMX DeepH-native directories,
     DeepH HDF5 directories, and `.npz` records) across heterogeneous elements and basis sets.
  2. Per-species OpenMX PBE19 PAO cutoff graph construction (`r_c(Z_i) + r_c(Z_j)`).
  3. Unified compressed HDF5 shard generation (`manifest.json` + `shard_*.h5`).
  4. Streaming universal `GenerativeHModel` training (`universal_basis=True`, `UniversalOrbitalProjection`,
     optional two-stage `float32 -> float64` refinement, and self-describing checkpointing).
  5. Per-material, per-species-pair, and Bloch band-structure evaluation on held-out crystals.
"""

from __future__ import annotations

import argparse
import json
import time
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
from generative_h.io.shards import ShardedHamiltonianDataset, write_hamiltonian_shards
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import compute_band_structure
from generative_h.train import (
    TrainConfig,
    evaluate_samples,
    evaluate_species_pairs,
    load_model_checkpoint,
    predict_sample,
    save_model_checkpoint,
    train_generative_h_streaming,
)

jax.config.update("jax_enable_x64", True)


def _discover_source_splits(
    source_dir: Path,
    max_train: int,
    max_val: int,
    max_test: int,
) -> dict[str, list[Path]]:
    """Resolve train/val/test sample paths from a dataset directory with `splits.json`."""
    splits_path = source_dir / "splits.json"
    if splits_path.exists():
        raw = json.loads(splits_path.read_text(encoding="utf-8"))
        val_key = "val" if "val" in raw else "validation"
        return {
            "train": [source_dir / n for n in raw.get("train", [])[:max_train]],
            "val": [source_dir / n for n in raw.get(val_key, [])[:max_val]],
            "test": [source_dir / n for n in raw.get("test", [])[:max_test]],
        }
    # Fallback: discover subdirectories containing info.json or hamiltonians.h5 or .scfout
    candidates = sorted(
        p
        for p in source_dir.iterdir()
        if p.is_dir()
        and (
            (p / "info.json").exists()
            or (p / "hamiltonians.h5").exists()
            or any(p.glob("*.scfout"))
        )
    )
    n_tr = min(max_train, max(1, int(0.7 * len(candidates))))
    n_va = min(max_val, max(1, int(0.15 * len(candidates))))
    return {
        "train": candidates[:n_tr],
        "val": candidates[n_tr : n_tr + n_va],
        "test": candidates[n_tr + n_va : n_tr + n_va + max_test],
    }


def _scan_global_species(
    tagged_paths: list[tuple[str, str, Path]],
) -> tuple[int, ...]:
    """Scan element atomic numbers across all heterogeneous OpenMX sources."""
    species: set[int] = set()
    for _mat, _split, path in tagged_paths:
        info_p = path / "info.json"
        elem_p = path / "element.dat"
        if info_p.exists():
            info = json.loads(info_p.read_text(encoding="utf-8"))
            if "elements_orbital_map" in info:
                species.update(int(k) for k in info["elements_orbital_map"].keys())
            if "atomic_numbers" in info:
                species.update(int(z) for z in info["atomic_numbers"])
        elif elem_p.exists():
            zs = np.atleast_1d(np.loadtxt(elem_p, dtype=np.int32))
            species.update(int(z) for z in zs)
    if not species:
        raise ValueError("Could not discover atomic species across input OpenMX sources.")
    return tuple(sorted(species))


def _compute_frontier_band_mae_mev(
    model: GenerativeHModel,
    sample: AbacusSample,
    *,
    jit_eval_fn=None,
    buckets=None,
    window_ev: float = 3.0,
    max_band_orbs: int = 1000,
) -> float | None:
    """Compute frontier band eigenvalue MAE (meV) within `E_F +/- window_ev` for real-overlap crystals."""
    if sample.s_offsite.size > 0 and float(np.max(np.abs(sample.s_offsite))) <= 1e-12:
        return None
    spin_fac = 2 if sample.spinful else 1
    site_norbs = [
        spin_fac * sum(2 * l + 1 for l in sample.element_orbitals[int(z)])
        for z in sample.structure.atomic_numbers
    ]
    if sum(site_norbs) > max_band_orbs:
        return None
    pred_on, pred_off = predict_sample(model, sample, jit_eval_fn=jit_eval_fn, buckets=buckets)
    d_s = int(sample.h_onsite.shape[-1])
    kpath = [
        ("G", np.array([0.0, 0.0, 0.0])),
        ("M", np.array([0.5, 0.0, 0.0])),
        ("K", np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])),
        ("G", np.array([0.0, 0.0, 0.0])),
    ]
    try:
        ref_b = compute_band_structure(
            sample.structure,
            sample.graph,
            sample.h_onsite,
            sample.h_offsite,
            sample.s_onsite,
            sample.s_offsite,
            high_sym_points=kpath,
            points_per_segment=6,
            site_norbs=site_norbs,
        )
        pred_b = compute_band_structure(
            sample.structure,
            sample.graph,
            pred_on[:, :d_s, :d_s],
            pred_off[:, :d_s, :d_s],
            sample.s_onsite,
            sample.s_offsite,
            high_sym_points=kpath,
            points_per_segment=6,
            site_norbs=site_norbs,
        )
    except np.linalg.LinAlgError:
        return None
    mask = np.abs(ref_b.eigenvalues_ev) <= window_ev
    if not np.any(mask):
        mask = np.ones_like(ref_b.eigenvalues_ev, dtype=bool)
    return float(np.mean(np.abs(pred_b.eigenvalues_ev[mask] - ref_b.eigenvalues_ev[mask])) * 1e3)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Universal multi-material OpenMX GenerativeH MVP pipeline (sharded streaming)."
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Named OpenMX dataset source as 'label=/path/to/dataset' (repeatable for multi-material training).",
    )
    parser.add_argument("--max-train-per-source", type=int, default=8)
    parser.add_argument("--max-val-per-source", type=int, default=2)
    parser.add_argument("--max-test-per-source", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--refine-float64-epochs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--min-lr", type=float, default=5.0e-5)
    parser.add_argument("--channels-by-l", type=str, default="32,16,8,6,4")
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-hidden", type=int, default=32)
    parser.add_argument("--num-radial-basis", type=int, default=16)
    parser.add_argument("--radial-dim", type=int, default=32)
    parser.add_argument("--num-buckets", type=int, default=4)
    parser.add_argument("--gauge-align-overlap", action="store_true")
    parser.add_argument("--soc-loss-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/openmx_universal_mvp"))
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / "shards"

    sources: list[tuple[str, Path]] = []
    for raw_spec in args.source:
        if "=" in raw_spec:
            lbl, path_s = raw_spec.split("=", 1)
        else:
            p_tmp = Path(raw_spec)
            lbl, path_s = p_tmp.name, raw_spec
        sources.append((lbl.strip(), Path(path_s.strip())))

    tagged_paths: list[tuple[str, str, Path]] = []
    for lbl, src_dir in sources:
        split_dict = _discover_source_splits(
            src_dir,
            args.max_train_per_source,
            args.max_val_per_source,
            args.max_test_per_source,
        )
        for sp_name, paths in split_dict.items():
            for p in paths:
                tagged_paths.append((lbl, sp_name, p))

    species_table = _scan_global_species(tagged_paths)
    species_cutoffs = openmx_species_cutoffs_angstrom(species_table)
    cutoff = recommended_openmx_cutoff(species_table)

    print(
        f"OpenMX Universal MVP | sources={[lbl for lbl, _ in sources]} | "
        f"species={species_table} | cutoff={cutoff:.3f} A | "
        f"per-species r_c={ {z: round(r, 3) for z, r in species_cutoffs.items()} }",
        flush=True,
    )

    def _stream_samples():
        for lbl, sp_name, p in tagged_paths:
            sample = load_sample_auto(
                p,
                cutoff=cutoff,
                species_table=species_table,
                species_cutoffs=species_cutoffs,
                dtype=jnp.float64,
            )
            sample = AbacusSample(
                name=f"{lbl}__{sample.name}",
                structure=sample.structure,
                element_orbitals=sample.element_orbitals,
                spinful=sample.spinful,
                graph=sample.graph,
                h_onsite=sample.h_onsite,
                h_offsite=sample.h_offsite,
                s_onsite=sample.s_onsite,
                s_offsite=sample.s_offsite,
            )
            yield (sp_name, sample)

    manifest = write_hamiltonian_shards(
        _stream_samples(),
        shard_dir,
        shard_size=args.shard_size,
        species_table=species_table,
        cutoff=cutoff,
        species_cutoffs=species_cutoffs,
    )
    print(
        f"Built {len(manifest.shards)} HDF5 shards ({len(manifest.samples)} crystals) in "
        f"{time.time() - t0:.1f}s | super_basis_shells={manifest.super_basis_shells}",
        flush=True,
    )

    dtype = jnp.float32 if args.dtype == "float32" else jnp.float64
    c_by_l = tuple(int(x.strip()) for x in args.channels_by_l.split(",") if x.strip())
    max_l_orb = max(l for sh in manifest.species_shell_ls for l in sh)
    lmax = max(2 * max_l_orb + (1 if manifest.spinful else 0), len(c_by_l) - 1)
    if len(c_by_l) < lmax + 1:
        c_by_l = c_by_l + (c_by_l[-1],) * (lmax + 1 - len(c_by_l))
    elif len(c_by_l) > lmax + 1:
        c_by_l = c_by_l[: lmax + 1]

    cfg = GenerativeHConfig(
        shell_ls=manifest.species_shell_ls[0],
        species_table=manifest.species_table,
        species_shell_ls=manifest.species_shell_ls,
        universal_basis=True,
        super_basis_shells=manifest.super_basis_shells,
        lmax=lmax,
        c_model=max(c_by_l),
        channels_by_l=c_by_l,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        num_radial_basis=args.num_radial_basis,
        radial_dim=args.radial_dim,
        cutoff=cutoff,
        spinful_soc=manifest.spinful,
    )
    model = GenerativeHModel(cfg, dtype=dtype, key=jax.random.PRNGKey(2026 + args.seed))
    n_params = sum(
        int(x.size) for x in jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda v: v, model))
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)
    )
    print(
        f"Universal GenerativeHModel | species={cfg.species_table} | "
        f"spatial_dims={cfg.species_spatial_dims} | channels_by_l={cfg.resolved_channels_by_l} | "
        f"params={n_params:,}",
        flush=True,
    )

    ckpt_path = args.output_dir / "best_universal_openmx.eqx"
    tcfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        num_buckets=args.num_buckets,
        gauge_align_overlap=args.gauge_align_overlap,
        soc_loss_weight=args.soc_loss_weight,
        checkpoint_path=ckpt_path,
        log_every=args.log_every,
        seed=args.seed,
    )

    with ShardedHamiltonianDataset(shard_dir) as ds:
        trained_model, history = train_generative_h_streaming(
            model,
            ds,
            tcfg,
            grad_accum_steps=args.grad_accum_steps,
            refine_float64_epochs=args.refine_float64_epochs,
        )
        save_model_checkpoint(trained_model, ckpt_path)
        reloaded = load_model_checkpoint(ckpt_path)

        eval_split = "test" if ds.split_indices("test") else "val"
        eval_dt = reloaded.node_species_emb.dtype
        eval_samples = [ds.load_sample(i, dtype=eval_dt) for i in ds.split_indices(eval_split)]
        eval_buckets = ds.compute_shape_buckets(splits=(eval_split,), num_buckets=args.num_buckets)

        @eqx.filter_jit
        def _jit_eval(m: GenerativeHModel, g):
            return m(g)

        overall = evaluate_samples(
            reloaded,
            eval_samples,
            jit_eval_fn=_jit_eval,
            buckets=eval_buckets,
            gauge_align_overlap=args.gauge_align_overlap,
        )
        pair_metrics = evaluate_species_pairs(
            reloaded, eval_samples, jit_eval_fn=_jit_eval, buckets=eval_buckets
        )

        val_samples = [ds.load_sample(i, dtype=eval_dt) for i in ds.split_indices("val")]
        all_eval_buckets = ds.compute_shape_buckets(
            splits=("val", "test"), num_buckets=max(args.num_buckets, 4)
        )
        per_material: dict[str, dict[str, float]] = {}
        for lbl, _ in sources:
            sub = [s for s in eval_samples if s.name.startswith(f"{lbl}__")]
            if not sub:
                continue
            m = evaluate_samples(
                reloaded,
                sub,
                jit_eval_fn=_jit_eval,
                buckets=all_eval_buckets,
                gauge_align_overlap=args.gauge_align_overlap,
            )
            band_candidates = sorted(
                sub + [s for s in val_samples if s.name.startswith(f"{lbl}__")],
                key=lambda x: x.structure.num_atoms,
            )
            band_mae = None
            for cand in band_candidates:
                band_mae = _compute_frontier_band_mae_mev(
                    reloaded, cand, jit_eval_fn=_jit_eval, buckets=all_eval_buckets
                )
                if band_mae is not None:
                    break
            rec: dict[str, float] = {
                "n_samples": float(len(sub)),
                "overall_mae_mev": m.overall_mae_mev,
                "onsite_mae_mev": m.onsite_mae_mev,
                "offsite_mae_mev": m.offsite_mae_mev,
                "rmse_mev": m.overall_rmse_mev,
            }
            if band_mae is not None:
                rec["frontier_band_mae_mev"] = band_mae
            per_material[lbl] = rec

    summary = {
        "species_table": list(cfg.species_table),
        "species_shell_ls": [list(sh) for sh in cfg.resolved_species_shells],
        "super_basis_shells": list(manifest.super_basis_shells),
        "cutoff_angstrom": cutoff,
        "species_cutoffs_angstrom": {str(z): r for z, r in species_cutoffs.items()},
        "trainable_params": n_params,
        "eval_split": eval_split,
        "overall_metrics": {
            "overall_mae_mev": overall.overall_mae_mev,
            "onsite_mae_mev": overall.onsite_mae_mev,
            "offsite_mae_mev": overall.offsite_mae_mev,
            "rmse_mev": overall.overall_rmse_mev,
            "max_error_mev": overall.max_error_mev,
        },
        "per_material_metrics": per_material,
        "per_species_pair_metrics": pair_metrics,
        "checkpoint": str(ckpt_path),
        "history": history,
        "total_elapsed_sec": time.time() - t0,
    }
    (args.output_dir / "mvp_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== OpenMX Universal MVP Summary ===", flush=True)
    print(json.dumps(summary["overall_metrics"], indent=2), flush=True)
    print("Per-material:", json.dumps(per_material, indent=2), flush=True)
    print("Per-species-pair:", json.dumps(pair_metrics, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
