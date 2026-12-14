"""Example & HPC GPU benchmark script: 100% Basis-Free (`.orb`-free) Unsupervised Real-Space
Kohn-Sham DFT training of `BasisFreeRealSpaceDensityModel` across periodic crystals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from generative_h.dft import (
    BasisFreeRealSpaceDensityModel,
    RealSpaceUnsupervisedConfig,
    build_realspace_ks_contexts,
    compute_realspace_band_structure,
    evaluate_realspace_model_bands_and_dirac,
    load_geometry_dataset,
    parse_upf_v2,
    run_realspace_scf,
    train_unsupervised_realspace_dft,
)
from generative_h.graph import build_periodic_graph
from generative_h.model import GenerativeHConfig
from generative_h.physics.band import plot_band_comparison

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def _discover_upf_only_map(pp_dir: Path) -> dict[int, object]:
    upf_map = {}
    for p in sorted(pp_dir.glob("*.upf")) + sorted(pp_dir.glob("*.UPF")):
        u = parse_upf_v2(p)
        upf_map[u.atomic_number] = u
    if not upf_map:
        raise FileNotFoundError(f"No .upf pseudopotential files found in {pp_dir}")
    return upf_map


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Basis-Free Unsupervised Real-Space Kohn-Sham DFT Training for GenerativeH"
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("data/graphene_abacus_16"))
    p.add_argument("--pp-dir", type=Path, default=Path("data/pp_orb"))
    p.add_argument("--universal-basis", action="store_true")
    p.add_argument("--include-supercells", action="store_true")
    p.add_argument("--ecut-grid-ry", type=float, default=95.0)
    p.add_argument("--slab-vacuum-cut-bohr", type=float, default=5.5)
    p.add_argument("--kmesh", type=int, nargs=3, default=(6, 6, 1))
    p.add_argument("--smearing-ev", type=float, default=0.02)

    p.add_argument("--c-model", type=int, default=32)
    p.add_argument("--channels-by-l", type=str, default=None)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-hidden", type=int, default=64)
    p.add_argument("--radial-dim", type=int, default=48)
    p.add_argument("--lmax-den", type=int, default=2)
    p.add_argument("--n-rad-den", type=int, default=4)
    p.add_argument("--k-channels", type=int, default=4)

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--inner-steps", type=int, default=6)
    p.add_argument("--target-mix-beta", type=float, default=0.5)
    p.add_argument("--kerker-q0", type=float, default=0.6)
    p.add_argument("--learning-rate", type=float, default=2.0e-3)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/unsupervised_realspace_hpc3"))
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()} | devices: {jax.devices()}", flush=True)

    upf_map = _discover_upf_only_map(args.pp_dir)
    geo_ds = load_geometry_dataset(args.dataset_dir)
    species_table = tuple(range(1, 119)) if args.universal_basis else geo_ds.unique_species

    train_recs = (
        list(geo_ds.train)
        if args.include_supercells
        else [r for r in geo_ds.train if r.structure.num_atoms == geo_ds.test[0].structure.num_atoms]
    )
    test_eq_rec = geo_ds.test[0]
    test_rot_rec = geo_ds.test[1] if len(geo_ds.test) > 1 else geo_ds.test[0]

    all_recs = [*train_recs, test_eq_rec, test_rot_rec]
    items = [
        (
            r.structure_id,
            r.structure,
            build_periodic_graph(r.structure, cutoff=8.7, species_table=species_table),
        )
        for r in all_recs
    ]
    ctxs = build_realspace_ks_contexts(
        items,
        upf_map,
        cutoff_angstrom=8.7,
        ecut_grid_ry=args.ecut_grid_ry,
        slab_vacuum_cut_bohr=args.slab_vacuum_cut_bohr,
        base_kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        lmax_den=args.lmax_den,
        n_rad_den=args.n_rad_den,
    )
    train_ctxs = ctxs[: len(train_recs)]
    test_eq_ctx = ctxs[-2]
    test_rot_ctx = ctxs[-1]

    rs_scf = run_realspace_scf(test_eq_ctx, smearing_ev=args.smearing_ev)
    print(
        f"Standalone Real-Space SCF ({test_eq_rec.structure_id}): converged={rs_scf.converged} "
        f"({rs_scf.iterations} iters), E_tot={rs_scf.total_energy_ev:.6f} eV, "
        f"E_F={rs_scf.fermi_energy_ev:.4f} eV",
        flush=True,
    )
    ref_rs_band = compute_realspace_band_structure(
        test_eq_ctx,
        upf_map,
        jnp.asarray(rs_scf.veff_active_ha),
        fermi_energy_ev=rs_scf.fermi_energy_ev,
    )

    channels_tuple = (
        tuple(int(x.strip()) for x in args.channels_by_l.split(",") if x.strip())
        if args.channels_by_l
        else None
    )
    backbone_cfg = GenerativeHConfig(
        shell_ls=(0,),
        species_table=species_table,
        universal_basis=args.universal_basis,
        lmax=max(2, args.lmax_den),
        c_model=args.c_model,
        channels_by_l=channels_tuple,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_hidden=args.ffn_hidden,
        radial_dim=args.radial_dim,
        cutoff=8.7,
    )
    z_val_map = {z: u.z_valence for z, u in upf_map.items()}
    model = BasisFreeRealSpaceDensityModel(
        backbone_cfg,
        lmax_den=args.lmax_den,
        n_rad_den=args.n_rad_den,
        k_channels=args.k_channels,
        species_valence_charges=z_val_map,
        dtype=jnp.float64,
        key=jax.random.PRNGKey(42),
    )

    u_cfg = RealSpaceUnsupervisedConfig(
        smearing_ev=args.smearing_ev,
        inner_steps=args.inner_steps,
        target_mix_beta=args.target_mix_beta,
        kerker_q0_bohr_inv=args.kerker_q0,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        checkpoint_path=args.output_dir / "realspace_unsupervised_best.eqx",
        log_every=args.log_every,
    )
    trained_model, hist = train_unsupervised_realspace_dft(model, train_ctxs, u_cfg)

    pred_band_eq, dirac_gap_eq, _ = evaluate_realspace_model_bands_and_dirac(
        trained_model, test_eq_ctx, upf_map
    )
    _, dirac_gap_rot, _ = evaluate_realspace_model_bands_and_dirac(
        trained_model, test_rot_ctx, upf_map
    )
    n_occ = int(round(test_eq_ctx.n_electrons / 2.0))
    val_band_mae_mev = float(
        np.mean(
            np.abs(pred_band_eq.eigenvalues_ev[:, :n_occ] - ref_rs_band.eigenvalues_ev[:, :n_occ])
        )
        * 1e3
    )
    low_band_mae_mev = float(
        np.mean(
            np.abs(
                pred_band_eq.eigenvalues_ev[:, : n_occ + 2]
                - ref_rs_band.eigenvalues_ev[:, : n_occ + 2]
            )
        )
        * 1e3
    )
    plot_band_comparison(
        ref_rs_band,
        pred_band_eq,
        args.output_dir / "bands_realspace_unsupervised.png",
        subtitle_metrics=(
            f"Real-Space Unsupervised (0 Labels, 0 .orb) | Valence MAE: {val_band_mae_mev:.2f} meV | "
            f"Frontier MAE: {low_band_mae_mev:.2f} meV | K-Dirac Gap: {dirac_gap_eq:.3f} meV"
        ),
    )
    summary = {
        "standalone_realspace_scf": {
            "converged": rs_scf.converged,
            "iterations": rs_scf.iterations,
            "total_energy_ev": rs_scf.total_energy_ev,
            "fermi_energy_ev": rs_scf.fermi_energy_ev,
        },
        "unsupervised_realspace_model": {
            "initial_coulomb_residual_mev_per_atom": hist[0].scf_coulomb_residual_mev_per_atom,
            "final_coulomb_residual_mev_per_atom": hist[-1].scf_coulomb_residual_mev_per_atom,
            "test_eq_valence_band_mae_mev": val_band_mae_mev,
            "test_eq_frontier_band_mae_mev": low_band_mae_mev,
            "test_eq_dirac_gap_mev": dirac_gap_eq,
            "test_rot3d_dirac_gap_mev": dirac_gap_rot,
        },
    }
    (args.output_dir / "realspace_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
