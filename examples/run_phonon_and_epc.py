"""End-to-end CLI pipeline for JAX-AD Force Constants, Phonon Dispersion/Thermodynamics, and
EPW-Grade Moving-NAO Electron-Phonon Coupling (`dft_ad`, `ml_variational`, and `ml_hybrid` modes).

Example (Graphene equilibrium test asset):
    python examples/run_phonon_and_epc.py --mode dft_ad --supercell 1 1 1 --ecut-rho-ry 65
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from generative_h.dft import (
    build_differentiable_ks_context,
    compute_dft_ad_ifc_and_dh_jax,
    compute_ml_variational_ifc_and_dh_jax,
    discover_pp_orb_maps,
    recommended_cutoff_angstrom,
)
from generative_h.graph import build_periodic_graph
from generative_h.io.abacus import load_sample_auto
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics import (
    build_epc_tensor_from_ad_result,
    build_epc_tensor_from_ml_model,
    build_force_constant_model,
    build_supercell,
    compute_carrier_mobility_serta,
    compute_electron_self_energy,
    compute_eliashberg_and_superconductivity,
    compute_phonon_band_structure,
    compute_phonon_dos_and_thermodynamics,
    export_phonopy_force_constants,
    import_phonopy_force_constants,
    plot_epc_summary,
    plot_phonon_dispersion_and_dos,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("dft_ad", "ml_variational", "ml_hybrid"),
        default="dft_ad",
        help="Force-constant & dH/dR engine: pure JAX-DFPT ('dft_ad'), SCF-free ML-KS ('ml_variational'), or external IFC + ML dH/dR ('ml_hybrid').",
    )
    p.add_argument(
        "--sample-dir",
        type=Path,
        default=Path("data/graphene_abacus_16/test_00_equilibrium"),
        help="Input ABACUS or DeepH HDF5 crystal directory.",
    )
    p.add_argument(
        "--pp-orb-dir",
        type=Path,
        default=Path("data/pp_orb"),
        help="Directory containing per-element .orb and .upf files.",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained GenerativeHModel .eqx checkpoint for ml_variational / ml_hybrid.",
    )
    p.add_argument(
        "--phonopy-fc",
        type=Path,
        default=None,
        help="External Phonopy FORCE_CONSTANTS file (required when --mode ml_hybrid).",
    )
    p.add_argument(
        "--supercell",
        type=int,
        nargs=3,
        default=(1, 1, 1),
        metavar=("N1", "N2", "N3"),
        help="Supercell dimensions (N1, N2, N3) for real-space IFCs & 3-center EPC unfolding.",
    )
    p.add_argument("--ecut-rho-ry", type=float, default=65.0)
    p.add_argument("--scf-kmesh", type=int, nargs=3, default=(3, 3, 1))
    p.add_argument("--epc-kmesh", type=int, nargs=3, default=(12, 12, 1))
    p.add_argument("--epc-qmesh", type=int, nargs=3, default=(6, 6, 1))
    p.add_argument("--temperature-k", type=float, default=300.0)
    p.add_argument("--mu-star", type=float, default=0.10)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/phonon_epc_demo"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample = load_sample_auto(args.sample_dir)
    prim = sample.structure
    uniq_z = tuple(sorted({int(z) for z in prim.atomic_numbers}))
    basis_map, upf_map = discover_pp_orb_maps(args.pp_orb_dir, required_species=uniq_z)
    rcut = recommended_cutoff_angstrom(basis_map, species=uniq_z)

    sc_map = build_supercell(prim, tuple(args.supercell))
    raw_sc_g = build_periodic_graph(sc_map.supercell, cutoff=rcut, species_table=uniq_z)

    model: GenerativeHModel | None = None
    if args.mode in ("ml_variational", "ml_hybrid"):
        sp_shells = tuple(basis_map[z].shell_ls for z in uniq_z)
        max_l_orb = max(l for sh in sp_shells for l in sh)
        cfg = GenerativeHConfig(
            shell_ls=sp_shells[0],
            species_table=uniq_z,
            species_shell_ls=sp_shells,
            universal_basis=len(uniq_z) > 1,
            lmax=max(4, 2 * max_l_orb),
            c_model=16,
            num_layers=2,
            num_heads=2,
            ffn_hidden=32,
            radial_dim=24,
            cutoff=rcut,
        )
        model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(0))
        if args.checkpoint is not None:
            model = eqx.tree_deserialise_leaves(args.checkpoint, model)

    if args.mode == "ml_hybrid":
        if args.phonopy_fc is None:
            raise ValueError("--phonopy-fc is required when --mode ml_hybrid.")
        assert model is not None
        ext_ifc = import_phonopy_force_constants(args.phonopy_fc)
        fc_model = build_force_constant_model(sc_map, ext_ifc)
        epc_tensor = build_epc_tensor_from_ml_model(
            fc_model, model, basis_map, upf_map, cutoff_angstrom=rcut
        )
    else:
        dctx = build_differentiable_ks_context(
            sample.name,
            sc_map.supercell,
            raw_sc_g,
            basis_map,
            upf_map,
            species_table=uniq_z,
            cutoff_angstrom=rcut,
            ecut_rho_ry=args.ecut_rho_ry,
            kmesh=tuple(args.scf_kmesh),
        )
        if args.mode == "dft_ad":
            ad_res = compute_dft_ad_ifc_and_dh_jax(
                dctx,
                basis_map,
                upf_map,
                selected_atom_indices=sc_map.central_atom_indices,
            )
        else:
            assert model is not None
            ad_res = compute_ml_variational_ifc_and_dh_jax(
                dctx,
                model,
                selected_atom_indices=sc_map.central_atom_indices,
            )
        fc_model = build_force_constant_model(sc_map, ad_res.ifc_selected_ev_ang2)
        epc_tensor = build_epc_tensor_from_ad_result(fc_model, dctx.graph, ad_res, basis_map)

    export_phonopy_force_constants(
        fc_model.ifc_supercell_ev_ang2, args.output_dir / "FORCE_CONSTANTS"
    )
    ph_band = compute_phonon_band_structure(fc_model)
    thermo = compute_phonon_dos_and_thermodynamics(
        fc_model, temperatures_k=(0.0, 100.0, args.temperature_k, 600.0)
    )
    plot_phonon_dispersion_and_dos(
        ph_band,
        thermo,
        args.output_dir / "phonon_dispersion_dos.png",
        color_by_chirality_z=True,
    )

    sc_res = compute_eliashberg_and_superconductivity(
        epc_tensor,
        kmesh=tuple(args.epc_kmesh),
        qmesh=tuple(args.epc_qmesh),
        mu_star=args.mu_star,
    )
    se_res = compute_electron_self_energy(
        epc_tensor,
        ph_band.q_frac[::4],
        qmesh=tuple(args.epc_qmesh),
        temperature_k=args.temperature_k,
    )
    tr_res = compute_carrier_mobility_serta(
        epc_tensor,
        kmesh=tuple(args.epc_kmesh),
        qmesh=tuple(args.epc_qmesh),
        temperatures_k=(args.temperature_k,),
    )
    plot_epc_summary(sc_res, se_res, args.output_dir / "epc_eliashberg_summary.png")

    summary = {
        "mode": args.mode,
        "supercell": list(args.supercell),
        "gamma_frequencies_thz": ph_band.frequencies_thz[0].tolist(),
        "zpe_ev_per_cell": thermo.zpe_ev_per_cell,
        "lambda_total": sc_res.lambda_total,
        "omega_log_mev": sc_res.omega_log_mev,
        "tc_allen_dynes_k": sc_res.tc_allen_dynes_k,
        "mobility_serta_xx_cm2_v_s": float(tr_res.mobility_serta_cm2_v_s[0, 0, 0]),
        "mobility_mrta_xx_cm2_v_s": float(tr_res.mobility_mrta_cm2_v_s[0, 0, 0]),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
