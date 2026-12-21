"""Unit tests for the decoupled `KohnShamDFT`, `HamiltonianPredictor`, and `compare_hamiltonians` APIs."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generative_h import (
    CrystalStructure,
    DFTResult,
    GenerativeHConfig,
    GenerativeHModel,
    HamiltonianPredictor,
    HamiltonianResult,
    KohnShamDFT,
    compare_hamiltonians,
    parse_openmx_pao_file,
    predict_hamiltonian,
    run_dft,
    save_model_checkpoint,
)
from generative_h.io.openmx import write_openmx_scfout

jax.config.update("jax_enable_x64", True)


def _graphene_structure() -> CrystalStructure:
    a = 2.46
    lat = np.array(
        [
            [a, 0.0, 0.0],
            [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, 16.0],
        ],
        dtype=np.float64,
    )
    coords = np.array(
        [
            [0.0, 0.0, 8.0],
            [0.5 * a, a / (2.0 * np.sqrt(3.0)), 8.0],
        ],
        dtype=np.float64,
    )
    return CrystalStructure(
        lattice=lat,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=coords,
    )


def _write_synthetic_openmx_pao_and_vps(root: Path) -> None:
    pao_dir = root / "PAO"
    vps_dir = root / "VPS"
    pao_dir.mkdir(parents=True, exist_ok=True)
    vps_dir.mkdir(parents=True, exist_ok=True)

    # Smooth normalized exponential-Gaussian radial functions on a logarithmic grid
    x = np.linspace(-6.0, np.log(6.0), 300)
    r = np.exp(x)
    r3 = r**3

    def _norm_rad(vals: np.ndarray) -> np.ndarray:
        taper = np.clip(1.0 - (r / 6.0) ** 4, 0.0, 1.0)
        v = vals * taper
        n2 = float(np.trapezoid((v**2) * r3, x))
        return v / np.sqrt(max(n2, 1e-30))

    s0 = _norm_rad(np.exp(-1.1 * r))
    s1 = _norm_rad((1.0 - 0.6 * r) * np.exp(-0.8 * r))
    p0 = _norm_rad(r * np.exp(-1.0 * r))
    p1 = _norm_rad(r * (1.0 - 0.4 * r) * np.exp(-0.75 * r))
    d0 = _norm_rad((r**2) * np.exp(-1.1 * r))

    lines = [
        "radial.cutoff.pao 6.0",
        "PAO.Lmax 2",
        "PAO.Mul 2",
        "<pseudo.atomic.orbitals.L=0",
    ]
    for xi, ri, a0, a1 in zip(x, r, s0, s1, strict=True):
        lines.append(f" {xi:.12f} {ri:.12f} {a0:.12f} {a1:.12f}")
    lines.append("pseudo.atomic.orbitals.L=0>")
    lines.append("<pseudo.atomic.orbitals.L=1")
    for xi, ri, a0, a1 in zip(x, r, p0, p1, strict=True):
        lines.append(f" {xi:.12f} {ri:.12f} {a0:.12f} {a1:.12f}")
    lines.append("pseudo.atomic.orbitals.L=1>")
    lines.append("<pseudo.atomic.orbitals.L=2")
    for xi, ri, a0 in zip(x, r, d0, strict=True):
        lines.append(f" {xi:.12f} {ri:.12f} {a0:.12f} {a0:.12f}")
    lines.append("pseudo.atomic.orbitals.L=2>")

    (pao_dir / "C6.0.pao").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (vps_dir / "C_PBE19.vps").write_text("valence.electron 4.0\n", encoding="utf-8")


def test_hamiltonian_predictor_is_geometry_only_with_pao_overlap(tmp_path: Path) -> None:
    """`HamiltonianPredictor` predicts `(H, S)`, Fermi energy, and bands from `CrystalStructure` alone."""
    _write_synthetic_openmx_pao_and_vps(tmp_path)
    pao = parse_openmx_pao_file(tmp_path / "PAO" / "C6.0.pao", "C6.0-s2p2d1")
    assert pao.s_onsite_block.shape == (13, 13)
    assert np.allclose(np.diag(pao.s_onsite_block), 1.0, atol=1e-4)

    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        species_shell_ls=((0, 0, 1, 1, 2),),
        universal_basis=True,
        lmax=4,
        c_model=8,
        channels_by_l=(8, 4, 4, 2, 2),
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        num_radial_basis=8,
        radial_dim=16,
        cutoff=6.5,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(7))
    ckpt = tmp_path / "universal_c.eqx"
    save_model_checkpoint(model, ckpt)

    predictor = HamiltonianPredictor.from_checkpoint(ckpt, basis_dir=tmp_path, dtype=jnp.float64)
    assert predictor.supported_atomic_numbers == (6,)
    assert predictor.supported_elements == ("C",)

    struct = _graphene_structure()
    res = predictor.predict(struct, compute_fermi=True, kmesh=(3, 3, 1))
    assert isinstance(res, HamiltonianResult)
    assert res.num_atoms == 2
    assert res.n_electrons == pytest.approx(8.0)
    assert res.h_onsite.shape == (2, 13, 13)
    assert res.s_onsite.shape == (2, 13, 13)
    assert np.allclose(res.h_onsite, np.swapaxes(res.h_onsite, -1, -2), atol=1e-12)
    assert np.isfinite(res.fermi_energy_ev)

    bands = res.compute_bands(
        [("Γ", (0.0, 0.0, 0.0)), ("M", (0.5, 0.0, 0.0)), ("K", (1 / 3, 1 / 3, 0.0))],
        points_per_segment=8,
    )
    assert bands.eigenvalues_ev.shape == (15, 26)
    assert np.all(np.isfinite(bands.eigenvalues_ev))

    # One-liner convenience wrapper matches predictor output identically
    res2 = predict_hamiltonian(ckpt, struct, basis_dir=tmp_path, compute_fermi=True, kmesh=(3, 3, 1))
    assert np.allclose(res2.h_onsite, res.h_onsite, atol=1e-12)
    assert np.allclose(res2.h_offsite, res.h_offsite, atol=1e-12)


def test_compare_hamiltonians_recovers_exact_potential_shift(tmp_path: Path) -> None:
    """`compare_hamiltonians` aligns global potential shifts `H -> H + c * S` accurately."""
    _write_synthetic_openmx_pao_and_vps(tmp_path)
    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        species_shell_ls=((0, 0, 1, 1, 2),),
        universal_basis=True,
        lmax=4,
        c_model=8,
        channels_by_l=(8, 4, 4, 2, 2),
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        num_radial_basis=8,
        radial_dim=16,
        cutoff=6.5,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(11))
    predictor = HamiltonianPredictor(model, basis_dir=tmp_path, dtype=jnp.float64)
    ref = predictor.predict(_graphene_structure(), compute_fermi=False)

    shift_ev = 2.75
    shifted = HamiltonianResult(
        structure=ref.structure,
        graph=ref.graph,
        element_orbitals=ref.element_orbitals,
        h_onsite=ref.h_onsite + shift_ev * ref.s_onsite,
        h_offsite=ref.h_offsite + shift_ev * ref.s_offsite,
        s_onsite=ref.s_onsite,
        s_offsite=ref.s_offsite,
        spinful=False,
    )
    metrics = compare_hamiltonians(shifted, ref, align_potential_zero=True)
    assert metrics["potential_shift_ev"] == pytest.approx(shift_ev, abs=1e-9)
    assert metrics["h_mae_overall_mev"] < 1e-9


def test_kohn_sham_dft_jax_backend_and_decoupled_comparison() -> None:
    """`KohnShamDFT(backend='jax')` runs end-to-end on tracked graphene `.orb`/`.upf` assets."""
    repo_root = Path(__file__).resolve().parents[1]
    pp_orb_dir = repo_root / "data" / "pp_orb"
    if not pp_orb_dir.is_dir():
        pytest.skip("Tracked data/pp_orb assets not present.")

    struct = _graphene_structure()
    dft = KohnShamDFT(
        struct,
        backend="jax",
        basis_dir=pp_orb_dir,
        xc="PBE",
        ecut=36.0,
        kmesh=(3, 3, 1),
        conv_tol=1e-2,
        max_cycle=8,
        smearing=0.05,
        max_ionic_steps=0,
        jax_grid_backend="dense",
    )
    dft_res = dft.kernel()
    assert isinstance(dft_res, DFTResult)
    assert dft_res.backend == "jax"
    assert dft_res.relaxed is False
    assert dft_res.num_atoms == 2
    assert dft_res.n_electrons == pytest.approx(8.0)
    assert np.isfinite(dft_res.total_energy_ev)
    assert np.isfinite(dft_res.fermi_energy_ev)

    dft_bands = dft_res.compute_bands(
        [("Γ", (0.0, 0.0, 0.0)), ("M", (0.5, 0.0, 0.0)), ("K", (1 / 3, 1 / 3, 0.0))],
        points_per_segment=6,
    )
    assert dft_bands.eigenvalues_ev.shape[0] == 11
    assert np.all(np.isfinite(dft_bands.eigenvalues_ev))

    # Build a small model with the same `.orb` basis and run decoupled prediction + comparison
    shells_c = dft_res.element_orbitals[6]
    cfg = GenerativeHConfig(
        shell_ls=shells_c,
        species_table=(6,),
        species_shell_ls=(shells_c,),
        universal_basis=True,
        lmax=2 * max(shells_c),
        c_model=8,
        channels_by_l=tuple(max(2, 8 // (2**l)) for l in range(2 * max(shells_c) + 1)),
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        num_radial_basis=8,
        radial_dim=16,
        cutoff=float(dft.cutoff) if dft.cutoff is not None else 8.7,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(3))
    predictor = HamiltonianPredictor(model, basis_dir=pp_orb_dir, dtype=jnp.float64)
    pred_res = predictor.predict(struct, compute_fermi=True, kmesh=(3, 3, 1))
    cmp = compare_hamiltonians(pred_res, dft_res)
    assert cmp["h_mae_overall_mev"] > 0.0
    assert np.isfinite(cmp["potential_shift_ev"])


def test_kohn_sham_dft_openmx_backend_reuse_and_relax_params(tmp_path: Path) -> None:
    """`KohnShamDFT(backend='openmx')` emits explicit static/relax parameters and parses outputs cleanly."""
    _write_synthetic_openmx_pao_and_vps(tmp_path)
    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        species_shell_ls=((0, 0, 1, 1, 2),),
        universal_basis=True,
        lmax=4,
        c_model=8,
        channels_by_l=(8, 4, 4, 2, 2),
        num_layers=1,
        num_heads=2,
        ffn_hidden=16,
        num_radial_basis=8,
        radial_dim=16,
        cutoff=6.5,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(19))
    pred = HamiltonianPredictor(model, basis_dir=tmp_path, dtype=jnp.float64).predict(
        _graphene_structure(), compute_fermi=False
    )

    work = tmp_path / "openmx_run"
    work.mkdir()
    write_openmx_scfout(pred.to_sample("c_test"), work / "openmx.scfout")
    (work / "openmx.out").write_text(
        "  SCF=14  NormRD= 3.2000e-09\n  Utot.   -11.250000000000\n",
        encoding="utf-8",
    )

    res = run_dft(
        _graphene_structure(),
        backend="openmx",
        basis_dir=tmp_path,
        work_dir=work,
        xc="PBE",
        ecut=300.0,
        conv_tol=1e-8,
        max_cycle=120,
        max_ionic_steps=0,
        reuse_existing=True,
    )
    assert isinstance(res, DFTResult)
    assert res.backend == "openmx"
    assert res.converged is True
    assert res.scf_iterations == 14
    assert res.total_energy_ev == pytest.approx(-11.25 * 27.211396, rel=1e-5)
    assert res.n_electrons == pytest.approx(8.0)
