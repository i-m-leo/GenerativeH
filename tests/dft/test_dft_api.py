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
    KohnShamDFT,
    compare_hamiltonians,
    run_dft,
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


def test_kohn_sham_dft_jax_backend_and_decoupled_comparison() -> None:
    """`KohnShamDFT(backend='jax')` runs end-to-end on tracked graphene `.orb`/`.upf` assets."""
    repo_root = Path(__file__).resolve().parents[2]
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


def test_openmx_vps_and_pao_jax_dft_pipeline(tmp_path: Path) -> None:
    """Verify OpenMX `.vps` parser, `PAO/`+`VPS/` discovery, and pure-JAX `KohnShamDFT` SCF."""
    from generative_h.dft.calculator import KohnShamDFT
    from generative_h.dft.orb_upf import (
        discover_pp_orb_maps,
        parse_openmx_pao_as_nao,
        parse_openmx_vps,
        parse_pseudopotential,
    )

    data_root = tmp_path / "openmx_data"
    pao_dir = data_root / "PAO"
    vps_dir = data_root / "VPS"
    pao_dir.mkdir(parents=True)
    vps_dir.mkdir(parents=True)

    # Synthetic j-dependent H_PBE19.vps with 1 s-projector, 1 p-projector, and PCC
    x_vps = np.linspace(-8.0, 2.8, 300)
    r_vps = np.exp(x_vps)
    from scipy.linalg import eigh as _eigh
    from scipy.special import erf

    v_core = -erf(1.2 * r_vps) / np.maximum(r_vps, 1.0e-12)
    vnl_s_p = 0.05 * np.exp(-2.5 * r_vps**2) * (r_vps < 2.5)
    vnl_s_m = vnl_s_p.copy()
    vnl_p_p = 0.4 * r_vps * np.exp(-2.2 * r_vps**2) * (r_vps < 2.5)
    vnl_p_m = 0.25 * r_vps * np.exp(-2.2 * r_vps**2) * (r_vps < 2.5)
    pcc_rho = 0.02 * np.exp(-3.0 * r_vps**2) * (r_vps < 2.0)

    # Synthetic H6.0.pao with exact ground-state 1s orbital of the synthetic VPS + 2s + 2p
    rcut_pao = 6.0
    x_pao = np.linspace(-8.0, np.log(rcut_pao), 260)
    r_pao = np.exp(x_pao)
    r_fd = np.linspace(0.02, rcut_pao - 0.02, 240)
    dr_fd = float(r_fd[1] - r_fd[0])
    t_fd = (
        np.diag(np.full(len(r_fd), 1.0 / (dr_fd**2)))
        - np.diag(np.full(len(r_fd) - 1, 0.5 / (dr_fd**2)), 1)
        - np.diag(np.full(len(r_fd) - 1, 0.5 / (dr_fd**2)), -1)
    )
    v_fd = -erf(1.2 * r_fd) / r_fd
    _, vecs_fd = _eigh(t_fd + np.diag(v_fd))
    u0_fd = vecs_fd[:, 0]
    if u0_fd[len(u0_fd) // 4] < 0:
        u0_fd = -u0_fd
    s0 = np.interp(r_pao, r_fd, u0_fd / r_fd, left=float(u0_fd[0] / r_fd[0]), right=0.0)
    t_env = np.clip(1.0 - (r_pao / rcut_pao) ** 2, 0.0, 1.0) ** 2
    s1 = (1.0 - 0.5 * r_pao) * np.exp(-0.7 * r_pao) * t_env
    p0 = r_pao * np.exp(-1.1 * r_pao) * t_env
    for arr in (s0, s1, p0):
        norm = float(np.sqrt(np.trapezoid((arr**2) * (r_pao**3), x_pao)))
        arr /= norm
    rho_val = (s0**2) / (4.0 * np.pi)

    pao_lines = [
        "AtomSpecies 1",
        f"radial.cutoff.pao {rcut_pao:.2f}",
        "<valence.charge.density",
        *[f" {xi:.12e} {ri:.12e} {di:.12e}" for xi, ri, di in zip(x_pao, r_pao, rho_val, strict=True)],
        "valence.charge.density>",
        "<pseudo.atomic.orbitals.L=0",
        *[f" {xi:.12e} {ri:.12e} {a0:.12e} {a1:.12e}" for xi, ri, a0, a1 in zip(x_pao, r_pao, s0, s1, strict=True)],
        "pseudo.atomic.orbitals.L=0>",
        "<pseudo.atomic.orbitals.L=1",
        *[f" {xi:.12e} {ri:.12e} {b0:.12e}" for xi, ri, b0 in zip(x_pao, r_pao, p0, strict=True)],
        "pseudo.atomic.orbitals.L=1>",
    ]
    pao_file = pao_dir / "H6.0.pao"
    pao_file.write_text("\n".join(pao_lines) + "\n", encoding="utf-8")

    vps_lines = [
        "AtomSpecies 1",
        "xc.type GGA",
        "valence.electron 1.0",
        "vps.type MBK",
        "j.dependent.pseudo.potentials on",
        "charge.pcc.calc on",
        "<project.energies",
        " 2",
        " 0  1.0  1.0",
        " 1  1.5  0.6",
        "project.energies>",
        "<Pseudo.Potentials",
        *[
            f" {xi:.12e} {ri:.12e} {vc:.12e} {sp:.12e} {sm:.12e} {pp:.12e} {pm:.12e}"
            for xi, ri, vc, sp, sm, pp, pm in zip(
                x_vps, r_vps, v_core, vnl_s_p, vnl_s_m, vnl_p_p, vnl_p_m, strict=True
            )
        ],
        "Pseudo.Potentials>",
        "<density.PCC",
        *[f" {xi:.12e} {ri:.12e} {pc:.12e}" for xi, ri, pc in zip(x_vps, r_vps, pcc_rho, strict=True)],
        "density.PCC>",
    ]
    vps_file = vps_dir / "H_PBE19.vps"
    vps_file.write_text("\n".join(vps_lines) + "\n", encoding="utf-8")

    # 1. Parse VPS directly & via auto-dispatch
    upf = parse_openmx_vps(vps_file)
    upf_auto = parse_pseudopotential(vps_file)
    assert upf.element == "H" and upf.atomic_number == 1 and upf.z_valence == 1.0
    assert upf.functional == "PBE" and upf.has_nlcc and upf.rho_core_bohr3 is not None
    assert len(upf.projectors) == 2
    # Check exact scalar-relativistic j-average for l=1: (2*1.5 + 1*0.6)/3 = 1.2
    np.testing.assert_allclose(upf.dij_ha[1, 1], 1.2, atol=1e-12)
    np.testing.assert_allclose(upf.r_grid_bohr[-1] * upf.v_local_ha[-1], -1.0, atol=1e-4)
    assert upf.max_projector_rcut_bohr < 3.0
    np.testing.assert_allclose(upf.v_local_ha, upf_auto.v_local_ha)

    # 2. Parse PAO as NAO & auto-discover OpenMX directory with strict PP/ORB validation
    bas = parse_openmx_pao_as_nao(pao_file, "H6.0-s2p1")
    assert bas.element == "H" and bas.shell_ls == (0, 0, 1) and bas.num_orbitals == 5
    bmap, umap = discover_pp_orb_maps(data_root, required_species=[1], verify_pp_orb_match=True)
    assert 1 in bmap and 1 in umap and umap[1].rho_atom_4pir2 is not None

    # 3. End-to-end pure-JAX KohnShamDFT using OpenMX PAO + VPS directory (H2 crystal)
    st_h2 = CrystalStructure(
        lattice=np.diag([6.0, 6.0, 6.0]),
        atomic_numbers=np.array([1, 1], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]], dtype=np.float64),
    )
    res = KohnShamDFT(
        st_h2,
        backend="jax",
        xc="PBE",
        ecut=45.0,
        kmesh=(1, 1, 1),
        conv_tol=1e-4,
        basis_dir=data_root,
    ).run()
    assert res.converged and np.isfinite(res.total_energy_ev)
    assert res.h_onsite.shape == (2, 5, 5)
    np.testing.assert_allclose(res.h_onsite, np.swapaxes(res.h_onsite, -1, -2), atol=1e-10)



def test_long_range_unsupervised_dft_otf_and_streaming_cache_wiring(tmp_path: Path) -> None:
    """Verify `long_range=True` integrates cleanly with OTF KS-DFT contexts & streaming disk cache."""
    from generative_h.dft import (
        BoundedStaticContextCache,
        StaticCacheConfig,
        build_single_otf_ks_context,
        discover_pp_orb_maps,
        load_geometry_info_json,
    )

    repo_root = Path(__file__).resolve().parents[2]
    basis_map, upf_map = discover_pp_orb_maps(repo_root / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(repo_root / "tests" / "fixtures" / "tiny" / "train_00_deformed")

    ctx = build_single_otf_ks_context(
        rec.structure_id,
        rec.structure,
        basis_map,
        upf_map,
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=80.0,
        kmesh=(2, 2, 1),
        lr_k_cutoff=2.0,
    )
    assert ctx.graph.lattice is not None and ctx.graph.cart_coords is not None
    assert ctx.graph.k_miller is not None and ctx.graph.k_mask is not None
    assert ctx.graph.s_onsite is not None and ctx.graph.s_offsite is not None

    cache = BoundedStaticContextCache(
        basis_map,
        upf_map,
        backend="otf",
        species_table=(6,),
        cutoff_angstrom=8.7,
        ecut_rho_ry=80.0,
        kmesh=(2, 2, 1),
        lr_k_cutoff=2.0,
        cache_config=StaticCacheConfig(max_ram_entries=1, disk_cache_dir=tmp_path / "cache"),
    )
    inner_1 = cache.get_inner_bundle(rec)
    g1 = inner_1.graph_jax()
    assert g1.k_miller is not None and g1.s_onsite is not None and g1.s_offsite is not None

    # Force disk reload roundtrip to verify optional LR graph fields serialize cleanly
    cache._ram_lru.clear()
    cache.stats.ram_bytes_current = 0
    cache.stats.ram_entries_current = 0
    inner_2 = cache.get_inner_bundle(rec)
    g2 = inner_2.graph_jax()
    assert g2.k_miller is not None and g2.k_mask is not None and g2.lattice is not None
    np.testing.assert_array_equal(np.asarray(g1.k_miller), np.asarray(g2.k_miller))

    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        universal_basis=True,
        super_basis_shells=(0, 0, 1, 1, 2),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=8.7,
        long_range=True,
        lr_k_cutoff=2.0,
    )
    model = GenerativeHModel(cfg, key=jax.random.PRNGKey(77))
    h_on_1, h_off_1 = model(ctx.graph)
    h_on_2, h_off_2 = model(g2)
    assert jnp.all(jnp.isfinite(h_on_1)) and jnp.all(jnp.isfinite(h_off_1))
    assert jnp.all(jnp.isfinite(h_on_2)) and jnp.all(jnp.isfinite(h_off_2))
    np.testing.assert_allclose(np.asarray(h_on_1), np.asarray(h_on_2), atol=1e-12)

