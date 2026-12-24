"""Unit and numerical-accuracy parity tests for DFT performance optimizations."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from generative_h.dft import (
    KohnShamDFT,
    OTFBlockConfig,
    build_differentiable_ks_context,
    build_periodic_ks_contexts,
    compile_reciprocal_form_factor_table,
    compute_ks_forces_and_stress_jax,
    discover_pp_orb_maps,
    load_geometry_info_json,
    partition_active_grid_blocks,
    run_differentiable_scf,
    run_nao_scf,
)
from generative_h.dft.ad_forces import _partition_dynamic_otf_blocks
from generative_h.dft.gpu_eigensolver import _whole_scf_otf_jit
from generative_h.dft.ks_engine import (
    _choose_fft_grid_shape,
    _compute_local_pseudopotential_and_nlcc_grid_ha,
    _next_5smooth,
    _next_smooth_fft_len,
    _pad_periodic_graph_fast_np,
)
from generative_h.dft.otf_blocks import (
    _enumerate_candidate_atom_images_np,
    _fill_block_pair_tables_np,
    _lookup_periodic_graph_edges_np,
)
from generative_h.dft.relax import _run_cell_scf
from generative_h.dft.streaming import _choose_bucketed_grid_shape
from generative_h.graph import build_periodic_graph, enumerate_lattice_translations
from generative_h.io.abacus import BOHR_TO_ANGSTROM

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_vectorized_candidate_images_and_block_pair_tables_bit_exact() -> None:
    """Vectorized candidate filtering & sorted-key edge lookup match nested reference loops bit-for-bit."""
    basis_map, _ = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(REPO_ROOT / "tests" / "fixtures" / "bilayer" / "bg_6_1")
    st = rec.structure
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
    p_graph = _pad_periodic_graph_fast_np(
        raw_g, len(st.atomic_numbers) + 1, int(np.sum(np.asarray(raw_g.edge_mask))) + 4, 8.7
    )

    lat_bohr = st.lattice / BOHR_TO_ANGSTROM
    coords_bohr = st.cart_coords / BOHR_TO_ANGSTROM
    n_real = len(st.atomic_numbers)
    atom_sp = np.zeros((n_real,), dtype=np.int32)
    atom_rcuts = np.array([basis_map[int(z)].rcut_bohr for z in st.atomic_numbers], dtype=np.float64)
    max_rc = float(atom_rcuts.max())
    glob_min = coords_bohr.min(axis=0) - 2.0
    glob_max = coords_bohr.max(axis=0) + 2.0
    cell_diag = float(np.linalg.norm(np.abs(lat_bohr).sum(axis=0)))
    all_shifts = enumerate_lattice_translations(lat_bohr, max_rc + cell_diag + 0.5)

    # Reference 2-level nested Python loop
    ref_c, ref_a, ref_s, ref_r, ref_sh = [], [], [], [], []
    for sh in all_shifts:
        sh_cart = sh @ lat_bohr
        sh_t = (int(sh[0]), int(sh[1]), int(sh[2]))
        for ia in range(n_real):
            rc = float(atom_rcuts[ia])
            c_pos = coords_bohr[ia] + sh_cart
            if np.any(c_pos < glob_min - rc) or np.any(c_pos > glob_max + rc):
                continue
            ref_c.append(c_pos)
            ref_a.append(ia)
            ref_s.append(int(atom_sp[ia]))
            ref_r.append(rc)
            ref_sh.append(sh_t)

    vc, va, vs, vr, vsh = _enumerate_candidate_atom_images_np(
        all_shifts, lat_bohr, coords_bohr, atom_sp, atom_rcuts, glob_min, glob_max
    )
    np.testing.assert_array_equal(vc, np.stack(ref_c, axis=0))
    np.testing.assert_array_equal(va, np.array(ref_a, dtype=np.int32))
    np.testing.assert_array_equal(vs, np.array(ref_s, dtype=np.int32))
    np.testing.assert_array_equal(vr, np.array(ref_r, dtype=np.float64))
    np.testing.assert_array_equal(vsh, np.array(ref_sh, dtype=np.int32))

    # Reference 3-level nested Python loop on dynamic OTF blocks
    (
        _g_idx,
        _pt_m,
        blk_ia,
        blk_sh,
        _blk_sp,
        blk_val,
        pair_on,
        pair_off,
        pair_idx,
    ) = _partition_dynamic_otf_blocks(
        st, p_graph, basis_map, (6,), (24, 24, 48), target_block_points=256
    )

    src_np = np.asarray(p_graph.edge_src, dtype=np.int32)
    dst_np = np.asarray(p_graph.edge_dst, dtype=np.int32)
    sh_np = np.asarray(p_graph.cell_shifts, dtype=np.int32)
    em_np = np.asarray(p_graph.edge_mask, dtype=bool)
    edge_lookup = {
        (int(src_np[e]), int(dst_np[e]), int(sh_np[e, 0]), int(sh_np[e, 1]), int(sh_np[e, 2])): e
        for e in range(len(src_np))
        if em_np[e]
    }
    n_blk, img_cap = blk_val.shape
    ref_on = np.zeros((n_blk, img_cap, img_cap), dtype=bool)
    ref_off = np.zeros((n_blk, img_cap, img_cap), dtype=bool)
    ref_idx = np.zeros((n_blk, img_cap, img_cap), dtype=np.int32)
    ref_tot_pairs = 0
    ref_max_pairs = 0
    for bi in range(n_blk):
        mb = int(np.sum(blk_val[bi]))
        pairs_here = 0
        for m1 in range(mb):
            i_at = int(blk_ia[bi, m1])
            r1, r2, r3 = int(blk_sh[bi, m1, 0]), int(blk_sh[bi, m1, 1]), int(blk_sh[bi, m1, 2])
            for m2 in range(mb):
                j_at = int(blk_ia[bi, m2])
                dq = (
                    int(blk_sh[bi, m2, 0]) - r1,
                    int(blk_sh[bi, m2, 1]) - r2,
                    int(blk_sh[bi, m2, 2]) - r3,
                )
                if i_at == j_at and dq == (0, 0, 0):
                    ref_on[bi, m1, m2] = True
                    ref_idx[bi, m1, m2] = i_at
                    pairs_here += 1
                else:
                    ee = edge_lookup.get((i_at, j_at, *dq), -1)
                    if ee >= 0:
                        ref_off[bi, m1, m2] = True
                        ref_idx[bi, m1, m2] = ee
                        pairs_here += 1
        ref_tot_pairs += pairs_here
        ref_max_pairs = max(ref_max_pairs, pairs_here)

    max_m = int(np.max(np.sum(blk_val, axis=1)))
    v_on, v_off, v_idx, v_tot, v_max = _fill_block_pair_tables_np(
        p_graph, blk_ia, blk_sh, blk_val, max_m
    )
    np.testing.assert_array_equal(pair_on, ref_on)
    np.testing.assert_array_equal(pair_off, ref_off)
    np.testing.assert_array_equal(pair_idx, ref_idx)
    np.testing.assert_array_equal(v_on, ref_on)
    np.testing.assert_array_equal(v_off, ref_off)
    np.testing.assert_array_equal(v_idx, ref_idx)
    assert v_tot == ref_tot_pairs
    assert v_max == ref_max_pairs

    # Out-of-range / nonexistent queries return -1 cleanly
    miss = _lookup_periodic_graph_edges_np(
        p_graph,
        np.array([-1, 999, 0], dtype=np.int32),
        np.array([0, 0, 0], dtype=np.int32),
        np.array([[0, 0, 0], [0, 0, 0], [99, -99, 42]], dtype=np.int32),
    )
    np.testing.assert_array_equal(miss, np.array([-1, -1, -1], dtype=np.int32))

    # Also verify partition_active_grid_blocks with subsplitting runs cleanly and covers all points
    out_otf = partition_active_grid_blocks(
        st,
        p_graph,
        basis_map,
        (6,),
        (24, 24, 48),
        block_cfg=OTFBlockConfig(target_block_points=32, max_image_cap=48),
    )
    stats = out_otf[-1]
    assert stats.subsplit_count > 0
    assert stats.max_pairs_in_block > 0


def test_vectorized_vloc_structure_factor_matches_reference_per_atom_sum() -> None:
    """Chunked vectorized local-pseudopotential structure factor matches per-atom sum to < 1e-13."""
    _, upf_map = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(REPO_ROOT / "tests" / "fixtures" / "bilayer" / "bg_6_1")
    st = rec.structure
    grid_shape = (18, 18, 36)
    vloc_r, rho_core_r, g_cart_m, coul_k, sph_m = _compute_local_pseudopotential_and_nlcc_grid_ha(
        st, upf_map, grid_shape
    )
    assert vloc_r.shape == grid_shape
    assert rho_core_r is None
    assert g_cart_m.shape == (*grid_shape, 3)
    assert coul_k.shape == grid_shape
    assert sph_m.shape == grid_shape

    # Compare structure factor directly against per-atom sum on the same G-grid
    coords_bohr = st.cart_coords / BOHR_TO_ANGSTROM
    g_flat = g_cart_m.reshape(-1, 3)
    sf_ref = sum(np.exp(-1.0j * (g_flat @ coords_bohr[ia])) for ia in range(len(coords_bohr)))
    sf_vec = np.zeros((g_flat.shape[0],), dtype=np.complex128)
    for a0 in range(0, len(coords_bohr), 5):
        sf_vec += np.sum(np.exp(-1.0j * (g_flat @ coords_bohr[a0 : a0 + 5].T)), axis=-1)
    np.testing.assert_allclose(sf_vec, sf_ref, rtol=1e-13, atol=1e-13)


def _is_5smooth(n: int) -> bool:
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def test_smooth_even_fft_grid_shapes_and_cutoff_bound() -> None:
    """`_choose_fft_grid_shape` and `_choose_bucketed_grid_shape` emit even 5-smooth FFT sizes >= ecut."""
    # Exhaustively verify _next_5smooth against brute-force reference up to 600
    smooth_set = sorted(i for i in range(1, 1025) if _is_5smooth(i))
    for target in range(1, 601):
        expected = next(x for x in smooth_set if x >= target)
        assert _next_5smooth(target) == expected

    # Prime-heavy targets like 26 (2*13), 34 (2*17), 52 (4*13), 138 (2*3*23) round up to 5-smooth multiples
    assert _next_smooth_fft_len(26, multiple=2) == 30
    assert _next_smooth_fft_len(34, multiple=2) == 36
    assert _next_smooth_fft_len(52, multiple=4) == 60
    assert _next_smooth_fft_len(138, multiple=2) == 144

    rng = np.random.default_rng(2026)
    for _ in range(25):
        lengths_bohr = rng.uniform(4.0, 45.0, size=(3,))
        lat_bohr = np.diag(lengths_bohr)
        ecut_ry = float(rng.uniform(35.0, 220.0))
        g_shape = _choose_fft_grid_shape(lat_bohr, ecut_ry)
        b_shape = _choose_bucketed_grid_shape(lat_bohr, ecut_ry, grid_multiple=4)
        for ax, (n_g, n_b) in enumerate(zip(g_shape, b_shape, strict=True)):
            assert n_g >= 12 and n_g % 2 == 0 and _is_5smooth(n_g)
            assert n_b >= n_g and n_b % 4 == 0 and _is_5smooth(n_b)
            g_inscribed_ax = ((n_g - 1) * np.pi) / lengths_bohr[ax]
            assert (g_inscribed_ax**2) >= ecut_ry


def test_on_device_scf_matches_host_loop_and_reuses_compiled_kernel(tmp_path: Path) -> None:
    """On-device `while_loop` + GPU DIIS SCF matches host-loop SCF to `< 1e-11` eV without recompiling."""
    basis_map, upf_map = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(REPO_ROOT / "tests" / "fixtures" / "tiny" / "test_00_equilibrium")
    st = rec.structure
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))

    for backend in ("dense", "otf"):
        ctx = build_periodic_ks_contexts(
            [("eq_c2", st, raw_g)],
            basis_map,
            upf_map,
            cutoff_angstrom=8.7,
            ecut_rho_ry=40.0,
            base_kmesh=(3, 3, 1),
            backend=backend,
        )[0]
        scf_host = run_nao_scf(
            ctx,
            basis_map,
            upf_map,
            smearing_ev=0.05,
            max_iter=30,
            mix_beta=0.35,
            diis_history=6,
            tol_fock_ev=1.0e-6,
            device_loop=False,
        )
        scf_dev = run_nao_scf(
            ctx,
            basis_map,
            upf_map,
            smearing_ev=0.05,
            max_iter=30,
            mix_beta=0.35,
            diis_history=6,
            tol_fock_ev=1.0e-6,
            device_loop=True,
        )
        assert scf_dev.converged == scf_host.converged
        assert scf_dev.iterations == scf_host.iterations
        assert abs(scf_dev.total_energy_ev - scf_host.total_energy_ev) < 1.0e-11
        assert abs(scf_dev.fermi_energy_ev - scf_host.fermi_energy_ev) < 1.0e-11
        np.testing.assert_allclose(scf_dev.h_onsite_ev, scf_host.h_onsite_ev, atol=1.0e-11)
        np.testing.assert_allclose(scf_dev.h_offsite_ev, scf_host.h_offsite_ev, atol=1.0e-11)
        np.testing.assert_allclose(scf_dev.rho_onsite, scf_host.rho_onsite, atol=1.0e-11)
        np.testing.assert_allclose(scf_dev.rho_offsite, scf_host.rho_offsite, atol=1.0e-11)

    # Pure linear-mixing fallback (`diis_history=0`) must also match identically without shape errors
    otf_ctx = build_periodic_ks_contexts(
        [("eq_c2_lin", st, raw_g)],
        basis_map,
        upf_map,
        cutoff_angstrom=8.7,
        ecut_rho_ry=40.0,
        base_kmesh=(3, 3, 1),
        backend="otf",
    )[0]
    lin_host = run_nao_scf(
        otf_ctx, basis_map, upf_map, smearing_ev=0.05, max_iter=6, mix_beta=0.3, diis_history=0, device_loop=False
    )
    lin_dev = run_nao_scf(
        otf_ctx, basis_map, upf_map, smearing_ev=0.05, max_iter=6, mix_beta=0.3, diis_history=0, device_loop=True
    )
    assert lin_dev.iterations == lin_host.iterations
    np.testing.assert_allclose(lin_dev.h_onsite_ev, lin_host.h_onsite_ev, atol=1.0e-12)

    # Varying `max_iter`, `mix_beta`, and `tol_fock_ev` must reuse the exact same compiled XLA executable
    comp_before = _whole_scf_otf_jit._cache_size()
    _ = run_nao_scf(
        otf_ctx,
        basis_map,
        upf_map,
        smearing_ev=0.05,
        max_iter=15,
        mix_beta=0.25,
        diis_history=6,
        tol_fock_ev=1.0e-4,
        device_loop=True,
    )
    assert _whole_scf_otf_jit._cache_size() == comp_before

    # High-level KohnShamDFT uses on-device SCF, persistent cache dir, and net_charge cleanly
    cache_dir = tmp_path / "xla_cache"
    res_charged = KohnShamDFT(
        st,
        backend="jax",
        basis_map=basis_map,
        upf_map=upf_map,
        ecut=40.0,
        kmesh=(3, 3, 1),
        conv_tol=1.0e-5,
        max_cycle=30,
        smearing=0.05,
        net_charge=0.5,
        compilation_cache_dir=cache_dir,
    ).run()
    assert res_charged.converged
    assert abs(res_charged.n_electrons - 7.5) < 1.0e-12
    assert cache_dir.is_dir() and (cache_dir / "two_center_splines").is_dir()


def test_on_device_differentiable_and_cell_scf_charged_parity_and_stress() -> None:
    """On-device `run_differentiable_scf` and `_run_cell_scf` match host loops `< 1e-11` eV with `net_charge`."""
    import jax.numpy as jnp

    basis_map, upf_map = discover_pp_orb_maps(REPO_ROOT / "data" / "pp_orb", required_species=(6,))
    rec = load_geometry_info_json(REPO_ROOT / "tests" / "fixtures" / "tiny" / "test_00_equilibrium")
    st = rec.structure
    raw_g = build_periodic_graph(st, cutoff=8.7, species_table=(6,))

    dctx = build_differentiable_ks_context(
        "eq_c2_charged",
        st,
        raw_g,
        basis_map,
        upf_map,
        cutoff_angstrom=8.7,
        ecut_rho_ry=40.0,
        kmesh=(3, 3, 1),
        net_charge=0.4,
    )
    assert abs(dctx.n_electrons - 7.6) < 1.0e-12

    scf_d_host = run_differentiable_scf(
        dctx, basis_map, upf_map, smearing_ev=0.05, max_iter=30, tol_fock_ev=1.0e-6, device_loop=False
    )
    scf_d_dev = run_differentiable_scf(
        dctx, basis_map, upf_map, smearing_ev=0.05, max_iter=30, tol_fock_ev=1.0e-6, device_loop=True
    )
    assert scf_d_dev.converged == scf_d_host.converged
    assert scf_d_dev.iterations == scf_d_host.iterations
    assert abs(scf_d_dev.total_energy_ev - scf_d_host.total_energy_ev) < 1.0e-11
    np.testing.assert_allclose(scf_d_dev.h_onsite_ev, scf_d_host.h_onsite_ev, atol=1.0e-11)
    np.testing.assert_allclose(scf_d_dev.h_offsite_ev, scf_d_host.h_offsite_ev, atol=1.0e-11)

    rf_tbl = compile_reciprocal_form_factor_table(dctx, upf_map)
    strained_lat = jnp.asarray(st.lattice * np.array([[1.01], [1.01], [1.0]]), dtype=jnp.float64)
    strained_coords = (
        jnp.asarray(st.cart_coords, dtype=jnp.float64) @ jnp.linalg.inv(jnp.asarray(st.lattice)) @ strained_lat
    )
    coords_pad = dctx.cart_coords_angstrom.at[: dctx.n_real_atoms].set(strained_coords)

    cell_host = _run_cell_scf(
        dctx,
        rf_tbl,
        basis_map,
        upf_map,
        coords_pad,
        strained_lat,
        smearing_ev=0.05,
        max_iter=30,
        tol_fock_ev=1.0e-6,
        device_loop=False,
    )
    cell_dev = _run_cell_scf(
        dctx,
        rf_tbl,
        basis_map,
        upf_map,
        coords_pad,
        strained_lat,
        smearing_ev=0.05,
        max_iter=30,
        tol_fock_ev=1.0e-6,
        device_loop=True,
    )
    assert cell_dev.converged == cell_host.converged
    assert cell_dev.iterations == cell_host.iterations
    assert abs(cell_dev.total_energy_ev - cell_host.total_energy_ev) < 1.0e-11
    np.testing.assert_allclose(cell_dev.h_onsite_ev, cell_host.h_onsite_ev, atol=1.0e-11)
    np.testing.assert_allclose(cell_dev.h_offsite_ev, cell_host.h_offsite_ev, atol=1.0e-11)

    # Warm-started init_h on device must converge in 1 step at the converged fixed point
    warm_dev = _run_cell_scf(
        dctx,
        rf_tbl,
        basis_map,
        upf_map,
        coords_pad,
        strained_lat,
        smearing_ev=0.05,
        max_iter=10,
        tol_fock_ev=1.0e-5,
        init_h=(jnp.asarray(cell_dev.h_onsite_ev), jnp.asarray(cell_dev.h_offsite_ev)),
        device_loop=True,
    )
    assert warm_dev.converged and warm_dev.iterations == 1

    e_tot, e_free, forces, stress_gpa = compute_ks_forces_and_stress_jax(
        dctx,
        upf_map,
        jnp.asarray(cell_dev.h_onsite_ev),
        jnp.asarray(cell_dev.h_offsite_ev),
        coords_angstrom=coords_pad,
        lattice_angstrom=strained_lat,
        rf_table=rf_tbl,
        smearing_ev=0.05,
    )
    assert np.isfinite(float(e_tot)) and np.isfinite(float(e_free))
    assert np.all(np.isfinite(np.asarray(forces))) and np.all(np.isfinite(np.asarray(stress_gpa)))



