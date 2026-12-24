"""CPU automated unit and numerical parity tests (`T1` & `T2`) for Geometry-Only I/O (`R1`),
Spatial Support Block Partitioning (`R2`), and Pure-JAX On-The-Fly NAO Kohn-Sham Autodiff (`R3`).

Run with:
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pytest -v tests/test_dft_otf.py
"""

from __future__ import annotations

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import generative_h.dft.ks_engine as ks_engine_mod
from generative_h.dft import (
    OTFBlockConfig,
    OTFCapacityOverflowError,
    PeriodicOTFContext,
    UnsupervisedDFTConfig,
    build_label_free_atomic_density,
    build_periodic_ks_contexts,
    build_single_otf_ks_context,
    compile_orbital_basis_table,
    compute_active_grid_indices,
    compute_unsupervised_dft_loss,
    evaluate_ks_energy_and_fock_jax,
    evaluate_ks_energy_and_fock_jit,
    evaluate_ks_energy_breakdown,
    evaluate_ks_grid_density,
    evaluate_nao_orbitals_otf_jax,
    load_geometry_dataset,
    load_geometry_info_json,
    parse_abacus_orb,
    parse_upf_v2,
    partition_active_grid_blocks,
    real_ylm_quantum,
    train_unsupervised_dft,
    validate_dft_backend_options,
)
from generative_h.dft.otf_blocks import ks_electronic_energy_otf_core
from generative_h.graph import build_periodic_graph, enumerate_lattice_translations
from generative_h.io.abacus import BOHR_TO_ANGSTROM
from generative_h.model import GenerativeHConfig, GenerativeHModel

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]
ORB_PATH = REPO_ROOT / "data/pp_orb/C_gga_8au_100Ry_2s2p1d.orb"
UPF_PATH = REPO_ROOT / "data/pp_orb/C_ONCV_PBE-1.0.upf"
TINY_FIXTURES_DIR = REPO_ROOT / "tests/fixtures/tiny"
BILAYER_FIXTURES_DIR = REPO_ROOT / "tests/fixtures/bilayer"


@pytest.fixture(scope="module")
def carbon_basis_and_upf():
    orb = parse_abacus_orb(ORB_PATH)
    upf = parse_upf_v2(UPF_PATH)
    return {6: orb}, {6: upf}


def _make_seeded_conjugate_perturbation(
    graph,
    d_orb: int,
    seed: int = 2026,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build a masked, conjugate-symmetric real-space perturbation `(D_on, D_off)`."""
    rng = np.random.default_rng(seed)
    nm = np.asarray(graph.node_mask, dtype=bool)
    em = np.asarray(graph.edge_mask, dtype=bool)
    conj_idx = np.asarray(graph.conj_edge_index, dtype=np.int32)

    raw_on = rng.standard_normal((len(nm), d_orb, d_orb))
    d_on = 0.5 * (raw_on + np.swapaxes(raw_on, -1, -2))
    d_on[~nm] = 0.0

    raw_off = rng.standard_normal((len(em), d_orb, d_orb))
    d_off = np.zeros_like(raw_off)
    valid_e = np.where(em)[0]
    for e in valid_e:
        ce = int(conj_idx[e])
        sym_blk = 0.5 * (raw_off[e] + raw_off[ce].T)
        d_off[e] = sym_blk
    d_off[~em] = 0.0
    return jnp.asarray(d_on, dtype=jnp.float64), jnp.asarray(d_off, dtype=jnp.float64)


# ==============================================================================
# T1: Geometry-Only Loading, Bilayer Graph/Block Mapping, Edge Cases & Safeguards
# ==============================================================================


def test_t1_bilayer_fixtures_graph_and_block_mapping_without_dense_or_scf(
    carbon_basis_and_upf,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1.1: Verify 64-atom bilayer `bg_6_1` (10,608 edges) & `bg_9_3` (10,674 edges) and block mappings."""
    basis_map, _ = carbon_basis_and_upf

    def _forbid_dense(*_args, **_kwargs):
        raise AssertionError("Dense psi_grid builder must NEVER be called for bilayer structures!")

    def _forbid_scf(*_args, **_kwargs):
        raise AssertionError("SCF must NEVER be invoked during T1 bilayer mapping test!")

    monkeypatch.setattr(ks_engine_mod, "_build_dense_psi_grid_blocks", _forbid_dense)
    monkeypatch.setattr(ks_engine_mod, "run_nao_scf", _forbid_scf)

    ds = load_geometry_dataset(BILAYER_FIXTURES_DIR)
    assert ds.train_ids == ("bg_6_1", "bg_9_3")
    assert ds.val_ids == ()
    assert ds.test_ids == ()

    expected_edges = {"bg_6_1": 10608, "bg_9_3": 10674}
    for rec in ds.iter_records("train"):
        st = rec.structure
        assert st.num_atoms == 64
        assert set(st.atomic_numbers.tolist()) == {6}

        g_raw = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
        n_edges = int(np.sum(np.asarray(g_raw.edge_mask)))
        assert n_edges == expected_edges[rec.structure_id], (
            f"{rec.structure_id}: got {n_edges} edges, expected {expected_edges[rec.structure_id]}"
        )

        # Check block & atom-pair mapping on a coarse 3D grid without building dense orbitals or running SCF
        p_graph = ks_engine_mod._pad_periodic_graph_fast_np(g_raw, 65, n_edges + 1, 8.7)
        (
            blk_grid_idx,
            blk_point_mask,
            _blk_centers,
            _blk_sp,
            blk_img_valid,
            blk_pair_on,
            blk_pair_off,
            blk_pair_idx,
            stats,
        ) = partition_active_grid_blocks(
            st,
            p_graph,
            basis_map,
            (6,),
            grid_shape=(24, 24, 36),
            block_cfg=OTFBlockConfig(target_block_points=512),
        )
        assert stats.num_active_points > 0
        assert int(np.sum(blk_point_mask)) == stats.num_active_points
        active_assigned = blk_grid_idx[blk_point_mask > 0.5]
        assert len(np.unique(active_assigned)) == stats.num_active_points

        # Onsite pairs can only occur on diagonal m1 == m2 of valid images; m1 != m2 never maps to onsite
        off_diag_onsite = blk_pair_on.copy()
        for m in range(stats.img_cap):
            off_diag_onsite[:, m, m] = False
        assert not np.any(off_diag_onsite)

        # Padded image slots never carry onsite or offsite flags
        invalid_img = ~blk_img_valid
        assert not np.any(blk_pair_on & invalid_img[:, :, None])
        assert not np.any(blk_pair_off & invalid_img[:, None, :])
        valid_off_edges = blk_pair_idx[blk_pair_off]
        assert np.all((valid_off_edges >= 0) & (valid_off_edges < n_edges))


def test_t1_two_atom_exhaustive_small_grid_and_block_edge_cases(carbon_basis_and_upf) -> None:
    """T1.2: Non-orthogonal lattice, cross-cell conjugate edges, same-atom-different-image, empty/tail blocks, overflow."""
    basis_map, _ = carbon_basis_and_upf
    ds = load_geometry_dataset(TINY_FIXTURES_DIR)
    assert len(ds.train_ids) == 3
    assert len(ds.val_ids) == 1
    assert len(ds.test_ids) == 1

    for sid in ("test_00_equilibrium", "test_01_strained_rotated3d"):
        rec = ds.get_record(sid)
        st = rec.structure
        # Non-orthogonal lattice check (off-diagonal dot products != 0)
        gram = st.lattice @ st.lattice.T
        off_gram = gram - np.diag(np.diag(gram))
        assert float(np.max(np.abs(off_gram))) > 1.0

        g_raw = build_periodic_graph(st, cutoff=8.7, species_table=(6,))
        n_edges = int(np.sum(np.asarray(g_raw.edge_mask)))
        p_graph = ks_engine_mod._pad_periodic_graph_fast_np(g_raw, 3, n_edges + 3, 8.7)

        # Verify conjugate edge mapping & presence of same-atom-different-image edges (src == dst, shift != 0)
        src_np = np.asarray(p_graph.edge_src)
        dst_np = np.asarray(p_graph.edge_dst)
        sh_np = np.asarray(p_graph.cell_shifts)
        em_np = np.asarray(p_graph.edge_mask, dtype=bool)
        conj_np = np.asarray(p_graph.conj_edge_index)
        same_atom_periodic = em_np & (src_np == dst_np) & np.any(sh_np != 0, axis=-1)
        assert int(np.sum(same_atom_periodic)) > 0
        for e in np.where(em_np)[0]:
            ce = int(conj_np[e])
            assert em_np[ce]
            assert src_np[ce] == dst_np[e] and dst_np[ce] == src_np[e]
            assert np.array_equal(sh_np[ce], -sh_np[e])

        # Exhaustive small-grid check: brute-force every 3D grid point and periodic image
        small_grid = (12, 12, 24)
        n1, n2, n3 = small_grid
        lat_bohr = st.lattice / BOHR_TO_ANGSTROM
        coords_bohr = st.cart_coords / BOHR_TO_ANGSTROM
        rcut = basis_map[6].rcut_bohr

        act_flat, _, _, _ = compute_active_grid_indices(lat_bohr, coords_bohr, rcut, small_grid)
        act_set = set(act_flat.tolist())

        ff1, ff2, ff3 = np.meshgrid(
            np.arange(n1) / n1, np.arange(n2) / n2, np.arange(n3) / n3, indexing="ij"
        )
        all_pts_bohr = np.stack([ff1, ff2, ff3], axis=-1).reshape(-1, 3) @ lat_bohr
        shifts_brute = enumerate_lattice_translations(
            lat_bohr, rcut + float(np.linalg.norm(np.abs(lat_bohr).sum(axis=0))) + 1.0
        )
        brute_centers = np.array(
            [coords_bohr[ia] + (sh @ lat_bohr) for sh in shifts_brute for ia in range(st.num_atoms)]
        )

        # Every grid point within rcut of ANY periodic atom image must be inside `act_set`
        d_all = np.linalg.norm(all_pts_bohr[:, None, :] - brute_centers[None, :, :], axis=-1)
        truly_active = set(np.where(np.min(d_all, axis=1) < rcut)[0].tolist())
        assert truly_active.issubset(act_set)

        # Partition with explicit empty padding block and tail block padding multiple
        (
            blk_grid_idx,
            blk_point_mask,
            blk_centers,
            _blk_sp,
            blk_img_valid,
            blk_pair_on,
            blk_pair_off,
            blk_pair_idx,
            stats,
        ) = partition_active_grid_blocks(
            st,
            p_graph,
            basis_map,
            (6,),
            small_grid,
            block_cfg=OTFBlockConfig(
                target_block_points=40,
                block_pad_multiple=4,
                include_empty_padding_block=True,
            ),
        )
        assert stats.num_blocks_padded % 4 == 0
        assert stats.num_blocks_padded > stats.num_blocks_raw
        per_block_pts = np.sum(blk_point_mask, axis=1)
        assert np.any(per_block_pts == 0.0)
        valid_flat = blk_grid_idx[blk_point_mask > 0.5]
        assert sorted(valid_flat.tolist()) == sorted(act_flat.tolist())

        # Every block retains ALL periodic atom images intersecting ANY point in that block
        for bi in range(stats.num_blocks_padded):
            mask_b = blk_point_mask[bi] > 0.5
            if not np.any(mask_b):
                continue
            pts_b = all_pts_bohr[blk_grid_idx[bi, mask_b]]
            d_b = np.linalg.norm(pts_b[:, None, :] - brute_centers[None, :, :], axis=-1)
            expected_centers = brute_centers[np.min(d_b, axis=0) < rcut]
            kept_centers = blk_centers[bi, blk_img_valid[bi]]
            for ec in expected_centers:
                min_err = float(np.min(np.linalg.norm(kept_centers - ec[None, :], axis=-1)))
                assert min_err < 1e-10, f"Block {bi} missed intersecting atom image at {ec}!"

            m_valid = int(np.sum(blk_img_valid[bi]))
            found_same_atom_offsite = False
            for m1 in range(m_valid):
                for m2 in range(m_valid):
                    if m1 != m2:
                        assert not blk_pair_on[bi, m1, m2]
                        if blk_pair_off[bi, m1, m2]:
                            ee = int(blk_pair_idx[bi, m1, m2])
                            if src_np[ee] == dst_np[ee]:
                                found_same_atom_offsite = True
            assert found_same_atom_offsite

        # Capacity overflow must raise OTFCapacityOverflowError rather than truncating neighbors
        with pytest.raises(
            OTFCapacityOverflowError, match="neighbor truncation is strictly forbidden"
        ):
            partition_active_grid_blocks(
                st,
                p_graph,
                basis_map,
                (6,),
                small_grid,
                block_cfg=OTFBlockConfig(target_block_points=32, max_image_cap=2),
            )


def test_t1_input_validation_errors_and_empty_splits(
    tmp_path: Path,
    carbon_basis_and_upf,
) -> None:
    """T1.3: Missing geometry keys, duplicate/overlapping IDs, empty val/test splits, and unsupported backend/modes."""
    bad_dir = tmp_path / "bad_info"
    bad_dir.mkdir()
    (bad_dir / "info.json").write_text(
        json.dumps({"lattice_angstrom": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "atomic_numbers": [6]}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="cart_coords_angstrom"):
        load_geometry_info_json(bad_dir)

    ok_ds_dir = tmp_path / "ok_ds"
    (ok_ds_dir / "s_alpha").mkdir(parents=True)
    (ok_ds_dir / "s_beta").mkdir(parents=True)
    sample_info = json.loads(
        (TINY_FIXTURES_DIR / "test_00_equilibrium/info.json").read_text(encoding="utf-8")
    )
    sample_info["ignored_extra_field"] = "no_hdf5_needed"
    (ok_ds_dir / "s_alpha/info.json").write_text(json.dumps(sample_info), encoding="utf-8")
    (ok_ds_dir / "s_beta/info.json").write_text(json.dumps(sample_info), encoding="utf-8")
    (ok_ds_dir / "splits.json").write_text(
        json.dumps({"train": ["s_beta", "s_alpha"], "val": [], "test": []}),
        encoding="utf-8",
    )
    ds = load_geometry_dataset(ok_ds_dir)
    assert ds.train_ids == ("s_beta", "s_alpha")
    assert ds.val_ids == ()
    assert ds.test_ids == ()

    (ok_ds_dir / "splits.json").write_text(
        json.dumps({"train": ["s_alpha", "s_alpha"], "val": [], "test": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate structure ID"):
        load_geometry_dataset(ok_ds_dir)

    (ok_ds_dir / "splits.json").write_text(
        json.dumps({"train": ["s_alpha"], "val": ["s_alpha"], "test": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mutually disjoint"):
        load_geometry_dataset(ok_ds_dir)

    (ok_ds_dir / "splits.json").write_text(
        json.dumps({"train": [], "val": ["s_alpha"], "test": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not be empty"):
        load_geometry_dataset(ok_ds_dir)

    with pytest.raises(ValueError, match="Unsupported DFT backend"):
        validate_dft_backend_options("plane_wave")
    with pytest.raises(ValueError, match="generalized_variational"):
        validate_dft_backend_options("otf", loss_mode="full_scf_residual")
    with pytest.raises(ValueError, match="xc_functional='PBE'"):
        validate_dft_backend_options("otf", xc_functional="LDA")
    with pytest.raises(ValueError, match="float64"):
        validate_dft_backend_options("otf", dtype=jnp.float32)

    basis_map, upf_map = carbon_basis_and_upf
    rec = load_geometry_info_json(TINY_FIXTURES_DIR / "test_00_equilibrium")
    ctx_otf = build_single_otf_ks_context(
        rec.structure_id, rec.structure, basis_map, upf_map, ecut_rho_ry=40.0, kmesh=(1, 1, 1)
    )
    m_cfg = GenerativeHConfig(
        shell_ls=basis_map[6].shell_ls,
        species_table=(6,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(0))
    bad_ucfg = UnsupervisedDFTConfig(loss_mode="full_scf_residual", epochs=1)
    with pytest.raises(ValueError, match="generalized_variational"):
        compute_unsupervised_dft_loss(model, ctx_otf, bad_ucfg)
    with pytest.raises(ValueError, match="generalized_variational"):
        train_unsupervised_dft(model, [ctx_otf], basis_map, upf_map, bad_ucfg, verbose=False)


def test_t1_otf_never_calls_dense_builder_and_saves_no_orbital_residuals_and_no_static_name_recompile(
    carbon_basis_and_upf,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1.4: Monkeypatch dense trap, inspect VJP saved residual shapes, and verify zero JIT recompilation across names/coords."""
    basis_map, upf_map = carbon_basis_and_upf

    def _trap_dense(*_args, **_kwargs):
        raise AssertionError("OTF path invoked _build_dense_psi_grid_blocks!")

    monkeypatch.setattr(ks_engine_mod, "_build_dense_psi_grid_blocks", _trap_dense)

    ds = load_geometry_dataset(TINY_FIXTURES_DIR)
    rec0 = ds.get_record("train_00_deformed")
    rec1 = ds.get_record("train_01_deformed")
    g0 = build_periodic_graph(rec0.structure, cutoff=8.7, species_table=(6,))
    g1 = build_periodic_graph(rec1.structure, cutoff=8.7, species_table=(6,))

    ctxs_otf = build_periodic_ks_contexts(
        [(rec0.structure_id, rec0.structure, g0), (rec1.structure_id, rec1.structure, g1)],
        basis_map,
        upf_map,
        ecut_rho_ry=40.0,
        base_kmesh=(1, 1, 1),
        backend="otf",
        otf_block_config=OTFBlockConfig(target_block_points=128),
    )
    ctx0, ctx1 = ctxs_otf[0], ctxs_otf[1]
    assert isinstance(ctx0, PeriodicOTFContext) and isinstance(ctx1, PeriodicOTFContext)
    assert not hasattr(ctx0, "psi_grid")

    r0_on, r0_off = build_label_free_atomic_density(ctx0, basis_map, upf_map)

    b_blocks = ctx0.n_blocks_pad
    m_pad = ctx0.img_cap
    k_pad = ctx0.pts_cap
    d_orb = ctx0.d_orb
    forbidden_shapes = {
        (b_blocks, m_pad * d_orb, k_pad),
        (b_blocks, m_pad, d_orb, k_pad),
        (m_pad * d_orb, b_blocks * k_pad),
    }

    _, vjp_fn = jax.vjp(
        lambda r_pair: ks_electronic_energy_otf_core(
            r_pair,
            ctx0.lattice_bohr,
            ctx0.h1e_onsite_ev,
            ctx0.h1e_offsite_ev,
            ctx0.vloc_full_ha,
            ctx0.g_cart_masked,
            ctx0.coulomb_kernel,
            ctx0.blk_grid_idx,
            ctx0.blk_point_mask,
            ctx0.blk_img_centers_bohr,
            ctx0.blk_img_sp_idx,
            ctx0.blk_img_valid,
            ctx0.blk_pair_is_onsite,
            ctx0.blk_pair_is_offsite,
            ctx0.blk_pair_idx,
            ctx0.basis_table,
            ctx0.omega_bohr3,
            ctx0.dv_bohr3,
            ctx0.grid_shape,
            "PBE",
        ),
        (r0_on, r0_off),
    )
    residual_shapes = [
        tuple(x.shape) for x in jax.tree_util.tree_leaves(vjp_fn) if hasattr(x, "shape")
    ]
    for sh in residual_shapes:
        assert sh not in forbidden_shapes, f"Forbidden stacked orbital tensor saved in VJP: {sh}"
    _ = vjp_fn(jnp.asarray(1.0, dtype=jnp.float64))

    trace_counter = {"count": 0}

    @eqx.filter_jit
    def _traced_otf_eval(c: PeriodicOTFContext, p_on: jax.Array, p_off: jax.Array):
        trace_counter["count"] += 1
        return evaluate_ks_energy_and_fock_jax(c, p_on, p_off)

    _ = _traced_otf_eval(ctx0, r0_on, r0_off)
    r1_on, r1_off = build_label_free_atomic_density(ctx1, basis_map, upf_map)
    _ = _traced_otf_eval(ctx1, r1_on, r1_off)
    assert ctx0.name != ctx1.name
    assert not np.allclose(
        np.asarray(ctx0.cart_coords_angstrom), np.asarray(ctx1.cart_coords_angstrom)
    )
    assert trace_counter["count"] == 1, (
        f"Expected 1 JIT compilation across bucket-aligned structures, got {trace_counter['count']}!"
    )


# ==============================================================================
# T2: Numerical Parity Between `otf` and `dense` Backends (40 Ry, Gamma, PBE, FP64)
# ==============================================================================


def test_t2_orbital_spline_and_real_ylm_pointwise_parity_and_cutoff(carbon_basis_and_upf) -> None:
    """T2.1: Single-point & batch NAO orbital parity (`<= 1e-10`) including `r=0`, `0<r<rcut`, `r=rcut`, `r>rcut`."""
    basis_map, _ = carbon_basis_and_upf
    orb = basis_map[6]
    tbl = compile_orbital_basis_table(basis_map, (6,))
    splines = [CubicSpline(orb.r_grid_bohr, sh.values, extrapolate=False) for sh in orb.shells]

    rng = np.random.default_rng(17)
    dirs = rng.standard_normal((64, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    radii = np.linspace(0.0, orb.rcut_bohr * 1.15, 64)
    radii[0] = 0.0
    radii[48] = orb.rcut_bohr
    pts = dirs * radii[:, None]

    ref = np.zeros((orb.num_orbitals, len(pts)), dtype=np.float64)
    dists = np.linalg.norm(pts, axis=-1)
    inside = dists < orb.rcut_bohr
    d_in = dists[inside]
    ylm_in = real_ylm_quantum(orb.lmax, pts[inside])
    offs = orb.shell_offsets
    for ish, sh in enumerate(orb.shells):
        s0, s1 = offs[ish], offs[ish + 1]
        r_val = np.where(d_in < 1e-12, sh.values[0] if sh.l == 0 else 0.0, splines[ish](d_in))
        ref[s0:s1, inside] = (r_val[:, None] * ylm_in[:, sh.l * sh.l : (sh.l + 1) ** 2]).T

    disp_pad = np.zeros((2, len(pts) + 2, 3), dtype=np.float64)
    disp_pad[0, : len(pts), :] = pts
    disp_pad[1, : len(pts), :] = pts * 0.5
    pt_mask = np.zeros((len(pts) + 2,), dtype=np.float64)
    pt_mask[: len(pts)] = 1.0

    phi_otf = np.asarray(
        evaluate_nao_orbitals_otf_jax(
            jnp.asarray(disp_pad),
            jnp.array([0, 0], dtype=jnp.int32),
            jnp.array([True, False]),
            jnp.asarray(pt_mask),
            tbl,
        )
    )
    phi_valid = phi_otf[: orb.num_orbitals, : len(pts)]
    max_orb_diff = float(np.max(np.abs(phi_valid - ref)))
    print(f"\n[T2.1] Max orbital spline+Ylm abs diff = {max_orb_diff:.3e}")
    assert max_orb_diff <= 1e-10, f"Max orbital diff {max_orb_diff:.3e} > 1e-10"
    assert np.all(phi_valid[:, ~inside] == 0.0)
    assert np.all(phi_otf[:, len(pts) :] == 0.0)
    assert np.all(phi_otf[orb.num_orbitals :, :] == 0.0)


@pytest.mark.parametrize("structure_id", ["test_00_equilibrium", "test_01_strained_rotated3d"])
def test_t2_density_energy_fock_fd_and_model_grad_parity(
    structure_id: str,
    carbon_basis_and_upf,
) -> None:
    """T2.2-T2.6: Full numerical parity across equilibrium & 3D-rotated/strained structures, 2 densities, and 3 block configs."""
    basis_map, upf_map = carbon_basis_and_upf
    rec = load_geometry_info_json(TINY_FIXTURES_DIR / structure_id)
    st = rec.structure
    raw_graph = build_periodic_graph(st, cutoff=8.7, species_table=(6,))

    ctx_dense = build_periodic_ks_contexts(
        [(rec.structure_id, st, raw_graph)],
        basis_map,
        upf_map,
        ecut_rho_ry=40.0,
        base_kmesh=(1, 1, 1),
        backend="dense",
    )[0]

    block_configs = [
        ("blk64", OTFBlockConfig(target_block_points=64)),
        (
            "blk256_pad",
            OTFBlockConfig(
                target_block_points=256,
                block_pad_multiple=3,
                include_empty_padding_block=True,
            ),
        ),
        ("blk96_shuffled", OTFBlockConfig(target_block_points=96, shuffle_blocks_seed=123)),
    ]
    otf_contexts = [
        (
            label,
            build_single_otf_ks_context(
                rec.structure_id,
                st,
                basis_map,
                upf_map,
                raw_graph=raw_graph,
                species_table=(6,),
                ecut_rho_ry=40.0,
                kmesh=(1, 1, 1),
                block_cfg=bcfg,
            ),
        )
        for label, bcfg in block_configs
    ]

    p_atom_on, p_atom_off = build_label_free_atomic_density(ctx_dense, basis_map, upf_map)
    d_on, d_off = _make_seeded_conjugate_perturbation(ctx_dense.graph, ctx_dense.d_orb, seed=2026)
    density_cases = [
        ("atomic_density", p_atom_on, p_atom_off),
        ("perturbed_density", p_atom_on + 0.05 * d_on, p_atom_off + 0.05 * d_off),
    ]

    nm = np.asarray(ctx_dense.graph.node_mask, dtype=bool)
    em = np.asarray(ctx_dense.graph.edge_mask, dtype=bool)
    conj_idx = np.asarray(ctx_dense.graph.conj_edge_index, dtype=np.int32)
    dv = float(ctx_dense.dv_bohr3)

    max_rel_l2_n = 0.0
    max_ne_diff = 0.0
    max_e_per_atom_diff = 0.0
    max_mae_on = 0.0
    max_mae_off = 0.0
    max_h_elem_diff = 0.0

    for dens_label, rho_on, rho_off in density_cases:
        n_dense = np.asarray(evaluate_ks_grid_density(ctx_dense, rho_on, rho_off))
        bd_dense = evaluate_ks_energy_breakdown(ctx_dense, rho_on, rho_off)
        e_dense, h_on_dense, h_off_dense = evaluate_ks_energy_and_fock_jit(
            ctx_dense, rho_on, rho_off
        )
        h_on_d_np = np.asarray(h_on_dense)
        h_off_d_np = np.asarray(h_off_dense)

        for blk_label, ctx_otf in otf_contexts:
            tag = f"{structure_id}|{dens_label}|{blk_label}"
            n_otf = np.asarray(evaluate_ks_grid_density(ctx_otf, rho_on, rho_off))
            rel_l2_n = float(
                np.linalg.norm(n_otf - n_dense) / max(float(np.linalg.norm(n_dense)), 1e-30)
            )
            ne_diff = abs(float(np.sum(n_otf) * dv - np.sum(n_dense) * dv))
            max_rel_l2_n = max(max_rel_l2_n, rel_l2_n)
            max_ne_diff = max(max_ne_diff, ne_diff)
            assert rel_l2_n <= 1e-9, f"[{tag}] Grid density rel L2 {rel_l2_n:.3e} > 1e-9"
            assert ne_diff <= 1e-6, f"[{tag}] Integrated electron diff {ne_diff:.3e} > 1e-6"

            bd_otf = evaluate_ks_energy_breakdown(ctx_otf, rho_on, rho_off)
            e_otf, h_on_otf, h_off_otf = evaluate_ks_energy_and_fock_jit(ctx_otf, rho_on, rho_off)
            e_per_atom_diff = abs(float(e_otf) - float(e_dense)) / float(ctx_otf.n_real_atoms)
            max_e_per_atom_diff = max(max_e_per_atom_diff, e_per_atom_diff)
            assert e_per_atom_diff <= 1e-7, (
                f"[{tag}] Per-atom total energy diff {e_per_atom_diff:.3e} > 1e-7 eV\n"
                f"  dense breakdown: {bd_dense}\n"
                f"  otf   breakdown: {bd_otf}"
            )

            h_on_o_np = np.asarray(h_on_otf)
            h_off_o_np = np.asarray(h_off_otf)
            assert np.all(np.isfinite(h_on_o_np)) and np.all(np.isfinite(h_off_o_np))

            assert np.all(h_on_o_np[~nm] == 0.0)
            assert np.all(h_off_o_np[~em] == 0.0)

            sym_on_err = float(np.max(np.abs(h_on_o_np - np.swapaxes(h_on_o_np, -1, -2))))
            sym_off_err = float(
                np.max(np.abs(h_off_o_np - np.swapaxes(h_off_o_np[conj_idx], -1, -2)))
            )
            assert sym_on_err <= 1e-12 and sym_off_err <= 1e-12

            diff_on_valid = np.abs(h_on_o_np[nm] - h_on_d_np[nm])
            diff_off_valid = np.abs(h_off_o_np[em] - h_off_d_np[em])
            mae_on = float(np.mean(diff_on_valid))
            mae_off = float(np.mean(diff_off_valid))
            max_h_diff = max(float(np.max(diff_on_valid)), float(np.max(diff_off_valid)))
            max_mae_on = max(max_mae_on, mae_on)
            max_mae_off = max(max_mae_off, mae_off)
            max_h_elem_diff = max(max_h_elem_diff, max_h_diff)
            assert mae_on <= 1e-7, f"[{tag}] H_KS onsite MAE {mae_on:.3e} > 1e-7 eV"
            assert mae_off <= 1e-7, f"[{tag}] H_KS offsite MAE {mae_off:.3e} > 1e-7 eV"
            assert max_h_diff <= 1e-5, f"[{tag}] H_KS max abs diff {max_h_diff:.3e} > 1e-5 eV"

    # Central finite-difference directional derivative on P across multiple step sizes vs OTF AD
    ctx_fd = otf_contexts[0][1]
    p_base_on = p_atom_on + 0.05 * d_on
    p_base_off = p_atom_off + 0.05 * d_off
    dir_on, dir_off = _make_seeded_conjugate_perturbation(ctx_fd.graph, ctx_fd.d_orb, seed=99)
    _, h_ad_on, h_ad_off = evaluate_ks_energy_and_fock_jit(ctx_fd, p_base_on, p_base_off)
    ad_dir = float(jnp.sum(h_ad_on * dir_on) + jnp.sum(h_ad_off * dir_off))

    fd_errors: dict[float, float] = {}
    for eps in (1e-2, 1e-4, 1e-5, 1e-6, 1e-7):
        e_plus, _, _ = evaluate_ks_energy_and_fock_jit(
            ctx_fd, p_base_on + eps * dir_on, p_base_off + eps * dir_off
        )
        e_minus, _, _ = evaluate_ks_energy_and_fock_jit(
            ctx_fd, p_base_on - eps * dir_on, p_base_off - eps * dir_off
        )
        fd_val = (float(e_plus) - float(e_minus)) / (2.0 * eps)
        norm_err = abs(ad_dir - fd_val) / max(1.0, abs(ad_dir), abs(fd_val))
        fd_errors[eps] = norm_err
    assert fd_errors[1e-5] < fd_errors[1e-2]
    assert fd_errors[1e-6] <= 1e-5, (
        f"[{structure_id}] Central FD vs AD normalized error {fd_errors[1e-6]:.3e} > 1e-5 (all={fd_errors})"
    )

    # Single-step model forward + parameter gradient parity (`otf` vs `dense`)
    m_cfg = GenerativeHConfig(
        shell_ls=basis_map[6].shell_ls,
        species_table=(6,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        radial_dim=12,
        cutoff=8.7,
    )
    model = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(31))
    u_cfg = UnsupervisedDFTConfig(
        loss_mode="generalized_variational",
        xc_functional="PBE",
        smearing_ev=0.025,
        epochs=1,
    )

    (loss_d, _), grads_d = eqx.filter_value_and_grad(compute_unsupervised_dft_loss, has_aux=True)(
        model, ctx_dense, u_cfg
    )
    (loss_o, _), grads_o = eqx.filter_value_and_grad(compute_unsupervised_dft_loss, has_aux=True)(
        model, ctx_fd, u_cfg
    )
    loss_diff = abs(float(loss_o) - float(loss_d))
    assert loss_diff <= 1e-7, f"[{structure_id}] Loss abs diff {loss_diff:.3e} > 1e-7"

    flat_gd = np.concatenate(
        [np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(grads_d) if x is not None]
    )
    flat_go = np.concatenate(
        [np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(grads_o) if x is not None]
    )
    norm_gd = float(np.linalg.norm(flat_gd))
    norm_go = float(np.linalg.norm(flat_go))
    grad_rel_l2 = float(np.linalg.norm(flat_go - flat_gd)) / max(1.0, norm_go, norm_gd)
    assert grad_rel_l2 <= 1e-5, f"[{structure_id}] Param grad normalized L2 {grad_rel_l2:.3e} > 1e-5"

    print(
        f"\n[T2 {structure_id}] rel_l2_n={max_rel_l2_n:.3e} | dNe={max_ne_diff:.3e} | "
        f"dE/atom={max_e_per_atom_diff:.3e} eV | H_on_MAE={max_mae_on:.3e} eV | "
        f"H_off_MAE={max_mae_off:.3e} eV | H_max={max_h_elem_diff:.3e} eV | "
        f"FD_err(1e-6)={fd_errors[1e-6]:.3e} | dLoss={loss_diff:.3e} | dGrad_L2={grad_rel_l2:.3e}"
    )
