"""CPU automated unit tests (`T3` & `T4`) for 4-Tier Bounded Caching, Streaming Update Schedule,
Checkpoint Serialization Round-Trip (`R4`), and CLI `--dry-run` Interface.

Run with:
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pytest -v tests/test_dft_streaming.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import generative_h.dft.ks_engine as ks_engine_mod
import generative_h.dft.otf_blocks as otf_blocks_mod
import generative_h.dft.streaming as streaming_mod
from generative_h.dft import (
    ActiveContextTracker,
    BoundedStaticContextCache,
    DynamicTargetStore,
    GeometryRecord,
    OTFBlockConfig,
    OuterEvalOutput,
    ResumeCheckpointError,
    StaticCacheConfig,
    UnsupervisedDFTConfig,
    load_fock_target_cache,
    load_geometry_dataset,
    load_streaming_resume_state,
    parse_abacus_orb,
    parse_upf_v2,
    run_streaming_unsupervised_schedule,
    train_unsupervised_dft_streaming,
)
from generative_h.graph import CrystalStructure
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


def _make_virtual_record(idx: int, n_atoms: int = 2) -> GeometryRecord:
    lat = np.array(
        [[2.46 + 0.001 * (idx % 7), 0.0, 0.0], [-1.23, 2.130422, 0.0], [0.0, 0.0, 15.0]],
        dtype=np.float64,
    )
    z = np.full((n_atoms,), 6, dtype=np.int32)
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for ia in range(n_atoms):
        coords[ia] = [0.2 * ia + 1e-3 * idx, 0.3 * ia, 7.5]
    return GeometryRecord(
        structure_id=f"virt_{idx:03d}",
        structure=CrystalStructure(lattice=lat, atomic_numbers=z, cart_coords=coords),
        info_path=Path(f"virtual/virt_{idx:03d}/info.json"),
    )


# ==============================================================================
# T3: Mocked Streaming Update Order, 180-Sample Active Window, Bounded Cache & Resume
# ==============================================================================


def test_t3a_three_ids_two_inner_steps_two_epochs_schedule_and_id_keyed_mixing() -> None:
    """T3.a: Verify 1 weighted atomic init, frozen outer refresh -> inner permutations, ID-keyed beta mixing, and model selection."""
    rec_a = _make_virtual_record(0, n_atoms=2)
    rec_b = _make_virtual_record(1, n_atoms=2)
    rec_c = _make_virtual_record(2, n_atoms=4)
    records = [rec_a, rec_b, rec_c]
    id_val = {"virt_000": 10.0, "virt_001": 20.0, "virt_002": 50.0}

    events: list[str] = []
    outer_seen_models: list[float] = []
    inner_seen_targets: list[tuple[str, float]] = []

    def _apply_init(m: jnp.ndarray, blocks: np.ndarray) -> jnp.ndarray:
        return m + jnp.asarray(blocks[0, 0, 0], dtype=jnp.float64)

    def _atomic_init(rec: GeometryRecord, tracker: ActiveContextTracker):
        with tracker.track(rec.structure_id):
            events.append(f"init:{rec.structure_id}")
            n_at = len(rec.structure.atomic_numbers)
            val = id_val[rec.structure_id]
            h0 = np.full((n_at, 2, 2), val, dtype=np.float64)
            return rec.structure.atomic_numbers, h0

    def _outer_fock(
        m: jnp.ndarray, rec: GeometryRecord, tracker: ActiveContextTracker
    ) -> OuterEvalOutput:
        with tracker.track(rec.structure_id):
            m_scalar = float(m[0])
            events.append(f"outer:{rec.structure_id}:m={m_scalar:.6f}")
            outer_seen_models.append(m_scalar)
            h_val = id_val[rec.structure_id] + 0.1 * m_scalar
            h_on = np.full((1, 2, 2), h_val, dtype=np.float64)
            h_off = np.full((1, 2, 2), 0.5 * h_val, dtype=np.float64)
            return OuterEvalOutput(
                e_free_per_atom_ev=-100.0 + h_val,
                h_ks_onsite_np=h_on,
                h_ks_offsite_np=h_off,
                scf_onsite_mae_mev=abs(m_scalar - h_val),
                scf_offsite_mae_mev=0.5 * abs(m_scalar - h_val),
                scf_overall_mae_mev=0.75 * abs(m_scalar - h_val),
            )

    def _inner_step(
        m: jnp.ndarray,
        o_state: jnp.ndarray,
        rec: GeometryRecord,
        t_on: np.ndarray,
        t_off: np.ndarray,
        step_idx: int,
    ):
        t_val = float(t_on[0, 0, 0])
        assert abs(float(t_off[0, 0, 0]) - 0.5 * t_val) < 1e-12
        events.append(f"inner:{rec.structure_id}")
        inner_seen_targets.append((rec.structure_id, t_val))
        new_m = m + jnp.asarray(0.25, dtype=jnp.float64)
        new_o = o_state + jnp.asarray(1.0, dtype=jnp.float64)
        ortho_rms_mev = 4.0 if step_idx < 6 else 9.0
        return new_m, new_o, abs(float(new_m[0]) - t_val), ortho_rms_mev

    cfg = UnsupervisedDFTConfig(
        epochs=2,
        inner_steps=2,
        target_mix_beta=0.6,
        init_from_atomic_fock=True,
        seed=7,
    )
    with pytest.raises(TypeError, match="multi-pass"):
        run_streaming_unsupervised_schedule(
            train_source=iter(records),
            initial_model=jnp.zeros((1,), dtype=jnp.float64),
            initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
            config=cfg,
            species_table=(6,),
            species_orbital_dims={6: 2},
            apply_onsite_init_fn=_apply_init,
            atomic_init_fn=_atomic_init,
            outer_fock_fn=_outer_fock,
            inner_step_fn=_inner_step,
            verbose=False,
        )

    target_store = DynamicTargetStore()
    tracker = ActiveContextTracker(prefetch_depth=0)
    best_m, hist = run_streaming_unsupervised_schedule(
        train_source=records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init,
        atomic_init_fn=_atomic_init,
        outer_fock_fn=_outer_fock,
        inner_step_fn=_inner_step,
        tracker=tracker,
        target_store=target_store,
        verbose=False,
    )

    expected_m0 = 32.5
    assert [e for e in events[:3]] == ["init:virt_000", "init:virt_001", "init:virt_002"]

    assert all(e.startswith("outer:") for e in events[3:6])
    assert outer_seen_models[:3] == [expected_m0, expected_m0, expected_m0]
    assert all(e.startswith("inner:") for e in events[6:12])
    ep1_perm1 = [sid for sid, _ in inner_seen_targets[0:3]]
    ep1_perm2 = [sid for sid, _ in inner_seen_targets[3:6]]
    assert sorted(ep1_perm1) == ["virt_000", "virt_001", "virt_002"]
    assert sorted(ep1_perm2) == ["virt_000", "virt_001", "virt_002"]
    for sid, t_val in inner_seen_targets[:6]:
        assert abs(t_val - (id_val[sid] + 0.1 * expected_m0)) < 1e-12

    expected_m1 = expected_m0 + 6 * 0.25
    assert all(e.startswith("outer:") for e in events[12:15])
    assert outer_seen_models[3:6] == [expected_m1, expected_m1, expected_m1]
    assert all(e.startswith("inner:") for e in events[15:21])
    assert all(e.startswith("outer:") for e in events[21:24])
    expected_m2 = expected_m1 + 6 * 0.25
    assert outer_seen_models[6:9] == [expected_m2, expected_m2, expected_m2]

    beta = 0.6
    for sid, t_val in inner_seen_targets[6:12]:
        t1 = id_val[sid] + 0.1 * expected_m0
        h2 = id_val[sid] + 0.1 * expected_m1
        expected_mixed = (1.0 - beta) * t1 + beta * h2
        assert abs(t_val - expected_mixed) < 1e-12

    assert len(hist) == 2
    assert abs(float(best_m[0]) - expected_m1) < 1e-12
    assert tracker.peak_live_count == 1
    assert tracker.live_count == 0


def test_t3b_180_virtual_structures_four_inner_steps_bounded_active_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3.b: 180 virtual IDs x 4 inner steps x 1 epoch -> 180 refreshes, 720 updates, live <= 1+prefetch, zero DFT allocs."""
    for mod, attr in [
        (ks_engine_mod, "_build_dense_psi_grid_blocks"),
        (otf_blocks_mod, "partition_active_grid_blocks"),
        (streaming_mod, "compute_one_electron_matrices"),
    ]:
        monkeypatch.setattr(
            mod,
            attr,
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("Real DFT kernel called during virtual 180-structure schedule test!")
            ),
        )

    virtual_records = [_make_virtual_record(i, n_atoms=2) for i in range(180)]
    counts = {"init": 0, "outer": 0, "inner": 0}
    tracker = ActiveContextTracker(prefetch_depth=0)

    with tracker.track("probe_0"):
        with pytest.raises(RuntimeError, match="Active heavy KS context limit exceeded"):
            with tracker.track("probe_1"):
                pass
    assert tracker.live_count == 0
    tracker.peak_live_count = 0

    def _atomic_init(rec: GeometryRecord, trk: ActiveContextTracker):
        with trk.track(rec.structure_id):
            counts["init"] += 1
            return rec.structure.atomic_numbers, np.ones((2, 1, 1), dtype=np.float64)

    def _outer_fock(
        m: jnp.ndarray, rec: GeometryRecord, trk: ActiveContextTracker
    ) -> OuterEvalOutput:
        with trk.track(rec.structure_id):
            counts["outer"] += 1
            val = float(m[0]) + 1.0
            return OuterEvalOutput(
                e_free_per_atom_ev=-10.0,
                h_ks_onsite_np=np.full((1, 1, 1), val, dtype=np.float64),
                h_ks_offsite_np=np.full((1, 1, 1), val, dtype=np.float64),
                scf_onsite_mae_mev=1.0,
                scf_offsite_mae_mev=1.0,
                scf_overall_mae_mev=1.0,
            )

    def _inner_step(m, o_state, _rec, _t_on, _t_off, _step):
        counts["inner"] += 1
        assert tracker.live_count == 0
        return m + 0.01, o_state + 1.0, 0.5, 2.0

    cfg = UnsupervisedDFTConfig(epochs=1, inner_steps=4, init_from_atomic_fock=True, seed=42)
    _, hist = run_streaming_unsupervised_schedule(
        train_source=virtual_records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg,
        species_table=(6,),
        species_orbital_dims={6: 1},
        apply_onsite_init_fn=lambda m, b: m + float(b[0, 0, 0]),
        atomic_init_fn=_atomic_init,
        outer_fock_fn=_outer_fock,
        inner_step_fn=_inner_step,
        tracker=tracker,
        verbose=False,
    )
    assert len(hist) == 1
    assert counts["init"] == 180
    assert counts["outer"] == 360
    assert counts["inner"] == 720
    assert tracker.peak_live_count == 1
    assert tracker.live_count == 0


def test_t3c_bounded_static_cache_hit_eviction_and_config_invalidation(
    tmp_path: Path,
    carbon_basis_and_upf,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3.c: Verify static RAM/disk cache hits, zero rebuild across epochs, LRU eviction, and config invalidation."""
    basis_map, upf_map = carbon_basis_and_upf
    ds = load_geometry_dataset(TINY_FIXTURES_DIR)
    recs = [
        ds.get_record("train_00_deformed"),
        ds.get_record("train_01_deformed"),
        ds.get_record("train_08_deformed"),
        ds.get_record("test_00_equilibrium"),
    ]

    build_calls = {"one_electron": 0}
    orig_1e = streaming_mod.compute_one_electron_matrices

    def _spy_1e(*args, **kwargs):
        build_calls["one_electron"] += 1
        return orig_1e(*args, **kwargs)

    monkeypatch.setattr(streaming_mod, "compute_one_electron_matrices", _spy_1e)

    disk_dir = tmp_path / "static_shards"
    cache = BoundedStaticContextCache(
        basis_map,
        upf_map,
        backend="otf",
        ecut_rho_ry=40.0,
        kmesh=(1, 1, 1),
        otf_block_config=OTFBlockConfig(target_block_points=128),
        cache_config=StaticCacheConfig(
            max_ram_entries=2,
            max_ram_bytes=64 * 1024 * 1024,
            disk_cache_dir=disk_dir,
            max_disk_entries=3,
            max_disk_bytes=128 * 1024 * 1024,
        ),
    )

    ib0 = cache.get_inner_bundle(recs[0])
    assert ib0.n_real_atoms == 2
    assert cache.stats.otf_block_builds == 0
    assert cache.stats.inner_grid_loads == 0
    assert build_calls["one_electron"] == 1

    _ = cache.get_inner_bundle(recs[1])
    assert build_calls["one_electron"] == 2
    _ = cache.get_inner_bundle(recs[0])
    _ = cache.get_inner_bundle(recs[1])
    assert build_calls["one_electron"] == 2
    assert cache.stats.ram_hits == 2
    assert cache.stats.hit_rate > 0.0

    # Checkout outer context on recs[0] updates its disk shard (`disk_lru` order becomes [recs[1], recs[0]])
    with cache.checkout_outer_context(recs[0]) as ctx0:
        assert ctx0.n_real_atoms == 2
        ref_vloc = np.asarray(ctx0.vloc_full_ha)
        assert cache.tracker.live_count == 1
    assert cache.tracker.live_count == 0
    assert cache.stats.otf_block_builds == 1
    with cache.checkout_outer_context(recs[0]):
        pass
    assert cache.stats.otf_block_builds == 1
    assert cache.stats.vloc_builds == 1

    # Touch recs[2] and recs[3] -> RAM retains [recs[2], recs[3]]; disk retains [recs[0], recs[2], recs[3]]
    _ = cache.get_inner_bundle(recs[2])
    _ = cache.get_inner_bundle(recs[3])
    assert cache.stats.ram_evictions >= 2
    assert cache.stats.disk_evictions >= 1
    assert cache.stats.ram_entries_current <= 2
    assert cache.stats.disk_entries_current <= 3
    assert cache.stats.bytes_written > 0

    # recs[0] was evicted from RAM (`max_ram_entries=2`) but still resides on disk (`max_disk_entries=3`)!
    prev_disk_hits = cache.stats.disk_hits
    _ = cache.get_inner_bundle(recs[0])
    assert cache.stats.disk_hits == prev_disk_hits + 1
    assert cache.stats.bytes_read > 0
    assert build_calls["one_electron"] == 4

    with cache.checkout_outer_context(recs[0]) as restored:
        np.testing.assert_array_equal(np.asarray(restored.vloc_full_ha), ref_vloc)
    assert cache.stats.vloc_builds == 1  # disk hit after RAM eviction

    # Changing configuration invalidates cache key (produces a miss against existing disk shards)
    cache_changed = BoundedStaticContextCache(
        basis_map,
        upf_map,
        backend="otf",
        ecut_rho_ry=50.0,
        kmesh=(1, 1, 1),
        otf_block_config=OTFBlockConfig(target_block_points=128),
        cache_config=StaticCacheConfig(
            max_ram_entries=2,
            disk_cache_dir=disk_dir,
            max_disk_entries=6,
        ),
    )
    assert cache_changed.compute_cache_key(recs[0]) != cache.compute_cache_key(recs[0])
    _ = cache_changed.get_inner_bundle(recs[0])
    assert cache_changed.stats.misses == 1
    assert cache_changed.stats.disk_hits == 0


def test_t3d_resume_checkpoint_roundtrip_and_corruption_errors(
    tmp_path: Path,
    carbon_basis_and_upf,
) -> None:
    """T3.d: Resume after Epoch 1 reproduces continuous 2-epoch run to machine precision; corrupt/mismatched archives fail."""
    basis_map, upf_map = carbon_basis_and_upf
    ds = load_geometry_dataset(TINY_FIXTURES_DIR)
    train_subset = [ds.get_record("train_00_deformed"), ds.get_record("train_01_deformed")]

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
    init_m = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(11))

    cfg_2ep = UnsupervisedDFTConfig(
        loss_mode="generalized_variational",
        xc_functional="PBE",
        smearing_ev=0.025,
        inner_steps=2,
        target_mix_beta=0.6,
        epochs=2,
        learning_rate=2.0e-3,
        warmup_epochs=1,
        init_from_atomic_fock=True,
        checkpoint_path=tmp_path / "cont_best.eqx",
        seed=99,
    )
    best_cont, hist_cont, _ = train_unsupervised_dft_streaming(
        init_m,
        train_subset,
        basis_map,
        upf_map,
        cfg_2ep,
        backend="otf",
        ecut_rho_ry=40.0,
        kmesh=(1, 1, 1),
        otf_block_config=OTFBlockConfig(target_block_points=128),
        verbose=False,
    )

    resume_file = tmp_path / "resume_ep2.ckpt"
    best_weights_file = tmp_path / "resumed_best.eqx"
    mid_resume_file = tmp_path / "mid_schedule_ep1.ckpt"
    sp_dims = {6: basis_map[6].num_orbitals}

    def _run_mocked_schedule(
        total_epochs: int,
        stop_after_ep: int | None,
        resume_p: Path | None,
        save_p: Path | None,
    ):
        w0 = GenerativeHModel(m_cfg, dtype=jnp.float64, key=jax.random.PRNGKey(11))
        o0 = jnp.array([0.0], dtype=jnp.float64)

        def _a_init(rec: GeometryRecord, trk: ActiveContextTracker):
            with trk.track(rec.structure_id):
                n_at = len(rec.structure.atomic_numbers)
                return (
                    rec.structure.atomic_numbers,
                    np.eye(13, dtype=np.float64)[None].repeat(n_at, axis=0) * -5.0,
                )

        def _o_fock(
            m: GenerativeHModel, rec: GeometryRecord, trk: ActiveContextTracker
        ) -> OuterEvalOutput:
            with trk.track(rec.structure_id):
                leaf0 = float(
                    jnp.sum(jax.tree_util.tree_leaves(eqx.filter(m, eqx.is_inexact_array))[0])
                )
                base = 1.5 if rec.structure_id.endswith("00_deformed") else -1.2
                val = base + 0.05 * leaf0
                return OuterEvalOutput(
                    e_free_per_atom_ev=-150.0 + val,
                    h_ks_onsite_np=np.full((3, 13, 13), val, dtype=np.float64),
                    h_ks_offsite_np=np.full((192, 13, 13), 0.2 * val, dtype=np.float64),
                    scf_onsite_mae_mev=abs(val) * 10.0,
                    scf_offsite_mae_mev=abs(val) * 5.0,
                    scf_overall_mae_mev=abs(val) * 7.5,
                )

        def _i_step(
            m: GenerativeHModel,
            o_s: jnp.ndarray,
            _rec: GeometryRecord,
            t_on: np.ndarray,
            _t_off: np.ndarray,
            step: int,
        ):
            factor = float(t_on[0, 0, 0]) * 1e-3 / (1.0 + float(step))
            arr_m, static_m = eqx.partition(m, eqx.is_inexact_array)
            arr_m = jax.tree_util.tree_map(lambda x: x - factor, arr_m)
            new_m = eqx.combine(arr_m, static_m)
            new_o = o_s + jnp.asarray(1.0 + factor, dtype=jnp.float64)
            rms = max(0.5, 20.0 - float(step))
            return new_m, new_o, abs(factor) * 100.0, rms

        u_c = UnsupervisedDFTConfig(
            epochs=total_epochs,
            inner_steps=2,
            target_mix_beta=0.6,
            init_from_atomic_fock=True,
            checkpoint_path=best_weights_file,
            seed=123,
        )
        return run_streaming_unsupervised_schedule(
            train_source=train_subset,
            initial_model=w0,
            initial_opt_state=o0,
            config=u_c,
            species_table=(6,),
            species_orbital_dims=sp_dims,
            apply_onsite_init_fn=lambda m_in, b: m_in.with_onsite_trace_init(b),
            atomic_init_fn=_a_init,
            outer_fock_fn=_o_fock,
            inner_step_fn=_i_step,
            resume_from=resume_p,
            save_resume_path=save_p,
            stop_after_epoch=stop_after_ep,
            save_best_weights_fn=lambda p, mb: eqx.tree_serialise_leaves(p, mb),
            verbose=False,
        )

    ref_best, ref_hist = _run_mocked_schedule(2, None, None, None)
    assert ref_best is not None and len(ref_hist) == 2

    with pytest.raises(ValueError, match="save_resume_path"):
        _run_mocked_schedule(2, 1, None, None)
    _, partial_hist = _run_mocked_schedule(2, 1, None, mid_resume_file)
    assert len(partial_hist) == 1
    assert mid_resume_file.is_file()
    assert best_weights_file.is_file()
    assert mid_resume_file != best_weights_file

    loaded_best_only = eqx.tree_deserialise_leaves(best_weights_file, init_m)
    assert isinstance(loaded_best_only, GenerativeHModel)

    res_best, res_hist = _run_mocked_schedule(2, None, mid_resume_file, resume_file)
    assert res_best is not None and len(res_hist) == 2

    for h_a, h_b in zip(ref_hist, res_hist, strict=True):
        assert h_a.epoch == h_b.epoch
        assert abs(h_a.loss - h_b.loss) <= 1e-12
        assert abs(h_a.ortho_kspace_mae_mev - h_b.ortho_kspace_mae_mev) <= 1e-12
        assert abs(h_a.scf_overall_mae_mev - h_b.scf_overall_mae_mev) <= 1e-12

    leaves_ref = jax.tree_util.tree_leaves(eqx.filter(ref_best, eqx.is_inexact_array))
    leaves_res = jax.tree_util.tree_leaves(eqx.filter(res_best, eqx.is_inexact_array))
    for la, lb in zip(leaves_ref, leaves_res, strict=True):
        assert float(np.max(np.abs(np.asarray(la) - np.asarray(lb)))) <= 1e-12

    assert (tmp_path / "cont_best.eqx").is_file()
    assert len(hist_cont) == 2
    assert isinstance(best_cont, GenerativeHModel)

    bad_raw = tmp_path / "not_a_zip.ckpt"
    bad_raw.write_bytes(b"corrupted_header_bytes")
    with pytest.raises(ResumeCheckpointError):
        load_streaming_resume_state(
            bad_raw,
            template_model=init_m,
            template_opt_state=jnp.array([0.0], dtype=jnp.float64),
            expected_data_fingerprint="abc",
        )

    with pytest.raises(ResumeCheckpointError, match="Dataset fingerprint mismatch"):
        load_streaming_resume_state(
            mid_resume_file,
            template_model=init_m,
            template_opt_state=jnp.array([0.0], dtype=jnp.float64),
            expected_data_fingerprint="0" * 64,
        )

    tampered = tmp_path / "tampered.ckpt"
    with zipfile.ZipFile(mid_resume_file, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "targets.npz":
                data = data[:-4] + b"\xff\xff\xff\xff"
            zout.writestr(item, data)
    _, real_fp = streaming_mod._compute_records_fingerprint(train_subset)
    with pytest.raises(ResumeCheckpointError, match="SHA-256 integrity check failed"):
        load_streaming_resume_state(
            tampered,
            template_model=init_m,
            template_opt_state=jnp.array([0.0], dtype=jnp.float64),
            expected_data_fingerprint=real_fp,
        )


# ==============================================================================
# T4: `--dry-run` and CLI Entrypoint Argument & Error Handling
# ==============================================================================


def test_t4_bilayer_and_monolayer_cli_dry_run_and_invalid_flag_combinations() -> None:
    """T4: Verify `--dry-run` prints backend, device, precision, splits, buckets, and cache budgets then exits 0."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_X64": "1",
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }

    cmd_bilayer = [
        sys.executable,
        str(REPO_ROOT / "examples/train_bilayer_dft.py"),
        "--backend",
        "otf",
        "--dry-run",
        "--dataset-dir",
        str(BILAYER_FIXTURES_DIR),
    ]
    proc = subprocess.run(
        cmd_bilayer, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, (
        f"Bilayer dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    out = proc.stdout
    assert "backend: otf" in out
    assert "jax_backend: cpu" in out
    assert "precision: float64/complex128" in out
    assert "splits: train=2, val=0, test=0" in out
    assert "atoms_per_structure: (64,)" in out
    assert "directed_edges_range: [10608, 10674]" in out
    assert "edge_buckets:" in out
    assert "fft_grid_shapes:" in out
    assert "otf_point_buckets:" in out
    assert "static_cache_budget:" in out
    assert "active_context_window: 1" in out

    cmd_mono = [
        sys.executable,
        str(REPO_ROOT / "examples/train_unsupervised_graphene_dft.py"),
        "--backend",
        "otf",
        "--dry-run",
        "--dataset-dir",
        str(TINY_FIXTURES_DIR),
    ]
    proc_mono = subprocess.run(
        cmd_mono, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert proc_mono.returncode == 0, f"Monolayer dry-run failed:\n{proc_mono.stderr}"
    assert "splits: train=3, val=1, test=1" in proc_mono.stdout

    for bad_args, expected_err in [
        (["--backend", "otf", "--loss-mode", "full_scf_residual"], "generalized_variational"),
        (["--backend", "otf", "--xc-functional", "LDA"], "xc_functional='PBE'"),
        (["--backend", "otf", "--precision", "float32"], "float64"),
        (["--backend", "otf", "--dataset-dir", "/nonexistent_dataset_dir_xyz"], "splits.json"),
    ]:
        bad_proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "examples/train_bilayer_dft.py"),
                "--dry-run",
                "--dataset-dir",
                str(BILAYER_FIXTURES_DIR),
                *bad_args,
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0
        assert expected_err in (bad_proc.stderr + bad_proc.stdout)


def test_t5a_periodic_refresh_and_residual_gated_skipping() -> None:
    """Verify periodic refresh (`refresh_every_epochs`) and residual-gated skipping with streak cap."""
    records = [_make_virtual_record(i, n_atoms=2) for i in range(4)]
    # virt_000 & virt_001 are easy (low SCF residual <= 2.0 meV); virt_002 & virt_003 are hard (> 2.0 meV)
    scf_by_id = {"virt_000": 0.8, "virt_001": 1.2, "virt_002": 5.5, "virt_003": 8.0}
    outer_calls_by_id: dict[str, int] = {r.structure_id: 0 for r in records}
    inner_calls = {"n": 0}

    def _apply_init(m: jnp.ndarray, _blocks: np.ndarray) -> jnp.ndarray:
        return m

    def _atomic_init(rec: GeometryRecord, _trk: ActiveContextTracker):
        return (
            rec.structure.atomic_numbers,
            np.ones((2, 2, 2), dtype=np.float64),
            np.zeros((2, 2, 2), dtype=np.float64),
            -10.0,
        )

    def _outer_fock(m: jnp.ndarray, rec: GeometryRecord, _trk: ActiveContextTracker) -> OuterEvalOutput:
        sid = rec.structure_id
        outer_calls_by_id[sid] += 1
        h_on = np.full((2, 2, 2), 1.0 + 0.01 * outer_calls_by_id[sid], dtype=np.float64)
        h_off = np.zeros((2, 2, 2), dtype=np.float64)
        scf = scf_by_id[sid]
        return OuterEvalOutput(
            e_free_per_atom_ev=-10.0,
            h_ks_onsite_np=h_on,
            h_ks_offsite_np=h_off,
            scf_onsite_mae_mev=scf,
            scf_offsite_mae_mev=scf,
            scf_overall_mae_mev=scf,
        )

    def _inner_step(m, o_state, _rec, _t_on, _t_off, _step):
        inner_calls["n"] += 1
        return m + 0.01, o_state + 1.0, 0.1, 1.0

    # Part 1: Periodic refresh every 3 epochs over 7 epochs (no bootstrap):
    # Scheduled refresh epochs: ep=1, ep=4, ep=7 (before inner) + ep=7 final check => 4 refreshes/struct (vs 8 legacy!)
    summary_p: dict[str, object] = {}
    cfg_p = UnsupervisedDFTConfig(
        epochs=7,
        inner_steps=1,
        refresh_every_epochs=3,
        init_from_atomic_fock=False,
        seed=11,
    )
    _, hist_p = run_streaming_unsupervised_schedule(
        train_source=records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg_p,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init,
        atomic_init_fn=_atomic_init,
        outer_fock_fn=_outer_fock,
        inner_step_fn=_inner_step,
        run_summary=summary_p,
        verbose=False,
    )
    assert inner_calls["n"] == 7 * 4
    assert [h.fock_refreshes for h in hist_p] == [4, 0, 0, 4, 0, 0, 8]
    assert [h.fock_skips for h in hist_p] == [0, 4, 4, 0, 4, 4, 0]
    assert summary_p["total_fock_evals"] == 16

    # Part 2: Residual-gated skipping (`threshold=2.0 meV`, `max_skip=2`) over 5 epochs with `refresh_every=1`:
    # Easy IDs refresh at ep=1, skip ep=2 & ep=3, force-refresh at ep=4, skip ep=5 (before inner), + final check at ep=5 => 3 calls
    # Hard IDs refresh at ep=1,2,3,4,5 (before inner) + final check at ep=5 => 6 calls
    for k in outer_calls_by_id:
        outer_calls_by_id[k] = 0
    cfg_r = UnsupervisedDFTConfig(
        epochs=5,
        inner_steps=1,
        refresh_every_epochs=1,
        residual_refresh_threshold_mev=2.0,
        residual_skip_max_epochs=2,
        init_from_atomic_fock=False,
        seed=12,
    )
    _, hist_r = run_streaming_unsupervised_schedule(
        train_source=records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg_r,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init,
        atomic_init_fn=_atomic_init,
        outer_fock_fn=_outer_fock,
        inner_step_fn=_inner_step,
        verbose=False,
    )
    assert outer_calls_by_id["virt_000"] == 3
    assert outer_calls_by_id["virt_001"] == 3
    assert outer_calls_by_id["virt_002"] == 6
    assert outer_calls_by_id["virt_003"] == 6
    assert [h.fock_skips for h in hist_r] == [0, 2, 2, 0, 2]


def test_t5b_fock_target_cache_save_cross_run_reload_partial_hit_and_physics_guard(
    tmp_path: Path,
) -> None:
    """Verify converged Fock target cache persistence, 0-init/0-Fock warmstart, partial hits, and physics mismatch guard."""
    records = [_make_virtual_record(i, n_atoms=2) for i in range(3)]
    cache_file = tmp_path / "converged_fock_targets.zip"
    phys_sig = {"species_table": (6,), "ecut_rho_ry": 110.0, "xc_functional": "PBE"}

    # Run 1: Unsupervised run that saves lowest-residual Fock target per structure
    call_counter = {"init": 0, "outer": 0}
    eval_round = {"n": 0}

    def _apply_init(m: jnp.ndarray, blocks: np.ndarray) -> jnp.ndarray:
        return m + jnp.asarray(blocks[0, 0, 0], dtype=jnp.float64)

    def _atomic_init(rec: GeometryRecord, _trk: ActiveContextTracker):
        call_counter["init"] += 1
        return (
            rec.structure.atomic_numbers,
            np.full((2, 2, 2), 5.0, dtype=np.float64),
            np.zeros((2, 2, 2), dtype=np.float64),
            -12.0,
        )

    def _outer_fock(m: jnp.ndarray, rec: GeometryRecord, _trk: ActiveContextTracker) -> OuterEvalOutput:
        call_counter["outer"] += 1
        # Residual drops across calls; lowest residual occurs at call 4..6 (h_val=9.0, scf=0.5)
        # then rises slightly on final check (h_val=10.0, scf=1.5) to test lowest-residual retention!
        stage = (call_counter["outer"] - 1) // len(records)
        eval_round["n"] = stage
        if stage == 0:
            h_val, scf = 7.0, 3.0
        elif stage == 1:
            h_val, scf = 9.0, 0.5
        else:
            h_val, scf = 10.0, 1.5
        return OuterEvalOutput(
            e_free_per_atom_ev=-15.0,
            h_ks_onsite_np=np.full((2, 2, 2), h_val, dtype=np.float64),
            h_ks_offsite_np=np.full((2, 2, 2), 0.25 * h_val, dtype=np.float64),
            scf_onsite_mae_mev=scf,
            scf_offsite_mae_mev=scf,
            scf_overall_mae_mev=scf,
        )

    def _inner_step(m, o_state, _rec, t_on, _t_off, _step):
        return m + 0.01, o_state + 1.0, float(abs(t_on[0, 0, 0])), 1.0

    summary1: dict[str, object] = {}
    cfg1 = UnsupervisedDFTConfig(
        epochs=2,
        inner_steps=1,
        init_from_atomic_fock=True,
        target_cache_save_path=cache_file,
        seed=21,
    )
    run_streaming_unsupervised_schedule(
        train_source=records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg1,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init,
        atomic_init_fn=_atomic_init,
        outer_fock_fn=_outer_fock,
        inner_step_fn=_inner_step,
        physics_signature=phys_sig,
        run_summary=summary1,
        verbose=False,
    )
    assert cache_file.is_file()
    assert summary1["target_cache_saved_path"] == str(cache_file)

    loaded = load_fock_target_cache(cache_file, expected_physics_signature=phys_sig)
    assert len(loaded.entries) == 3
    for sid in ("virt_000", "virt_001", "virt_002"):
        # Must retain lowest-residual target (stage 1: h_val=9.0, scf=0.5), NOT stage 2 (scf=1.5)!
        assert abs(loaded.entries[sid].scf_overall_mae_mev - 0.5) < 1e-12
        np.testing.assert_allclose(loaded.entries[sid].h_onsite_np, 9.0)

    # Physics mismatch must raise cleanly
    with pytest.raises(ValueError, match="physics mismatch"):
        load_fock_target_cache(
            cache_file,
            expected_physics_signature={"species_table": (6,), "ecut_rho_ry": 140.0, "xc_functional": "PBE"},
        )

    # Run 2: Reload cache with `cached_target_supervised_epochs=3` over 5 epochs:
    # Expect ZERO `atomic_init_fn` calls, ZERO `outer_fock_fn` calls during epochs 1..3,
    # and on-site init derived directly from cached h_onsite_np (= 9.0)!
    run2_counts = {"init": 0, "outer": 0}
    run2_seen_init_m: list[float] = []

    def _apply_init_2(m: jnp.ndarray, blocks: np.ndarray) -> jnp.ndarray:
        run2_seen_init_m.append(float(blocks[0, 0, 0]))
        return m + jnp.asarray(blocks[0, 0, 0], dtype=jnp.float64)

    def _atomic_init_2(rec: GeometryRecord, _trk: ActiveContextTracker):
        run2_counts["init"] += 1
        return rec.structure.atomic_numbers, np.full((2, 2, 2), 5.0, dtype=np.float64)

    def _outer_fock_2(m: jnp.ndarray, rec: GeometryRecord, _trk: ActiveContextTracker) -> OuterEvalOutput:
        run2_counts["outer"] += 1
        return OuterEvalOutput(
            e_free_per_atom_ev=-15.0,
            h_ks_onsite_np=np.full((2, 2, 2), 9.0, dtype=np.float64),
            h_ks_offsite_np=np.full((2, 2, 2), 2.25, dtype=np.float64),
            scf_onsite_mae_mev=0.4,
            scf_offsite_mae_mev=0.4,
            scf_overall_mae_mev=0.4,
        )

    summary2: dict[str, object] = {}
    cfg2 = UnsupervisedDFTConfig(
        epochs=5,
        inner_steps=1,
        init_from_atomic_fock=True,
        cached_target_supervised_epochs=3,
        refresh_every_epochs=2,
        target_cache_load_path=cache_file,
        seed=22,
    )
    _, hist2 = run_streaming_unsupervised_schedule(
        train_source=records,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg2,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init_2,
        atomic_init_fn=_atomic_init_2,
        outer_fock_fn=_outer_fock_2,
        inner_step_fn=_inner_step,
        physics_signature=phys_sig,
        run_summary=summary2,
        verbose=False,
    )
    assert run2_counts["init"] == 0
    assert run2_seen_init_m == [9.0]
    assert summary2["target_cache_hits"] == 3
    # Epochs 1..3: 0 Fock evals; ep=4 (first_online_ep): 3 evals; ep=5 (skip pre-inner, run final SCF): 3 evals
    assert [h.fock_refreshes for h in hist2] == [0, 0, 0, 3, 3]
    assert run2_counts["outer"] == 6

    # Run 3: Partial cache hit (add 1 brand-new geometry -> only the 1 new geometry calls atomic_init_fn!)
    records_ext = [*records, _make_virtual_record(99, n_atoms=2)]
    run3_init_ids: list[str] = []

    def _atomic_init_3(rec: GeometryRecord, _trk: ActiveContextTracker):
        run3_init_ids.append(rec.structure_id)
        return rec.structure.atomic_numbers, np.full((2, 2, 2), 4.0, dtype=np.float64)

    summary3: dict[str, object] = {}
    cfg3 = UnsupervisedDFTConfig(
        epochs=1,
        inner_steps=1,
        init_from_atomic_fock=True,
        target_cache_load_path=cache_file,
        seed=23,
    )
    run_streaming_unsupervised_schedule(
        train_source=records_ext,
        initial_model=jnp.zeros((1,), dtype=jnp.float64),
        initial_opt_state=jnp.zeros((1,), dtype=jnp.float64),
        config=cfg3,
        species_table=(6,),
        species_orbital_dims={6: 2},
        apply_onsite_init_fn=_apply_init,
        atomic_init_fn=_atomic_init_3,
        outer_fock_fn=_outer_fock_2,
        inner_step_fn=_inner_step,
        physics_signature=phys_sig,
        run_summary=summary3,
        verbose=False,
    )
    assert run3_init_ids == ["virt_099"]
    assert summary3["target_cache_hits"] == 3
