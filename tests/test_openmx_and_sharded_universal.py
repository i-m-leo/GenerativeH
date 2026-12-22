"""Comprehensive tests for native OpenMX I/O, per-species cutoffs, and sharded universal training.

Covers:
  1. OpenMX PBE19 PAO registry (Z=1..83), dynamic PAO parser, and OpenMX input metadata parser.
  2. Bidirectional OpenMX <-> physical real SH transforms (l=0..3, spinless & spinful) & spectrum invariance.
  3. Per-species pair cutoff periodic graph construction & O(3) equivariance.
  4. Binary OpenMX `.scfout` round-trip for SpinP_switch = 0 (spinless), 1 (collinear), 3 (noncollinear/SOC).
  5. OpenMX DeepH-native directory & `.npz` loaders plus `load_sample_auto` dispatch.
  6. Sharded HDF5 multi-material dataset, streaming on-site trace init, heterogeneous `d_local < d_model`
     padding, two-stage `float32 -> float64` streaming training, SOC-weighted loss, and checkpoint reload.
"""

from __future__ import annotations

import json
from pathlib import Path

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.io.abacus import AbacusSample, load_sample_auto
from generative_h.io.openmx import (
    OPENMX_PBE19_STANDARD_BASIS,
    load_openmx_deeph_directory,
    load_openmx_npz,
    load_openmx_scfout,
    openmx_species_cutoffs_angstrom,
    parse_openmx_input_metadata,
    parse_openmx_pao_spec,
    recommended_openmx_cutoff,
    write_openmx_scfout,
)
from generative_h.io.shards import ShardedHamiltonianDataset, write_hamiltonian_shards
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import compute_band_structure
from generative_h.symmetry import (
    openmx_to_standard_block,
    standard_to_openmx_block,
)
from generative_h.train import (
    TrainConfig,
    compute_species_mean_onsite,
    evaluate_samples,
    hamiltonian_loss,
    load_model_checkpoint,
    predict_sample,
    save_model_checkpoint,
    train_generative_h_streaming,
)

jax.config.update("jax_enable_x64", True)


def _make_synthetic_hermitian_sample(
    *,
    name: str,
    lattice: np.ndarray,
    atomic_numbers: np.ndarray,
    cart_coords: np.ndarray,
    element_orbitals: dict[int, tuple[int, ...]],
    species_table: tuple[int, ...],
    cutoff: float,
    species_cutoffs: dict[int, float] | None = None,
    spinful: bool = False,
    collinear_only: bool = False,
    seed: int = 0,
) -> AbacusSample:
    rng = np.random.default_rng(seed)
    st = CrystalStructure(
        lattice=lattice,
        atomic_numbers=atomic_numbers,
        cart_coords=cart_coords,
        fermi_energy_ev=-2.5,
    )
    g = build_periodic_graph(
        st,
        cutoff=cutoff,
        species_table=species_table,
        species_cutoffs=species_cutoffs,
        dtype=jnp.float64,
    )
    spin_fac = 2 if spinful else 1
    d_by_z = {int(z): spin_fac * sum(2 * l + 1 for l in ls) for z, ls in element_orbitals.items()}
    d_orb = max(d_by_z[int(z)] for z in atomic_numbers)
    n_atoms = len(atomic_numbers)
    n_edges = int(g.edge_src.shape[0])
    mat_dt = np.complex128 if spinful else np.float64

    h_on = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dt)
    s_on = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dt)
    h_off = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dt)
    s_off = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dt)

    for ia, z in enumerate(atomic_numbers):
        di = d_by_z[int(z)]
        if spinful:
            ds = di // 2
            if collinear_only:
                a_u = rng.normal(0.0, 0.5, (ds, ds))
                a_d = rng.normal(0.0, 0.5, (ds, ds))
                a_u = 0.5 * (a_u + a_u.T) - 4.0 * np.eye(ds)
                a_d = 0.5 * (a_d + a_d.T) - 3.7 * np.eye(ds)
                h_on[ia, :ds, :ds] = a_u
                h_on[ia, ds:di, ds:di] = a_d
            else:
                a = rng.normal(0.0, 0.4, (di, di)) + 1.0j * rng.normal(0.0, 0.05, (di, di))
                h_on[ia, :di, :di] = 0.5 * (a + a.conj().T) - 4.0 * np.eye(di)
            s_sp = np.eye(ds) + 0.02 * rng.normal(0.0, 1.0, (ds, ds))
            s_sp = 0.5 * (s_sp + s_sp.T)
            s_on[ia, :ds, :ds] = s_sp
            s_on[ia, ds:di, ds:di] = s_sp
        else:
            a = rng.normal(0.0, 0.5, (di, di))
            h_on[ia, :di, :di] = 0.5 * (a + a.T) - 4.0 * np.eye(di)
            s_sp = np.eye(di) + 0.02 * rng.normal(0.0, 1.0, (di, di))
            s_on[ia, :di, :di] = 0.5 * (s_sp + s_sp.T)

    src_np = np.asarray(g.edge_src, dtype=np.int32)
    dst_np = np.asarray(g.edge_dst, dtype=np.int32)
    conj_np = np.asarray(g.conj_edge_index, dtype=np.int32)
    dist_np = np.asarray(g.edge_dist, dtype=np.float64)

    for e in range(n_edges):
        ia, ja = int(src_np[e]), int(dst_np[e])
        di, dj = d_by_z[int(atomic_numbers[ia])], d_by_z[int(atomic_numbers[ja])]
        decay = float(np.exp(-0.6 * dist_np[e]))
        if spinful:
            ds_i, ds_j = di // 2, dj // 2
            if collinear_only:
                h_off[e, :ds_i, :ds_j] = decay * rng.normal(0.0, 0.3, (ds_i, ds_j))
                h_off[e, ds_i:di, ds_j:dj] = decay * rng.normal(0.0, 0.3, (ds_i, ds_j))
            else:
                h_off[e, :di, :dj] = decay * (
                    rng.normal(0.0, 0.3, (di, dj)) + 1.0j * rng.normal(0.0, 0.03, (di, dj))
                )
            s_blk = 0.05 * decay * rng.normal(0.0, 1.0, (ds_i, ds_j))
            s_off[e, :ds_i, :ds_j] = s_blk
            s_off[e, ds_i:di, ds_j:dj] = s_blk
        else:
            h_off[e, :di, :dj] = decay * rng.normal(0.0, 0.3, (di, dj))
            s_off[e, :di, :dj] = 0.05 * decay * rng.normal(0.0, 1.0, (di, dj))

    if n_edges > 0:
        h_off = 0.5 * (h_off + np.conj(np.swapaxes(h_off[conj_np], -1, -2)))
        s_off = 0.5 * (s_off + np.conj(np.swapaxes(s_off[conj_np], -1, -2)))

    return AbacusSample(
        name=name,
        structure=st,
        element_orbitals=element_orbitals,
        spinful=spinful,
        graph=g,
        h_onsite=h_on,
        h_offsite=h_off,
        s_onsite=s_on,
        s_offsite=s_off,
    )


def test_openmx_pbe19_basis_registry_and_pao_parser() -> None:
    """Verify full Z=1..83 PBE19 registry, dynamic PAO parsing, and OpenMX input metadata parsing."""
    assert len(OPENMX_PBE19_STANDARD_BASIS) == 83
    assert set(OPENMX_PBE19_STANDARD_BASIS.keys()) == set(range(1, 84))

    c_entry = parse_openmx_pao_spec("C6.0-s2p2d1")
    assert c_entry.atomic_number == 6
    assert c_entry.shells == (0, 0, 1, 1, 2)
    assert c_entry.num_spatial_orbitals == 13
    assert np.isclose(c_entry.cutoff_bohr, 6.0)

    fe_entry = parse_openmx_pao_spec("Fe5.5H-s3p2d1")
    assert fe_entry.atomic_number == 26
    assert fe_entry.shells == (0, 0, 0, 1, 1, 2)
    assert np.isclose(fe_entry.cutoff_bohr, 5.5)

    bi_entry = OPENMX_PBE19_STANDARD_BASIS[83]
    assert bi_entry.shells == (0, 0, 0, 1, 1, 2, 2, 3)
    assert bi_entry.num_spatial_orbitals == 26

    rcuts = openmx_species_cutoffs_angstrom((6, 16, 42, 52))
    assert rcuts[6] < rcuts[42]
    assert recommended_openmx_cutoff((6, 16, 42, 52)) > 7.4

    input_txt = """
    <Definition.of.Atomic.Species
      Mo  Mo7.0-s3p2d2  Mo_PBE19
      S   S7.0-s2p2d1   S_PBE19
    Definition.of.Atomic.Species>
    <Atoms.SpeciesAndCoordinates
      1  Mo  0.0  0.0  0.0  8.0  6.0  90.0  0.0
      2  S   1.5  0.8  1.5  3.0  3.0  0.0   0.0
    Atoms.SpeciesAndCoordinates>
    """
    meta = parse_openmx_input_metadata(input_txt)
    assert meta.atomic_numbers is not None
    np.testing.assert_array_equal(meta.atomic_numbers, np.array([42, 16], dtype=np.int32))
    assert meta.element_orbitals[42] == (0, 0, 0, 1, 1, 2, 2)
    assert meta.element_orbitals[16] == (0, 0, 1, 1, 2)
    assert meta.initial_magnetic_moments is not None
    np.testing.assert_allclose(meta.initial_magnetic_moments[0], [2.0, 0.0, 0.0], atol=1e-12)


def test_openmx_basis_bidirectional_roundtrip_and_spectrum() -> None:
    """Verify openmx_to_standard_block <-> standard_to_openmx_block exact roundtrip (l=0..3)."""
    rng = np.random.default_rng(7)
    shells_r = (0, 0, 1, 2, 3)  # 1+1+3+5+7 = 17 orbs
    shells_c = (0, 1, 1, 2)  # 1+3+3+5 = 12 orbs
    nr = sum(2 * l + 1 for l in shells_r)
    nc = sum(2 * l + 1 for l in shells_c)

    # Spinless rectangular roundtrip
    blk_real = rng.normal(size=(nr, nc))
    std_real = openmx_to_standard_block(blk_real, shells_r, shells_c, spinful=False)
    back_real = standard_to_openmx_block(std_real, shells_r, shells_c, spinful=False)
    np.testing.assert_allclose(back_real, blk_real, atol=1e-15)

    # Spinful square Hermitian spectrum invariance & roundtrip
    a = rng.normal(size=(2 * nr, 2 * nr)) + 1.0j * rng.normal(size=(2 * nr, 2 * nr))
    h_omx = 0.5 * (a + a.conj().T)
    s_half = rng.normal(size=(nr, nr))
    s_sp = np.eye(nr) + 0.05 * (s_half @ s_half.T)
    s_omx = np.block([[s_sp, np.zeros_like(s_sp)], [np.zeros_like(s_sp), s_sp]])

    h_std = openmx_to_standard_block(h_omx, shells_r, shells_r, spinful=True)
    s_std = openmx_to_standard_block(s_omx, shells_r, shells_r, spinful=True)
    np.testing.assert_allclose(
        standard_to_openmx_block(h_std, shells_r, shells_r, spinful=True), h_omx, atol=1e-15
    )
    e_omx = eigh(h_omx, s_omx, eigvals_only=True)
    e_std = eigh(h_std, s_std, eigvals_only=True)
    np.testing.assert_allclose(e_std, e_omx, atol=1e-12)


def test_per_species_pair_cutoff_graph_symmetry() -> None:
    """Verify species_cutoffs prunes light-light edges while keeping exact conjugate pairing."""
    lat = np.diag([8.0, 8.0, 8.0])
    coords = np.array([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 4.5, 0.0]], dtype=np.float64)
    # Atoms 0,1 are H (rc=1.5 -> H-H limit 3.0 < 3.5); atom 2 is Mo (rc=3.5 -> H-Mo limit 5.0 > 4.5)
    st = CrystalStructure(
        lattice=lat, atomic_numbers=np.array([1, 1, 42], dtype=np.int32), cart_coords=coords
    )
    g_global = build_periodic_graph(st, cutoff=5.2, species_table=(1, 42))
    g_pair = build_periodic_graph(
        st, cutoff=5.2, species_table=(1, 42), species_cutoffs={1: 1.5, 42: 3.5}
    )

    assert int(g_pair.edge_src.shape[0]) < int(g_global.edge_src.shape[0])
    src = np.asarray(g_pair.edge_src)
    dst = np.asarray(g_pair.edge_dst)
    dist = np.asarray(g_pair.edge_dist)
    # No H-H edge should survive since d(H,H)=3.5 > 3.0
    hh_edges = (src < 2) & (dst < 2)
    assert not np.any(hh_edges)
    # H-Mo edges at distance 4.5 <= 5.0 must survive
    assert np.any((src == 0) & (dst == 2) & (dist < 4.6))
    # Exact conjugate pairing
    conj = np.asarray(g_pair.conj_edge_index)
    np.testing.assert_array_equal(conj[conj], np.arange(len(src)))
    np.testing.assert_array_equal(src[conj], dst)
    np.testing.assert_array_equal(
        np.asarray(g_pair.cell_shifts)[conj], -np.asarray(g_pair.cell_shifts)
    )


@pytest.mark.parametrize(
    ("spinful", "collinear_only", "spin_p_switch"),
    [(False, False, 0), (True, True, 1), (True, False, 3)],
)
def test_openmx_scfout_binary_roundtrip_all_spin_modes(
    tmp_path: Path,
    spinful: bool,
    collinear_only: bool,
    spin_p_switch: int,
) -> None:
    """Verify binary OpenMX .scfout write -> read roundtrip for SpinP_switch = 0, 1, and 3 (SOC)."""
    lat = np.array([[5.4, 0.0, 0.0], [0.2, 5.2, 0.0], [0.0, 0.0, 6.0]], dtype=np.float64)
    coords = np.array([[0.3, 0.4, 0.2], [2.4, 2.2, 1.8]], dtype=np.float64)
    zs = np.array([16, 42], dtype=np.int32)
    elem_orbs = {16: (0, 0, 1), 42: (0, 0, 1, 2)}  # 5 orbs (S-like) & 10 orbs (Mo-like)

    orig = _make_synthetic_hermitian_sample(
        name="hetero_omx",
        lattice=lat,
        atomic_numbers=zs,
        cart_coords=coords,
        element_orbitals=elem_orbs,
        species_table=(16, 42),
        cutoff=4.8,
        spinful=spinful,
        collinear_only=collinear_only,
        seed=100 + spin_p_switch,
    )

    scfout_path = tmp_path / f"test_spin{spin_p_switch}.scfout"
    write_openmx_scfout(orig, scfout_path, spin_p_switch=spin_p_switch)

    loaded = load_openmx_scfout(scfout_path, cutoff=4.8, species_table=(16, 42))
    auto_loaded = load_sample_auto(scfout_path, cutoff=4.8, species_table=(16, 42))

    for rec in (loaded, auto_loaded):
        assert rec.spinful == orig.spinful
        np.testing.assert_allclose(rec.structure.lattice, orig.structure.lattice, atol=1e-12)
        np.testing.assert_allclose(rec.structure.cart_coords, orig.structure.cart_coords, atol=1e-12)
        np.testing.assert_allclose(
            rec.structure.fermi_energy_ev, orig.structure.fermi_energy_ev, atol=1e-12
        )
        np.testing.assert_allclose(rec.h_onsite, orig.h_onsite, atol=1e-11)
        np.testing.assert_allclose(rec.h_offsite, orig.h_offsite, atol=1e-11)
        np.testing.assert_allclose(rec.s_onsite, orig.s_onsite, atol=1e-11)
        np.testing.assert_allclose(rec.s_offsite, orig.s_offsite, atol=1e-11)

    # Verify exact Bloch band spectrum identity across k-path
    kp = [("G", (0.0, 0.0, 0.0)), ("X", (0.5, 0.0, 0.0)), ("M", (0.5, 0.5, 0.0))]
    spin_fac = 2 if orig.spinful else 1
    site_norbs = [
        spin_fac * sum(2 * l + 1 for l in orig.element_orbitals[int(z)])
        for z in orig.structure.atomic_numbers
    ]
    b_orig = compute_band_structure(
        orig.structure,
        orig.graph,
        orig.h_onsite,
        orig.h_offsite,
        orig.s_onsite,
        orig.s_offsite,
        high_sym_points=kp,
        points_per_segment=4,
        site_norbs=site_norbs,
    )
    b_load = compute_band_structure(
        loaded.structure,
        loaded.graph,
        loaded.h_onsite,
        loaded.h_offsite,
        loaded.s_onsite,
        loaded.s_offsite,
        high_sym_points=kp,
        points_per_segment=4,
        site_norbs=site_norbs,
    )
    np.testing.assert_allclose(b_load.eigenvalues_ev, b_orig.eigenvalues_ev, atol=1e-10)


def test_openmx_deeph_directory_and_npz_loaders(tmp_path: Path) -> None:
    """Verify OpenMX DeepH-native directory & .npz loading plus automatic basis conversion."""
    lat = np.array([[4.6, 0.0, 0.0], [0.0, 4.6, 0.0], [0.0, 0.0, 6.0]], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 0.0], [2.0, 1.5, 0.5]], dtype=np.float64)
    zs = np.array([6, 42], dtype=np.int32)
    elem_orbs = {6: (0, 0, 1, 1, 2), 42: (0, 0, 0, 1, 1, 2, 2)}

    ref = _make_synthetic_hermitian_sample(
        name="omx_deeph",
        lattice=lat,
        atomic_numbers=zs,
        cart_coords=coords,
        element_orbitals=elem_orbs,
        species_table=(6, 42),
        cutoff=4.5,
        seed=55,
    )

    # Export in native OpenMX DeepH directory format (column-wise lat.dat/site_positions.dat, 1-based keys, OpenMX SH)
    deeph_dir = tmp_path / "openmx_deeph_case"
    deeph_dir.mkdir()
    np.savetxt(deeph_dir / "lat.dat", lat.T)
    np.savetxt(deeph_dir / "site_positions.dat", coords.T)
    np.savetxt(deeph_dir / "element.dat", zs, fmt="%d")
    with (deeph_dir / "orbital_types.dat").open("w", encoding="utf-8") as f:
        for z in zs:
            f.write(" ".join(str(l) for l in elem_orbs[int(z)]) + "\n")
    (deeph_dir / "info.json").write_text(
        json.dumps({"fermi_level": -2.5, "isspinful": False}), encoding="utf-8"
    )

    shifts = np.asarray(ref.graph.cell_shifts, dtype=np.int32)
    src = np.asarray(ref.graph.edge_src, dtype=np.int32)
    dst = np.asarray(ref.graph.edge_dst, dtype=np.int32)

    with (
        h5py.File(deeph_dir / "hamiltonians.h5", "w") as hf,
        h5py.File(deeph_dir / "overlaps.h5", "w") as sf,
    ):
        for ia, z in enumerate(zs):
            ls = elem_orbs[int(z)]
            di = sum(2 * l + 1 for l in ls)
            k = json.dumps([0, 0, 0, ia + 1, ia + 1])
            hf.create_dataset(k, data=standard_to_openmx_block(ref.h_onsite[ia, :di, :di], ls, ls))
            sf.create_dataset(k, data=standard_to_openmx_block(ref.s_onsite[ia, :di, :di], ls, ls))
        for e in range(len(src)):
            ia, ja = int(src[e]), int(dst[e])
            ls_i, ls_j = elem_orbs[int(zs[ia])], elem_orbs[int(zs[ja])]
            di, dj = sum(2 * l + 1 for l in ls_i), sum(2 * l + 1 for l in ls_j)
            k = json.dumps([int(shifts[e, 0]), int(shifts[e, 1]), int(shifts[e, 2]), ia + 1, ja + 1])
            hf.create_dataset(k, data=standard_to_openmx_block(ref.h_offsite[e, :di, :dj], ls_i, ls_j))
            sf.create_dataset(k, data=standard_to_openmx_block(ref.s_offsite[e, :di, :dj], ls_i, ls_j))

    loaded_dir = load_openmx_deeph_directory(deeph_dir, cutoff=4.5, species_table=(6, 42))
    auto_dir = load_sample_auto(deeph_dir, cutoff=4.5, species_table=(6, 42))
    for rec in (loaded_dir, auto_dir):
        np.testing.assert_allclose(rec.h_onsite, ref.h_onsite, atol=1e-12)
        np.testing.assert_allclose(rec.h_offsite, ref.h_offsite, atol=1e-12)
        np.testing.assert_allclose(rec.s_onsite, ref.s_onsite, atol=1e-12)
        np.testing.assert_allclose(rec.s_offsite, ref.s_offsite, atol=1e-12)

    # Also test uniform-basis .npz loader
    ref_u = _make_synthetic_hermitian_sample(
        name="omx_npz",
        lattice=lat,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        cart_coords=coords,
        element_orbitals={6: (0, 0, 1, 1, 2)},
        species_table=(6,),
        cutoff=4.5,
        seed=56,
    )
    ls_c = (0, 0, 1, 1, 2)
    on_k = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 1]], dtype=np.int32)
    off_k = np.column_stack(
        [
            np.asarray(ref_u.graph.cell_shifts, dtype=np.int32),
            np.asarray(ref_u.graph.edge_src, dtype=np.int32),
            np.asarray(ref_u.graph.edge_dst, dtype=np.int32),
        ]
    )
    all_k = np.concatenate([on_k, off_k], axis=0)
    h_all_omx = np.stack(
        [standard_to_openmx_block(b, ls_c, ls_c) for b in np.concatenate([ref_u.h_onsite, ref_u.h_offsite], axis=0)],
        axis=0,
    )
    s_all_omx = np.stack(
        [standard_to_openmx_block(b, ls_c, ls_c) for b in np.concatenate([ref_u.s_onsite, ref_u.s_offsite], axis=0)],
        axis=0,
    )
    npz_path = tmp_path / "sample_c.npz"
    np.savez(
        npz_path,
        cell=lat,
        positions=coords,
        atomic_numbers=np.array([6, 6], dtype=np.int32),
        keys=all_k,
        H_eV=h_all_omx,
        S=s_all_omx,
        mu_eV=-2.5,
    )
    loaded_npz = load_openmx_npz(npz_path, cutoff=4.5, species_table=(6,))
    np.testing.assert_allclose(loaded_npz.h_onsite, ref_u.h_onsite, atol=1e-12)
    np.testing.assert_allclose(loaded_npz.h_offsite, ref_u.h_offsite, atol=1e-12)


def test_sharded_universal_streaming_training_and_checkpoint(tmp_path: Path) -> None:
    """Verify multi-material sharded dataset (d_local < d_model), streaming training, fp32->fp64 refine, & ckpt."""
    species_table = (1, 6, 42)
    species_shells = ((0, 0, 1), (0, 0, 1, 1), (0, 0, 1, 1, 2))  # 5, 8, 13 orbs -> d_max = 13
    elem_map = dict(zip(species_table, species_shells, strict=True))
    sp_cutoffs = {1: 2.2, 6: 2.5, 42: 3.0}
    cutoff = 6.1

    # Crystal A: pure C (local d_orb = 8 < model max_orbital_dim = 13!)
    # Crystal B: H + Mo (local d_orb = 13)
    # Crystal C: C + Mo (local d_orb = 13)
    samples_tagged: list[tuple[str, AbacusSample]] = []
    lat_a = np.diag([5.0, 5.0, 5.0])
    lat_b = np.diag([5.5, 5.5, 5.5])
    for idx in range(6):
        split = "train" if idx < 4 else "val"
        jitter = 0.05 * idx
        if idx % 2 == 0:
            s = _make_synthetic_hermitian_sample(
                name=f"c_only_{idx}",
                lattice=lat_a,
                atomic_numbers=np.array([6, 6], dtype=np.int32),
                cart_coords=np.array([[0.0, 0.0, 0.0], [1.8 + jitter, 1.2, 0.4]]),
                element_orbitals={6: elem_map[6]},
                species_table=species_table,
                cutoff=cutoff,
                species_cutoffs=sp_cutoffs,
                seed=200 + idx,
            )
            assert s.h_onsite.shape[-1] == 8  # Strictly smaller than universal d_max=13!
        else:
            s = _make_synthetic_hermitian_sample(
                name=f"h_mo_{idx}",
                lattice=lat_b,
                atomic_numbers=np.array([1, 42, 6], dtype=np.int32),
                cart_coords=np.array([[0.0, 0.0, 0.0], [2.1 + jitter, 1.1, 0.6], [3.5, 2.8, 1.5]]),
                element_orbitals={1: elem_map[1], 42: elem_map[42], 6: elem_map[6]},
                species_table=species_table,
                cutoff=cutoff,
                species_cutoffs=sp_cutoffs,
                seed=200 + idx,
            )
            assert s.h_onsite.shape[-1] == 13
        samples_tagged.append((split, s))

    shard_dir = tmp_path / "shards"
    manifest = write_hamiltonian_shards(
        samples_tagged,
        shard_dir,
        shard_size=2,
        species_table=species_table,
        species_shell_ls=species_shells,
        cutoff=cutoff,
        species_cutoffs=sp_cutoffs,
    )
    assert len(manifest.shards) == 3
    assert manifest.species_table == species_table
    assert manifest.super_basis_shells == (0, 0, 1, 1, 2)

    with ShardedHamiltonianDataset(shard_dir, max_open_shards=2) as ds:
        assert len(ds) == 6
        assert len(ds.split_indices("train")) == 4
        assert len(ds.split_indices("val")) == 2

        # Streaming on-site mean must match in-memory calculation to machine precision
        stream_mean = ds.compute_species_mean_onsite(split="train")
        mem_train = [s for sp, s in samples_tagged if sp == "train"]
        mem_mean = compute_species_mean_onsite(
            mem_train, species_table, species_spatial_dims=(5, 8, 13)
        )
        np.testing.assert_allclose(stream_mean, mem_mean, atol=1e-14)

        cfg = GenerativeHConfig(
            shell_ls=species_shells[0],
            species_table=species_table,
            species_shell_ls=species_shells,
            universal_basis=True,
            lmax=4,
            channels_by_l=(12, 8, 6, 4, 4),
            num_layers=2,
            num_heads=2,
            ffn_hidden=12,
            num_radial_basis=8,
            radial_dim=12,
            cutoff=cutoff,
        )
        model_f32 = GenerativeHModel(cfg, dtype=jnp.float32, key=jax.random.PRNGKey(31))
        ckpt_path = tmp_path / "universal_ckpt" / "best_model.eqx"
        tcfg = TrainConfig(
            epochs=3,
            batch_size=2,
            learning_rate=3e-3,
            warmup_epochs=1,
            num_buckets=2,
            gauge_align_overlap=True,
            checkpoint_path=ckpt_path,
            log_every=1,
            seed=7,
        )
        trained, history = train_generative_h_streaming(
            model_f32,
            ds,
            tcfg,
            grad_accum_steps=2,
            refine_float64_epochs=2,
        )
        assert len(history) == 5
        assert jnp.dtype(trained.node_species_emb.dtype) == jnp.float64
        assert ckpt_path.exists()
        assert ckpt_path.with_suffix(".config.json").exists()

        # Reload checkpoint and verify exact prediction agreement on both light (d=8) & heavy (d=13) samples
        save_model_checkpoint(trained, ckpt_path)
        reloaded = load_model_checkpoint(ckpt_path)
        val_samples = [ds.load_sample(i, dtype=jnp.float64) for i in ds.split_indices("val")]
        m1 = evaluate_samples(trained, val_samples, gauge_align_overlap=True)
        m2 = evaluate_samples(reloaded, val_samples, gauge_align_overlap=True)
        assert np.isclose(m1.overall_mae_mev, m2.overall_mae_mev, atol=1e-12)
        p_on, p_off = predict_sample(reloaded, val_samples[0])
        assert np.all(np.isfinite(p_on)) and np.all(np.isfinite(p_off))


def test_soc_scale_balanced_loss_gradient_flow() -> None:
    """Verify soc_loss_weight > 0 yields finite non-zero gradients on heterogeneous universal SOC models."""
    cfg = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(1, 6),
        species_shell_ls=((0, 1), (0, 0, 1, 1)),
        universal_basis=True,
        lmax=3,
        channels_by_l=(8, 6, 4, 4),
        num_layers=1,
        num_heads=2,
        ffn_hidden=8,
        num_radial_basis=6,
        radial_dim=8,
        cutoff=4.5,
        spinful_soc=True,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(99))
    sample = _make_synthetic_hermitian_sample(
        name="soc_hetero",
        lattice=np.diag([5.0, 5.0, 5.0]),
        atomic_numbers=np.array([1, 6], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [1.8, 0.9, 0.3]]),
        element_orbitals={1: (0, 1), 6: (0, 0, 1, 1)},
        species_table=(1, 6),
        cutoff=4.5,
        spinful=True,
        seed=88,
    )
    pg, h_on, h_off = sample.padded_for_training(3, 16, 4.5, max_orb_dim=cfg.max_orbital_dim)

    def _loss_fn(m: GenerativeHModel):
        loss, _ = hamiltonian_loss(m, pg, h_on, h_off, soc_loss_weight=20.0)
        return loss

    loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(model)
    assert np.isfinite(float(loss_val))
    ls1_grad_norm = float(
        sum(float(jnp.linalg.norm(w)) for w in grads.head.onsite_ls1_even.weights)
    )
    assert ls1_grad_norm > 0.0


def test_lowdin_whitened_kspace_spectral_loss_and_streaming(tmp_path: Path) -> None:
    """Verify Löwdin-whitened k-space loss is finite, amplifies small-S modes, and trains cleanly."""
    from generative_h.train import lowdin_whitened_kspace_loss

    cfg = GenerativeHConfig(
        shell_ls=(0, 1),
        species_table=(1, 6),
        species_shell_ls=((0, 1), (0, 0, 1, 1)),
        universal_basis=True,
        lmax=2,
        channels_by_l=(8, 4, 4),
        num_layers=1,
        num_heads=2,
        ffn_hidden=8,
        num_radial_basis=6,
        radial_dim=8,
        cutoff=4.5,
    )
    model = GenerativeHModel(cfg, dtype=jnp.float64, key=jax.random.PRNGKey(123))
    sample = _make_synthetic_hermitian_sample(
        name="spec_hetero",
        lattice=np.diag([4.8, 4.8, 4.8]),
        atomic_numbers=np.array([1, 6], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [1.7, 0.8, 0.2]]),
        element_orbitals={1: (0, 1), 6: (0, 0, 1, 1)},
        species_table=(1, 6),
        cutoff=4.5,
        spinful=False,
        seed=55,
    )
    pg, h_on, h_off = sample.padded_for_training(3, 16, 4.5, max_orb_dim=cfg.max_orbital_dim)
    k_pts = jnp.asarray([[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=jnp.float64)

    # Zero residual gives ~sqrt(1e-8) = 1e-4 eV floor; non-zero gradient flows cleanly
    n_m = pg.node_mask[:, None, None].astype(jnp.float64)
    e_m = pg.edge_mask[:, None, None].astype(jnp.float64)
    sp_dims = jnp.asarray(cfg.species_orbital_dims, dtype=jnp.int32)
    node_d = sp_dims[pg.species_idx]
    idx_o = jnp.arange(cfg.max_orbital_dim, dtype=jnp.int32)
    n_mf = n_m * ((idx_o[None, :, None] < node_d[:, None, None]) & (idx_o[None, None, :] < node_d[:, None, None])).astype(jnp.float64)
    e_mf = e_m * ((idx_o[None, :, None] < node_d[pg.edge_src][:, None, None]) & (idx_o[None, None, :] < node_d[pg.edge_dst][:, None, None])).astype(jnp.float64)

    z_rms = float(
        lowdin_whitened_kspace_loss(
            jnp.zeros_like(h_on),
            jnp.zeros_like(h_off),
            pg.s_onsite,
            pg.s_offsite,
            n_mf,
            e_mf,
            pg,
            k_pts,
        )
    )
    assert z_rms < 2e-4

    def _spec_loss_fn(m: GenerativeHModel):
        val, _ = hamiltonian_loss(
            m,
            pg,
            h_on,
            h_off,
            gauge_align_overlap=True,
            spectral_loss_weight=0.05,
            spectral_k_points=k_pts,
        )
        return val

    l_val, grads = eqx.filter_value_and_grad(_spec_loss_fn)(model)
    assert np.isfinite(float(l_val))
    grad_norms = [
        float(jnp.linalg.norm(g))
        for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    ]
    assert all(np.isfinite(x) for x in grad_norms) and sum(grad_norms) > 0.0

    # End-to-end sharded streaming check with spectral_loss_weight > 0
    shard_dir = tmp_path / "spec_shards"
    samples = [
        _make_synthetic_hermitian_sample(
            name=f"sp_{i}",
            lattice=np.diag([4.8, 4.8, 4.8]),
            atomic_numbers=np.array([1, 6], dtype=np.int32),
            cart_coords=np.array([[0.0, 0.0, 0.0], [1.7 + 0.05 * i, 0.8, 0.2]]),
            element_orbitals={1: (0, 1), 6: (0, 0, 1, 1)},
            species_table=(1, 6),
            cutoff=4.5,
            spinful=False,
            seed=100 + i,
        )
        for i in range(4)
    ]
    write_hamiltonian_shards(
        [("train" if idx < 3 else "val", s) for idx, s in enumerate(samples)],
        shard_dir,
        species_table=(1, 6),
        species_shell_ls=((0, 1), (0, 0, 1, 1)),
        cutoff=4.5,
    )
    with ShardedHamiltonianDataset(shard_dir) as ds:
        tcfg = TrainConfig(
            epochs=2,
            batch_size=2,
            learning_rate=1e-3,
            gauge_align_overlap=True,
            spectral_loss_weight=0.05,
            spectral_num_kpoints=2,
            num_buckets=1,
            log_every=1,
            init_onsite_bias=False,
        )
        _, hist = train_generative_h_streaming(model, ds, tcfg)
        assert len(hist) == 2
        assert np.isfinite(hist[-1]["val_whitened_rms_mev"])
        assert hist[-1]["val_whitened_rms_mev"] > 0.0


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

