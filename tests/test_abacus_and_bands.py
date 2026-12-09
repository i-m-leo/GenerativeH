"""Unit tests for ABACUS directory parsing, DeepH HDF5 export/import, and Bloch band solving."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.io.abacus import export_deeph_hdf5, load_deeph_hdf5, load_sample_auto
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import (
    assemble_bloch_matrices,
    compute_band_structure,
    make_kpath,
    solve_bloch_bands_jax,
)
from generative_h.symmetry import physical_wigner_d

jax.config.update("jax_enable_x64", True)

DATASET_EQ_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "graphene_abacus_16" / "test_00_equilibrium"
)


def test_abacus_loader_hdf5_roundtrip_and_graphene_dirac_point(tmp_path: Path) -> None:
    """Verify ABACUS CSR loader reproduces exact Dirac cone at K and round-trips via HDF5."""
    sample = load_sample_auto(DATASET_EQ_DIR, cutoff=8.7)
    assert sample.structure.num_atoms == 2
    assert sample.h_onsite.shape == (2, 13, 13)
    assert sample.s_onsite.shape == (2, 13, 13)

    # HDF5 round-trip
    h5_dir = tmp_path / "deeph_export"
    export_deeph_hdf5(sample, h5_dir)
    reloaded = load_deeph_hdf5(h5_dir, cutoff=8.7)
    np.testing.assert_allclose(reloaded.h_onsite, sample.h_onsite, atol=1e-13)
    np.testing.assert_allclose(reloaded.h_offsite, sample.h_offsite, atol=1e-13)
    np.testing.assert_allclose(reloaded.s_offsite, sample.s_offsite, atol=1e-13)

    # Check Bloch bands & exact Dirac cone degeneracy at K = (1/3, 1/3, 0)
    band = compute_band_structure(
        sample.structure,
        sample.graph,
        sample.h_onsite,
        sample.h_offsite,
        sample.s_onsite,
        sample.s_offsite,
        points_per_segment=31,
    )
    # Find K-point index (tick index 2)
    k_idx = int(np.argmin(np.abs(band.k_dist - band.tick_positions[2])))
    dirac_gap = abs(band.eigenvalues_ev[k_idx, 4] - band.eigenvalues_ev[k_idx, 3])
    assert dirac_gap < 1e-4

    # Differentiable JAX Cholesky band solver matches SciPy eigh to <1e-10 eV
    k_sub, _, _, _ = make_kpath(
        sample.structure,
        [("Γ", (0.0, 0.0, 0.0)), ("K", (1.0 / 3.0, 1.0 / 3.0, 0.0))],
        points_per_segment=8,
    )
    hk, sk = assemble_bloch_matrices(
        k_sub, sample.graph, sample.h_onsite, sample.h_offsite, sample.s_onsite, sample.s_offsite
    )
    e_jax = (
        np.asarray(solve_bloch_bands_jax(jnp.asarray(hk), jnp.asarray(sk)))
        - sample.structure.fermi_energy_ev
    )
    from scipy.linalg import eigh

    for ik in range(len(k_sub)):
        ref_evals = eigh(hk[ik], sk[ik], eigvals_only=True) - sample.structure.fermi_energy_ev
        np.testing.assert_allclose(e_jax[ik], ref_evals, atol=1e-10)
    assert np.all(np.isfinite(e_jax))
    np.testing.assert_allclose(e_jax[-1, 4] - e_jax[-1, 3], 0.0, atol=1e-4)

    # Rotating the 3D crystal + rotating H & S by D(R) leaves all k-space band energies invariant!
    rot = Rotation.from_euler("zyx", [0.47, -0.85, 1.12]).as_matrix()
    d_site = np.asarray(physical_wigner_d("0e + 0e + 1o + 1o + 2e", jnp.asarray(rot)))
    rot_struct = CrystalStructure(
        lattice=sample.structure.lattice @ rot.T,
        atomic_numbers=sample.structure.atomic_numbers,
        cart_coords=sample.structure.cart_coords @ rot.T,
        fermi_energy_ev=sample.structure.fermi_energy_ev,
    )
    rot_graph = build_periodic_graph(rot_struct, cutoff=8.7)
    h_on_rot = np.einsum("ab,nbc,dc->nad", d_site, sample.h_onsite, d_site)
    s_on_rot = np.einsum("ab,nbc,dc->nad", d_site, sample.s_onsite, d_site)
    h_off_rot = np.einsum("ab,ebc,dc->ead", d_site, sample.h_offsite, d_site)
    s_off_rot = np.einsum("ab,ebc,dc->ead", d_site, sample.s_offsite, d_site)

    band_rot = compute_band_structure(
        rot_struct, rot_graph, h_on_rot, h_off_rot, s_on_rot, s_off_rot, points_per_segment=31
    )
    np.testing.assert_allclose(band_rot.eigenvalues_ev, band.eigenvalues_ev, atol=1e-11)


def test_float32_gpu_ready_dtype_preservation() -> None:
    """Ensure float32 models execute strictly in float32 on GPU without float64 upcasting."""
    sample_f32 = load_sample_auto(DATASET_EQ_DIR, cutoff=4.5, dtype=jnp.float32)
    cfg = GenerativeHConfig(
        shell_ls=(0, 0, 1, 1, 2),
        species_table=(6,),
        lmax=4,
        c_model=8,
        num_layers=1,
        num_heads=2,
        ffn_hidden=12,
        cutoff=4.5,
    )
    model_f32 = GenerativeHModel(cfg, dtype=jnp.float32, key=jax.random.PRNGKey(99))
    h_on, h_off = model_f32(sample_f32.graph)
    assert h_on.dtype == jnp.float32
    assert h_off.dtype == jnp.float32
