"""High-level periodic Kohn-Sham DFT calculator with explicit electronic & ionic parameters.

Provides a unified, self-contained interface (`KohnShamDFT` and `run_dft`) over both:
  - `backend="jax"`: pure-JAX periodic numerical-atomic-orbital Kohn-Sham DFT solver
    (`run_nao_scf` + optional analytical-force/stress `relax_structure_jax`), and
  - `backend="openmx"`: OpenMX PBE19 self-consistent DFT solver (`run_openmx_dft`).

Both backends accept the same standard electronic-step (`xc`, `ecut`, `kmesh`, `conv_tol`,
`max_cycle`, `smearing`, `mix_beta`, `diis_space`, `spin_polarized`) and ionic-step
(`max_ionic_steps`, `force_tol`, `stress_tol`, `relax_cell`, `relax_volume`, `relax_axes`)
parameters and return a `DFTResult` (subclass of `HamiltonianResult`) with `.compute_bands(...)`.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from generative_h.dft.density_matrix import SmearingType
from generative_h.dft.gpu_eigensolver import (
    EigensolverMode,
    enable_xla_persistent_cache,
    run_nao_scf_spin_jax,
)
from generative_h.dft.ks_engine import build_periodic_ks_contexts, run_nao_scf
from generative_h.dft.orb_upf import (
    NormConservingUPF,
    NumericalOrbitalBasis,
    discover_pp_orb_maps,
    recommended_cutoff_angstrom,
)
from generative_h.dft.relax import relax_structure_jax
from generative_h.dft.xc import XCFunctionalName
from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.hamiltonian import HamiltonianResult
from generative_h.io.openmx import (
    OpenMXBasisEntry,
    _auto_openmx_kgrid,
    openmx_species_cutoffs_angstrom,
    openmx_valence_electrons,
    parse_openmx_out_summary,
    run_openmx_dft,
)

# Boltzmann constant in eV / K
_KB_EV_PER_K: float = 8.617333262e-5

DFTCalculatorBackend = Literal["jax", "openmx"]


@dataclass
class DFTResult(HamiltonianResult):
    """Complete result of a periodic Kohn-Sham DFT calculation (static SCF or relaxed)."""

    converged: bool = True
    scf_iterations: int = 0
    total_energy_ev: float = 0.0
    electronic_energy_ev: float = 0.0
    ewald_energy_ev: float = 0.0
    max_residual_ev: float = 0.0
    forces_ev_ang: np.ndarray | None = None
    stress_gpa: np.ndarray | None = None
    total_magnetization: float | None = None
    relaxed: bool = False
    relax_steps: int = 0
    backend: str = "jax"


def _normalize_openmx_xc(xc: str) -> str:
    xc_u = xc.strip().upper()
    if xc_u in ("PBE", "GGA-PBE", "GGA_PBE"):
        return "GGA-PBE"
    if xc_u in ("LDA", "LDA-CA", "CA"):
        return "LDA"
    return xc.strip()


def _normalize_jax_xc(xc: str) -> XCFunctionalName:
    xc_u = xc.strip().upper()
    if xc_u in ("PBE", "GGA-PBE", "GGA_PBE"):
        return "PBE"
    if xc_u in ("LDA", "LDA-PW92", "PW92"):
        return "LDA"
    raise ValueError(f"Unsupported JAX DFT exchange-correlation functional {xc!r}; use 'PBE' or 'LDA'.")


class KohnShamDFT:
    """Periodic Kohn-Sham DFT calculator for `CrystalStructure`.

    Parameters
    ----------
    structure:
        Periodic crystal unit cell (`CrystalStructure`).
    backend:
        `"jax"` for the built-in pure-JAX NAO-DFT solver or `"openmx"` for OpenMX PBE19.
    xc:
        Exchange-correlation functional (`"PBE"` or `"LDA"`).
    ecut:
        Charge-density / real-space grid cutoff in Ry (`80.0` default for `"jax"`, `300.0` for `"openmx"`).
    kmesh:
        Monkhorst-Pack k-point grid `(nk1, nk2, nk3)`. When `None`, chosen automatically from
        lattice vector lengths (using `1` along vacuum directions >= 15 Angstrom).
    conv_tol:
        Electronic SCF convergence threshold (Fock residual in eV for `"jax"`, density residual
        in Hartree for `"openmx"`).
    max_cycle:
        Maximum number of electronic SCF iterations.
    smearing:
        Electronic smearing width in eV (default `0.02585 eV` ≈ 300 K).
    smearing_type:
        Electronic smearing distribution for `"jax"` (`"fd"`, `"gaussian"`, `"mv"`).
    mix_beta:
        Linear mixing weight for electronic SCF density/Hamiltonian mixing.
    diis_space:
        DIIS / Pulay subspace history size.
    spin_polarized:
        Enable collinear spin polarization (`False` for spin-restricted closed-shell calculations).
    max_ionic_steps:
        Maximum ionic optimization steps (`0` performs a static single-point SCF calculation).
    force_tol:
        Maximum atomic force convergence threshold in eV/Angstrom (when `max_ionic_steps > 0`).
    stress_tol:
        Maximum active stress threshold in GPa (when `max_ionic_steps > 0` and `relax_cell=True`).
    relax_cell:
        Relax lattice vectors alongside atomic positions when `max_ionic_steps > 0`.
    relax_volume:
        Allow cell volume to change when `relax_cell=True` (`False` preserves cell volume).
    relax_axes:
        Active Cartesian axes `(rx, ry, rz)` for cell relaxation (e.g. `(True, True, False)` for 2D slabs).
    basis_dir:
        Directory containing orbital & pseudopotential assets (`.orb`/`.upf` for `"jax"`, or
        `PAO`/`VPS` directory for `"openmx"`).
    basis_map, upf_map:
        Optional pre-parsed orbital basis and pseudopotential maps for `"jax"`.
    pao_overrides:
        Optional per-element PAO specification overrides for `"openmx"`.
    openmx_bin:
        Path to the OpenMX executable (used when `backend="openmx"`).
    work_dir:
        Working directory for `"openmx"` calculation files (uses a temporary directory if `None`).
    num_threads:
        OpenMP thread count for `"openmx"`.
    cutoff:
        Optional neighbor-graph radial cutoff in Angstrom.
    species_table:
        Optional global species ordering for consistent graph species indices.
    jax_grid_backend:
        Internal real-space grid evaluation backend for `"jax"` (`"otf"` or `"dense"`).
    reuse_existing:
        Reuse an existing converged `openmx.scfout` in `work_dir` when present.
    verbose:
        Print iteration/relaxation progress.
    """

    def __init__(
        self,
        structure: CrystalStructure,
        *,
        backend: DFTCalculatorBackend = "jax",
        xc: str = "PBE",
        ecut: float | None = None,
        kmesh: tuple[int, int, int] | None = None,
        conv_tol: float | None = None,
        max_cycle: int = 100,
        smearing: float = 0.02585,
        smearing_type: SmearingType = "fd",
        mix_beta: float = 0.30,
        diis_space: int = 8,
        spin_polarized: bool = False,
        net_charge: float | None = None,
        max_ionic_steps: int = 0,
        force_tol: float = 1.0e-2,
        stress_tol: float = 0.05,
        relax_cell: bool = False,
        relax_volume: bool = True,
        relax_axes: tuple[bool, bool, bool] = (True, True, True),
        basis_dir: str | Path | None = None,
        basis_map: Mapping[int, NumericalOrbitalBasis] | None = None,
        upf_map: Mapping[int, NormConservingUPF] | None = None,
        pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
        openmx_bin: str | Path = "openmx",
        work_dir: str | Path | None = None,
        num_threads: int = 8,
        cutoff: float | None = None,
        species_table: Sequence[int] | None = None,
        jax_grid_backend: Literal["otf", "dense"] = "otf",
        eigensolver: EigensolverMode = "auto",
        cache_phi_max_gb: float = 8.0,
        compilation_cache_dir: str | Path | None = None,
        verify_pp_orb_match: bool = True,
        reuse_existing: bool = True,
        verbose: bool = False,
    ) -> None:
        if backend not in ("jax", "openmx"):
            raise ValueError(f"Unsupported DFT backend {backend!r}; choose 'jax' or 'openmx'.")
        self.structure = structure
        self.backend: DFTCalculatorBackend = backend
        self.xc = xc
        self.ecut = (300.0 if backend == "openmx" else 80.0) if ecut is None else float(ecut)
        self.kmesh = kmesh
        self.conv_tol = (1.0e-8 if backend == "openmx" else 1.0e-5) if conv_tol is None else float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.smearing = float(smearing)
        self.smearing_type: SmearingType = smearing_type
        self.mix_beta = float(mix_beta)
        self.diis_space = int(diis_space)
        self.spin_polarized = bool(spin_polarized)
        self.net_charge = float(structure.net_charge if net_charge is None else net_charge)
        self.max_ionic_steps = int(max_ionic_steps)
        self.force_tol = float(force_tol)
        self.stress_tol = float(stress_tol)
        self.relax_cell = bool(relax_cell)
        self.relax_volume = bool(relax_volume)
        self.relax_axes = relax_axes
        self.basis_dir = Path(basis_dir).resolve() if basis_dir is not None else None
        self.basis_map = dict(basis_map) if basis_map is not None else None
        self.upf_map = dict(upf_map) if upf_map is not None else None
        self.pao_overrides = dict(pao_overrides) if pao_overrides is not None else None
        self.openmx_bin = openmx_bin
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self.num_threads = int(num_threads)
        self.cutoff = cutoff
        self.species_table = tuple(int(z) for z in species_table) if species_table is not None else None
        self.jax_grid_backend: Literal["otf", "dense"] = jax_grid_backend
        self.eigensolver: EigensolverMode = eigensolver
        self.cache_phi_max_gb = float(cache_phi_max_gb)
        self.compilation_cache_dir = (
            Path(compilation_cache_dir).expanduser().resolve()
            if compilation_cache_dir is not None
            else None
        )
        self.verify_pp_orb_match = bool(verify_pp_orb_match)
        self.reuse_existing = bool(reuse_existing)
        self.verbose = bool(verbose)

    def _run_jax_backend(self) -> DFTResult:
        if self.spin_polarized and self.max_ionic_steps > 0:
            raise NotImplementedError(
                "Ionic relaxation with collinear spin polarization is not yet supported in the pure-JAX backend."
            )
        if self.compilation_cache_dir is not None:
            enable_xla_persistent_cache(self.compilation_cache_dir)
        zs = [int(z) for z in np.asarray(self.structure.atomic_numbers, dtype=np.int32).tolist()]
        uniq_z = sorted(set(zs))

        if self.basis_map is not None and self.upf_map is not None:
            bmap, umap = self.basis_map, self.upf_map
        elif self.basis_dir is not None:
            bmap, umap = discover_pp_orb_maps(
                self.basis_dir,
                required_species=uniq_z,
                pao_overrides=self.pao_overrides,
                verify_pp_orb_match=self.verify_pp_orb_match,
            )
        else:
            raise ValueError(
                "Provide `basis_dir` (containing `.orb` and `.upf` files) or both `basis_map` and `upf_map` "
                "when using `backend='jax'`."
            )

        xc_name = _normalize_jax_xc(self.xc)
        kmesh = _auto_openmx_kgrid(self.structure.lattice) if self.kmesh is None else self.kmesh
        cutoff_ang = (
            float(self.cutoff)
            if self.cutoff is not None
            else float(recommended_cutoff_angstrom(bmap, margin_angstrom=0.2))
        )

        active_struct = self.structure
        relaxed = False
        relax_steps = 0
        forces_out: np.ndarray | None = None
        stress_out: np.ndarray | None = None

        if self.max_ionic_steps > 0:
            isif: Literal[2, 3, 4] = 2 if not self.relax_cell else (3 if self.relax_volume else 4)
            rel = relax_structure_jax(
                active_struct,
                bmap,
                umap,
                mode="dft",
                isif=isif,
                relax_axes=self.relax_axes,
                cutoff_angstrom=cutoff_ang,
                ecut_rho_ry=self.ecut,
                kmesh=kmesh,
                xc_functional=xc_name,
                smearing_ev=self.smearing,
                smearing_type=self.smearing_type,
                fmax_ev_ang=self.force_tol,
                smax_gpa=self.stress_tol,
                max_steps=self.max_ionic_steps,
                scf_tol_fock_ev=self.conv_tol,
                verbose=self.verbose,
                net_charge=self.net_charge,
            )
            active_struct = rel.final_structure
            relaxed = bool(rel.converged)
            relax_steps = max(0, len(rel.history) - 1)
            forces_out = np.asarray(rel.final_forces_ev_ang, dtype=np.float64)
            stress_out = np.asarray(rel.final_stress_gpa, dtype=np.float64)

        sp_table = self.species_table if self.species_table is not None else tuple(uniq_z)
        raw_graph = build_periodic_graph(
            structure=active_struct,
            cutoff=cutoff_ang,
            species_table=sp_table,
            dtype=jnp.float64,
        )
        ctxs = build_periodic_ks_contexts(
            [("crystal", active_struct, raw_graph)],
            bmap,
            umap,
            cutoff_angstrom=cutoff_ang,
            ecut_rho_ry=self.ecut,
            base_kmesh=kmesh,
            species_table=sp_table,
            backend=self.jax_grid_backend,
            verify_pp_orb_match=self.verify_pp_orb_match,
            net_charge=self.net_charge,
        )
        ctx = ctxs[0]
        if self.spin_polarized:
            scf = run_nao_scf_spin_jax(
                ctx,
                bmap,
                umap,
                xc_functional=xc_name,
                smearing_ev=self.smearing,
                smearing_type=self.smearing_type,
                max_iter=self.max_cycle,
                mix_beta=self.mix_beta,
                diis_history=self.diis_space,
                tol_fock_ev=self.conv_tol,
                initial_magnetic_moments=active_struct.magnetic_moments,
                cache_phi_max_gb=self.cache_phi_max_gb,
            )
        else:
            scf = run_nao_scf(
                ctx,
                bmap,
                umap,
                xc_functional=xc_name,
                smearing_ev=self.smearing,
                smearing_type=self.smearing_type,
                max_iter=self.max_cycle,
                mix_beta=self.mix_beta,
                diis_history=self.diis_space,
                tol_fock_ev=self.conv_tol,
                eigensolver=self.eigensolver,
                cache_phi_max_gb=self.cache_phi_max_gb,
            )

        # Slice padded context arrays back to exact real atom/edge counts
        n_real = ctx.n_real_atoms
        e_mask = np.asarray(ctx.graph.edge_mask, dtype=bool)
        e_real = int(np.sum(e_mask))
        elem_orbs = {z: bmap[z].shell_ls for z in uniq_z}
        d_loc = max(bmap[z].num_orbitals for z in uniq_z)
        s_on_np = np.asarray(ctx.s_onsite[:n_real, :d_loc, :d_loc], dtype=np.float64)
        s_off_np = np.asarray(ctx.s_offsite[:e_real, :d_loc, :d_loc], dtype=np.float64)

        if self.spin_polarized:
            # Pack collinear (2, ..., d_loc, d_loc) into OpenMX-compatible spinful (..., 2*d_loc, 2*d_loc)
            site_d = [bmap[int(active_struct.atomic_numbers[ia])].num_orbitals for ia in range(n_real)]
            h_on_out = np.zeros((n_real, 2 * d_loc, 2 * d_loc), dtype=np.complex128)
            s_on_out = np.zeros((n_real, 2 * d_loc, 2 * d_loc), dtype=np.float64)
            for ia in range(n_real):
                di = site_d[ia]
                h_on_out[ia, :di, :di] = scf.h_onsite_ev[0, ia, :di, :di]
                h_on_out[ia, di : 2 * di, di : 2 * di] = scf.h_onsite_ev[1, ia, :di, :di]
                s_on_out[ia, :di, :di] = s_on_np[ia, :di, :di]
                s_on_out[ia, di : 2 * di, di : 2 * di] = s_on_np[ia, :di, :di]
            src_real = np.asarray(raw_graph.edge_src, dtype=np.int32)
            dst_real = np.asarray(raw_graph.edge_dst, dtype=np.int32)
            h_off_out = np.zeros((e_real, 2 * d_loc, 2 * d_loc), dtype=np.complex128)
            s_off_out = np.zeros((e_real, 2 * d_loc, 2 * d_loc), dtype=np.float64)
            for ee in range(e_real):
                di = site_d[int(src_real[ee])]
                dj = site_d[int(dst_real[ee])]
                h_off_out[ee, :di, :dj] = scf.h_offsite_ev[0, ee, :di, :dj]
                h_off_out[ee, di : 2 * di, dj : 2 * dj] = scf.h_offsite_ev[1, ee, :di, :dj]
                s_off_out[ee, :di, :dj] = s_off_np[ee, :di, :dj]
                s_off_out[ee, di : 2 * di, dj : 2 * dj] = s_off_np[ee, :di, :dj]
            mag_out = (
                np.stack(
                    [
                        np.zeros((n_real,), dtype=np.float64),
                        np.zeros((n_real,), dtype=np.float64),
                        np.asarray(scf.atomic_magnetic_moments, dtype=np.float64),
                    ],
                    axis=-1,
                )
                if scf.atomic_magnetic_moments is not None
                else active_struct.magnetic_moments
            )
        else:
            h_on_out = np.asarray(scf.h_onsite_ev[:n_real, :d_loc, :d_loc], dtype=np.float64)
            h_off_out = np.asarray(scf.h_offsite_ev[:e_real, :d_loc, :d_loc], dtype=np.float64)
            s_on_out = s_on_np
            s_off_out = s_off_np
            mag_out = active_struct.magnetic_moments

        final_struct = CrystalStructure(
            lattice=np.asarray(active_struct.lattice, dtype=np.float64),
            atomic_numbers=np.asarray(active_struct.atomic_numbers, dtype=np.int32),
            cart_coords=np.asarray(active_struct.cart_coords, dtype=np.float64),
            fermi_energy_ev=float(scf.fermi_energy_ev),
            magnetic_moments=mag_out,
            net_charge=self.net_charge,
        )
        clean_graph = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            raw_graph,
            (jnp.asarray(s_on_out, dtype=jnp.float64), jnp.asarray(s_off_out, dtype=jnp.float64)),
            is_leaf=lambda x: x is None,
        )

        return DFTResult(
            structure=final_struct,
            graph=clean_graph,
            element_orbitals=elem_orbs,
            h_onsite=h_on_out,
            h_offsite=h_off_out,
            s_onsite=s_on_out,
            s_offsite=s_off_out,
            spinful=bool(self.spin_polarized),
            fermi_energy_ev=float(scf.fermi_energy_ev),
            n_electrons=float(ctx.n_electrons),
            converged=bool(scf.converged),
            scf_iterations=int(scf.iterations),
            total_energy_ev=float(scf.total_energy_ev),
            electronic_energy_ev=float(scf.electronic_energy_ev),
            ewald_energy_ev=float(scf.ewald_energy_ev),
            max_residual_ev=float(scf.max_fock_residual_ev),
            forces_ev_ang=forces_out,
            stress_gpa=stress_out,
            total_magnetization=scf.total_magnetization,
            relaxed=relaxed,
            relax_steps=relax_steps,
            backend="jax",
        )

    def _run_openmx_backend(self) -> DFTResult:
        if self.basis_dir is None:
            raise ValueError("Provide `basis_dir` (OpenMX `DFT_DATA19` directory) when using `backend='openmx'`.")
        run_dir = (
            self.work_dir
            if self.work_dir is not None
            else Path(tempfile.mkdtemp(prefix="generative_h_openmx_"))
        )
        temp_k = max(10.0, float(self.smearing) / _KB_EV_PER_K)
        zs = [int(z) for z in np.asarray(self.structure.atomic_numbers, dtype=np.int32).tolist()]
        uniq_z = sorted(set(zs))
        sp_table = self.species_table if self.species_table is not None else tuple(uniq_z)
        sp_cutoffs = {
            z: c + 0.05
            for z, c in openmx_species_cutoffs_angstrom(sp_table, self.pao_overrides).items()
        }

        sample = run_openmx_dft(
            self.structure,
            work_dir=run_dir,
            data_path=self.basis_dir,
            openmx_bin=self.openmx_bin,
            kgrid=self.kmesh,
            energy_cutoff_ry=self.ecut,
            xc_type=_normalize_openmx_xc(self.xc),
            spin_polarized=self.spin_polarized,
            net_charge=self.net_charge,
            electronic_temp_k=temp_k,
            scf_criterion=self.conv_tol,
            max_iter=self.max_cycle,
            mix_weight=self.mix_beta,
            mix_history=self.diis_space,
            max_ionic_steps=self.max_ionic_steps,
            force_tol_ev_ang=self.force_tol,
            relax_cell=self.relax_cell,
            num_threads=self.num_threads,
            pao_overrides=self.pao_overrides,
            species_table=sp_table,
            species_cutoffs=sp_cutoffs,
            cutoff=self.cutoff,
            dtype=jnp.float64,
            reuse_existing=self.reuse_existing,
        )
        out_summary = parse_openmx_out_summary(run_dir / "openmx.out")
        n_elec = float(
            sum(
                openmx_valence_electrons(z, data_path=self.basis_dir, pao_overrides=self.pao_overrides)
                for z in zs
            )
        ) - float(self.net_charge)
        return DFTResult(
            structure=sample.structure,
            graph=sample.graph,
            element_orbitals=dict(sample.element_orbitals),
            h_onsite=np.asarray(sample.h_onsite),
            h_offsite=np.asarray(sample.h_offsite),
            s_onsite=np.asarray(sample.s_onsite),
            s_offsite=np.asarray(sample.s_offsite),
            spinful=bool(sample.spinful),
            fermi_energy_ev=float(sample.structure.fermi_energy_ev),
            n_electrons=n_elec,
            converged=bool(out_summary["converged"]),
            scf_iterations=int(out_summary["scf_iterations"]),
            total_energy_ev=float(out_summary["total_energy_ev"]),
            max_residual_ev=float(out_summary["max_residual_ev"]),
            relaxed=(self.max_ionic_steps > 0 and bool(out_summary["converged"])),
            relax_steps=self.max_ionic_steps if self.max_ionic_steps > 0 else 0,
            backend="openmx",
        )

    def kernel(self) -> DFTResult:
        """Execute the configured Kohn-Sham DFT calculation and return a `DFTResult`."""
        if self.backend == "openmx":
            return self._run_openmx_backend()
        return self._run_jax_backend()

    def run(self) -> DFTResult:
        """Alias for `kernel()`."""
        return self.kernel()


def run_dft(structure: CrystalStructure, **kwargs) -> DFTResult:
    """One-call convenience helper constructing `KohnShamDFT(structure, **kwargs).kernel()`."""
    return KohnShamDFT(structure, **kwargs).kernel()
