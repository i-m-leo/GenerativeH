"""Decoupled periodic crystal Hamiltonian prediction, representation, and comparison module.

Provides:
  - `HamiltonianResult`: self-contained real-space crystal Hamiltonian `(H, S)` paired with
    `structure`, `graph`, orbital metadata, Fermi-level solver, and Bloch band-structure helpers.
  - `HamiltonianPredictor`: geometry-only neural Hamiltonian inference engine that takes a
    `CrystalStructure` and atomic-orbital basis files (`.pao` or `.orb`) to build the periodic
    graph and geometric two-center overlap matrix `S`, then predicts `(H_onsite, H_offsite)`
    completely independently of any reference DFT Hamiltonian.
  - `predict_hamiltonian`: one-call convenience wrapper around `HamiltonianPredictor`.
  - `compare_hamiltonians`: standalone quantitative comparator between two `HamiltonianResult`
    objects on the same periodic crystal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh

from generative_h.elements import ELEMENT_SYMBOLS
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    _cast_overlap_array,
    build_periodic_graph,
)
from generative_h.io.abacus import BOHR_TO_ANGSTROM, AbacusSample
from generative_h.io.openmx import (
    OpenMXBasisEntry,
    compute_openmx_overlap_matrices,
    openmx_species_cutoffs_angstrom,
    openmx_valence_electrons,
)
from generative_h.model import GenerativeHModel
from generative_h.physics.band import (
    BandPathResult,
    assemble_bloch_matrices,
    compute_band_structure,
)
from generative_h.train import load_model_checkpoint, optimal_overlap_gauge_shift

if TYPE_CHECKING:
    from generative_h.dft.orb_upf import NumericalOrbitalBasis


def _auto_kmesh_for_fermi(lattice_ang: np.ndarray, k_density_ang: float = 24.0) -> tuple[int, int, int]:
    """Choose a balanced Monkhorst-Pack k-mesh for Fermi-level determination."""
    norms = np.linalg.norm(np.asarray(lattice_ang, dtype=np.float64), axis=1)
    mesh: list[int] = []
    for length in norms:
        if length >= 15.0:
            mesh.append(1)
        else:
            nk = int(round(k_density_ang / max(float(length), 1.0)))
            mesh.append(max(3, min(9, nk)))
    return (mesh[0], mesh[1], mesh[2])


def _solve_fermi_level_bisection(
    eigvals: np.ndarray,
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    spinful: bool = False,
    smearing_ev: float = 0.02585,
) -> float:
    """Solve `sum_{k,n} w_k * g_s * f((E_{nk} - mu) / sigma) = n_electrons` via bisection."""
    spin_deg = 1.0 if spinful else 2.0
    sigma = max(float(smearing_ev), 1.0e-5)
    lo = float(np.min(eigvals)) - 10.0 * sigma - 1.0
    hi = float(np.max(eigvals)) + 10.0 * sigma + 1.0

    def _electron_count(mu: float) -> float:
        x = np.clip((eigvals - mu) / sigma, -60.0, 60.0)
        occ = 1.0 / (1.0 + np.exp(x))
        return float(spin_deg * np.sum(k_weights[:, None] * occ))

    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _electron_count(mid) < n_electrons:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1.0e-11:
            break
    return 0.5 * (lo + hi)


@dataclass
class HamiltonianResult:
    """Self-contained real-space crystal Hamiltonian `(H, S)` and electronic-structure helpers."""

    structure: CrystalStructure
    graph: PeriodicCrystalGraph
    element_orbitals: dict[int, tuple[int, ...]]
    h_onsite: np.ndarray  # (N, D_orb, D_orb) in eV
    h_offsite: np.ndarray  # (E, D_orb, D_orb) in eV
    s_onsite: np.ndarray  # (N, D_orb, D_orb) dimensionless overlap
    s_offsite: np.ndarray  # (E, D_orb, D_orb) dimensionless overlap
    spinful: bool = False
    fermi_energy_ev: float = 0.0
    n_electrons: float | None = None

    @property
    def num_atoms(self) -> int:
        return self.structure.num_atoms

    @property
    def num_edges(self) -> int:
        return int(self.h_offsite.shape[0])

    @property
    def site_norbs(self) -> list[int]:
        """Number of active orbitals on each atom (accounting for spinor doubling when `spinful=True`)."""
        spin_fac = 2 if self.spinful else 1
        return [
            spin_fac * sum(2 * l + 1 for l in self.element_orbitals[int(z)])
            for z in np.asarray(self.structure.atomic_numbers, dtype=np.int32).tolist()
        ]

    @property
    def num_occupied_bands(self) -> int | None:
        """Nominal occupied band count for closed-shell non-spinful or spinful crystals."""
        if self.n_electrons is None:
            return None
        deg = 1.0 if self.spinful else 2.0
        return int(round(float(self.n_electrons) / deg))

    def compute_fermi_energy(
        self,
        *,
        n_electrons: float | None = None,
        kmesh: tuple[int, int, int] | None = None,
        smearing_ev: float = 0.02585,
    ) -> float:
        """Compute the Fermi level (in eV) directly from `(H, S)` on a Monkhorst-Pack k-mesh."""
        n_elec = self.n_electrons if n_electrons is None else float(n_electrons)
        if n_elec is None or n_elec <= 0.0:
            raise ValueError(
                "Total valence electron count `n_electrons` is required to compute the Fermi energy."
            )
        from generative_h.dft.density_matrix import make_monkhorst_pack_kmesh

        nk = _auto_kmesh_for_fermi(self.structure.lattice) if kmesh is None else kmesh
        k_frac, k_weights = make_monkhorst_pack_kmesh(
            int(nk[0]), int(nk[1]), int(nk[2]), time_reversal_reduce=True
        )
        hk_all, sk_all = assemble_bloch_matrices(
            k_frac,
            self.graph,
            self.h_onsite,
            self.h_offsite,
            self.s_onsite,
            self.s_offsite,
            site_norbs=self.site_norbs,
        )
        eigvals = np.stack(
            [eigh(hk_all[ik], sk_all[ik], eigvals_only=True) for ik in range(len(k_frac))],
            axis=0,
        )
        return _solve_fermi_level_bisection(
            eigvals,
            k_weights,
            n_elec,
            spinful=self.spinful,
            smearing_ev=smearing_ev,
        )

    def compute_bands(
        self,
        high_sym_points: Sequence[tuple[str, Sequence[float]]] = (
            ("Γ", (0.0, 0.0, 0.0)),
            ("M", (0.5, 0.0, 0.0)),
            ("K", (1.0 / 3.0, 1.0 / 3.0, 0.0)),
            ("Γ", (0.0, 0.0, 0.0)),
        ),
        *,
        points_per_segment: int = 40,
        fermi_energy_ev: float | None = None,
    ) -> BandPathResult:
        """Solve Bloch band energies `H(k) v = E(k) S(k) v` along `high_sym_points`."""
        e_fermi = self.fermi_energy_ev if fermi_energy_ev is None else float(fermi_energy_ev)
        return compute_band_structure(
            self.structure,
            self.graph,
            self.h_onsite,
            self.h_offsite,
            self.s_onsite,
            self.s_offsite,
            high_sym_points=high_sym_points,
            points_per_segment=points_per_segment,
            fermi_energy_ev=e_fermi,
            site_norbs=self.site_norbs,
        )

    def band_gap(
        self,
        bands: BandPathResult,
        *,
        n_occ_bands: int | None = None,
    ) -> tuple[float, float, float]:
        """Compute `(band_gap_ev, vbm_ev, cbm_ev)` from a computed `BandPathResult`."""
        n_occ = self.num_occupied_bands if n_occ_bands is None else int(n_occ_bands)
        if n_occ is None:
            raise ValueError("Specify `n_occ_bands` or populate `n_electrons` to compute the band gap.")
        eig = np.asarray(bands.eigenvalues_ev, dtype=np.float64)
        if n_occ <= 0 or n_occ >= eig.shape[1]:
            raise ValueError(f"Invalid occupied band count {n_occ} for {eig.shape[1]} total bands.")
        vbm = float(np.max(eig[:, n_occ - 1]))
        cbm = float(np.min(eig[:, n_occ]))
        return max(0.0, cbm - vbm), vbm, cbm

    def to_sample(self, name: str = "crystal") -> AbacusSample:
        """Convert to `AbacusSample` / `HamiltonianSample` for compatibility with training/export tools."""
        st = CrystalStructure(
            lattice=np.asarray(self.structure.lattice, dtype=np.float64),
            atomic_numbers=np.asarray(self.structure.atomic_numbers, dtype=np.int32),
            cart_coords=np.asarray(self.structure.cart_coords, dtype=np.float64),
            fermi_energy_ev=float(self.fermi_energy_ev),
            magnetic_moments=self.structure.magnetic_moments,
        )
        return AbacusSample(
            name=name,
            structure=st,
            element_orbitals=dict(self.element_orbitals),
            spinful=self.spinful,
            graph=self.graph,
            h_onsite=np.asarray(self.h_onsite),
            h_offsite=np.asarray(self.h_offsite),
            s_onsite=np.asarray(self.s_onsite),
            s_offsite=np.asarray(self.s_offsite),
        )


def _compute_nao_overlap_matrices(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    *,
    d_orb_target: int | None = None,
    dk_bohr_inv: float = 0.015,
    kmax_bohr_inv: float = 75.0,
) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[int, ...]]]:
    """Compute geometric two-center overlap matrices `(s_onsite, s_offsite)` from `NumericalOrbitalBasis`."""
    from generative_h.dft.integrals import _hankel_transforms_orb, evaluate_two_center_pair

    zs = [int(z) for z in np.asarray(structure.atomic_numbers, dtype=np.int32).tolist()]
    uniq_z = sorted(set(zs))
    missing = [z for z in uniq_z if z not in basis_map]
    if missing:
        raise ValueError(f"Missing orbital basis definitions for atomic numbers {missing}.")

    n_k = max(128, int(round(kmax_bohr_inv / dk_bohr_inv)))
    k_grid = np.arange(1, n_k + 1, dtype=np.float64) * float(dk_bohr_inv)
    fk_by_z = {z: _hankel_transforms_orb(basis_map[z], k_grid) for z in uniq_z}
    elem_orbs = {z: basis_map[z].shell_ls for z in uniq_z}

    d_local = max(basis_map[z].num_orbitals for z in uniq_z)
    d_out = d_local if d_orb_target is None else max(d_local, int(d_orb_target))
    n_nodes = int(graph.node_mask.shape[0])
    n_edges = int(graph.edge_mask.shape[0])
    n_real = int(np.sum(np.asarray(graph.node_mask, dtype=bool)))
    e_mask = np.asarray(graph.edge_mask, dtype=bool)

    s_on = np.zeros((n_nodes, d_out, d_out), dtype=np.float64)
    s_off = np.zeros((n_edges, d_out, d_out), dtype=np.float64)

    zero_1 = np.zeros((1, 3), dtype=np.float64)
    for z in uniq_z:
        bas = basis_map[z]
        di = bas.num_orbitals
        tag = ("nao_orb", z, z, bas.rcut_bohr, bas.ecut_ry, len(k_grid))
        s_z = evaluate_two_center_pair(
            zero_1,
            bas.shell_ls,
            fk_by_z[z],
            bas.shell_ls,
            fk_by_z[z],
            k_grid,
            2.0 * bas.rcut_bohr,
            cache_tag=tag,
        )[0]
        for ia in range(n_real):
            if zs[ia] == z:
                s_on[ia, :di, :di] = s_z

    src = np.asarray(graph.edge_src, dtype=np.int32)
    dst = np.asarray(graph.edge_dst, dtype=np.int32)
    ev_bohr = np.asarray(graph.edge_vec, dtype=np.float64) / BOHR_TO_ANGSTROM

    for zi in uniq_z:
        bi = basis_map[zi]
        di = bi.num_orbitals
        for zj in uniq_z:
            bj = basis_map[zj]
            dj = bj.num_orbitals
            sel = np.array(
                [
                    e
                    for e in range(n_edges)
                    if e_mask[e] and zs[int(src[e])] == zi and zs[int(dst[e])] == zj
                ],
                dtype=np.int64,
            )
            if len(sel) == 0:
                continue
            tag = ("nao_orb", zi, zj, bi.rcut_bohr, bj.rcut_bohr, len(k_grid))
            s_off[sel, :di, :dj] = evaluate_two_center_pair(
                ev_bohr[sel],
                bi.shell_ls,
                fk_by_z[zi],
                bj.shell_ls,
                fk_by_z[zj],
                k_grid,
                bi.rcut_bohr + bj.rcut_bohr,
                cache_tag=tag,
            )

    if n_edges > 0:
        conj = np.asarray(graph.conj_edge_index, dtype=np.int32)
        s_off = 0.5 * (s_off + np.swapaxes(s_off[conj], -1, -2))

    return s_on, s_off, elem_orbs


def _detect_basis_format(basis_dir: Path) -> str:
    """Detect whether `basis_dir` holds OpenMX `.pao` files or `.orb` files."""
    if (basis_dir / "PAO").is_dir() or any(basis_dir.glob("*.pao")):
        return "openmx_pao"
    if any(basis_dir.glob("*.orb")) or any(basis_dir.glob("*.orb.gz")):
        return "nao_orb"
    raise FileNotFoundError(
        f"Could not locate `.pao` or `.orb` orbital basis files inside {basis_dir}."
    )


@eqx.filter_jit
def _jit_forward_model(
    model: GenerativeHModel,
    graph: PeriodicCrystalGraph,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fused JIT forward pass for `GenerativeHModel` to avoid eager per-op GPU kernel launches."""
    return model(graph)


class HamiltonianPredictor:
    """Geometry-only crystal Hamiltonian predictor backed by a trained `GenerativeHModel`.

    Accepts only a `CrystalStructure` at prediction time—never a reference DFT Hamiltonian—and
    computes geometric two-center overlap matrices `S` directly from atomic-orbital basis files
    (`.pao` or `.orb`) before running the equivariant model forward pass.
    """

    def __init__(
        self,
        model: GenerativeHModel,
        *,
        basis_dir: str | Path | None = None,
        basis_map: Mapping[int, NumericalOrbitalBasis] | None = None,
        pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
        species_cutoffs: Mapping[int, float] | None = None,
        cutoff_margin_ang: float = 0.05,
        dtype: jnp.dtype | None = None,
    ) -> None:
        self.model = model
        self.basis_dir = Path(basis_dir).resolve() if basis_dir is not None else None
        self.basis_map: dict[int, NumericalOrbitalBasis] | None = (
            {int(k): v for k, v in basis_map.items()} if basis_map is not None else None
        )
        self.pao_overrides = dict(pao_overrides) if pao_overrides is not None else None
        self.cutoff_margin_ang = float(cutoff_margin_ang)
        self.dtype = (
            jnp.dtype(model.node_species_emb.dtype) if dtype is None else jnp.dtype(dtype)
        )
        self._basis_format: str | None = (
            _detect_basis_format(self.basis_dir) if (self.basis_dir is not None and self.basis_map is None) else None
        )
        self._explicit_species_cutoffs = (
            {int(k): float(v) for k, v in species_cutoffs.items()}
            if species_cutoffs is not None
            else None
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        basis_dir: str | Path | None = None,
        basis_map: Mapping[int, NumericalOrbitalBasis] | None = None,
        pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
        species_cutoffs: Mapping[int, float] | None = None,
        cutoff_margin_ang: float = 0.05,
        dtype: jnp.dtype = jnp.float64,
    ) -> HamiltonianPredictor:
        """Load a self-describing `GenerativeH` checkpoint (`.eqx` + `.config.json`) into a predictor."""
        model = load_model_checkpoint(checkpoint_path, dtype=dtype)
        return cls(
            model,
            basis_dir=basis_dir,
            basis_map=basis_map,
            pao_overrides=pao_overrides,
            species_cutoffs=species_cutoffs,
            cutoff_margin_ang=cutoff_margin_ang,
            dtype=dtype,
        )

    @property
    def config(self):
        return self.model.config

    @property
    def supported_atomic_numbers(self) -> tuple[int, ...]:
        return tuple(int(z) for z in self.model.config.species_table)

    @property
    def supported_elements(self) -> tuple[str, ...]:
        return tuple(ELEMENT_SYMBOLS[z] for z in self.supported_atomic_numbers)

    def _resolve_species_cutoffs(self, uniq_z: Sequence[int]) -> dict[int, float] | None:
        if self._explicit_species_cutoffs is not None:
            return self._explicit_species_cutoffs
        if self.basis_map is not None:
            return {
                int(z): float(self.basis_map[int(z)].rcut_bohr * BOHR_TO_ANGSTROM + self.cutoff_margin_ang)
                for z in uniq_z
                if int(z) in self.basis_map
            }
        if self._basis_format == "openmx_pao":
            base = openmx_species_cutoffs_angstrom(self.supported_atomic_numbers, self.pao_overrides)
            return {z: c + self.cutoff_margin_ang for z, c in base.items()}
        if self._basis_format == "nao_orb" and self.basis_dir is not None:
            loaded = self._load_nao_basis_for_species(uniq_z)
            return {
                z: float(loaded[z].rcut_bohr * BOHR_TO_ANGSTROM + self.cutoff_margin_ang)
                for z in uniq_z
            }
        return None

    def _load_nao_basis_for_species(self, uniq_z: Sequence[int]) -> dict[int, NumericalOrbitalBasis]:
        from generative_h.dft.orb_upf import parse_abacus_orb

        assert self.basis_dir is not None
        if self.basis_map is None:
            self.basis_map = {}
        missing = [int(z) for z in uniq_z if int(z) not in self.basis_map]
        if missing:
            for orb_file in sorted(self.basis_dir.glob("*.orb*")):
                if orb_file.is_file():
                    bas = parse_abacus_orb(orb_file)
                    if int(bas.atomic_number) in missing:
                        self.basis_map[int(bas.atomic_number)] = bas
        still_missing = [int(z) for z in uniq_z if int(z) not in self.basis_map]
        if still_missing:
            raise FileNotFoundError(
                f"Could not find `.orb` files for atomic numbers {still_missing} in {self.basis_dir}."
            )
        return self.basis_map

    def _infer_valence_electrons(self, atomic_numbers: Sequence[int]) -> float | None:
        if self.basis_dir is None:
            return None
        zs = [int(z) for z in atomic_numbers]
        uniq_z = sorted(set(zs))
        if self._basis_format == "openmx_pao":
            vps_dir = self.basis_dir / "VPS"
            if not vps_dir.is_dir():
                return None
            try:
                per_z = {
                    z: openmx_valence_electrons(z, data_path=self.basis_dir, pao_overrides=self.pao_overrides)
                    for z in uniq_z
                }
                return float(sum(per_z[z] for z in zs))
            except (FileNotFoundError, ValueError):
                return None
        if self._basis_format == "nao_orb":
            from generative_h.dft.orb_upf import discover_pp_orb_maps

            try:
                _, upf_map = discover_pp_orb_maps(
                    self.basis_dir, required_species=uniq_z, verify_pp_orb_match=False
                )
                return float(sum(upf_map[z].z_valence for z in zs))
            except (FileNotFoundError, ValueError):
                return None
        return None

    def predict(
        self,
        structure: CrystalStructure,
        *,
        compute_fermi: bool = True,
        kmesh: tuple[int, int, int] | None = None,
        smearing: float = 0.02585,
        n_electrons: float | None = None,
        overlap: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> HamiltonianResult:
        """Predict the crystal Hamiltonian `(H_onsite, H_offsite)` directly from `structure`.

        Parameters
        ----------
        structure:
            Periodic crystal geometry (`CrystalStructure`).
        compute_fermi:
            When `True` and valence electron count is available, compute the self-consistent
            Fermi energy directly from the predicted `(H, S)` on a Monkhorst-Pack k-mesh.
        kmesh:
            Optional k-mesh `(nk1, nk2, nk3)` for Fermi-level determination.
        smearing:
            Electronic Fermi-Dirac smearing width in eV (default `0.02585 eV`, i.e. 300 K).
        n_electrons:
            Optional total valence electron count overriding automatic detection from basis files.
        overlap:
            Optional precomputed geometric overlap matrices `(s_onsite, s_offsite)` matching the
            model's periodic graph. When omitted (recommended), computed automatically from
            `basis_dir` or `basis_map`.
        """
        zs = [int(z) for z in np.asarray(structure.atomic_numbers, dtype=np.int32).tolist()]
        uniq_z = sorted(set(zs))
        supported = set(self.supported_atomic_numbers)
        unsupported = [z for z in uniq_z if z not in supported]
        if unsupported:
            raise ValueError(
                f"Structure contains elements {[ELEMENT_SYMBOLS[z] for z in unsupported]} "
                f"outside model support {list(self.supported_elements)}."
            )

        sp_cutoffs = self._resolve_species_cutoffs(uniq_z)
        cutoff = float(self.model.config.cutoff)
        if sp_cutoffs is not None:
            cutoff = max(cutoff, float(2.0 * max(sp_cutoffs.values()) + 0.1))

        graph = build_periodic_graph(
            structure=structure,
            cutoff=cutoff,
            species_table=self.supported_atomic_numbers,
            species_cutoffs=sp_cutoffs,
            dtype=self.dtype,
        )

        # Element orbital shells from model config
        sp_to_shells = dict(
            zip(self.model.config.species_table, self.model.config.resolved_species_shells, strict=True)
        )
        elem_orbs = {z: tuple(sp_to_shells[z]) for z in uniq_z}
        spin_fac = 2 if self.model.config.spinful_soc else 1
        d_local = max(spin_fac * sum(2 * l + 1 for l in elem_orbs[z]) for z in uniq_z)
        d_model = int(self.model.config.max_orbital_dim)

        if overlap is not None:
            s_on_loc = np.asarray(overlap[0], dtype=np.float64)[:, :d_local, :d_local]
            s_off_loc = np.asarray(overlap[1], dtype=np.float64)[:, :d_local, :d_local]
        elif self.basis_map is not None:
            s_on_loc, s_off_loc, _ = _compute_nao_overlap_matrices(
                structure, graph, self.basis_map, d_orb_target=d_local
            )
        elif self._basis_format == "openmx_pao" and self.basis_dir is not None:
            s_on_loc, s_off_loc, _ = compute_openmx_overlap_matrices(
                structure,
                graph,
                self.basis_dir,
                pao_overrides=self.pao_overrides,
                d_orb_target=d_local,
            )
        elif self._basis_format == "nao_orb" and self.basis_dir is not None:
            bmap = self._load_nao_basis_for_species(uniq_z)
            s_on_loc, s_off_loc, _ = _compute_nao_overlap_matrices(
                structure, graph, bmap, d_orb_target=d_local
            )
        else:
            # Identity fallback when no basis files are provided
            n_atoms = structure.num_atoms
            n_edges = int(graph.edge_src.shape[0])
            s_on_loc = np.broadcast_to(np.eye(d_local, dtype=np.float64)[None, :, :], (n_atoms, d_local, d_local)).copy()
            s_off_loc = np.zeros((n_edges, d_local, d_local), dtype=np.float64)

        # Pad overlap to model orbital width for forward pass
        d_pad = max(0, d_model - d_local)
        s_on_m = np.pad(s_on_loc, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0) if d_pad > 0 else s_on_loc
        s_off_m = np.pad(s_off_loc, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0) if d_pad > 0 else s_off_loc

        graph_for_model = eqx.tree_at(
            lambda g: (g.s_onsite, g.s_offsite),
            graph,
            (_cast_overlap_array(s_on_m, self.dtype), _cast_overlap_array(s_off_m, self.dtype)),
            is_leaf=lambda x: x is None,
        )

        pred_on_full, pred_off_full = _jit_forward_model(self.model, graph_for_model)
        h_on = np.asarray(pred_on_full[:, :d_local, :d_local], dtype=np.float64 if not self.model.config.spinful_soc else np.complex128)
        h_off = np.asarray(pred_off_full[:, :d_local, :d_local], dtype=h_on.dtype)

        # Enforce exact Hermiticity
        h_on = 0.5 * (h_on + np.conj(np.swapaxes(h_on, -1, -2)))
        if h_off.shape[0] > 0:
            conj = np.asarray(graph.conj_edge_index, dtype=np.int32)
            h_off = 0.5 * (h_off + np.conj(np.swapaxes(h_off[conj], -1, -2)))

        resolved_n_elec = float(n_electrons) if n_electrons is not None else self._infer_valence_electrons(zs)
        result = HamiltonianResult(
            structure=structure,
            graph=graph,
            element_orbitals=elem_orbs,
            h_onsite=h_on,
            h_offsite=h_off,
            s_onsite=s_on_loc,
            s_offsite=s_off_loc,
            spinful=bool(self.model.config.spinful_soc),
            fermi_energy_ev=0.0,
            n_electrons=resolved_n_elec,
        )
        if compute_fermi and resolved_n_elec is not None and resolved_n_elec > 0.0:
            result.fermi_energy_ev = result.compute_fermi_energy(
                n_electrons=resolved_n_elec,
                kmesh=kmesh,
                smearing_ev=smearing,
            )
            result.structure = CrystalStructure(
                lattice=np.asarray(structure.lattice, dtype=np.float64),
                atomic_numbers=np.asarray(structure.atomic_numbers, dtype=np.int32),
                cart_coords=np.asarray(structure.cart_coords, dtype=np.float64),
                fermi_energy_ev=result.fermi_energy_ev,
                magnetic_moments=structure.magnetic_moments,
            )
        return result


def predict_hamiltonian(
    model_or_checkpoint: GenerativeHModel | str | Path,
    structure: CrystalStructure,
    *,
    basis_dir: str | Path | None = None,
    basis_map: Mapping[int, NumericalOrbitalBasis] | None = None,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    compute_fermi: bool = True,
    kmesh: tuple[int, int, int] | None = None,
    smearing: float = 0.02585,
    n_electrons: float | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> HamiltonianResult:
    """One-call convenience helper to predict a crystal Hamiltonian from `structure` alone."""
    if isinstance(model_or_checkpoint, (str, Path)):
        predictor = HamiltonianPredictor.from_checkpoint(
            model_or_checkpoint,
            basis_dir=basis_dir,
            basis_map=basis_map,
            pao_overrides=pao_overrides,
            dtype=dtype,
        )
    else:
        predictor = HamiltonianPredictor(
            model_or_checkpoint,
            basis_dir=basis_dir,
            basis_map=basis_map,
            pao_overrides=pao_overrides,
            dtype=dtype,
        )
    return predictor.predict(
        structure,
        compute_fermi=compute_fermi,
        kmesh=kmesh,
        smearing=smearing,
        n_electrons=n_electrons,
    )


def compare_hamiltonians(
    pred: HamiltonianResult,
    ref: HamiltonianResult,
    *,
    align_potential_zero: bool = True,
) -> dict[str, float]:
    """Quantitatively compare two independent `HamiltonianResult` objects on the same crystal.

    Matches edges by `(src, dst, R1, R2, R3)` so comparisons remain valid even when `pred` and
    `ref` construct their neighbor lists in different orders.
    """
    if pred.num_atoms != ref.num_atoms:
        raise ValueError(f"Atom count mismatch: pred={pred.num_atoms} vs ref={ref.num_atoms}.")

    site_norbs = ref.site_norbs
    n_atoms = ref.num_atoms
    d_loc = int(ref.h_onsite.shape[-1])

    # Align off-site blocks by exact edge key (src, dst, R1, R2, R3)
    p_src = np.asarray(pred.graph.edge_src, dtype=np.int32)
    p_dst = np.asarray(pred.graph.edge_dst, dtype=np.int32)
    p_sh = np.asarray(pred.graph.cell_shifts, dtype=np.int32)
    pred_edge_map = {
        (int(p_src[e]), int(p_dst[e]), int(p_sh[e, 0]), int(p_sh[e, 1]), int(p_sh[e, 2])): e
        for e in range(len(p_src))
    }

    r_src = np.asarray(ref.graph.edge_src, dtype=np.int32)
    r_dst = np.asarray(ref.graph.edge_dst, dtype=np.int32)
    r_sh = np.asarray(ref.graph.cell_shifts, dtype=np.int32)

    h_pred_on = np.asarray(pred.h_onsite[:, :d_loc, :d_loc])
    h_ref_on = np.asarray(ref.h_onsite[:, :d_loc, :d_loc])
    s_ref_on = np.asarray(ref.s_onsite[:, :d_loc, :d_loc])

    n_ref_e = len(r_src)
    h_pred_off_aligned = np.zeros_like(ref.h_offsite[:, :d_loc, :d_loc])
    h_ref_off = np.asarray(ref.h_offsite[:, :d_loc, :d_loc])
    s_ref_off = np.asarray(ref.s_offsite[:, :d_loc, :d_loc])

    mask_on = np.zeros((n_atoms, d_loc, d_loc), dtype=bool)
    for ia, di in enumerate(site_norbs):
        mask_on[ia, :di, :di] = True
    mask_off = np.zeros((n_ref_e, d_loc, d_loc), dtype=bool)
    for e in range(n_ref_e):
        key = (int(r_src[e]), int(r_dst[e]), int(r_sh[e, 0]), int(r_sh[e, 1]), int(r_sh[e, 2]))
        if key in pred_edge_map:
            pe = pred_edge_map[key]
            h_pred_off_aligned[e] = pred.h_offsite[pe, :d_loc, :d_loc]
        mask_off[e, : site_norbs[r_src[e]], : site_norbs[r_dst[e]]] = True

    potential_shift_ev = 0.0
    if align_potential_zero:
        c_arr = optimal_overlap_gauge_shift(
            jnp.asarray(h_pred_on - h_ref_on),
            jnp.asarray(h_pred_off_aligned - h_ref_off),
            jnp.asarray(s_ref_on),
            jnp.asarray(s_ref_off),
            jnp.asarray(mask_on.astype(np.float64)),
            jnp.asarray(mask_off.astype(np.float64)),
        )
        potential_shift_ev = float(c_arr)
        h_pred_on = h_pred_on - potential_shift_ev * s_ref_on
        h_pred_off_aligned = h_pred_off_aligned - potential_shift_ev * s_ref_off

    err_on = np.abs(h_pred_on - h_ref_on)[mask_on] * 1e3
    err_off = np.abs(h_pred_off_aligned - h_ref_off)[mask_off] * 1e3
    err_all = np.concatenate([err_on, err_off]) if err_off.size > 0 else err_on

    return {
        "h_mae_overall_mev": float(np.mean(err_all)),
        "h_mae_onsite_mev": float(np.mean(err_on)),
        "h_mae_offsite_mev": float(np.mean(err_off)) if err_off.size > 0 else 0.0,
        "h_rmse_overall_mev": float(np.sqrt(np.mean(err_all**2))),
        "h_max_error_mev": float(np.max(err_all)),
        "potential_shift_ev": potential_shift_ev,
    }
