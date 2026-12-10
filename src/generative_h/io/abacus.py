"""Native ABACUS (v3.x LTS) LCAO parser & DeepH HDF5 converter.

Parses `running_scf.log` (or `running_get_S.log`), `data-HR-sparse_SPIN*.csr`, and
`data-SR-sparse_SPIN0.csr`, transforms orbital matrix blocks from ABACUS's internal
`m = 0, +1, -1, ...` convention into standard physical real spherical harmonics
`m = -l, ..., 0, ..., +l` with `(-1)^m` Condon-Shortley phase, converts Rydberg energies
to eV (`RY_TO_EV = 13.605698`), and pairs blocks directly with `PeriodicCrystalGraph` edges.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    build_periodic_graph,
    pad_periodic_graph,
)
from generative_h.symmetry import abacus_to_standard_block

BOHR_TO_ANGSTROM: float = 0.529177
HARTREE_TO_EV: float = 27.211396
RY_TO_EV: float = HARTREE_TO_EV / 2.0

PERIODIC_TABLE: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Mo": 42,
    "Te": 52,
    "W": 74,
    "Bi": 83,
}


@dataclass
class AbacusSample:
    """Complete periodic crystal structure, graph, Hamiltonian, and Overlap sample."""

    name: str
    structure: CrystalStructure
    element_orbitals: dict[int, tuple[int, ...]]
    spinful: bool
    graph: PeriodicCrystalGraph
    h_onsite: np.ndarray  # (N, D_orb, D_orb) in eV
    h_offsite: np.ndarray  # (E, D_orb, D_orb) in eV aligned with graph edges
    s_onsite: np.ndarray  # (N, D_orb, D_orb) dimensionless overlap
    s_offsite: np.ndarray  # (E, D_orb, D_orb) dimensionless overlap aligned with graph edges

    def padded_for_training(
        self,
        max_nodes: int,
        max_edges: int,
        cutoff: float,
        dtype: jnp.dtype | None = None,
    ) -> tuple[PeriodicCrystalGraph, jnp.ndarray, jnp.ndarray]:
        """Return statically padded `(graph, h_onsite, h_offsite)` JAX arrays for `jax.jit`."""
        p_graph = pad_periodic_graph(self.graph, max_nodes, max_edges, cutoff, dtype=dtype)
        dn = max_nodes - self.h_onsite.shape[0]
        de = max_edges - self.h_offsite.shape[0]
        if dtype is None:
            h_dtype = None
        elif self.spinful:
            h_dtype = jnp.complex64 if jnp.dtype(dtype) == jnp.float32 else jnp.complex128
        else:
            h_dtype = jnp.dtype(dtype)
        h_on = jnp.asarray(
            np.pad(self.h_onsite, ((0, dn), (0, 0), (0, 0)), constant_values=0.0),
            dtype=h_dtype,
        )
        h_off = jnp.asarray(
            np.pad(self.h_offsite, ((0, de), (0, 0), (0, 0)), constant_values=0.0),
            dtype=h_dtype,
        )
        return p_graph, h_on, h_off


def _parse_abacus_log(log_path: Path) -> tuple[CrystalStructure, dict[int, tuple[int, ...]], int]:
    """Parse unit cell, orbital shells, coordinates, nspin, and Fermi level from ABACUS log."""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    idx = 0
    n_lines = len(lines)

    def _seek(substr: str, start: int = 0) -> int:
        for k in range(start, n_lines):
            if substr in lines[k]:
                return k
        raise ValueError(f"Could not find {substr!r} in {log_path}")

    idx = _seek("READING UNITCELL", 0)
    num_atom_types = int(lines[idx + 1].split()[-1])
    idx = _seek("lattice constant (Angstrom)", idx)
    lat_const_ang = float(lines[idx].split()[-1])

    elem_orbitals: dict[int, tuple[int, ...]] = {}
    for _ in range(num_atom_types):
        idx = _seek("READING ATOM TYPE", idx)
        idx += 1
        symbol = lines[idx].split()[-1]
        z_num = PERIODIC_TABLE[symbol]
        shells: list[int] = []
        idx += 1
        while idx < n_lines and "number of zeta" in lines[idx]:
            parts = lines[idx].split()
            l_val = int(parts[0].replace("L=", "").rstrip(","))
            n_zeta = int(parts[-1])
            shells.extend([l_val] * n_zeta)
            idx += 1
        elem_orbitals[z_num] = tuple(shells)

    idx = _seek("TOTAL ATOM NUMBER", idx)
    n_atoms = int(lines[idx].split()[-1])

    idx = _seek(" COORDINATES", idx)
    is_direct = "DIRECT" in lines[idx]
    idx += 2  # skip header line 'atom x y z ...'
    raw_coords = np.zeros((n_atoms, 3), dtype=np.float64)
    atomic_numbers = np.zeros((n_atoms,), dtype=np.int32)
    for ia in range(n_atoms):
        parts = lines[idx + ia].split()
        sym = "".join(re.findall(r"[A-Za-z]", parts[0].replace("tauc_", "").replace("taud_", "")))
        atomic_numbers[ia] = PERIODIC_TABLE[sym]
        raw_coords[ia] = [float(parts[1]), float(parts[2]), float(parts[3])]

    idx = _seek("Lattice vectors", idx)
    lattice = np.zeros((3, 3), dtype=np.float64)
    for r in range(3):
        lattice[r] = [float(v) for v in lines[idx + 1 + r].split()[:3]]
    lattice *= lat_const_ang

    cart_coords = (raw_coords @ lattice) if is_direct else (raw_coords * lat_const_ang)

    idx_spin = _seek("nspin", idx)
    nspin = int(lines[idx_spin].split()[-1])

    fermi_ev = 0.0
    for line in reversed(lines):
        if "EFERMI" in line and "eV" in line:
            fermi_ev = float(line.split()[2])
            break

    structure = CrystalStructure(
        lattice=lattice,
        atomic_numbers=atomic_numbers,
        cart_coords=cart_coords,
        fermi_energy_ev=fermi_ev,
    )
    return structure, elem_orbitals, nspin


def parse_abacus_csr_file(
    csr_path: Path, complex_entries: bool = False
) -> dict[tuple[int, int, int], csr_matrix]:
    """Read an ABACUS `data-*R-sparse_SPIN*.csr` file into `{ (R1, R2, R3): csr_matrix }`."""
    matrices: dict[tuple[int, int, int], csr_matrix] = {}
    with csr_path.open("r", encoding="utf-8") as f:
        line = f.readline()
        if "STEP" in line or "TEP" in line:
            line = f.readline()
        dim = int(line.split()[-1])
        num_r = int(f.readline().split()[-1])

        for _ in range(num_r):
            header = f.readline().split()
            r_vec = (int(header[0]), int(header[1]), int(header[2]))
            nnz = int(header[3])
            if nnz == 0:
                continue
            raw_vals = f.readline().split()
            cols = np.array(f.readline().split(), dtype=np.int32)
            indptr = np.array(f.readline().split(), dtype=np.int32)

            if not complex_entries:
                vals = np.array(raw_vals, dtype=np.float64)
            else:
                cleaned = [
                    tok.strip("()").replace(",", "+").replace("+-", "-") + "j" for tok in raw_vals
                ]
                vals = np.array(cleaned, dtype=np.complex128)
            matrices[r_vec] = csr_matrix((vals, cols, indptr), shape=(dim, dim))
    return matrices


def load_abacus_directory(
    job_dir: str | Path,
    *,
    cutoff: float = 8.7,
    species_table: Sequence[int] | None = None,
    out_subdir: str = "OUT.ABACUS",
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load an ABACUS calculation directory into an `AbacusSample` ready for training/bands."""
    job_path = Path(job_dir)
    out_dir = job_path / out_subdir
    if not out_dir.exists():
        # Support pointing directly to OUT.ABACUS
        out_dir = job_path

    log_path = out_dir / "running_scf.log"
    if not log_path.exists():
        log_path = out_dir / "running_get_S.log"
    structure, elem_orbitals, nspin = _parse_abacus_log(log_path)
    spinful = nspin == 4
    resolved_species = (
        tuple(sorted(elem_orbitals.keys())) if species_table is None else tuple(species_table)
    )

    sr_path = out_dir / "data-SR-sparse_SPIN0.csr"
    if not sr_path.exists():
        sr_path = out_dir / "SR.csr"
    hr_path = out_dir / "data-HR-sparse_SPIN0.csr"

    sr_dict = parse_abacus_csr_file(sr_path, complex_entries=spinful)
    hr_dict = parse_abacus_csr_file(hr_path, complex_entries=spinful) if hr_path.exists() else {}

    graph = build_periodic_graph(
        structure=structure,
        cutoff=cutoff,
        species_table=resolved_species,
        dtype=dtype,
    )

    n_atoms = structure.num_atoms
    spin_fac = 2 if spinful else 1
    site_norbs = [
        spin_fac * sum(2 * l + 1 for l in elem_orbitals[int(z)]) for z in structure.atomic_numbers
    ]
    d_orb = max(site_norbs)
    offsets = np.insert(np.cumsum(site_norbs), 0, 0)

    dtype = np.complex128 if spinful else np.float64
    h_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=dtype)
    s_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=dtype)

    zero_r = (0, 0, 0)
    for ia in range(n_atoms):
        ls_i = elem_orbitals[int(structure.atomic_numbers[ia])]
        di = site_norbs[ia]
        r0, r1 = offsets[ia], offsets[ia + 1]
        if zero_r in sr_dict:
            s_blk = sr_dict[zero_r][r0:r1, r0:r1].toarray()
            s_onsite[ia, :di, :di] = abacus_to_standard_block(s_blk, ls_i, ls_i, spinful=spinful)
        if zero_r in hr_dict:
            h_blk = hr_dict[zero_r][r0:r1, r0:r1].toarray() * RY_TO_EV
            h_onsite[ia, :di, :di] = abacus_to_standard_block(h_blk, ls_i, ls_i, spinful=spinful)

    n_edges = int(graph.edge_src.shape[0])
    h_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=dtype)
    s_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=dtype)

    shifts_np = np.asarray(graph.cell_shifts)
    src_np = np.asarray(graph.edge_src)
    dst_np = np.asarray(graph.edge_dst)

    for e in range(n_edges):
        r_key = (int(shifts_np[e, 0]), int(shifts_np[e, 1]), int(shifts_np[e, 2]))
        ia, ja = int(src_np[e]), int(dst_np[e])
        ls_i = elem_orbitals[int(structure.atomic_numbers[ia])]
        ls_j = elem_orbitals[int(structure.atomic_numbers[ja])]
        di, dj = site_norbs[ia], site_norbs[ja]
        r0, r1 = offsets[ia], offsets[ia + 1]
        c0, c1 = offsets[ja], offsets[ja + 1]

        if r_key in sr_dict:
            s_blk = sr_dict[r_key][r0:r1, c0:c1].toarray()
            if np.any(s_blk):
                s_offsite[e, :di, :dj] = abacus_to_standard_block(
                    s_blk, ls_i, ls_j, spinful=spinful
                )
        if r_key in hr_dict:
            h_blk = hr_dict[r_key][r0:r1, c0:c1].toarray() * RY_TO_EV
            if np.any(h_blk):
                h_offsite[e, :di, :dj] = abacus_to_standard_block(
                    h_blk, ls_i, ls_j, spinful=spinful
                )

    return AbacusSample(
        name=job_path.name,
        structure=structure,
        element_orbitals=elem_orbitals,
        spinful=spinful,
        graph=graph,
        h_onsite=h_onsite,
        h_offsite=h_offsite,
        s_onsite=s_onsite,
        s_offsite=s_offsite,
    )


def export_deeph_hdf5(sample: AbacusSample, output_dir: str | Path) -> None:
    """Export an `AbacusSample` into DeepH-dock / DeepX standard HDF5 + info.json directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_atoms = sample.structure.num_atoms
    n_edges = int(sample.graph.edge_src.shape[0])
    d_orb = sample.h_onsite.shape[-1]

    # Combine on-site (R=0, i, i) + off-site (R, i, j) into DeepH-dock flat chunk format
    on_pairs = np.stack(
        [
            np.zeros(n_atoms, dtype=np.int32),
            np.zeros(n_atoms, dtype=np.int32),
            np.zeros(n_atoms, dtype=np.int32),
            np.arange(n_atoms, dtype=np.int32),
            np.arange(n_atoms, dtype=np.int32),
        ],
        axis=1,
    )
    off_pairs = np.concatenate(
        [
            np.asarray(sample.graph.cell_shifts, dtype=np.int32),
            np.asarray(sample.graph.edge_src, dtype=np.int32)[:, None],
            np.asarray(sample.graph.edge_dst, dtype=np.int32)[:, None],
        ],
        axis=1,
    )
    atom_pairs = np.concatenate([on_pairs, off_pairs], axis=0)
    total_blocks = n_atoms + n_edges
    chunk_shapes = np.tile(np.array([[d_orb, d_orb]], dtype=np.int32), (total_blocks, 1))
    chunk_boundaries = np.arange(total_blocks + 1, dtype=np.int64) * (d_orb * d_orb)

    h_entries = np.concatenate([sample.h_onsite, sample.h_offsite], axis=0).reshape(-1)
    s_entries = np.concatenate([sample.s_onsite, sample.s_offsite], axis=0).reshape(-1)

    for fname, entries in [("hamiltonian.h5", h_entries), ("overlap.h5", s_entries)]:
        with h5py.File(out / fname, "w") as hf:
            hf.create_dataset("atom_pairs", data=atom_pairs, compression="gzip")
            hf.create_dataset("chunk_shapes", data=chunk_shapes, compression="gzip")
            hf.create_dataset("chunk_boundaries", data=chunk_boundaries, compression="gzip")
            hf.create_dataset("entries", data=entries, compression="gzip")

    info = {
        "atoms_quantity": n_atoms,
        "orbits_quantity": n_atoms * d_orb,
        "orthogonal_basis": False,
        "spinful": sample.spinful,
        "fermi_energy_eV": sample.structure.fermi_energy_ev,
        "elements_orbital_map": {str(z): list(ls) for z, ls in sample.element_orbitals.items()},
        "lattice_angstrom": sample.structure.lattice.tolist(),
        "atomic_numbers": sample.structure.atomic_numbers.tolist(),
        "cart_coords_angstrom": sample.structure.cart_coords.tolist(),
    }
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_deeph_hdf5(
    data_dir: str | Path,
    *,
    cutoff: float = 8.7,
    species_table: Sequence[int] | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load a DeepH-dock / EquiHam HDF5 directory (`info.json`, `hamiltonian.h5`, `overlap.h5`)."""
    dpath = Path(data_dir)
    info = json.loads((dpath / "info.json").read_text(encoding="utf-8"))
    structure = CrystalStructure(
        lattice=np.array(info["lattice_angstrom"], dtype=np.float64),
        atomic_numbers=np.array(info["atomic_numbers"], dtype=np.int32),
        cart_coords=np.array(info["cart_coords_angstrom"], dtype=np.float64),
        fermi_energy_ev=float(info.get("fermi_energy_eV", 0.0)),
    )
    elem_orbitals = {
        int(k): tuple(int(x) for x in v) for k, v in info["elements_orbital_map"].items()
    }
    spinful = bool(info["spinful"])
    resolved_species = (
        tuple(sorted(elem_orbitals.keys())) if species_table is None else tuple(species_table)
    )

    with h5py.File(dpath / "overlap.h5", "r") as sf:
        s_pairs = sf["atom_pairs"][:]
        s_bounds = sf["chunk_boundaries"][:]
        s_shapes = sf["chunk_shapes"][:]
        s_entries = sf["entries"][:]

    with h5py.File(dpath / "hamiltonian.h5", "r") as hf:
        h_pairs = hf["atom_pairs"][:]
        h_bounds = hf["chunk_boundaries"][:]
        h_shapes = hf["chunk_shapes"][:]
        h_entries = hf["entries"][:]

    graph = build_periodic_graph(
        structure=structure, cutoff=cutoff, species_table=resolved_species, dtype=dtype
    )
    spin_fac = 2 if spinful else 1
    d_orb = max(spin_fac * sum(2 * l + 1 for l in ls) for ls in elem_orbitals.values())
    dtype = np.complex128 if spinful else np.float64

    n_atoms = structure.num_atoms
    n_edges = int(graph.edge_src.shape[0])
    h_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=dtype)
    s_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=dtype)
    h_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=dtype)
    s_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=dtype)

    shifts_np = np.asarray(graph.cell_shifts)
    src_np = np.asarray(graph.edge_src)
    dst_np = np.asarray(graph.edge_dst)
    edge_lookup = {
        (
            int(shifts_np[e, 0]),
            int(shifts_np[e, 1]),
            int(shifts_np[e, 2]),
            int(src_np[e]),
            int(dst_np[e]),
        ): e
        for e in range(n_edges)
    }

    s_pairs_list = s_pairs.tolist()
    h_pairs_list = h_pairs.tolist()
    for k, row in enumerate(s_pairs_list):
        key = (row[0], row[1], row[2], row[3], row[4])
        nr, nc = int(s_shapes[k, 0]), int(s_shapes[k, 1])
        blk = s_entries[s_bounds[k] : s_bounds[k + 1]].reshape(nr, nc)
        if key[:3] == (0, 0, 0) and key[3] == key[4]:
            s_onsite[key[3], :nr, :nc] = blk
        elif key in edge_lookup:
            s_offsite[edge_lookup[key], :nr, :nc] = blk

    for k, row in enumerate(h_pairs_list):
        key = (row[0], row[1], row[2], row[3], row[4])
        nr, nc = int(h_shapes[k, 0]), int(h_shapes[k, 1])
        blk = h_entries[h_bounds[k] : h_bounds[k + 1]].reshape(nr, nc)
        if key[:3] == (0, 0, 0) and key[3] == key[4]:
            h_onsite[key[3], :nr, :nc] = blk
        elif key in edge_lookup:
            h_offsite[edge_lookup[key], :nr, :nc] = blk

    return AbacusSample(
        name=dpath.name,
        structure=structure,
        element_orbitals=elem_orbitals,
        spinful=spinful,
        graph=graph,
        h_onsite=h_onsite,
        h_offsite=h_offsite,
        s_onsite=s_onsite,
        s_offsite=s_offsite,
    )


def load_sample_auto(
    path: str | Path,
    *,
    cutoff: float = 8.7,
    species_table: Sequence[int] | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Auto-detect and load either a DeepH HDF5 folder (`info.json`) or raw ABACUS folder."""
    p = Path(path)
    if (p / "info.json").exists() and (p / "hamiltonian.h5").exists():
        return load_deeph_hdf5(p, cutoff=cutoff, species_table=species_table, dtype=dtype)
    return load_abacus_directory(p, cutoff=cutoff, species_table=species_table, dtype=dtype)
