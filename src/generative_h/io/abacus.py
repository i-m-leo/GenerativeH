"""Native ABACUS (v3.x LTS) LCAO parser & DeepH HDF5 converter.

Supports spinless (`nspin=1`), collinear magnetic (`nspin=2`, stacking `SPIN0` and `SPIN1`
into `[[H_up, 0], [0, H_dn]]`), and noncollinear / SOC (`nspin=4`) calculations, as well as
atomic magnetic moments (`magnetic_moments_bohr_mag`) in `info.json` and ABACUS logs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import h5py
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    _cast_overlap_array,
    attach_reciprocal_grid,
    build_periodic_graph,
    pad_periodic_graph,
)
from generative_h.symmetry import abacus_to_standard_block

BOHR_TO_ANGSTROM: float = 0.529177
HARTREE_TO_EV: float = 27.211396
RY_TO_EV: float = HARTREE_TO_EV / 2.0

from generative_h.elements import PERIODIC_TABLE  # noqa: E402 (full Z=1..118)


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
        *,
        max_orb_dim: int | None = None,
        lr_k_cutoff: float | None = None,
        max_k: int | None = None,
    ) -> tuple[PeriodicCrystalGraph, jnp.ndarray, jnp.ndarray]:
        """Return statically padded `(graph, h_onsite, h_offsite)` JAX arrays for `jax.jit`."""
        base_g = self.graph
        target_r_dt = base_g.edge_vec.dtype if dtype is None else jnp.dtype(dtype)
        d_cur = int(self.h_onsite.shape[-1])
        d_target = d_cur if max_orb_dim is None else max(d_cur, int(max_orb_dim))
        d_pad = d_target - d_cur

        s_on_arr = self.s_onsite
        s_off_arr = self.s_offsite
        if d_pad > 0:
            s_on_arr = np.pad(s_on_arr, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0)
            s_off_arr = np.pad(s_off_arr, ((0, 0), (0, d_pad), (0, d_pad)), constant_values=0.0)

        need_s_update = (
            base_g.s_onsite is None
            or base_g.s_offsite is None
            or int(base_g.s_onsite.shape[-1]) != d_target
        )
        if need_s_update:
            base_g = eqx.tree_at(
                lambda g: (g.s_onsite, g.s_offsite),
                base_g,
                (
                    _cast_overlap_array(s_on_arr, target_r_dt),
                    _cast_overlap_array(s_off_arr, target_r_dt),
                ),
                is_leaf=lambda x: x is None,
            )
        if lr_k_cutoff is not None and lr_k_cutoff > 0.0:
            base_g = attach_reciprocal_grid(base_g, lr_k_cutoff, max_k=max_k)

        p_graph = pad_periodic_graph(
            base_g, max_nodes, max_edges, cutoff, dtype=dtype, max_k=max_k
        )
        dn = max_nodes - self.h_onsite.shape[0]
        de = max_edges - self.h_offsite.shape[0]
        if dtype is None:
            h_dtype = None
        elif self.spinful or np.iscomplexobj(self.h_onsite):
            h_dtype = jnp.complex64 if jnp.dtype(dtype) == jnp.float32 else jnp.complex128
        else:
            h_dtype = jnp.dtype(dtype)
        h_on = jnp.asarray(
            np.pad(self.h_onsite, ((0, dn), (0, d_pad), (0, d_pad)), constant_values=0.0),
            dtype=h_dtype,
        )
        h_off = jnp.asarray(
            np.pad(self.h_offsite, ((0, de), (0, d_pad), (0, d_pad)), constant_values=0.0),
            dtype=h_dtype,
        )
        return p_graph, h_on, h_off


def _parse_abacus_log(log_path: Path) -> tuple[CrystalStructure, dict[int, tuple[int, ...]], int]:
    """Parse unit cell, orbital shells, coordinates, nspin, magnetic moments, & Fermi level."""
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
    idx += 2
    raw_coords = np.zeros((n_atoms, 3), dtype=np.float64)
    atomic_numbers = np.zeros((n_atoms,), dtype=np.int32)
    init_mags = np.zeros((n_atoms, 3), dtype=np.float64)
    has_mag = False
    for ia in range(n_atoms):
        parts = lines[idx + ia].split()
        sym = "".join(re.findall(r"[A-Za-z]", parts[0].replace("tauc_", "").replace("taud_", "")))
        atomic_numbers[ia] = PERIODIC_TABLE[sym]
        raw_coords[ia] = [float(parts[1]), float(parts[2]), float(parts[3])]
        if "mag" in lines[idx + ia]:
            mag_idx = parts.index("mag") if "mag" in parts else -1
            if mag_idx >= 0 and mag_idx + 3 < len(parts):
                init_mags[ia] = [
                    float(parts[mag_idx + 1]),
                    float(parts[mag_idx + 2]),
                    float(parts[mag_idx + 3]),
                ]
                has_mag = True
            elif mag_idx >= 0 and mag_idx + 1 < len(parts):
                init_mags[ia, 2] = float(parts[mag_idx + 1])
                has_mag = True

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
        magnetic_moments=init_mags if (has_mag or nspin != 1) else None,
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


def _stack_collinear_spin_block(up: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """Stack spin-up `(d_i, d_j)` and spin-down `(d_i, d_j)` into `[[up, 0], [0, dn]]`."""
    z = np.zeros_like(up)
    return np.block([[up, z], [z, dn]]).astype(np.complex128)


def load_abacus_directory(
    job_dir: str | Path,
    *,
    cutoff: float = 8.7,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    out_subdir: str = "OUT.ABACUS",
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load an ABACUS calculation directory (`nspin = 1, 2, or 4`) into an `AbacusSample`."""
    job_path = Path(job_dir)
    out_dir = job_path / out_subdir
    if not out_dir.exists():
        out_dir = job_path

    log_path = out_dir / "running_scf.log"
    if not log_path.exists():
        log_path = out_dir / "running_get_S.log"
    structure, elem_orbitals, nspin = _parse_abacus_log(log_path)
    spin4 = nspin == 4
    spin2 = nspin == 2
    spinful = nspin != 1
    resolved_species = (
        tuple(sorted(elem_orbitals.keys())) if species_table is None else tuple(species_table)
    )

    sr_path = out_dir / "data-SR-sparse_SPIN0.csr"
    if not sr_path.exists():
        sr_path = out_dir / "SR.csr"
    hr0_path = out_dir / "data-HR-sparse_SPIN0.csr"
    hr1_path = out_dir / "data-HR-sparse_SPIN1.csr"

    sr_dict = parse_abacus_csr_file(sr_path, complex_entries=spin4)
    hr0_dict = parse_abacus_csr_file(hr0_path, complex_entries=spin4) if hr0_path.exists() else {}
    hr1_dict = (
        parse_abacus_csr_file(hr1_path, complex_entries=False)
        if (spin2 and hr1_path.exists())
        else {}
    )

    graph = build_periodic_graph(
        structure=structure,
        cutoff=cutoff,
        species_table=resolved_species,
        species_cutoffs=species_cutoffs,
        dtype=dtype,
    )

    n_atoms = structure.num_atoms
    spatial_norbs = [
        sum(2 * l + 1 for l in elem_orbitals[int(z)]) for z in structure.atomic_numbers
    ]
    csr_norbs = [2 * d if spin4 else d for d in spatial_norbs]
    out_norbs = [2 * d if spinful else d for d in spatial_norbs]

    d_orb = max(out_norbs)
    csr_offsets = np.insert(np.cumsum(csr_norbs), 0, 0)

    mat_dtype = np.complex128 if spinful else np.float64
    h_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)
    s_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)

    zero_r = (0, 0, 0)
    for ia in range(n_atoms):
        ls_i = elem_orbitals[int(structure.atomic_numbers[ia])]
        di_out = out_norbs[ia]
        r0, r1 = csr_offsets[ia], csr_offsets[ia + 1]
        if zero_r in sr_dict:
            s_raw = sr_dict[zero_r][r0:r1, r0:r1].toarray()
            s_std = abacus_to_standard_block(s_raw, ls_i, ls_i, spinful=spin4)
            s_onsite[ia, :di_out, :di_out] = (
                _stack_collinear_spin_block(s_std, s_std) if spin2 else s_std
            )
        if zero_r in hr0_dict:
            h0_raw = hr0_dict[zero_r][r0:r1, r0:r1].toarray() * RY_TO_EV
            h0_std = abacus_to_standard_block(h0_raw, ls_i, ls_i, spinful=spin4)
            if spin2 and zero_r in hr1_dict:
                h1_raw = hr1_dict[zero_r][r0:r1, r0:r1].toarray() * RY_TO_EV
                h1_std = abacus_to_standard_block(h1_raw, ls_i, ls_i, spinful=False)
                h_onsite[ia, :di_out, :di_out] = _stack_collinear_spin_block(h0_std, h1_std)
            else:
                h_onsite[ia, :di_out, :di_out] = h0_std

    n_edges = int(graph.edge_src.shape[0])
    h_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)
    s_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)

    shifts_np = np.asarray(graph.cell_shifts)
    src_np = np.asarray(graph.edge_src)
    dst_np = np.asarray(graph.edge_dst)

    for e in range(n_edges):
        r_key = (int(shifts_np[e, 0]), int(shifts_np[e, 1]), int(shifts_np[e, 2]))
        ia, ja = int(src_np[e]), int(dst_np[e])
        ls_i = elem_orbitals[int(structure.atomic_numbers[ia])]
        ls_j = elem_orbitals[int(structure.atomic_numbers[ja])]
        di_out, dj_out = out_norbs[ia], out_norbs[ja]
        r0, r1 = csr_offsets[ia], csr_offsets[ia + 1]
        c0, c1 = csr_offsets[ja], csr_offsets[ja + 1]

        if r_key in sr_dict:
            s_raw = sr_dict[r_key][r0:r1, c0:c1].toarray()
            if np.any(s_raw):
                s_std = abacus_to_standard_block(s_raw, ls_i, ls_j, spinful=spin4)
                s_offsite[e, :di_out, :dj_out] = (
                    _stack_collinear_spin_block(s_std, s_std) if spin2 else s_std
                )
        if r_key in hr0_dict:
            h0_raw = hr0_dict[r_key][r0:r1, c0:c1].toarray() * RY_TO_EV
            h1_raw = (
                hr1_dict[r_key][r0:r1, c0:c1].toarray() * RY_TO_EV
                if (spin2 and r_key in hr1_dict)
                else None
            )
            if np.any(h0_raw) or (h1_raw is not None and np.any(h1_raw)):
                h0_std = abacus_to_standard_block(h0_raw, ls_i, ls_j, spinful=spin4)
                if spin2 and h1_raw is not None:
                    h1_std = abacus_to_standard_block(h1_raw, ls_i, ls_j, spinful=False)
                    h_offsite[e, :di_out, :dj_out] = _stack_collinear_spin_block(h0_std, h1_std)
                else:
                    h_offsite[e, :di_out, :dj_out] = h0_std

    graph = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite),
        graph,
        (_cast_overlap_array(s_onsite, dtype), _cast_overlap_array(s_offsite, dtype)),
        is_leaf=lambda x: x is None,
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

    info: dict = {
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
    if sample.structure.magnetic_moments is not None:
        info["magnetic_moments_bohr_mag"] = np.asarray(
            sample.structure.magnetic_moments, dtype=np.float64
        ).tolist()
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_deeph_hdf5(
    data_dir: str | Path,
    *,
    cutoff: float = 8.7,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load a DeepH-dock / GenerativeH HDF5 directory (`info.json`, `hamiltonian.h5`, `overlap.h5`)."""
    dpath = Path(data_dir)
    info = json.loads((dpath / "info.json").read_text(encoding="utf-8"))
    mag_raw = info.get("magnetic_moments_bohr_mag")
    mag_arr = np.array(mag_raw, dtype=np.float64) if mag_raw is not None else None
    structure = CrystalStructure(
        lattice=np.array(info["lattice_angstrom"], dtype=np.float64),
        atomic_numbers=np.array(info["atomic_numbers"], dtype=np.int32),
        cart_coords=np.array(info["cart_coords_angstrom"], dtype=np.float64),
        fermi_energy_ev=float(info.get("fermi_energy_eV", 0.0)),
        magnetic_moments=mag_arr,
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
        structure=structure,
        cutoff=cutoff,
        species_table=resolved_species,
        species_cutoffs=species_cutoffs,
        dtype=dtype,
    )
    spin_fac = 2 if spinful else 1
    d_orb = max(spin_fac * sum(2 * l + 1 for l in ls) for ls in elem_orbitals.values())
    mat_dtype = np.complex128 if (spinful or np.iscomplexobj(h_entries)) else np.float64

    n_atoms = structure.num_atoms
    n_edges = int(graph.edge_src.shape[0])
    h_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)
    s_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)
    h_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)
    s_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)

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
        if nr < d_orb and spinful and nr * 2 <= d_orb:
            # Overlap stored as spatial-only in DeepH-dock spinful exports -> expand kron(I_2, S)
            blk = _stack_collinear_spin_block(blk, blk)
            nr, nc = nr * 2, nc * 2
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

    graph = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite),
        graph,
        (_cast_overlap_array(s_onsite, dtype), _cast_overlap_array(s_offsite, dtype)),
        is_leaf=lambda x: x is None,
    )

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
    species_cutoffs: Mapping[int, float] | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Auto-detect and load OpenMX (`.scfout` / DeepH-native / `.npz`), DeepH HDF5, or ABACUS."""
    p = Path(path)
    if p.is_file():
        from generative_h.io.openmx import load_openmx_npz, load_openmx_scfout

        if p.suffix.lower() == ".scfout":
            return load_openmx_scfout(
                p,
                cutoff=cutoff,
                species_table=species_table,
                species_cutoffs=species_cutoffs,
                dtype=dtype,
            )
        if p.suffix.lower() == ".npz":
            return load_openmx_npz(
                p,
                cutoff=cutoff,
                species_table=species_table,
                species_cutoffs=species_cutoffs,
                dtype=dtype,
            )
    if (p / "info.json").exists() and (p / "hamiltonian.h5").exists():
        return load_deeph_hdf5(
            p,
            cutoff=cutoff,
            species_table=species_table,
            species_cutoffs=species_cutoffs,
            dtype=dtype,
        )
    if (p / "lat.dat").exists() and (p / "hamiltonians.h5").exists():
        from generative_h.io.openmx import load_openmx_deeph_directory

        return load_openmx_deeph_directory(
            p,
            cutoff=cutoff,
            species_table=species_table,
            species_cutoffs=species_cutoffs,
            dtype=dtype,
        )
    scfout_files = sorted(p.glob("*.scfout")) if p.is_dir() else []
    if scfout_files:
        from generative_h.io.openmx import load_openmx_scfout

        return load_openmx_scfout(
            scfout_files[0],
            cutoff=cutoff,
            species_table=species_table,
            species_cutoffs=species_cutoffs,
            dtype=dtype,
        )
    return load_abacus_directory(
        p,
        cutoff=cutoff,
        species_table=species_table,
        species_cutoffs=species_cutoffs,
        dtype=dtype,
    )
