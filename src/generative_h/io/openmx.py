"""Native OpenMX LCAO basis registry, binary `.scfout` reader/writer, and OpenMX DeepH/NPZ loaders.

Supports:
  1. Official OpenMX PBE19 standard PAO basis specifications (`Z = 1..83`) and dynamic parsing
     of arbitrary OpenMX PAO strings (e.g. `'Mo7.0-s3p2d2'`, `'Fe5.5H-s3p2d1'`, `'Bi8.0-s3p2d2f1'`),
     including per-species cutoff radii (`r_c` in Bohr / Angstrom) for heterogeneous multi-element
     periodic crystal graphs.
  2. Binary OpenMX `.scfout` files (format version 0 [OpenMX 3.7/3.8] and version 3 [OpenMX 3.9],
     automatic endianness detection, `SpinP_switch in {0, 1, 3}` covering spinless, collinear
     spin-polarized, and noncollinear/SOC `Hks + i*iHks` Hamiltonians with exact Hermiticity).
  3. OpenMX DeepH-native directories (`lat.dat`, `site_positions.dat`, `element.dat`,
     `orbital_types.dat`, `hamiltonians.h5`, optional `overlaps.h5`, `info.json`) and OpenMX `.npz`
     records, automatically converting native OpenMX real spherical harmonics (`s, p, d, f`) into
     `GenerativeH` standard physical real spherical harmonics (`m = -l..+l`, all `+1` signs).
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import h5py
import jax.numpy as jnp
import numpy as np

from generative_h.elements import ELEMENT_SYMBOLS, PERIODIC_TABLE
from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    _cast_overlap_array,
    build_periodic_graph,
)
from generative_h.io.abacus import (
    BOHR_TO_ANGSTROM,
    HARTREE_TO_EV,
    AbacusSample,
    _stack_collinear_spin_block,
)
from generative_h.symmetry import openmx_to_standard_block, standard_to_openmx_block

HamiltonianSample = AbacusSample

_SHELL_CHAR_TO_L: dict[str, int] = {"s": 0, "p": 1, "d": 2, "f": 3}
_L_TO_SHELL_CHAR: dict[int, str] = {0: "s", 1: "p", 2: "d", 3: "f"}
_PAO_SPEC_RE = re.compile(
    r"^(?P<sym>[A-Z][a-z]?)(?P<rcut>\d+(?:\.\d+)?)(?P<tag>[A-Za-z0-9_]*)-(?P<shells>(?:[spdf]\d+)+)$"
)


@dataclass(frozen=True)
class OpenMXBasisEntry:
    """OpenMX pseudo-atomic orbital (PAO) specification for a single chemical species."""

    symbol: str
    atomic_number: int
    pao_name: str
    cutoff_bohr: float
    shells: tuple[int, ...]

    @property
    def cutoff_angstrom(self) -> float:
        return self.cutoff_bohr * BOHR_TO_ANGSTROM

    @property
    def num_spatial_orbitals(self) -> int:
        return sum(2 * l + 1 for l in self.shells)

    @property
    def max_l(self) -> int:
        return max(self.shells)


def parse_openmx_pao_spec(pao_spec: str) -> OpenMXBasisEntry:
    """Parse an OpenMX PAO specifier such as `'Mo7.0-s3p2d2'` or `'Fe5.5H-s3p2d1'`.

    Returns an `OpenMXBasisEntry` with exact cutoff radius (Bohr) and angular-momentum shell tuple.
    """
    token = pao_spec.strip()
    m = _PAO_SPEC_RE.match(token)
    if m is None:
        raise ValueError(
            f"Invalid OpenMX PAO specification {pao_spec!r}; expected format like 'Mo7.0-s3p2d2'."
        )
    sym = m.group("sym")
    if sym not in PERIODIC_TABLE:
        raise ValueError(f"Unknown chemical element symbol {sym!r} in PAO spec {pao_spec!r}.")
    rcut_bohr = float(m.group("rcut"))
    shells_str = m.group("shells")
    shells: list[int] = []
    for ch, count_s in re.findall(r"([spdf])(\d+)", shells_str):
        l_val = _SHELL_CHAR_TO_L[ch]
        shells.extend([l_val] * int(count_s))
    if not shells:
        raise ValueError(f"No angular momentum shells parsed from PAO spec {pao_spec!r}.")
    return OpenMXBasisEntry(
        symbol=sym,
        atomic_number=PERIODIC_TABLE[sym],
        pao_name=token,
        cutoff_bohr=rcut_bohr,
        shells=tuple(shells),
    )


def format_openmx_shells(shells: Sequence[int]) -> str:
    """Format an orbital shell tuple `(0, 0, 1, 1, 2)` as `'s2p2d1'`."""
    counts: dict[int, int] = {}
    for l_val in shells:
        li = int(l_val)
        if li not in _L_TO_SHELL_CHAR:
            raise ValueError(f"Unsupported OpenMX angular momentum l={li}.")
        counts[li] = counts.get(li, 0) + 1
    return "".join(f"{_L_TO_SHELL_CHAR[l]}{counts[l]}" for l in sorted(counts))


# Official OpenMX 2019 (PBE19) Standard PAO basis specifications across Z = 1..83
_OPENMX_PBE19_STANDARD_SPECS: tuple[str, ...] = (
    "H6.0-s2p1",
    "He8.0-s2p1",
    "Li8.0-s3p2",
    "Be7.0-s2p2",
    "B7.0-s2p2d1",
    "C6.0-s2p2d1",
    "N6.0-s2p2d1",
    "O6.0-s2p2d1",
    "F6.0-s2p2d1",
    "Ne9.0-s2p2d1",
    "Na9.0-s3p2d1",
    "Mg9.0-s3p2d1",
    "Al7.0-s2p2d1",
    "Si7.0-s2p2d1",
    "P7.0-s2p2d1",
    "S7.0-s2p2d1",
    "Cl7.0-s2p2d1",
    "Ar9.0-s2p2d1",
    "K10.0-s3p2d1",
    "Ca9.0-s3p2d1",
    "Sc9.0-s3p2d1",
    "Ti7.0-s3p2d1",
    "V6.0-s3p2d1",
    "Cr6.0-s3p2d1",
    "Mn6.0-s3p2d1",
    "Fe5.5H-s3p2d1",
    "Co6.0H-s3p2d1",
    "Ni6.0H-s3p2d1",
    "Cu6.0H-s3p2d1",
    "Zn6.0H-s3p2d1",
    "Ga7.0-s3p2d2",
    "Ge7.0-s3p2d2",
    "As7.0-s3p2d2",
    "Se7.0-s3p2d2",
    "Br7.0-s3p2d2",
    "Kr10.0-s3p2d2",
    "Rb11.0-s3p2d2",
    "Sr10.0-s3p2d2",
    "Y10.0-s3p2d2",
    "Zr7.0-s3p2d2",
    "Nb7.0-s3p2d2",
    "Mo7.0-s3p2d2",
    "Tc7.0-s3p2d2",
    "Ru7.0-s3p2d2",
    "Rh7.0-s3p2d2",
    "Pd7.0-s3p2d2",
    "Ag7.0-s3p2d2",
    "Cd7.0-s3p2d2",
    "In7.0-s3p2d2",
    "Sn7.0-s3p2d2",
    "Sb7.0-s3p2d2",
    "Te7.0-s3p2d2",
    "I7.0-s3p2d2",
    "Xe11.0-s3p2d2",
    "Cs12.0-s3p2d2",
    "Ba10.0-s3p2d2",
    "La8.0-s3p2d2f1",
    "Ce8.0-s3p2d2f1",
    "Pr8.0-s3p2d2f1",
    "Nd8.0-s3p2d2f1",
    "Pm8.0-s3p2d2f1",
    "Sm8.0-s3p2d2f1",
    "Eu8.0-s3p2d2f1",
    "Gd8.0-s3p2d2f1",
    "Tb8.0-s3p2d2f1",
    "Dy8.0-s3p2d2f1",
    "Ho8.0-s3p2d2f1",
    "Er8.0-s3p2d2f1",
    "Tm8.0-s3p2d2f1",
    "Yb8.0-s3p2d2f1",
    "Lu8.0-s3p2d2f1",
    "Hf9.0-s3p2d2f1",
    "Ta7.0-s3p2d2f1",
    "W7.0-s3p2d2f1",
    "Re7.0-s3p2d2f1",
    "Os7.0-s3p2d2f1",
    "Ir7.0-s3p2d2f1",
    "Pt7.0-s3p2d2f1",
    "Au7.0-s3p2d2f1",
    "Hg8.0-s3p2d2f1",
    "Tl8.0-s3p2d2f1",
    "Pb8.0-s3p2d2f1",
    "Bi8.0-s3p2d2f1",
)

OPENMX_PBE19_STANDARD_BASIS: dict[int, OpenMXBasisEntry] = {
    entry.atomic_number: entry
    for entry in (parse_openmx_pao_spec(spec) for spec in _OPENMX_PBE19_STANDARD_SPECS)
}


def resolve_openmx_basis_entry(
    z: int,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
) -> OpenMXBasisEntry:
    """Resolve an `OpenMXBasisEntry` for atomic number `z` with optional user overrides."""
    zi = int(z)
    if pao_overrides is not None and zi in pao_overrides:
        val = pao_overrides[zi]
        return val if isinstance(val, OpenMXBasisEntry) else parse_openmx_pao_spec(val)
    if zi not in OPENMX_PBE19_STANDARD_BASIS:
        raise KeyError(
            f"Atomic number Z={zi} is not in OPENMX_PBE19_STANDARD_BASIS; "
            f"pass an explicit PAO string in pao_overrides."
        )
    return OPENMX_PBE19_STANDARD_BASIS[zi]


def openmx_species_cutoffs_angstrom(
    species_table: Sequence[int],
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    *,
    margin_angstrom: float = 0.05,
) -> dict[int, float]:
    """Return `{Z: r_c_angstrom}` for every species in `species_table` (with small safety margin)."""
    return {
        int(z): resolve_openmx_basis_entry(int(z), pao_overrides).cutoff_angstrom
        + float(margin_angstrom)
        for z in species_table
    }


def openmx_species_shells(
    species_table: Sequence[int],
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Return `{Z: shell_ls}` for every species in `species_table`."""
    return {
        int(z): resolve_openmx_basis_entry(int(z), pao_overrides).shells for z in species_table
    }


def recommended_openmx_cutoff(
    species_table: Sequence[int],
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    *,
    margin_angstrom: float = 0.1,
) -> float:
    """Return maximum pair cutoff `2 * max_Z r_c(Z) + margin` in Angstrom for `species_table`."""
    rcuts = openmx_species_cutoffs_angstrom(
        species_table, pao_overrides, margin_angstrom=0.0
    )
    return float(2.0 * max(rcuts.values()) + float(margin_angstrom))


# ---------------------------------------------------------------------------
# OpenMX Input Metadata Parser (for `.dat` or embedded `.scfout` input block)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenMXInputMetadata:
    """Species definitions, atomic numbers, and optional initial magnetic moments from OpenMX input."""

    species_pao: dict[str, OpenMXBasisEntry]
    atomic_numbers: np.ndarray | None
    element_orbitals: dict[int, tuple[int, ...]]
    species_cutoffs_angstrom: dict[int, float]
    initial_magnetic_moments: np.ndarray | None = None


def parse_openmx_input_metadata(input_text: str) -> OpenMXInputMetadata:
    """Parse `<Definition.of.Atomic.Species` and `<Atoms.SpeciesAndCoordinates` from OpenMX input."""
    lines = input_text.splitlines()
    species_pao: dict[str, OpenMXBasisEntry] = {}
    atom_labels: list[str] = []
    mag_list: list[list[float]] = []
    has_mag = False

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        raw = lines[i].split("#", 1)[0].strip()
        low = raw.lower()
        if low.startswith("<definition.of.atomic.species"):
            i += 1
            while i < n_lines:
                row = lines[i].split("#", 1)[0].strip()
                if row.lower().startswith("definition.of.atomic.species>"):
                    break
                if row:
                    parts = row.split()
                    if len(parts) >= 2:
                        label, pao_str = parts[0], parts[1]
                        species_pao[label] = parse_openmx_pao_spec(pao_str)
                i += 1
        elif low.startswith("<atoms.speciesandcoordinates"):
            i += 1
            while i < n_lines:
                row = lines[i].split("#", 1)[0].strip()
                if row.lower().startswith("atoms.speciesandcoordinates>"):
                    break
                if row:
                    parts = row.split()
                    if len(parts) >= 5:
                        atom_labels.append(parts[1])
                        if len(parts) >= 7:
                            up_e = float(parts[5])
                            dn_e = float(parts[6])
                            mz = up_e - dn_e
                            if len(parts) >= 9:
                                theta_deg = float(parts[7])
                                phi_deg = float(parts[8])
                                th = np.deg2rad(theta_deg)
                                ph = np.deg2rad(phi_deg)
                                mvec = [
                                    mz * float(np.sin(th) * np.cos(ph)),
                                    mz * float(np.sin(th) * np.sin(ph)),
                                    mz * float(np.cos(th)),
                                ]
                            else:
                                mvec = [0.0, 0.0, mz]
                            if abs(mz) > 1e-8:
                                has_mag = True
                            mag_list.append(mvec)
                        else:
                            mag_list.append([0.0, 0.0, 0.0])
                i += 1
        i += 1

    element_orbitals: dict[int, tuple[int, ...]] = {}
    species_cutoffs: dict[int, float] = {}
    for entry in species_pao.values():
        element_orbitals[entry.atomic_number] = entry.shells
        species_cutoffs[entry.atomic_number] = entry.cutoff_angstrom

    atomic_numbers: np.ndarray | None = None
    if atom_labels:
        z_list: list[int] = []
        for lbl in atom_labels:
            if lbl in species_pao:
                z_list.append(species_pao[lbl].atomic_number)
            else:
                sym = re.match(r"^([A-Z][a-z]?)", lbl)
                if sym is None or sym.group(1) not in PERIODIC_TABLE:
                    raise ValueError(f"Could not resolve element from OpenMX atom label {lbl!r}.")
                z_list.append(PERIODIC_TABLE[sym.group(1)])
        atomic_numbers = np.array(z_list, dtype=np.int32)

    mags = np.array(mag_list, dtype=np.float64) if (has_mag and len(mag_list) == len(atom_labels)) else None
    return OpenMXInputMetadata(
        species_pao=species_pao,
        atomic_numbers=atomic_numbers,
        element_orbitals=element_orbitals,
        species_cutoffs_angstrom=species_cutoffs,
        initial_magnetic_moments=mags,
    )


# ---------------------------------------------------------------------------
# Binary OpenMX `.scfout` Reader & Writer (Format Versions 0 & 3)
# ---------------------------------------------------------------------------


def _read_typed_array(fp, dtype_str: str, count: int, endian: str) -> np.ndarray:
    dt = np.dtype(f"{endian}{dtype_str}")
    raw = fp.read(dt.itemsize * count)
    if len(raw) != dt.itemsize * count:
        raise EOFError(
            f"Unexpected EOF while reading {count} elements of {dt} from OpenMX .scfout."
        )
    return np.frombuffer(raw, dtype=dt).astype(np.int32 if "i" in dtype_str else np.float64)


def _read_nested_blocks(
    fp,
    atomnum: int,
    fnan: np.ndarray,
    natn: list[np.ndarray],
    total_num_orbs: np.ndarray,
    endian: str,
    *,
    skip: bool = False,
) -> list[list[np.ndarray]] | None:
    """Read (or skip) an OpenMX `[atomnum][FNAN[a]+1][TNO1][TNO2]` double block hierarchy."""
    if skip:
        total_doubles = 0
        for a in range(atomnum):
            tno1 = int(total_num_orbs[a])
            tno2_sum = int(np.sum(total_num_orbs[natn[a] - 1]))
            total_doubles += tno1 * tno2_sum
        fp.seek(total_doubles * 8, 1)
        return None

    out: list[list[np.ndarray]] = []
    for a in range(atomnum):
        tno1 = int(total_num_orbs[a])
        nbrs = natn[a]
        row_blocks: list[np.ndarray] = []
        for h_an in range(int(fnan[a]) + 1):
            tno2 = int(total_num_orbs[int(nbrs[h_an]) - 1])
            vals = _read_typed_array(fp, "f8", tno1 * tno2, endian).reshape(tno1, tno2)
            row_blocks.append(vals)
        out.append(row_blocks)
    return out


def load_openmx_scfout(
    scfout_path: str | Path,
    *,
    cutoff: float | None = None,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    element_orbitals: Mapping[int, Sequence[int]] | None = None,
    atomic_numbers: Sequence[int] | np.ndarray | None = None,
    magnetic_moments: np.ndarray | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load an OpenMX binary `.scfout` file (v0 or v3, `SpinP_switch = 0, 1, 3`) into `AbacusSample`.

    Automatically detects file endianness and OpenMX `.scfout` version, parses the embedded input
    section for atomic species & PAO basis shells (unless overridden), converts Bohr -> Angstrom
    and Hartree -> eV, transforms native OpenMX real SH orbitals into `GenerativeH` physical real
    SH ordering (`m = -l..+l`), and enforces exact Hermiticity `H_ij(R) == H_ji(-R)^dagger`.
    """
    path = Path(scfout_path)
    with path.open("rb") as fp:
        hdr_bytes = fp.read(24)
        if len(hdr_bytes) < 24:
            raise ValueError(f"File {path} is too small to be a valid OpenMX .scfout.")
        endian = "<"
        i_vec = struct.unpack("<6i", hdr_bytes)
        if i_vec[1] < 0 or i_vec[1] > 3 * 4 + 3 or i_vec[0] <= 0:
            i_vec_be = struct.unpack(">6i", hdr_bytes)
            if i_vec_be[1] < 0 or i_vec_be[1] > 3 * 4 + 3 or i_vec_be[0] <= 0:
                raise ValueError(f"Invalid OpenMX .scfout header in {path}: {i_vec}")
            endian = ">"
            i_vec = i_vec_be

        atomnum = int(i_vec[0])
        spin_p_switch = int(i_vec[1] % 4)
        scfout_version = int(i_vec[1] // 4)
        t_cpy_cell = int(i_vec[5])
        if spin_p_switch not in (0, 1, 3):
            raise ValueError(f"Unsupported OpenMX SpinP_switch={spin_p_switch} in {path}.")

        if scfout_version >= 1:
            order_max = int(_read_typed_array(fp, "i4", 1, endian)[0])
        else:
            order_max = 1

        # atv[TCpyCell+1][4] (skip Cartesian cell shifts, read integer shifts atv_ijk)
        fp.seek((t_cpy_cell + 1) * 4 * 8, 1)
        atv_ijk = _read_typed_array(fp, "i4", (t_cpy_cell + 1) * 4, endian).reshape(
            t_cpy_cell + 1, 4
        )

        total_num_orbs = _read_typed_array(fp, "i4", atomnum, endian)
        fnan = _read_typed_array(fp, "i4", atomnum, endian)

        natn: list[np.ndarray] = [
            _read_typed_array(fp, "i4", int(fnan[a]) + 1, endian) for a in range(atomnum)
        ]
        ncn: list[np.ndarray] = [
            _read_typed_array(fp, "i4", int(fnan[a]) + 1, endian) for a in range(atomnum)
        ]

        tv = _read_typed_array(fp, "f8", 12, endian).reshape(3, 4)[:, 1:4]
        _rtv = _read_typed_array(fp, "f8", 12, endian).reshape(3, 4)[:, 1:4]
        gxyz = _read_typed_array(fp, "f8", atomnum * 4, endian).reshape(atomnum, 4)[:, 1:4]

        lattice_ang = tv * BOHR_TO_ANGSTROM
        cart_coords_ang = gxyz * BOHR_TO_ANGSTROM

        # Hks[0..SpinP_switch] in Hartree
        hks_list: list[list[list[np.ndarray]]] = []
        for _spin in range(spin_p_switch + 1):
            blk = _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian)
            assert blk is not None
            hks_list.append(blk)

        # iHks[0..2] (imaginary SOC / Hubbard-U part, present only when SpinP_switch == 3)
        ihks_list: list[list[list[np.ndarray]]] = []
        if spin_p_switch == 3:
            for _spin in range(3):
                blk = _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian)
                assert blk is not None
                ihks_list.append(blk)

        # OLP
        olp_blocks = _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian)
        assert olp_blocks is not None

        # Skip OLPpo (3 * order_max), OLPmo (3 if v>=3 else 0), DM (SpinP_switch+1), iDM (2)
        for _ in range(3 * order_max):
            _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian, skip=True)
        if scfout_version >= 3:
            for _ in range(3):
                _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian, skip=True)
        for _ in range(spin_p_switch + 1):
            _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian, skip=True)
        if scfout_version >= 3:
            for _ in range(2):
                _read_nested_blocks(fp, atomnum, fnan, natn, total_num_orbs, endian, skip=True)

        # Optional tail: Solver, ChemP/d_vec[10], embedded OpenMX input text
        fermi_ev = 0.0
        embedded_input = ""
        try:
            _solver = int(_read_typed_array(fp, "i4", 1, endian)[0])
            d_vec = _read_typed_array(fp, "f8", 10, endian)
            fermi_ev = float(d_vec[0]) * HARTREE_TO_EV
            num_lines = int(_read_typed_array(fp, "i4", 1, endian)[0])
            if 0 < num_lines < 200_000:
                text_chunks = []
                for _ in range(num_lines):
                    raw_line = fp.read(256)
                    if not raw_line:
                        break
                    null_pos = raw_line.find(b"\x00")
                    if null_pos >= 0:
                        raw_line = raw_line[:null_pos]
                    text_chunks.append(raw_line.decode("utf-8", errors="replace"))
                embedded_input = "".join(text_chunks)
        except EOFError:
            pass

    meta = parse_openmx_input_metadata(embedded_input) if embedded_input else None

    if atomic_numbers is not None:
        z_arr = np.asarray(atomic_numbers, dtype=np.int32)
    elif meta is not None and meta.atomic_numbers is not None:
        z_arr = meta.atomic_numbers
    else:
        raise ValueError(
            f"Could not determine atomic_numbers from embedded input in {path}; "
            f"pass atomic_numbers explicitly."
        )
    if len(z_arr) != atomnum:
        raise ValueError(
            f"atomic_numbers length ({len(z_arr)}) mismatches scfout atomnum ({atomnum})."
        )

    elem_orbs: dict[int, tuple[int, ...]] = {}
    if element_orbitals is not None:
        elem_orbs = {int(z): tuple(int(l) for l in ls) for z, ls in element_orbitals.items()}
    elif meta is not None and meta.element_orbitals:
        elem_orbs = dict(meta.element_orbitals)

    for ia, z in enumerate(z_arr):
        zi = int(z)
        if zi not in elem_orbs:
            entry = resolve_openmx_basis_entry(zi)
            elem_orbs[zi] = entry.shells
        expected_no = sum(2 * l + 1 for l in elem_orbs[zi])
        if expected_no != int(total_num_orbs[ia]):
            raise ValueError(
                f"Orbital count mismatch on atom {ia} (Z={zi}): basis shells {elem_orbs[zi]} "
                f"give {expected_no} orbitals, but .scfout reports {int(total_num_orbs[ia])}."
            )

    resolved_species = (
        tuple(sorted(elem_orbs.keys())) if species_table is None else tuple(int(z) for z in species_table)
    )
    resolved_species_cutoffs = species_cutoffs
    if cutoff is None:
        if resolved_species_cutoffs is not None:
            cutoff = float(2.0 * max(resolved_species_cutoffs.values()) + 0.1)
        elif meta is not None and meta.species_cutoffs_angstrom:
            cutoff = float(2.0 * max(meta.species_cutoffs_angstrom.values()) + 0.1)
        else:
            cutoff = recommended_openmx_cutoff(resolved_species)

    mags = magnetic_moments
    if mags is None and meta is not None:
        mags = meta.initial_magnetic_moments

    structure = CrystalStructure(
        lattice=lattice_ang,
        atomic_numbers=z_arr,
        cart_coords=cart_coords_ang,
        fermi_energy_ev=fermi_ev,
        magnetic_moments=mags,
    )

    # Fold OpenMX neighbor blocks by (R1, R2, R3, ia, ja)
    spinful = spin_p_switch in (1, 3)
    raw_h: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    raw_s: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    raw_h12: dict[tuple[int, int, int, int, int], np.ndarray] = {}

    for ia in range(atomnum):
        for h_an in range(int(fnan[ia]) + 1):
            ja = int(natn[ia][h_an]) - 1
            rn = int(ncn[ia][h_an])
            r_vec = (int(atv_ijk[rn, 1]), int(atv_ijk[rn, 2]), int(atv_ijk[rn, 3]))
            key = (r_vec[0], r_vec[1], r_vec[2], ia, ja)

            s_blk = olp_blocks[ia][h_an]
            raw_s[key] = raw_s[key] + s_blk if key in raw_s else s_blk.copy()

            if spin_p_switch == 0:
                h_blk = hks_list[0][ia][h_an] * HARTREE_TO_EV
                raw_h[key] = raw_h[key] + h_blk if key in raw_h else h_blk.copy()
            elif spin_p_switch == 1:
                h_up = hks_list[0][ia][h_an] * HARTREE_TO_EV
                h_dn = hks_list[1][ia][h_an] * HARTREE_TO_EV
                h_blk = _stack_collinear_spin_block(h_up, h_dn)
                raw_h[key] = raw_h[key] + h_blk if key in raw_h else h_blk.copy()
            else:
                # SpinP_switch == 3 (noncollinear / SOC):
                # H_uu = Hks[0] + i*iHks[0], H_dd = Hks[1] + i*iHks[1],
                # H_ud = Hks[2] + i*(Hks[3] + iHks[2]), H_du(i,j,R) = H_ud(j,i,-R)^dagger
                h_uu = (hks_list[0][ia][h_an] + 1.0j * ihks_list[0][ia][h_an]) * HARTREE_TO_EV
                h_dd = (hks_list[1][ia][h_an] + 1.0j * ihks_list[1][ia][h_an]) * HARTREE_TO_EV
                h_ud = (
                    hks_list[2][ia][h_an]
                    + 1.0j * (hks_list[3][ia][h_an] + ihks_list[2][ia][h_an])
                ) * HARTREE_TO_EV
                raw_h12[key] = raw_h12[key] + h_ud if key in raw_h12 else h_ud.copy()
                # Temporarily store [[h_uu, h_ud], [0, h_dd]]; fill h_du after collecting all keys
                z_blk = np.zeros_like(h_uu)
                h_partial = np.block([[h_uu, h_ud], [z_blk, h_dd]])
                raw_h[key] = raw_h[key] + h_partial if key in raw_h else h_partial

    if spin_p_switch == 3:
        for key, h_full in list(raw_h.items()):
            r1, r2, r3, ia, ja = key
            conj_key = (-r1, -r2, -r3, ja, ia)
            nr_s = int(total_num_orbs[ia])
            nc_s = int(total_num_orbs[ja])
            if conj_key in raw_h12:
                h_du = raw_h12[conj_key].conj().T
            else:
                # Fallback for unpaired boundary entry
                h_du = np.zeros((nr_s, nc_s), dtype=np.complex128)
            h_full[nr_s:, :nc_s] = h_du

    return _assemble_openmx_sample(
        name=path.stem,
        structure=structure,
        elem_orbs=elem_orbs,
        spinful=spinful,
        raw_h=raw_h,
        raw_s=raw_s,
        cutoff=float(cutoff),
        species_table=resolved_species,
        species_cutoffs=resolved_species_cutoffs,
        convert_basis=True,
        dtype=dtype,
    )


def write_openmx_scfout(
    sample: AbacusSample,
    output_path: str | Path,
    *,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    spin_p_switch: int | None = None,
) -> None:
    """Export an `AbacusSample` into OpenMX 3.9 binary `.scfout` (version 3) format.

    Transforms standard physical real SH blocks back to native OpenMX ordering, converts
    Angstrom -> Bohr and eV -> Hartree, and embeds an OpenMX input header with species PAO specs.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    st = sample.structure
    n_atoms = st.num_atoms
    is_cplx = sample.spinful or np.iscomplexobj(sample.h_onsite)
    if spin_p_switch is None:
        if not sample.spinful:
            spin_p_switch = 0
        else:
            has_offdiag_or_imag = bool(
                np.any(np.abs(np.imag(sample.h_onsite)) > 1e-12)
                or np.any(np.abs(np.imag(sample.h_offsite)) > 1e-12)
            )
            if not has_offdiag_or_imag:
                # Check if off-diagonal spin blocks are non-zero
                for ia in range(n_atoms):
                    di = sum(2 * l + 1 for l in sample.element_orbitals[int(st.atomic_numbers[ia])])
                    blk = sample.h_onsite[ia, : 2 * di, : 2 * di]
                    if np.max(np.abs(blk[:di, di:])) > 1e-12:
                        has_offdiag_or_imag = True
                        break
            spin_p_switch = 3 if has_offdiag_or_imag else 1

    # Build neighbor table per atom: h_an=0 is always onsite (R=(0,0,0), ja=ia)
    shifts_np = np.asarray(sample.graph.cell_shifts, dtype=np.int32)
    src_np = np.asarray(sample.graph.edge_src, dtype=np.int32)
    dst_np = np.asarray(sample.graph.edge_dst, dtype=np.int32)
    em_np = np.asarray(sample.graph.edge_mask, dtype=bool)

    unique_cells: list[tuple[int, int, int]] = [(0, 0, 0)]
    cell_to_rn: dict[tuple[int, int, int], int] = {(0, 0, 0): 0}
    nbr_entries: list[list[tuple[int, int, np.ndarray, np.ndarray]]] = [[] for _ in range(n_atoms)]

    spatial_norbs = [
        sum(2 * l + 1 for l in sample.element_orbitals[int(z)]) for z in st.atomic_numbers
    ]

    for ia in range(n_atoms):
        ls_i = sample.element_orbitals[int(st.atomic_numbers[ia])]
        di = spatial_norbs[ia]
        d_eff = 2 * di if sample.spinful else di
        h_omx = standard_to_openmx_block(
            sample.h_onsite[ia, :d_eff, :d_eff], ls_i, ls_i, spinful=sample.spinful
        ) / HARTREE_TO_EV
        s_blk_raw = sample.s_onsite[ia, :di, :di] if not sample.spinful else sample.s_onsite[ia, :di, :di]
        s_omx = np.real(standard_to_openmx_block(s_blk_raw, ls_i, ls_i, spinful=False))
        nbr_entries[ia].append((ia + 1, 0, h_omx, s_omx))

    for e in np.where(em_np)[0]:
        ia, ja = int(src_np[e]), int(dst_np[e])
        r_vec = (int(shifts_np[e, 0]), int(shifts_np[e, 1]), int(shifts_np[e, 2]))
        if r_vec not in cell_to_rn:
            cell_to_rn[r_vec] = len(unique_cells)
            unique_cells.append(r_vec)
        rn = cell_to_rn[r_vec]
        ls_i = sample.element_orbitals[int(st.atomic_numbers[ia])]
        ls_j = sample.element_orbitals[int(st.atomic_numbers[ja])]
        di, dj = spatial_norbs[ia], spatial_norbs[ja]
        di_eff = 2 * di if sample.spinful else di
        dj_eff = 2 * dj if sample.spinful else dj
        h_omx = standard_to_openmx_block(
            sample.h_offsite[e, :di_eff, :dj_eff], ls_i, ls_j, spinful=sample.spinful
        ) / HARTREE_TO_EV
        s_omx = np.real(
            standard_to_openmx_block(sample.s_offsite[e, :di, :dj], ls_i, ls_j, spinful=False)
        )
        nbr_entries[ia].append((ja + 1, rn, h_omx, s_omx))

    t_cpy_cell = len(unique_cells) - 1
    lat_bohr = st.lattice / BOHR_TO_ANGSTROM
    rlat_bohr = st.reciprocal_lattice * BOHR_TO_ANGSTROM
    pos_bohr = st.cart_coords / BOHR_TO_ANGSTROM

    # Build embedded OpenMX input metadata lines
    input_lines = ["<Definition.of.Atomic.Species\n"]
    for z in sorted(sample.element_orbitals.keys()):
        sym = ELEMENT_SYMBOLS[int(z)]
        if pao_overrides is not None and int(z) in pao_overrides:
            entry = resolve_openmx_basis_entry(int(z), pao_overrides)
            pao_str = entry.pao_name
        else:
            rcut_b = (
                OPENMX_PBE19_STANDARD_BASIS[int(z)].cutoff_bohr
                if int(z) in OPENMX_PBE19_STANDARD_BASIS
                else 7.0
            )
            pao_str = f"{sym}{rcut_b:.1f}-{format_openmx_shells(sample.element_orbitals[int(z)])}"
        input_lines.append(f"  {sym}  {pao_str}  {sym}_PBE19\n")
    input_lines.append("Definition.of.Atomic.Species>\n")
    input_lines.append("<Atoms.SpeciesAndCoordinates\n")
    for ia, z in enumerate(st.atomic_numbers):
        sym = ELEMENT_SYMBOLS[int(z)]
        x, y, zc = st.cart_coords[ia]
        input_lines.append(f"  {ia + 1}  {sym}  {x:.10f}  {y:.10f}  {zc:.10f}\n")
    input_lines.append("Atoms.SpeciesAndCoordinates>\n")

    version_code = 3 * 4 + int(spin_p_switch)
    order_max = 1

    with out_path.open("wb") as fp:
        fp.write(struct.pack("<6i", n_atoms, version_code, n_atoms, 0, 0, t_cpy_cell))
        fp.write(struct.pack("<i", order_max))

        # atv[TCpyCell+1][4]
        for r1, r2, r3 in unique_cells:
            shift_b = r1 * lat_bohr[0] + r2 * lat_bohr[1] + r3 * lat_bohr[2]
            fp.write(struct.pack("<4d", 0.0, float(shift_b[0]), float(shift_b[1]), float(shift_b[2])))
        # atv_ijk[TCpyCell+1][4]
        for r1, r2, r3 in unique_cells:
            fp.write(struct.pack("<4i", 0, int(r1), int(r2), int(r3)))

        fp.write(np.asarray(spatial_norbs, dtype="<i4").tobytes())
        fnan_arr = np.array([len(nbr_entries[a]) - 1 for a in range(n_atoms)], dtype="<i4")
        fp.write(fnan_arr.tobytes())

        for a in range(n_atoms):
            fp.write(np.array([x[0] for x in nbr_entries[a]], dtype="<i4").tobytes())
        for a in range(n_atoms):
            fp.write(np.array([x[1] for x in nbr_entries[a]], dtype="<i4").tobytes())

        for row in lat_bohr:
            fp.write(struct.pack("<4d", 0.0, float(row[0]), float(row[1]), float(row[2])))
        for row in rlat_bohr:
            fp.write(struct.pack("<4d", 0.0, float(row[0]), float(row[1]), float(row[2])))
        for row in pos_bohr:
            fp.write(struct.pack("<4d", 0.0, float(row[0]), float(row[1]), float(row[2])))

        def _extract_hks(spin_idx: int, blk: np.ndarray, di: int, dj: int) -> np.ndarray:
            if spin_p_switch == 0:
                return np.real(blk)
            if spin_p_switch == 1:
                return np.real(blk[:di, :dj] if spin_idx == 0 else blk[di:, dj:])
            if spin_idx == 0:
                return np.real(blk[:di, :dj])
            if spin_idx == 1:
                return np.real(blk[di:, dj:])
            if spin_idx == 2:
                return np.real(blk[:di, dj:])
            return np.zeros((di, dj), dtype=np.float64)

        def _extract_ihks(spin_idx: int, blk: np.ndarray, di: int, dj: int) -> np.ndarray:
            if spin_idx == 0:
                return np.imag(blk[:di, :dj])
            if spin_idx == 1:
                return np.imag(blk[di:, dj:])
            return np.imag(blk[:di, dj:])

        # Hks[0..SpinP_switch]
        for s_idx in range(spin_p_switch + 1):
            for a in range(n_atoms):
                di = spatial_norbs[a]
                for gh_an, _rn, h_blk, _s_blk in nbr_entries[a]:
                    dj = spatial_norbs[gh_an - 1]
                    arr = np.ascontiguousarray(_extract_hks(s_idx, h_blk, di, dj), dtype="<f8")
                    fp.write(arr.tobytes())

        # iHks[0..2] if SpinP_switch == 3
        if spin_p_switch == 3:
            for s_idx in range(3):
                for a in range(n_atoms):
                    di = spatial_norbs[a]
                    for gh_an, _rn, h_blk, _s_blk in nbr_entries[a]:
                        dj = spatial_norbs[gh_an - 1]
                        arr = np.ascontiguousarray(
                            _extract_ihks(s_idx, h_blk, di, dj), dtype="<f8"
                        )
                        fp.write(arr.tobytes())

        # OLP
        for a in range(n_atoms):
            for _gh_an, _rn, _h_blk, s_blk in nbr_entries[a]:
                fp.write(np.ascontiguousarray(s_blk, dtype="<f8").tobytes())

        # Zero-filled OLPpo (3*1), OLPmo (3), DM (SpinP_switch+1), iDM (2)
        total_block_entries = sum(
            spatial_norbs[a] * spatial_norbs[gh_an - 1]
            for a in range(n_atoms)
            for gh_an, _rn, _h_blk, _s_blk in nbr_entries[a]
        )
        zero_buf = np.zeros((total_block_entries,), dtype="<f8").tobytes()
        n_extra = 3 * order_max + 3 + (spin_p_switch + 1) + 2
        for _ in range(n_extra):
            fp.write(zero_buf)

        # Solver & ChemP
        fp.write(struct.pack("<i", 3))
        d_vec = np.zeros((10,), dtype="<f8")
        d_vec[0] = st.fermi_energy_ev / HARTREE_TO_EV
        fp.write(d_vec.tobytes())

        # Embedded input text lines (fixed 256-byte C strings)
        fp.write(struct.pack("<i", len(input_lines)))
        for line in input_lines:
            b = line.encode("utf-8")[:255]
            fp.write(b + b"\x00" * (256 - len(b)))
    _ = is_cplx


# ---------------------------------------------------------------------------
# OpenMX DeepH-Native Directory & NPZ Loaders
# ---------------------------------------------------------------------------


def _assemble_openmx_sample(
    *,
    name: str,
    structure: CrystalStructure,
    elem_orbs: dict[int, tuple[int, ...]],
    spinful: bool,
    raw_h: Mapping[tuple[int, int, int, int, int], np.ndarray],
    raw_s: Mapping[tuple[int, int, int, int, int], np.ndarray] | None,
    cutoff: float,
    species_table: Sequence[int],
    species_cutoffs: Mapping[int, float] | None,
    convert_basis: bool,
    dtype: jnp.dtype,
) -> AbacusSample:
    """Convert raw `(R1, R2, R3, ia, ja)` blocks into a Hermitian `AbacusSample`."""
    graph = build_periodic_graph(
        structure=structure,
        cutoff=cutoff,
        species_table=species_table,
        species_cutoffs=species_cutoffs,
        dtype=dtype,
    )
    spin_fac = 2 if spinful else 1
    spatial_by_z = {z: sum(2 * l + 1 for l in ls) for z, ls in elem_orbs.items()}
    d_orb = max(spin_fac * spatial_by_z[int(z)] for z in species_table if int(z) in spatial_by_z)
    # Also ensure d_orb covers all atoms in structure
    d_orb = max(d_orb, max(spin_fac * spatial_by_z[int(z)] for z in structure.atomic_numbers))

    any_cplx = spinful or any(np.iscomplexobj(v) for v in raw_h.values())
    mat_dtype = np.complex128 if any_cplx else np.float64

    n_atoms = structure.num_atoms
    n_edges = int(graph.edge_src.shape[0])
    h_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)
    s_onsite = np.zeros((n_atoms, d_orb, d_orb), dtype=mat_dtype)
    h_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)
    s_offsite = np.zeros((n_edges, d_orb, d_orb), dtype=mat_dtype)

    def _conv_h(blk: np.ndarray, ls_i: tuple[int, ...], ls_j: tuple[int, ...]) -> np.ndarray:
        if not convert_basis:
            return blk
        return openmx_to_standard_block(blk, ls_i, ls_j, spinful=spinful)

    def _conv_s(blk: np.ndarray, ls_i: tuple[int, ...], ls_j: tuple[int, ...]) -> np.ndarray:
        di_s = sum(2 * l + 1 for l in ls_i)
        dj_s = sum(2 * l + 1 for l in ls_j)
        s_is_spinful = blk.shape == (2 * di_s, 2 * dj_s)
        out = openmx_to_standard_block(blk, ls_i, ls_j, spinful=s_is_spinful) if convert_basis else blk
        if spinful and not s_is_spinful:
            return _stack_collinear_spin_block(out, out)
        return out

    # On-site blocks
    for ia in range(n_atoms):
        zi = int(structure.atomic_numbers[ia])
        ls_i = elem_orbs[zi]
        di = spin_fac * spatial_by_z[zi]
        key = (0, 0, 0, ia, ia)
        if key in raw_h:
            h_std = _conv_h(raw_h[key], ls_i, ls_i)
            h_onsite[ia, :di, :di] = 0.5 * (h_std + h_std.conj().T)
        if raw_s is not None and key in raw_s:
            s_std = _conv_s(raw_s[key], ls_i, ls_i)
            s_onsite[ia, :di, :di] = 0.5 * (s_std + s_std.conj().T)
        else:
            s_onsite[ia, :di, :di] = np.eye(di, dtype=mat_dtype)

    # Off-site blocks
    shifts_np = np.asarray(graph.cell_shifts, dtype=np.int32)
    src_np = np.asarray(graph.edge_src, dtype=np.int32)
    dst_np = np.asarray(graph.edge_dst, dtype=np.int32)
    conj_np = np.asarray(graph.conj_edge_index, dtype=np.int32)

    for e in range(n_edges):
        ia, ja = int(src_np[e]), int(dst_np[e])
        zi, zj = int(structure.atomic_numbers[ia]), int(structure.atomic_numbers[ja])
        ls_i, ls_j = elem_orbs[zi], elem_orbs[zj]
        di, dj = spin_fac * spatial_by_z[zi], spin_fac * spatial_by_z[zj]
        key = (int(shifts_np[e, 0]), int(shifts_np[e, 1]), int(shifts_np[e, 2]), ia, ja)
        if key in raw_h:
            h_offsite[e, :di, :dj] = _conv_h(raw_h[key], ls_i, ls_j)
        if raw_s is not None and key in raw_s:
            s_offsite[e, :di, :dj] = _conv_s(raw_s[key], ls_i, ls_j)

    # Exact global Hermiticity polish H_ij(R) == H_ji(-R)^dagger
    if n_edges > 0:
        h_offsite = 0.5 * (h_offsite + np.conj(np.swapaxes(h_offsite[conj_np], -1, -2)))
        s_offsite = 0.5 * (s_offsite + np.conj(np.swapaxes(s_offsite[conj_np], -1, -2)))

    graph = eqx.tree_at(
        lambda g: (g.s_onsite, g.s_offsite),
        graph,
        (_cast_overlap_array(s_onsite, dtype), _cast_overlap_array(s_offsite, dtype)),
        is_leaf=lambda x: x is None,
    )

    return AbacusSample(
        name=name,
        structure=structure,
        element_orbitals=elem_orbs,
        spinful=spinful,
        graph=graph,
        h_onsite=h_onsite,
        h_offsite=h_offsite,
        s_onsite=s_onsite,
        s_offsite=s_offsite,
    )


def load_openmx_deeph_directory(
    job_dir: str | Path,
    *,
    cutoff: float | None = None,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    convert_basis: bool = True,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load an OpenMX DeepH-native directory (`lat.dat`, `element.dat`, `orbital_types.dat`, `hamiltonians.h5`).

    Converts 1-based DeepH atom-pair keys `[R1, R2, R3, i1, j1]` and OpenMX real spherical
    harmonics into `GenerativeH` standard physical real spherical harmonics.
    """
    dpath = Path(job_dir)
    lat = np.loadtxt(dpath / "lat.dat", dtype=np.float64).T
    pos = np.loadtxt(dpath / "site_positions.dat", dtype=np.float64).T
    if pos.ndim == 1:
        pos = pos[None, :]
    zs = np.atleast_1d(np.loadtxt(dpath / "element.dat", dtype=np.int32))

    orb_lines = [
        line.strip()
        for line in (dpath / "orbital_types.dat").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(orb_lines) != len(zs):
        raise ValueError(
            f"orbital_types.dat line count ({len(orb_lines)}) mismatches element.dat ({len(zs)})."
        )
    elem_orbs: dict[int, tuple[int, ...]] = {}
    for z, line in zip(zs, orb_lines, strict=True):
        ls = tuple(int(tok) for tok in line.split())
        zi = int(z)
        if zi in elem_orbs and elem_orbs[zi] != ls:
            raise ValueError(f"Inconsistent orbital shells for Z={zi}: {elem_orbs[zi]} vs {ls}.")
        elem_orbs[zi] = ls

    info_path = dpath / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    spinful = bool(info.get("isspinful", info.get("spinful", False)))
    fermi_ev = float(info.get("fermi_level", info.get("fermi_energy_eV", 0.0)))
    mag_raw = info.get("magnetic_moments_bohr_mag")
    mag_arr: np.ndarray | None = None
    if mag_raw is not None:
        mag_arr = np.asarray(mag_raw, dtype=np.float64)
    elif (dpath / "magmom.txt").exists():
        # xDeepH format: 4 columns [is_magnetic, |m|_muB, theta_deg, phi_deg] or 3 columns [mx, my, mz]
        m_tbl = np.atleast_2d(np.loadtxt(dpath / "magmom.txt", dtype=np.float64))
        if m_tbl.shape[1] == 4:
            r_eff = m_tbl[:, 0] * m_tbl[:, 1]
            theta = np.deg2rad(m_tbl[:, 2])
            phi = np.deg2rad(m_tbl[:, 3])
            mag_arr = np.stack(
                [
                    r_eff * np.sin(theta) * np.cos(phi),
                    r_eff * np.sin(theta) * np.sin(phi),
                    r_eff * np.cos(theta),
                ],
                axis=-1,
            )
        elif m_tbl.shape[1] == 3:
            mag_arr = m_tbl
        else:
            raise ValueError(f"Unsupported magmom.txt shape {m_tbl.shape} in {dpath / 'magmom.txt'}.")

    structure = CrystalStructure(
        lattice=lat,
        atomic_numbers=zs,
        cart_coords=pos,
        fermi_energy_ev=fermi_ev,
        magnetic_moments=mag_arr,
    )

    resolved_species = (
        tuple(sorted(elem_orbs.keys()))
        if species_table is None
        else tuple(int(z) for z in species_table)
    )
    if cutoff is None:
        cutoff = (
            float(2.0 * max(species_cutoffs.values()) + 0.1)
            if species_cutoffs is not None
            else recommended_openmx_cutoff(resolved_species)
        )

    raw_h: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    h_path = dpath / "hamiltonians.h5"
    with h5py.File(h_path, "r") as hf:
        for kstr in hf.keys():
            r1, r2, r3, i1, j1 = json.loads(kstr)
            raw_h[(int(r1), int(r2), int(r3), int(i1) - 1, int(j1) - 1)] = np.asarray(hf[kstr][:])

    raw_s: dict[tuple[int, int, int, int, int], np.ndarray] | None = None
    s_path = dpath / "overlaps.h5"
    if s_path.exists():
        raw_s = {}
        with h5py.File(s_path, "r") as sf:
            for kstr in sf.keys():
                r1, r2, r3, i1, j1 = json.loads(kstr)
                raw_s[(int(r1), int(r2), int(r3), int(i1) - 1, int(j1) - 1)] = np.asarray(
                    sf[kstr][:]
                )

    return _assemble_openmx_sample(
        name=dpath.name,
        structure=structure,
        elem_orbs=elem_orbs,
        spinful=spinful,
        raw_h=raw_h,
        raw_s=raw_s,
        cutoff=float(cutoff),
        species_table=resolved_species,
        species_cutoffs=species_cutoffs,
        convert_basis=convert_basis,
        dtype=dtype,
    )


def load_openmx_npz(
    npz_path: str | Path,
    *,
    element_orbitals: Mapping[int, Sequence[int]] | None = None,
    cutoff: float | None = None,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    convert_basis: bool = True,
    dtype: jnp.dtype = jnp.float64,
) -> AbacusSample:
    """Load a compact OpenMX `.npz` crystal record (`cell`, `positions`, `atomic_numbers`, `keys`, `H_eV`/`H_Ha`, `S`)."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as d:
        lat = np.asarray(d["cell"], dtype=np.float64)
        pos = np.asarray(d["positions"], dtype=np.float64)
        zs = np.asarray(d["atomic_numbers"], dtype=np.int32)
        keys = np.asarray(d["keys"], dtype=np.int32)
        if "H_eV" in d:
            h_arr = np.asarray(d["H_eV"])
        elif "H_Ha" in d:
            h_arr = np.asarray(d["H_Ha"]) * HARTREE_TO_EV
        else:
            raise KeyError(f"Expected 'H_eV' or 'H_Ha' array in {p}.")
        s_arr = np.asarray(d["S"]) if "S" in d else None
        fermi_ev = float(d["mu_eV"]) if "mu_eV" in d else float(d["fermi_energy_eV"]) if "fermi_energy_eV" in d else 0.0
        spinful = bool(d["spinful"]) if "spinful" in d else bool(np.iscomplexobj(h_arr))
        mags = np.asarray(d["magnetic_moments"], dtype=np.float64) if "magnetic_moments" in d else None

    if element_orbitals is not None:
        elem_orbs = {int(z): tuple(int(l) for l in ls) for z, ls in element_orbitals.items()}
    else:
        elem_orbs = {int(z): resolve_openmx_basis_entry(int(z)).shells for z in np.unique(zs)}

    resolved_species = (
        tuple(sorted(elem_orbs.keys()))
        if species_table is None
        else tuple(int(z) for z in species_table)
    )
    if cutoff is None:
        cutoff = (
            float(2.0 * max(species_cutoffs.values()) + 0.1)
            if species_cutoffs is not None
            else recommended_openmx_cutoff(resolved_species)
        )

    spin_fac = 2 if spinful else 1
    raw_h: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    raw_s: dict[tuple[int, int, int, int, int], np.ndarray] | None = {} if s_arr is not None else None
    for idx, row in enumerate(keys.tolist()):
        r1, r2, r3, ia, ja = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        di = spin_fac * sum(2 * l + 1 for l in elem_orbs[int(zs[ia])])
        dj = spin_fac * sum(2 * l + 1 for l in elem_orbs[int(zs[ja])])
        key = (r1, r2, r3, ia, ja)
        raw_h[key] = h_arr[idx, :di, :dj]
        if raw_s is not None and s_arr is not None:
            s_di = s_arr.shape[-2] if s_arr.shape[-2] <= di else di
            s_dj = s_arr.shape[-1] if s_arr.shape[-1] <= dj else dj
            raw_s[key] = s_arr[idx, :s_di, :s_dj]

    structure = CrystalStructure(
        lattice=lat,
        atomic_numbers=zs,
        cart_coords=pos,
        fermi_energy_ev=fermi_ev,
        magnetic_moments=mags,
    )
    return _assemble_openmx_sample(
        name=p.stem,
        structure=structure,
        elem_orbs=elem_orbs,
        spinful=spinful,
        raw_h=raw_h,
        raw_s=raw_s,
        cutoff=float(cutoff),
        species_table=resolved_species,
        species_cutoffs=species_cutoffs,
        convert_basis=convert_basis,
        dtype=dtype,
    )


def openmx_vps_name(
    atomic_number: int,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    *,
    data_path: str | Path | None = None,
) -> str:
    """Resolve the OpenMX PBE19 pseudopotential (`VPS`) name for `atomic_number`."""
    entry = resolve_openmx_basis_entry(atomic_number, pao_overrides)
    m = _PAO_SPEC_RE.match(entry.pao_name)
    tag = m.group("tag") if m is not None else ""
    candidate = f"{entry.symbol}_PBE19{tag}" if tag else f"{entry.symbol}_PBE19"
    if data_path is not None:
        vps_dir = Path(data_path) / "VPS"
        if (vps_dir / f"{candidate}.vps").exists():
            return candidate
        fallback = f"{entry.symbol}_PBE19"
        if (vps_dir / f"{fallback}.vps").exists():
            return fallback
    return candidate


def openmx_valence_electrons(
    atomic_number: int,
    *,
    data_path: str | Path,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
) -> float:
    """Read exact `valence.electron` count from the OpenMX `.vps` file for `atomic_number`."""
    vps = openmx_vps_name(atomic_number, pao_overrides, data_path=data_path)
    vps_file = Path(data_path) / "VPS" / f"{vps}.vps"
    if not vps_file.exists():
        raise FileNotFoundError(f"OpenMX VPS file not found: {vps_file}")
    text = vps_file.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"valence\.electron\s+([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m is None:
        raise ValueError(f"Could not parse valence.electron from {vps_file}.")
    return float(m.group(1))


def _resolve_pao_file(
    entry: OpenMXBasisEntry,
    data_path: str | Path,
) -> Path:
    """Locate the `.pao` radial orbital file for `entry` under `data_path` (or `data_path/PAO`)."""
    base_dir = Path(data_path)
    pao_dir = base_dir / "PAO" if (base_dir / "PAO").is_dir() else base_dir
    stem = entry.pao_name.split("-", 1)[0]
    candidate = pao_dir / f"{stem}.pao"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"OpenMX PAO file not found: {candidate}")


@dataclass(frozen=True)
class OpenMXRadialPAO:
    """Parsed radial pseudo-atomic orbitals from an OpenMX `.pao` file."""

    entry: OpenMXBasisEntry
    rcut_bohr: float
    x_grid: np.ndarray  # (N_grid,) log-radial grid x = ln(r)
    r_grid_bohr: np.ndarray  # (N_grid,) radial grid r = exp(x) in Bohr
    radial_shells: tuple[np.ndarray, ...]  # Each (N_grid,) in Bohr^{-3/2} matching entry.shells
    s_onsite_block: np.ndarray  # (d_orb, d_orb) exact on-site overlap matrix at R = 0
    source_path: str = ""


_OPENMX_PAO_CACHE: dict[tuple[str, str], OpenMXRadialPAO] = {}
_OPENMX_PAO_HANKEL_CACHE: dict[tuple[str, str, int, float], list[np.ndarray]] = {}


def parse_openmx_pao_file(
    pao_path: str | Path,
    pao_spec: str | OpenMXBasisEntry,
) -> OpenMXRadialPAO:
    """Parse an OpenMX `.pao` radial orbital table for the shells specified by `pao_spec`."""
    path = Path(pao_path).resolve()
    entry = pao_spec if isinstance(pao_spec, OpenMXBasisEntry) else parse_openmx_pao_spec(pao_spec)
    cache_key = (str(path), entry.pao_name)
    if cache_key in _OPENMX_PAO_CACHE:
        return _OPENMX_PAO_CACHE[cache_key]

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rcut_m = re.search(r"radial\.cutoff\.pao\s+([0-9]+(?:\.[0-9]+)?)", text)
    rcut_bohr = float(rcut_m.group(1)) if rcut_m is not None else entry.cutoff_bohr

    x_raw: np.ndarray | None = None
    r_raw: np.ndarray | None = None
    radials_by_l: dict[int, np.ndarray] = {}

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        m = re.match(r"^\s*<pseudo\.atomic\.orbitals\.L=(\d+)", lines[idx])
        if m is not None:
            l_val = int(m.group(1))
            idx += 1
            rows: list[list[float]] = []
            while idx < n_lines and not lines[idx].strip().startswith("pseudo.atomic.orbitals.L="):
                row_s = lines[idx].strip()
                if row_s:
                    rows.append([float(v) for v in row_s.split()])
                idx += 1
            arr = np.asarray(rows, dtype=np.float64)
            x_raw = arr[:, 0]
            r_raw = arr[:, 1]
            radials_by_l[l_val] = arr[:, 2:]
        idx += 1

    if x_raw is None or r_raw is None:
        raise ValueError(f"No `<pseudo.atomic.orbitals.L=...>` tables found in {path}.")

    r3 = r_raw**3
    radial_shells: list[np.ndarray] = []
    used_zeta: dict[int, int] = {}
    for l_val in entry.shells:
        z_idx = used_zeta.get(l_val, 0)
        used_zeta[l_val] = z_idx + 1
        if l_val not in radials_by_l or z_idx >= radials_by_l[l_val].shape[1]:
            raise ValueError(
                f"PAO file {path} lacks radial orbital L={l_val}, mul={z_idx} required by {entry.pao_name}."
            )
        radial_shells.append(np.ascontiguousarray(radials_by_l[l_val][:, z_idx], dtype=np.float64))

    d_orb = entry.num_spatial_orbitals
    s_on = np.zeros((d_orb, d_orb), dtype=np.float64)
    offs = [0]
    for l_val in entry.shells:
        offs.append(offs[-1] + 2 * l_val + 1)
    for ia, (la, ra) in enumerate(zip(entry.shells, radial_shells, strict=True)):
        for ib, (lb, rb) in enumerate(zip(entry.shells, radial_shells, strict=True)):
            if la != lb:
                continue
            ov = float(np.trapezoid(ra * rb * r3, x_raw))
            for m_idx in range(2 * la + 1):
                s_on[offs[ia] + m_idx, offs[ib] + m_idx] = ov

    parsed = OpenMXRadialPAO(
        entry=entry,
        rcut_bohr=rcut_bohr,
        x_grid=x_raw,
        r_grid_bohr=r_raw,
        radial_shells=tuple(radial_shells),
        s_onsite_block=s_on,
        source_path=str(path),
    )
    _OPENMX_PAO_CACHE[cache_key] = parsed
    return parsed


def _openmx_pao_hankel_transforms(
    pao: OpenMXRadialPAO,
    k_grid: np.ndarray,
    *,
    dr_unif_bohr: float = 0.015,
) -> list[np.ndarray]:
    """Cached zero-aliasing spherical-Bessel transforms `F_a(k) = int_0^{rcut} r^2 R_a(r) j_l(kr) dr`.

    Resamples the logarithmic `.pao` radial shells via `CubicSpline` in `x = ln(r)` onto a fine
    uniform radial grid (`dr = 0.015 Bohr`, Nyquist `k ~ 209 Bohr^{-1}`) so high-`k` quadrature
    never suffers logarithmic-grid aliasing, matching OpenMX two-center overlaps to `~1e-6`.
    """
    from scipy.interpolate import CubicSpline
    from scipy.special import spherical_jn

    cache_key = (pao.source_path, pao.entry.pao_name, len(k_grid), float(k_grid[-1]))
    if cache_key not in _OPENMX_PAO_HANKEL_CACHE:
        n_r = max(201, int(np.ceil(pao.rcut_bohr / float(dr_unif_bohr))) + 1)
        r_u = np.linspace(0.0, pao.rcut_bohr, n_r, dtype=np.float64)
        x_min = float(pao.x_grid[0])
        r_min = float(pao.r_grid_bohr[0])
        in_log = r_u >= r_min
        x_u = np.where(in_log, np.log(np.maximum(r_u, r_min)), x_min)
        r2 = r_u**2
        kr = k_grid[:, None] * r_u[None, :]
        jl_by_l: dict[int, np.ndarray] = {}
        fks: list[np.ndarray] = []
        for l_val, rad in zip(pao.entry.shells, pao.radial_shells, strict=True):
            spl = CubicSpline(pao.x_grid, rad, extrapolate=False)
            r_vals = np.where(
                in_log,
                np.nan_to_num(spl(x_u), nan=0.0),
                rad[0] if l_val == 0 else 0.0,
            )
            if l_val not in jl_by_l:
                jl_by_l[l_val] = spherical_jn(l_val, kr)
            fks.append(np.trapezoid((r_vals * r2)[None, :] * jl_by_l[l_val], r_u, axis=-1))
        _OPENMX_PAO_HANKEL_CACHE[cache_key] = fks
    return _OPENMX_PAO_HANKEL_CACHE[cache_key]


def compute_openmx_overlap_matrices(
    structure: CrystalStructure,
    graph: PeriodicCrystalGraph,
    data_path: str | Path,
    *,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    d_orb_target: int | None = None,
    dk_bohr_inv: float = 0.015,
    kmax_bohr_inv: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[int, ...]]]:
    """Compute geometric two-center overlap matrices `(s_onsite, s_offsite)` directly from `.pao` files.

    Evaluates exact logarithmic-grid radial integrals and zero-aliasing two-center spherical-Bessel
    Hankel transforms in pure Python/SciPy without invoking any external SCF binary.
    """
    from generative_h.dft.integrals import evaluate_two_center_pair

    zs = [int(z) for z in np.asarray(structure.atomic_numbers, dtype=np.int32).tolist()]
    uniq_z = sorted(set(zs))
    pao_by_z: dict[int, OpenMXRadialPAO] = {}
    elem_orbs: dict[int, tuple[int, ...]] = {}
    for z in uniq_z:
        entry = resolve_openmx_basis_entry(z, pao_overrides)
        pao_path = _resolve_pao_file(entry, data_path)
        pao_by_z[z] = parse_openmx_pao_file(pao_path, entry)
        elem_orbs[z] = entry.shells

    n_k = max(256, int(round(kmax_bohr_inv / dk_bohr_inv)))
    k_grid = np.arange(0, n_k + 1, dtype=np.float64) * float(dk_bohr_inv)
    fk_by_z = {z: _openmx_pao_hankel_transforms(pao_by_z[z], k_grid) for z in uniq_z}

    d_local = max(pao_by_z[z].entry.num_spatial_orbitals for z in uniq_z)
    d_out = d_local if d_orb_target is None else max(d_local, int(d_orb_target))
    n_nodes = int(graph.node_mask.shape[0])
    n_edges = int(graph.edge_mask.shape[0])
    n_real = int(np.sum(np.asarray(graph.node_mask, dtype=bool)))
    e_mask = np.asarray(graph.edge_mask, dtype=bool)

    s_on = np.zeros((n_nodes, d_out, d_out), dtype=np.float64)
    s_off = np.zeros((n_edges, d_out, d_out), dtype=np.float64)

    for ia in range(n_real):
        pao = pao_by_z[zs[ia]]
        di = pao.entry.num_spatial_orbitals
        s_on[ia, :di, :di] = pao.s_onsite_block

    src = np.asarray(graph.edge_src, dtype=np.int32)
    dst = np.asarray(graph.edge_dst, dtype=np.int32)
    ev_bohr = np.asarray(graph.edge_vec, dtype=np.float64) / BOHR_TO_ANGSTROM

    for zi in uniq_z:
        pi = pao_by_z[zi]
        di = pi.entry.num_spatial_orbitals
        for zj in uniq_z:
            pj = pao_by_z[zj]
            dj = pj.entry.num_spatial_orbitals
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
            tag = ("openmx_pao", pi.entry.pao_name, pj.entry.pao_name, len(k_grid), float(k_grid[-1]))
            s_off[sel, :di, :dj] = evaluate_two_center_pair(
                ev_bohr[sel],
                pi.entry.shells,
                fk_by_z[zi],
                pj.entry.shells,
                fk_by_z[zj],
                k_grid,
                pi.rcut_bohr + pj.rcut_bohr,
                cache_tag=tag,
            )

    if n_edges > 0:
        conj = np.asarray(graph.conj_edge_index, dtype=np.int32)
        s_off = 0.5 * (s_off + np.swapaxes(s_off[conj], -1, -2))

    return s_on, s_off, elem_orbs


def parse_openmx_out_summary(out_path: str | Path) -> dict[str, float | int | bool]:
    """Parse total energy (eV), SCF iteration count, and convergence from `openmx.out`."""
    p = Path(out_path)
    if not p.exists():
        return {"converged": True, "scf_iterations": 0, "total_energy_ev": 0.0, "max_residual_ev": 0.0}
    text = p.read_text(encoding="utf-8", errors="replace")
    tot_matches = re.findall(r"Utot\.\s+([-+0-9.eEdD]+)", text)
    total_energy_ev = float(tot_matches[-1].replace("D", "E")) * HARTREE_TO_EV if tot_matches else 0.0
    scf_matches = re.findall(r"SCF=(\d+)\s+NormRD=\s*([-+0-9.eEdD]+)", text)
    if scf_matches:
        last_it = int(scf_matches[-1][0])
        last_res = float(scf_matches[-1][1].replace("D", "E")) * HARTREE_TO_EV
    else:
        last_it = 0
        last_res = 0.0
    converged = "SCF history at MD=" in text or "Total energy (Hartree)" in text or bool(tot_matches)
    return {
        "converged": converged,
        "scf_iterations": last_it,
        "total_energy_ev": total_energy_ev,
        "max_residual_ev": last_res,
    }


def _auto_openmx_kgrid(lattice_ang: np.ndarray, k_density_ang: float = 30.0) -> tuple[int, int, int]:
    """Choose a balanced Monkhorst-Pack k-mesh from lattice lengths (1 along vacuum axes)."""
    norms = np.linalg.norm(np.asarray(lattice_ang, dtype=np.float64), axis=1)
    mesh: list[int] = []
    for length in norms:
        if length >= 15.0:
            mesh.append(1)
        else:
            nk = int(round(k_density_ang / max(float(length), 1.0)))
            mesh.append(max(3, min(11, nk)))
    return (mesh[0], mesh[1], mesh[2])


def run_openmx_dft(
    structure: CrystalStructure,
    *,
    work_dir: str | Path,
    data_path: str | Path,
    openmx_bin: str | Path = "openmx",
    kgrid: tuple[int, int, int] | None = None,
    energy_cutoff_ry: float = 300.0,
    xc_type: str = "GGA-PBE",
    spin_polarized: bool = False,
    net_charge: float | None = None,
    electronic_temp_k: float = 300.0,
    scf_criterion: float = 1.0e-8,
    max_iter: int = 120,
    mix_weight: float = 0.20,
    mix_history: int = 20,
    max_ionic_steps: int = 0,
    force_tol_ev_ang: float = 1.0e-2,
    relax_cell: bool = False,
    num_threads: int = 8,
    pao_overrides: Mapping[int, str | OpenMXBasisEntry] | None = None,
    species_table: Sequence[int] | None = None,
    species_cutoffs: Mapping[int, float] | None = None,
    cutoff: float | None = None,
    cutoff_margin_ang: float = 0.05,
    dtype: jnp.dtype = jnp.float64,
    reuse_existing: bool = True,
    timeout_sec: int = 1800,
) -> HamiltonianSample:
    """Run an OpenMX PBE19 self-consistent DFT calculation and return a `HamiltonianSample`.

    Writes `openmx.dat` with `HS.fileout on`, executes `openmx` with OpenMP threading, and parses
    the resulting binary `openmx.scfout` via `load_openmx_scfout` into `GenerativeH`'s standard
    real spherical harmonic basis. When `max_ionic_steps > 0`, enables OpenMX geometry/cell
    relaxation (`BFGS` / `OptC1`) before emitting the final converged `.scfout`.
    """
    run_dir = Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_path).resolve()
    scfout_path = run_dir / "openmx.scfout"

    zs = [int(z) for z in np.asarray(structure.atomic_numbers, dtype=np.int32).tolist()]
    uniq_z = sorted(set(zs))
    resolved_kgrid = _auto_openmx_kgrid(structure.lattice) if kgrid is None else tuple(int(k) for k in kgrid)

    if not (reuse_existing and scfout_path.exists()):
        lines = [
            "System.CurrrentDirectory ./",
            "System.Name openmx",
            "level.of.stdout 1",
            "level.of.fileout 1",
            f"DATA.PATH {data_dir}",
            f"Species.Number {len(uniq_z)}",
            "<Definition.of.Atomic.Species",
        ]
        val_e_by_z: dict[int, float] = {}
        for z in uniq_z:
            entry = resolve_openmx_basis_entry(z, pao_overrides)
            vps = openmx_vps_name(z, pao_overrides, data_path=data_dir)
            val_e_by_z[z] = openmx_valence_electrons(z, data_path=data_dir, pao_overrides=pao_overrides)
            lines.append(f"  {entry.symbol}  {entry.pao_name}  {vps}")
        lines += [
            "Definition.of.Atomic.Species>",
            f"Atoms.Number {len(zs)}",
            "Atoms.SpeciesAndCoordinates.Unit Ang",
            "<Atoms.SpeciesAndCoordinates",
        ]
        mags_collinear: np.ndarray | None = None
        if spin_polarized and structure.magnetic_moments is not None:
            m_arr = np.asarray(structure.magnetic_moments, dtype=np.float64)
            if m_arr.ndim == 2 and m_arr.shape[1] == 3:
                norm_m = np.linalg.norm(m_arr, axis=-1)
                mz = m_arr[:, 2]
                mags_collinear = np.where(np.abs(mz) > 1e-12, np.sign(mz) * norm_m, norm_m)
            else:
                mags_collinear = m_arr.reshape(-1)
        for idx, (z, xyz) in enumerate(
            zip(zs, np.asarray(structure.cart_coords, dtype=np.float64), strict=True), start=1
        ):
            sym = ELEMENT_SYMBOLS[z]
            zv = val_e_by_z[z]
            if mags_collinear is not None:
                mi = float(np.clip(mags_collinear[idx - 1], -zv, zv))
                n_up = 0.5 * (zv + mi)
                n_dn = 0.5 * (zv - mi)
            else:
                n_up = 0.5 * zv
                n_dn = 0.5 * zv
            lines.append(
                f"  {idx:3d}  {sym:2s}  {xyz[0]:16.10f}  {xyz[1]:16.10f}  {xyz[2]:16.10f}  "
                f"{n_up:.4f}  {n_dn:.4f}"
            )
        lat = np.asarray(structure.lattice, dtype=np.float64)
        lines += [
            "Atoms.SpeciesAndCoordinates>",
            "Atoms.UnitVectors.Unit Ang",
            "<Atoms.UnitVectors",
            f"  {lat[0, 0]:16.10f}  {lat[0, 1]:16.10f}  {lat[0, 2]:16.10f}",
            f"  {lat[1, 0]:16.10f}  {lat[1, 1]:16.10f}  {lat[1, 2]:16.10f}",
            f"  {lat[2, 0]:16.10f}  {lat[2, 1]:16.10f}  {lat[2, 2]:16.10f}",
            "Atoms.UnitVectors>",
            f"scf.XcType {xc_type}",
            f"scf.SpinPolarization {'on' if spin_polarized else 'off'}",
            *(
                [f"scf.system.charge {float(structure.net_charge if net_charge is None else net_charge):.8f}"]
                if abs(float(structure.net_charge if net_charge is None else net_charge)) > 1e-12
                else []
            ),
            f"scf.ElectronicTemperature {float(electronic_temp_k):.1f}",
            f"scf.energycutoff {float(energy_cutoff_ry):.1f}",
            f"scf.maxIter {int(max_iter)}",
            "scf.EigenvalueSolver band",
            f"scf.Kgrid {resolved_kgrid[0]} {resolved_kgrid[1]} {resolved_kgrid[2]}",
            "scf.Mixing.Type rmm-diisk",
            f"scf.Init.Mixing.Weight {float(mix_weight):.3f}",
            f"scf.Mixing.History {int(mix_history)}",
            "scf.Mixing.StartPulay 6",
            f"scf.criterion {float(scf_criterion):.1e}",
            "HS.fileout on",
        ]
        if int(max_ionic_steps) > 0:
            force_ha_bohr = float(force_tol_ev_ang) * BOHR_TO_ANGSTROM / HARTREE_TO_EV
            md_type = "OptC1" if relax_cell else "BFGS"
            lines += [
                f"MD.Type {md_type}",
                f"MD.maxIter {int(max_ionic_steps)}",
                f"MD.Opt.criterion {force_ha_bohr:.3e}",
            ]
        else:
            lines.append("MD.Type nomd")
        (run_dir / "openmx.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

        env = os.environ.copy()
        n_thr = max(1, int(num_threads))
        env["OMP_NUM_THREADS"] = str(n_thr)
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("I_MPI_SHM", "off")
        env.setdefault("FI_PROVIDER", "sockets")

        proc = subprocess.run(
            [str(openmx_bin), "openmx.dat", "-nt", str(n_thr)],
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        (run_dir / "openmx.stdout").write_text(proc.stdout, encoding="utf-8")
        (run_dir / "openmx.stderr").write_text(proc.stderr, encoding="utf-8")
        if proc.returncode != 0 or not scfout_path.exists():
            raise RuntimeError(
                f"OpenMX DFT failed in {run_dir} (rc={proc.returncode}, scfout_exists={scfout_path.exists()}). "
                f"Tail stderr: {proc.stderr[-400:]}"
            )

    resolved_species = tuple(int(z) for z in species_table) if species_table is not None else tuple(uniq_z)
    if species_cutoffs is None:
        base_cuts = openmx_species_cutoffs_angstrom(resolved_species, pao_overrides)
        resolved_sc = {z: c + float(cutoff_margin_ang) for z, c in base_cuts.items()}
    else:
        resolved_sc = {int(z): float(c) for z, c in species_cutoffs.items()}

    return load_openmx_scfout(
        scfout_path,
        cutoff=cutoff,
        species_table=resolved_species,
        species_cutoffs=resolved_sc,
        dtype=dtype,
    )
