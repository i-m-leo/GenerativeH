"""Parsers for ABACUS Numerical Atomic Orbital (`.orb`) and SG15/ONCV Norm-Conserving
Pseudopotential (`.upf` v2.0.1) files.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from generative_h.io.abacus import PERIODIC_TABLE


@dataclass(frozen=True)
class OrbitalShellRadial:
    """Single radial numerical atomic orbital shell `R_{l, zeta}(r)` on a uniform radial grid."""

    l: int
    zeta: int
    values: np.ndarray  # (N_mesh,) in Bohr^{-3/2}, normalized to int_0^{rcut} R(r)^2 r^2 dr = 1


@dataclass(frozen=True)
class NumericalOrbitalBasis:
    """Parsed ABACUS `.orb` radial basis specification for a chemical element."""

    element: str
    atomic_number: int
    ecut_ry: float
    rcut_bohr: float
    dr_bohr: float
    r_grid_bohr: np.ndarray  # (N_mesh,)
    shells: tuple[OrbitalShellRadial, ...]

    @property
    def shell_ls(self) -> tuple[int, ...]:
        """Ordered angular momentum quantum numbers, e.g. `(0, 0, 1, 1, 2)` for `2s2p1d`."""
        return tuple(s.l for s in self.shells)

    @property
    def lmax(self) -> int:
        return max(s.l for s in self.shells)

    @property
    def num_orbitals(self) -> int:
        return sum(2 * s.l + 1 for s in self.shells)

    @property
    def shell_offsets(self) -> tuple[int, ...]:
        offs = [0]
        for s in self.shells:
            offs.append(offs[-1] + 2 * s.l + 1)
        return tuple(offs)


@dataclass(frozen=True)
class KBProjectorRadial:
    """Kleinman-Bylander nonlocal projector radial function `r * beta_p(r)` from UPF v2.0.1."""

    l: int
    r_beta: np.ndarray  # (N_mesh,) r * beta(r) in UPF Rydberg units
    cutoff_index: int


@dataclass(frozen=True)
class NormConservingUPF:
    """Parsed norm-conserving pseudopotential (UPF v2.0.1) for Kohn-Sham DFT."""

    element: str
    atomic_number: int
    z_valence: float
    functional: str
    l_max: int
    r_grid_bohr: np.ndarray  # (N_mesh,)
    rab_bohr: np.ndarray  # (N_mesh,) radial integration weights dr
    v_local_ha: np.ndarray  # (N_mesh,) local potential in Hartree (0.5 * V_UPF_Ry)
    projectors: tuple[KBProjectorRadial, ...]
    dij_ha: np.ndarray  # (N_proj, N_proj) nonlocal coupling matrix in Hartree (0.5 * D_UPF_Ry)

    @property
    def max_projector_rcut_bohr(self) -> float:
        if not self.projectors:
            return 0.0
        max_idx = max(min(p.cutoff_index, len(self.r_grid_bohr) - 1) for p in self.projectors)
        return float(self.r_grid_bohr[max_idx])


def parse_abacus_orb(path: str | Path) -> NumericalOrbitalBasis:
    """Parse an ABACUS numerical atomic orbital (`.orb`) file."""
    orb_path = Path(path)
    text = orb_path.read_text(encoding="utf-8")

    elem_m = re.search(r"Element\s+([A-Za-z]+)", text)
    ecut_m = re.search(r"Energy Cutoff\(Ry\)\s+([0-9.eE+-]+)", text)
    rcut_m = re.search(r"Radius Cutoff\(a\.u\.\)\s+([0-9.eE+-]+)", text)
    mesh_m = re.search(r"Mesh\s+(\d+)", text)
    dr_m = re.search(r"dr\s+([0-9.eE+-]+)", text)
    if not (elem_m and ecut_m and rcut_m and mesh_m and dr_m):
        raise ValueError(f"Malformed ABACUS .orb header in {orb_path}")

    element = elem_m.group(1).strip()
    if element not in PERIODIC_TABLE:
        raise ValueError(f"Element {element!r} not found in PERIODIC_TABLE.")
    z_num = PERIODIC_TABLE[element]
    ecut_ry = float(ecut_m.group(1))
    rcut_bohr = float(rcut_m.group(1))
    mesh = int(mesh_m.group(1))
    dr_bohr = float(dr_m.group(1))
    r_grid = np.arange(mesh, dtype=np.float64) * dr_bohr

    raw_blocks = re.split(r"Type\s+L\s+N", text)[1:]
    if not raw_blocks:
        raise ValueError(f"No radial orbital blocks found in {orb_path}")

    parsed_shells: list[OrbitalShellRadial] = []
    for blk in raw_blocks:
        lines = blk.strip().splitlines()
        hdr = lines[0].split()
        l_val, zeta_val = int(hdr[1]), int(hdr[2])
        vals = np.fromstring(" ".join(lines[1:]), sep=" ", dtype=np.float64)
        if len(vals) != mesh:
            raise ValueError(f"Expected {mesh} radial points for L={l_val}, N={zeta_val}, got {len(vals)}")
        parsed_shells.append(OrbitalShellRadial(l=l_val, zeta=zeta_val, values=vals))

    # Ensure canonical ABACUS shell ordering by (l, zeta)
    parsed_shells.sort(key=lambda s: (s.l, s.zeta))
    return NumericalOrbitalBasis(
        element=element,
        atomic_number=z_num,
        ecut_ry=ecut_ry,
        rcut_bohr=rcut_bohr,
        dr_bohr=dr_bohr,
        r_grid_bohr=r_grid,
        shells=tuple(parsed_shells),
    )


def parse_upf_v2(path: str | Path) -> NormConservingUPF:
    """Parse an SG15 / ONCVPSP norm-conserving pseudopotential in UPF v2.0.1 XML format."""
    upf_path = Path(path)
    root = ET.fromstring(upf_path.read_text(encoding="utf-8"))

    hdr = root.find("PP_HEADER")
    if hdr is None:
        raise ValueError(f"Missing <PP_HEADER> in {upf_path}")

    element = hdr.attrib["element"].strip()
    if element not in PERIODIC_TABLE:
        raise ValueError(f"Element {element!r} not found in PERIODIC_TABLE.")
    z_num = PERIODIC_TABLE[element]
    z_val = float(hdr.attrib["z_valence"])
    functional = hdr.attrib.get("functional", "PBE").strip().upper()
    l_max = int(hdr.attrib["l_max"])
    n_proj = int(hdr.attrib["number_of_proj"])

    if hdr.attrib.get("is_ultrasoft", "F").strip().upper() == "T":
        raise ValueError(f"Ultrasoft UPF pseudopotentials are not supported: {upf_path}")
    if hdr.attrib.get("is_paw", "F").strip().upper() == "T":
        raise ValueError(f"PAW UPF pseudopotentials are not supported: {upf_path}")

    r_node = root.find("PP_MESH/PP_R")
    rab_node = root.find("PP_MESH/PP_RAB")
    vloc_node = root.find("PP_LOCAL")
    if r_node is None or rab_node is None or vloc_node is None:
        raise ValueError(f"Missing mesh or local potential nodes in {upf_path}")

    r_grid = np.fromstring(r_node.text or "", sep=" ", dtype=np.float64)
    rab = np.fromstring(rab_node.text or "", sep=" ", dtype=np.float64)
    vloc_ry = np.fromstring(vloc_node.text or "", sep=" ", dtype=np.float64)

    projectors: list[KBProjectorRadial] = []
    for idx in range(1, n_proj + 1):
        b_node = root.find(f"PP_NONLOCAL/PP_BETA.{idx}")
        if b_node is None:
            raise ValueError(f"Missing <PP_BETA.{idx}> in {upf_path}")
        l_b = int(b_node.attrib["angular_momentum"])
        rc_idx = int(b_node.attrib.get("cutoff_radius_index", len(r_grid)))
        r_beta = np.fromstring(b_node.text or "", sep=" ", dtype=np.float64)
        projectors.append(KBProjectorRadial(l=l_b, r_beta=r_beta, cutoff_index=rc_idx))

    dij_node = root.find("PP_NONLOCAL/PP_DIJ")
    if n_proj > 0 and dij_node is not None:
        dij_ry = np.fromstring(dij_node.text or "", sep=" ", dtype=np.float64).reshape((n_proj, n_proj))
    else:
        dij_ry = np.zeros((0, 0), dtype=np.float64)

    # Convert UPF Rydberg energies (1 Ry = 0.5 Ha) to Hartree atomic units
    return NormConservingUPF(
        element=element,
        atomic_number=z_num,
        z_valence=z_val,
        functional=functional,
        l_max=l_max,
        r_grid_bohr=r_grid,
        rab_bohr=rab,
        v_local_ha=0.5 * vloc_ry,
        projectors=tuple(projectors),
        dij_ha=0.5 * dij_ry,
    )
