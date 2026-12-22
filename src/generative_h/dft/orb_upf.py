"""Parsers for ABACUS Numerical Atomic Orbital (`.orb`) and SG15/PseudoDojo/ONCVPSP
Norm-Conserving Pseudopotential (`.upf` v2.0.1, `.psp8`, and `.gz` compressed) files.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

from generative_h.io.abacus import BOHR_TO_ANGSTROM, HARTREE_TO_EV, PERIODIC_TABLE

_Z_TO_ELEMENT: dict[int, str] = {int(z): sym for sym, z in PERIODIC_TABLE.items()}

_PSP8_XC_MAP: dict[int, str] = {
    1: "LDA",
    2: "LDA",
    7: "LDA",
    11: "PBE",
    12: "PBE",
    -101130: "PBE",
    -116133: "PBESOL",
    -1012: "LDA",
}


def _read_text_maybe_gzip(path: Path) -> str:
    """Read UTF-8 text transparently from plain or `.gz`-compressed files."""
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class ONCVPSPMetadata:
    """Generator & validation metadata extracted from ONCVPSP `.upf` or `.psp8` files."""

    format: str  # "upf_v2" or "psp8"
    generator: str = ""
    relativistic: str = "scalar"  # "scalar", "full", or "nonrel"
    has_so: bool = False
    l_local: int = -1
    ecut_hint_ry: dict[str, float] | None = None
    n_pruned_zero_projectors: int = 0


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
    source_path: str = ""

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
    has_nlcc: bool = False
    rho_core_bohr3: np.ndarray | None = None  # (N_mesh,) nonlinear core density rho_core(r) in Bohr^{-3}
    rho_atom_4pir2: np.ndarray | None = None  # (N_mesh,) atomic density 4*pi*r^2*rho_atom(r) in Bohr^{-1}
    metadata: ONCVPSPMetadata | None = None
    source_path: str = ""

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
        source_path=str(orb_path),
    )


def _sanitize_upf_xml(raw_text: str) -> str:
    """Escape raw `<`, `>`, `&` inside `<PP_INFO>` so non-strict ONCVPSP/QE XML always parses cleanly."""

    def _clean_info(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner = inner.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f"<PP_INFO>{inner}</PP_INFO>"

    text = re.sub(r"<PP_INFO>(.*?)</PP_INFO>", _clean_info, raw_text, count=1, flags=re.DOTALL)
    # Strip leading junk/comments before <UPF ...> if any
    upf_start = text.find("<UPF")
    if upf_start > 0:
        text = text[upf_start:]
    return text


def _extract_pseudodojo_hints(text: str) -> dict[str, float] | None:
    """Parse optional PseudoDojo `ecut` hints (Ha -> Ry) from UPF/PSP8 text."""
    hints: dict[str, float] = {}
    for tier in ("low", "normal", "high"):
        m = re.search(rf'"{tier}"\s*:\s*\{{\s*"ecut"\s*:\s*([0-9.eE+-]+)', text)
        if m:
            # PseudoDojo JSON hints store ecut in Hartree; convert to Ry (x2)
            hints[tier] = 2.0 * float(m.group(1))
    return hints or None


def _prune_and_tighten_projectors(
    projectors: list[KBProjectorRadial],
    dij_ha: np.ndarray,
    *,
    prune_zero_projectors: bool = True,
    zero_tol: float = 1.0e-14,
) -> tuple[tuple[KBProjectorRadial, ...], np.ndarray, int]:
    """Optionally drop identically-zero dummy projectors and tighten cutoff_index to actual support."""
    keep_indices: list[int] = []
    tight_projs: list[KBProjectorRadial] = []
    n_pruned = 0
    for idx, proj in enumerate(projectors):
        nz = np.where(np.abs(proj.r_beta) > zero_tol)[0]
        if prune_zero_projectors and len(nz) == 0:
            n_pruned += 1
            continue
        if len(nz) > 0:
            tight_rc = min(int(proj.cutoff_index), int(nz[-1]) + 2, len(proj.r_beta))
        else:
            tight_rc = min(int(proj.cutoff_index), len(proj.r_beta))
        keep_indices.append(idx)
        tight_projs.append(KBProjectorRadial(l=proj.l, r_beta=proj.r_beta, cutoff_index=tight_rc))

    if len(keep_indices) == 0:
        return (), np.zeros((0, 0), dtype=np.float64), n_pruned
    ix = np.asarray(keep_indices, dtype=np.int32)
    return tuple(tight_projs), np.asarray(dij_ha[np.ix_(ix, ix)], dtype=np.float64), n_pruned


def parse_upf_v2(
    path: str | Path,
    *,
    prune_zero_projectors: bool = True,
) -> NormConservingUPF:
    """Parse an SG15 / PseudoDojo / ONCVPSP norm-conserving pseudopotential in UPF v2.0.1 XML format.

    Transparently handles `.upf` and `.upf.gz` files, sanitizes `<PP_INFO>` XML quirks,
    extracts ONCVPSP/PseudoDojo metadata, and optionally prunes zero-amplitude dummy projectors.
    """
    upf_path = Path(path)
    raw_text = _read_text_maybe_gzip(upf_path)
    root = ET.fromstring(_sanitize_upf_xml(raw_text))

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
    l_local = int(hdr.attrib.get("l_local", "-1"))
    n_proj = int(hdr.attrib["number_of_proj"])
    relativistic = hdr.attrib.get("relativistic", "scalar").strip().lower()
    has_so = hdr.attrib.get("has_so", "F").strip().upper() in ("T", "TRUE", "1", ".TRUE.")
    generator = hdr.attrib.get("generated", "").strip()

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

    tight_projs, dij_ha, n_pruned = _prune_and_tighten_projectors(
        projectors, 0.5 * dij_ry, prune_zero_projectors=prune_zero_projectors
    )
    eff_l_max = max((p.l for p in tight_projs), default=l_max)

    core_corr_flag = hdr.attrib.get("core_correction", "F").strip().upper()
    has_nlcc = core_corr_flag in ("T", "TRUE", "1", ".TRUE.")
    rho_core: np.ndarray | None = None
    nlcc_node = root.find("PP_NLCC")
    if has_nlcc:
        if nlcc_node is None:
            raise ValueError(f"UPF header specifies core_correction=T but <PP_NLCC> is missing: {upf_path}")
        rho_core = np.fromstring(nlcc_node.text or "", sep=" ", dtype=np.float64)
        if len(rho_core) != len(r_grid):
            raise ValueError(
                f"<PP_NLCC> length {len(rho_core)} mismatches radial mesh length {len(r_grid)} in {upf_path}"
            )
        if not np.any(rho_core > 0.0):
            has_nlcc = False
            rho_core = None

    rho_atom: np.ndarray | None = None
    rho_atom_node = root.find("PP_RHOATOM")
    if rho_atom_node is not None:
        raw_atom = np.fromstring(rho_atom_node.text or "", sep=" ", dtype=np.float64)
        if len(raw_atom) == len(r_grid):
            rho_atom = raw_atom

    meta = ONCVPSPMetadata(
        format="upf_v2",
        generator=generator,
        relativistic=relativistic,
        has_so=has_so,
        l_local=l_local,
        ecut_hint_ry=_extract_pseudodojo_hints(raw_text),
        n_pruned_zero_projectors=n_pruned,
    )

    # Convert UPF Rydberg energies (1 Ry = 0.5 Ha) to Hartree atomic units
    return NormConservingUPF(
        element=element,
        atomic_number=z_num,
        z_valence=z_val,
        functional=functional,
        l_max=eff_l_max,
        r_grid_bohr=r_grid,
        rab_bohr=rab,
        v_local_ha=0.5 * vloc_ry,
        projectors=tight_projs,
        dij_ha=dij_ha,
        has_nlcc=has_nlcc,
        rho_core_bohr3=rho_core,
        rho_atom_4pir2=rho_atom,
        metadata=meta,
        source_path=str(upf_path),
    )


def parse_oncvpsp_psp8(
    path: str | Path,
    *,
    prune_zero_projectors: bool = True,
    tail_pad_bohr: float = 14.0,
) -> NormConservingUPF:
    """Parse a native ONCVPSP / ABINIT / PseudoDojo `.psp8` (or `.psp8.gz`) pseudopotential file.

    Supports scalar-relativistic and fully-relativistic (extracting the scalar part and setting
    `metadata.has_so=True`) ONCVPSP `pspcod=8` files, including multi-projector channels up to
    arbitrary `l_max` (`s, p, d, f, ...`), `lloc=4` or `lloc<=lmax`, NLCC core charge (`fchrg>0`),
    and atomic valence density (`extension_switch >= 1`).

    The uniform radial grid is optionally extended to `tail_pad_bohr` with the exact asymptotic
    Coulomb tail `v_loc(r) = -Z_val / r` so Ewald short-range/long-range radial integrals match
    long-grid UPF v2.0.1 files to machine precision.
    """
    psp_path = Path(path)
    raw_text = _read_text_maybe_gzip(psp_path)
    lines = raw_text.splitlines()
    if len(lines) < 7:
        raise ValueError(f"Truncated ONCVPSP .psp8 file: {psp_path}")

    title = lines[0].strip()
    l2 = lines[1].split()
    l3 = lines[2].split()
    l4 = lines[3].split()
    l5 = lines[4].split()
    l6 = lines[5].split()

    z_atom = int(round(float(l2[0])))
    if z_atom not in _Z_TO_ELEMENT:
        raise ValueError(f"Unsupported atomic number zatom={z_atom} in {psp_path}")
    element = _Z_TO_ELEMENT[z_atom]
    z_val = float(l2[1])

    pspcod = int(l3[0])
    if pspcod != 8:
        raise ValueError(f"Expected ABINIT/ONCVPSP pspcod=8, got pspcod={pspcod} in {psp_path}")
    pspxc = int(l3[1])
    functional = _PSP8_XC_MAP.get(pspxc, f"XC_{pspxc}")
    l_max = int(l3[2])
    l_local = int(l3[3])
    mmax = int(l3[4])

    fchrg = float(l4[1])
    nproj_per_l = [int(tok) for tok in l5[:5]]
    ext_sw = int(l6[0])
    has_so = ext_sw in (2, 3)

    cursor = 6
    nprojso_per_l: list[int] = [0, 0, 0, 0, 0]
    if has_so:
        # Fully-relativistic psp8 has an extra line listing nprojso for l=1..l_max
        so_toks = lines[cursor].split()
        for idx, tok in enumerate(so_toks):
            if idx + 1 < len(nprojso_per_l):
                nprojso_per_l[idx + 1] = int(tok)
        cursor += 1

    r_grid: np.ndarray | None = None
    v_local_ha: np.ndarray | None = None
    raw_projectors: list[tuple[int, float, np.ndarray]] = []

    def _read_table(start_line: int, n_rows: int, n_cols: int) -> tuple[np.ndarray, int]:
        if start_line + n_rows > len(lines):
            raise ValueError(f"Unexpected EOF at line {start_line + 1} in {psp_path}")
        block_str = " ".join(lines[start_line : start_line + n_rows])
        arr = np.fromstring(block_str, sep=" ", dtype=np.float64)
        if arr.size != n_rows * n_cols:
            raise ValueError(
                f"Malformed psp8 data block at line {start_line + 1} in {psp_path}: "
                f"expected {n_rows}x{n_cols} floats, got {arr.size}"
            )
        return arr.reshape(n_rows, n_cols), start_line + n_rows

    # Read scalar nonlocal blocks (l = 0..l_max) and local potential block (l == l_local)
    for l_ch in range(l_max + 1):
        n_p = nproj_per_l[l_ch] if l_ch < len(nproj_per_l) else 0
        if l_ch == l_local:
            hdr_toks = lines[cursor].split()
            if int(hdr_toks[0]) != l_ch:
                raise ValueError(f"Expected local block l={l_ch} at line {cursor + 1} in {psp_path}")
            cursor += 1
            tbl, cursor = _read_table(cursor, mmax, 3)
            r_grid = tbl[:, 1].copy()
            v_local_ha = tbl[:, 2].copy()
        elif n_p > 0:
            hdr_toks = lines[cursor].split()
            if int(hdr_toks[0]) != l_ch:
                raise ValueError(f"Expected projector block l={l_ch} at line {cursor + 1} in {psp_path}")
            ekbs = [float(x) for x in hdr_toks[1 : 1 + n_p]]
            cursor += 1
            tbl, cursor = _read_table(cursor, mmax, 2 + n_p)
            if r_grid is None:
                r_grid = tbl[:, 1].copy()
            for p_i in range(n_p):
                raw_projectors.append((l_ch, ekbs[p_i], tbl[:, 2 + p_i].copy()))

    # When l_local > l_max (standard ONCVPSP lloc = 4), local potential follows the nonlocal blocks
    if v_local_ha is None:
        hdr_toks = lines[cursor].split()
        if int(hdr_toks[0]) != l_local:
            raise ValueError(
                f"Expected local potential header l={l_local} at line {cursor + 1} in {psp_path}, "
                f"got {hdr_toks!r}"
            )
        cursor += 1
        tbl, cursor = _read_table(cursor, mmax, 3)
        if r_grid is None:
            r_grid = tbl[:, 1].copy()
        v_local_ha = tbl[:, 2].copy()

    # Skip optional spin-orbit projector blocks if present (extension_switch in {2, 3})
    if has_so:
        for l_ch in range(1, l_max + 1):
            n_so = nprojso_per_l[l_ch] if l_ch < len(nprojso_per_l) else 0
            if n_so > 0:
                cursor += 1  # l_ch ekb_so...
                _, cursor = _read_table(cursor, mmax, 2 + n_so)

    assert r_grid is not None and v_local_ha is not None
    dr = float(r_grid[1] - r_grid[0]) if mmax > 1 else 0.01

    # Optional NLCC core charge block (fchrg > 0): ABINIT stores 4*pi*rho_core(r) + 4 derivatives (7 cols)
    has_nlcc = False
    rho_core: np.ndarray | None = None
    if fchrg > 0.0 and cursor + mmax <= len(lines):
        first_cols = len(lines[cursor].split())
        tbl_c, cursor = _read_table(cursor, mmax, first_cols)
        rho_core_raw = tbl_c[:, 2] / (4.0 * math.pi)
        if np.any(rho_core_raw > 0.0):
            has_nlcc = True
            rho_core = rho_core_raw

    # Optional atomic valence density block (extension_switch >= 1): col3 is 4*pi*rho_atom(r)
    rho_atom_4pir2: np.ndarray | None = None
    if ext_sw >= 1 and cursor + mmax <= len(lines):
        first_cols = len(lines[cursor].split())
        if first_cols >= 3 and lines[cursor].split()[0] == "1":
            tbl_a, cursor = _read_table(cursor, mmax, first_cols)
            rho_atom_4pir2 = (r_grid**2) * tbl_a[:, 2]

    # Pad uniform radial grid to >= tail_pad_bohr with exact -Z_val/r tail for accurate Ewald SR/LR integrals
    n_orig = len(r_grid)
    if tail_pad_bohr > float(r_grid[-1]) + 0.5 * dr:
        n_extra = int(math.ceil((float(tail_pad_bohr) - float(r_grid[-1])) / dr))
        r_extra = float(r_grid[-1]) + dr * np.arange(1, n_extra + 1, dtype=np.float64)
        r_full = np.concatenate([r_grid, r_extra])
        v_full = np.concatenate([v_local_ha, -z_val / r_extra])
        if rho_core is not None:
            rho_core = np.concatenate([rho_core, np.zeros(n_extra, dtype=np.float64)])
        if rho_atom_4pir2 is not None:
            rho_atom_4pir2 = np.concatenate([rho_atom_4pir2, np.zeros(n_extra, dtype=np.float64)])
    else:
        n_extra = 0
        r_full = r_grid
        v_full = v_local_ha

    rab_full = np.full(len(r_full), dr, dtype=np.float64)

    n_proj = len(raw_projectors)
    dij_ha = np.zeros((n_proj, n_proj), dtype=np.float64)
    proj_list: list[KBProjectorRadial] = []
    for p_i, (l_ch, ekb_ha, r_beta) in enumerate(raw_projectors):
        dij_ha[p_i, p_i] = ekb_ha
        rb_full = np.concatenate([r_beta, np.zeros(n_extra, dtype=np.float64)]) if n_extra > 0 else r_beta
        proj_list.append(KBProjectorRadial(l=l_ch, r_beta=rb_full, cutoff_index=n_orig))

    tight_projs, dij_tight, n_pruned = _prune_and_tighten_projectors(
        proj_list, dij_ha, prune_zero_projectors=prune_zero_projectors
    )
    eff_l_max = max((p.l for p in tight_projs), default=l_max)

    meta = ONCVPSPMetadata(
        format="psp8",
        generator=title,
        relativistic="full" if has_so else "scalar",
        has_so=has_so,
        l_local=l_local,
        ecut_hint_ry=_extract_pseudodojo_hints(raw_text),
        n_pruned_zero_projectors=n_pruned,
    )

    return NormConservingUPF(
        element=element,
        atomic_number=z_atom,
        z_valence=z_val,
        functional=functional,
        l_max=eff_l_max,
        r_grid_bohr=r_full,
        rab_bohr=rab_full,
        v_local_ha=v_full,
        projectors=tight_projs,
        dij_ha=dij_tight,
        has_nlcc=has_nlcc,
        rho_core_bohr3=rho_core,
        rho_atom_4pir2=rho_atom_4pir2,
        metadata=meta,
        source_path=str(psp_path),
    )


def parse_openmx_vps(
    path: str | Path,
    *,
    dr_bohr: float = 0.010,
    rmax_bohr: float = 15.0,
    prune_zero_projectors: bool = True,
) -> NormConservingUPF:
    """Parse an OpenMX norm-conserving pseudopotential (`.vps` or `.vps.gz`) into `NormConservingUPF`.

    Supports ADPACK 1.2–1.7+ OpenMX `.vps` files (including PBE19 MBK/TM scalar- and
    `j`-dependent pseudopotentials with optional partial core correction `<density.PCC>`).
    For `j`-dependent relativistic `.vps` files (`j.dependent.pseudo.potentials on`), applies the
    exact OpenMX scalar-relativistic `j`-degeneracy average `((l+1)*X_+ + l*X_-) / (2*l+1)` to
    both `<project.energies>` and `<Pseudo.Potentials>` radial projectors, then resamples onto a
    fine uniform radial grid (`dr = 0.010 Bohr`) via `CubicSpline` in `x = ln(r)` to eliminate
    logarithmic-grid aliasing in reciprocal-space form factors and Hankel transforms.
    """
    vps_path = Path(path)
    text = _read_text_maybe_gzip(vps_path)

    m_z = re.search(r"^\s*AtomSpecies\s+([0-9]+(?:\.[0-9]+)?)", text, re.M)
    if m_z is None:
        raise ValueError(f"Could not find `AtomSpecies` in OpenMX VPS file {vps_path}.")
    z_num = int(round(float(m_z.group(1))))
    if z_num not in _Z_TO_ELEMENT:
        raise ValueError(f"Unknown atomic number Z={z_num} in OpenMX VPS file {vps_path}.")
    element = _Z_TO_ELEMENT[z_num]

    m_zv = re.search(r"^\s*valence\.electron\s+([0-9]+(?:\.[0-9]+)?)", text, re.M)
    if m_zv is None:
        raise ValueError(f"Could not find `valence.electron` in OpenMX VPS file {vps_path}.")
    z_val = float(m_zv.group(1))

    m_xc = re.search(r"^\s*xc\.type\s+(\S+)", text, re.M)
    xc_raw = m_xc.group(1).strip().upper() if m_xc is not None else "GGA"
    functional = "LDA" if xc_raw.startswith(("LDA", "CA", "PZ", "PW")) else "PBE"

    m_jdep = re.search(r"^\s*j\.dependent\.pseudo\.potentials\s+(\S+)", text, re.M | re.I)
    j_dependent = bool(m_jdep is not None and m_jdep.group(1).strip().lower() in ("on", "yes", "true", "1"))

    m_pcc_flag = re.search(r"^\s*charge\.pcc\.calc\s+(\S+)", text, re.M | re.I)
    pcc_enabled = bool(
        m_pcc_flag is not None and m_pcc_flag.group(1).strip().lower() in ("on", "yes", "true", "1")
    )

    m_pe = re.search(r"<project\.energies(.*?)project\.energies>", text, re.S)
    if m_pe is None:
        raise ValueError(f"Could not find `<project.energies>` block in OpenMX VPS file {vps_path}.")
    pe_lines = [ln.strip() for ln in m_pe.group(1).strip().splitlines() if ln.strip()]
    n_proj = int(pe_lines[0].split()[0])
    proj_ls: list[int] = []
    proj_ekb_ha: list[float] = []
    for ln in pe_lines[1 : 1 + n_proj]:
        cols = ln.split()
        l_val = int(cols[0])
        if j_dependent and len(cols) >= 3:
            e_avg = ((l_val + 1.0) * float(cols[1]) + float(l_val) * float(cols[2])) / (2.0 * l_val + 1.0)
        else:
            e_avg = float(cols[1])
        proj_ls.append(l_val)
        proj_ekb_ha.append(e_avg)

    m_pp = re.search(r"<Pseudo\.Potentials(.*?)Pseudo\.Potentials>", text, re.S)
    if m_pp is None:
        raise ValueError(f"Could not find `<Pseudo.Potentials>` block in OpenMX VPS file {vps_path}.")
    pp_rows = [
        [float(v) for v in ln.split()]
        for ln in m_pp.group(1).strip().splitlines()
        if ln.strip()
    ]
    pp_arr = np.asarray(pp_rows, dtype=np.float64)
    if pp_arr.ndim != 2 or pp_arr.shape[1] < 3:
        raise ValueError(f"Malformed `<Pseudo.Potentials>` table in {vps_path}: shape={pp_arr.shape}.")

    x_raw = pp_arr[:, 0]
    r_raw = pp_arr[:, 1]
    v_core_raw = pp_arr[:, 2]  # Local potential V_loc(r) directly in Hartree
    x_min = float(x_raw[0])
    r_min = float(r_raw[0])
    r_max_raw = float(r_raw[-1])

    vnl_raw_list: list[np.ndarray] = []
    expected_j_cols = 3 + 2 * n_proj
    use_j_cols = j_dependent and pp_arr.shape[1] >= expected_j_cols
    for p_i, l_val in enumerate(proj_ls):
        if use_j_cols:
            vp = pp_arr[:, 3 + 2 * p_i]
            vm = pp_arr[:, 3 + 2 * p_i + 1]
            vnl_avg = ((l_val + 1.0) * vp + float(l_val) * vm) / (2.0 * l_val + 1.0)
        else:
            vnl_avg = pp_arr[:, 3 + p_i]
        vnl_raw_list.append(vnl_avg)

    pcc_x: np.ndarray | None = None
    pcc_r: np.ndarray | None = None
    pcc_raw: np.ndarray | None = None
    m_pcc = re.search(r"<density\.PCC(.*?)density\.PCC>", text, re.S)
    if pcc_enabled and m_pcc is not None:
        pcc_rows = [
            [float(v) for v in ln.split()]
            for ln in m_pcc.group(1).strip().splitlines()
            if ln.strip()
        ]
        if pcc_rows:
            pcc_arr = np.asarray(pcc_rows, dtype=np.float64)
            pcc_x = pcc_arr[:, 0]
            pcc_r = pcc_arr[:, 1]
            pcc_raw = pcc_arr[:, 2]

    # Determine tight uniform grid ceiling covering V_loc short-range tail, projectors, and PCC
    max_support = float(rmax_bohr)
    for vnl_arr in vnl_raw_list:
        nz = np.where(np.abs(vnl_arr) > 1.0e-14)[0]
        if len(nz) > 0:
            max_support = max(max_support, float(r_raw[nz[-1]]) + 1.0)
    if pcc_r is not None and pcc_raw is not None:
        nz_c = np.where(pcc_raw > 1.0e-15)[0]
        if len(nz_c) > 0:
            max_support = max(max_support, float(pcc_r[nz_c[-1]]) + 1.0)

    n_u = max(401, int(math.ceil(max_support / float(dr_bohr))) + 1)
    r_u = np.linspace(0.0, max_support, n_u, dtype=np.float64)
    dr_eff = float(r_u[1] - r_u[0])
    rab_u = np.full(n_u, dr_eff, dtype=np.float64)
    rab_u[0] = 0.5 * dr_eff
    rab_u[-1] = 0.5 * dr_eff

    in_log = (r_u >= r_min) & (r_u <= r_max_raw)
    beyond_log = r_u > r_max_raw
    x_u = np.where(in_log, np.log(np.maximum(r_u, r_min)), x_min)

    # Local potential V_loc(r) in Hartree
    spl_vloc = CubicSpline(x_raw, v_core_raw, extrapolate=False)
    v_local_ha = np.where(
        in_log,
        np.nan_to_num(spl_vloc(x_u), nan=0.0),
        np.where(beyond_log, -z_val / np.maximum(r_u, 1.0e-30), v_core_raw[0]),
    )

    # Nonlocal projectors r * beta_p(r) on uniform grid with tight support pruning
    kept_projs: list[KBProjectorRadial] = []
    kept_ekb: list[float] = []
    n_pruned = 0
    for l_val, ekb, vnl_arr in zip(proj_ls, proj_ekb_ha, vnl_raw_list, strict=True):
        vnl_peak = float(np.max(np.abs(vnl_arr)))
        rel_tol = max(1.0e-12, 1.0e-6 * vnl_peak)
        nz = np.where(np.abs(vnl_arr) > rel_tol)[0]
        if len(nz) == 0 or abs(ekb) <= 1.0e-15:
            if prune_zero_projectors:
                n_pruned += 1
                continue
            r_beta_u = np.zeros_like(r_u)
            cut_idx = 1
        else:
            r_sup = float(r_raw[min(int(nz[-1]) + 1, len(r_raw) - 1)])
            spl_vnl = CubicSpline(x_raw, vnl_arr, extrapolate=False)
            in_sup = (r_u >= r_min) & (r_u <= r_sup)
            vnl_u = np.where(
                in_sup,
                np.nan_to_num(spl_vnl(x_u), nan=0.0),
                np.where(r_u < r_min, vnl_arr[0] if l_val == 0 else 0.0, 0.0),
            )
            r_beta_u = r_u * vnl_u
            rb_peak = float(np.max(np.abs(r_beta_u)))
            nz_u = np.where(np.abs(r_beta_u) > max(1.0e-12, 1.0e-6 * rb_peak))[0]
            if len(nz_u) == 0 and prune_zero_projectors:
                n_pruned += 1
                continue
            cut_idx = int(nz_u[-1]) + 1 if len(nz_u) > 0 else 1
            r_beta_u[cut_idx:] = 0.0
        kept_projs.append(KBProjectorRadial(l=l_val, r_beta=r_beta_u, cutoff_index=cut_idx))
        kept_ekb.append(ekb)

    dij_ha = np.diag(np.asarray(kept_ekb, dtype=np.float64)) if kept_ekb else np.zeros((0, 0), dtype=np.float64)
    eff_l_max = max((p.l for p in kept_projs), default=0)

    # Optional partial core correction (PCC) density rho_core(r) in Bohr^{-3}
    has_nlcc = False
    rho_core: np.ndarray | None = None
    if pcc_x is not None and pcc_r is not None and pcc_raw is not None and float(np.max(pcc_raw)) > 1.0e-14:
        has_nlcc = True
        pcc_r_min = float(pcc_r[0])
        pcc_r_max = float(pcc_r[-1])
        in_pcc = (r_u >= pcc_r_min) & (r_u <= pcc_r_max)
        x_pcc_u = np.where(in_pcc, np.log(np.maximum(r_u, pcc_r_min)), float(pcc_x[0]))
        spl_pcc = CubicSpline(pcc_x, pcc_raw, extrapolate=False)
        rho_core = np.maximum(
            0.0,
            np.where(
                in_pcc,
                np.nan_to_num(spl_pcc(x_pcc_u), nan=0.0),
                np.where(r_u < pcc_r_min, pcc_raw[0], 0.0),
            ),
        )

    m_vtype = re.search(r"^\s*vps\.type\s+(\S+)", text, re.M)
    gen_tag = f"OpenMX-ADPACK ({m_vtype.group(1)})" if m_vtype is not None else "OpenMX-ADPACK"
    meta = ONCVPSPMetadata(
        format="openmx_vps",
        generator=gen_tag,
        relativistic="scalar" if j_dependent else "nonrel",
        has_so=False,
        l_local=-1,
        ecut_hint_ry=None,
        n_pruned_zero_projectors=n_pruned,
    )

    return NormConservingUPF(
        element=element,
        atomic_number=z_num,
        z_valence=z_val,
        functional=functional,
        l_max=eff_l_max,
        r_grid_bohr=r_u,
        rab_bohr=rab_u,
        v_local_ha=v_local_ha,
        projectors=tuple(kept_projs),
        dij_ha=dij_ha,
        has_nlcc=has_nlcc,
        rho_core_bohr3=rho_core,
        rho_atom_4pir2=None,
        metadata=meta,
        source_path=str(vps_path),
    )


def parse_openmx_pao_as_nao(
    pao_path: str | Path,
    pao_spec: str | object,
    *,
    dr_bohr: float = 0.015,
    ecut_ry: float = 200.0,
) -> NumericalOrbitalBasis:
    """Parse an OpenMX `.pao` file into a uniform-grid `NumericalOrbitalBasis` for pure-JAX DFT/AD."""
    from generative_h.io.openmx import parse_openmx_pao_file

    pao = parse_openmx_pao_file(pao_path, pao_spec)  # type: ignore[arg-type]
    entry = pao.entry
    n_r = max(201, int(math.ceil(pao.rcut_bohr / float(dr_bohr))) + 1)
    r_u = np.linspace(0.0, pao.rcut_bohr, n_r, dtype=np.float64)
    dr_eff = float(r_u[1] - r_u[0])
    x_min = float(pao.x_grid[0])
    r_min = float(pao.r_grid_bohr[0])
    in_log = r_u >= r_min
    x_u = np.where(in_log, np.log(np.maximum(r_u, r_min)), x_min)

    shells: list[OrbitalShellRadial] = []
    used_zeta: dict[int, int] = {}
    for l_val, rad in zip(entry.shells, pao.radial_shells, strict=True):
        z_idx = used_zeta.get(l_val, 0)
        used_zeta[l_val] = z_idx + 1
        spl = CubicSpline(pao.x_grid, rad, extrapolate=False)
        vals = np.where(in_log, np.nan_to_num(spl(x_u), nan=0.0), rad[0] if l_val == 0 else 0.0)
        shells.append(OrbitalShellRadial(l=int(l_val), zeta=z_idx, values=np.ascontiguousarray(vals, dtype=np.float64)))

    return NumericalOrbitalBasis(
        element=entry.symbol,
        atomic_number=int(entry.atomic_number),
        ecut_ry=float(ecut_ry),
        rcut_bohr=float(pao.rcut_bohr),
        dr_bohr=dr_eff,
        r_grid_bohr=r_u,
        shells=tuple(shells),
        source_path=str(pao.source_path),
    )


def _parse_openmx_pao_valence_density_4pir2(
    pao_path: str | Path,
    r_grid_bohr: np.ndarray,
    z_valence: float,
) -> np.ndarray | None:
    """Extract normalized `4 * pi * r^2 * rho_atom(r)` from an OpenMX `.pao` file if present."""
    text = Path(pao_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<valence\.charge\.density(.*?)valence\.charge\.density>", text, re.S)
    if m is None:
        return None
    rows = [[float(v) for v in ln.split()] for ln in m.group(1).strip().splitlines() if ln.strip()]
    if len(rows) < 4:
        return None
    arr = np.asarray(rows, dtype=np.float64)
    x_raw, r_raw, rho_raw = arr[:, 0], arr[:, 1], arr[:, 2]
    r_min, r_max = float(r_raw[0]), float(r_raw[-1])
    in_log = (r_grid_bohr >= r_min) & (r_grid_bohr <= r_max)
    x_u = np.where(in_log, np.log(np.maximum(r_grid_bohr, r_min)), float(x_raw[0]))
    spl = CubicSpline(x_raw, rho_raw, extrapolate=False)
    rho_u = np.maximum(
        0.0,
        np.where(in_log, np.nan_to_num(spl(x_u), nan=0.0), np.where(r_grid_bohr < r_min, rho_raw[0], 0.0)),
    )
    rho4pi = 4.0 * math.pi * (r_grid_bohr**2) * rho_u
    q = float(np.trapezoid(rho4pi, r_grid_bohr))
    if q > 1.0e-8:
        rho4pi = rho4pi * (float(z_valence) / q)
    return rho4pi


def _pseudopotential_format(path: Path) -> str | None:
    """Detect supported norm-conserving pseudopotential format from filename suffixes."""
    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        return None
    if suffixes[-1] == ".gz" and len(suffixes) >= 2:
        core = suffixes[-2]
    else:
        core = suffixes[-1]
    if core == ".upf":
        return "upf_v2"
    if core == ".psp8":
        return "psp8"
    if core == ".vps":
        return "openmx_vps"
    return None


def parse_pseudopotential(
    path: str | Path,
    *,
    prune_zero_projectors: bool = True,
) -> NormConservingUPF:
    """Auto-dispatch parser for UPF v2.0.1 (`.upf`), ONCVPSP (`.psp8`), and OpenMX (`.vps`)."""
    pp_path = Path(path)
    fmt = _pseudopotential_format(pp_path)
    if fmt == "upf_v2":
        return parse_upf_v2(pp_path, prune_zero_projectors=prune_zero_projectors)
    if fmt == "psp8":
        return parse_oncvpsp_psp8(pp_path, prune_zero_projectors=prune_zero_projectors)
    if fmt == "openmx_vps":
        return parse_openmx_vps(pp_path, prune_zero_projectors=prune_zero_projectors)
    raise ValueError(
        f"Unsupported pseudopotential extension for {pp_path}; expected .upf/.psp8/.vps (optionally .gz)."
    )


class PPOrbMismatchError(ValueError):
    """Raised when a pseudopotential (`.upf`/`.psp8`) and NAO orbital (`.orb`) pair are incompatible."""


@dataclass(frozen=True)
class PPOrbCompatibilityReport:
    """First-principles isolated-atom radial variational diagnostic for a `(basis, upf)` pair."""

    element: str
    atomic_number: int
    s_shell_err_ev: float
    max_occ_err_ev: float
    err_per_electron_ev: float
    shell_errors_ev: tuple[tuple[int, float, float], ...]  # (l, occ, dE_ev)


_PP_ORB_COMPAT_CACHE: dict[tuple, PPOrbCompatibilityReport] = {}


def _pp_orb_content_fingerprint(basis: NumericalOrbitalBasis, upf: NormConservingUPF) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{basis.atomic_number}:{upf.atomic_number}:{upf.z_valence:.6f}:{basis.rcut_bohr:.6f}".encode())
    h.update(np.ascontiguousarray(basis.r_grid_bohr, dtype=np.float64).tobytes())
    for sh in basis.shells:
        h.update(f"s{sh.l},{sh.zeta}".encode())
        h.update(np.ascontiguousarray(sh.values, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(upf.r_grid_bohr, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(upf.v_local_ha, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(upf.dij_ha, dtype=np.float64).tobytes())
    for p in upf.projectors:
        h.update(f"p{p.l}".encode())
        h.update(np.ascontiguousarray(p.r_beta, dtype=np.float64).tobytes())
    if upf.rho_core_bohr3 is not None:
        h.update(np.ascontiguousarray(upf.rho_core_bohr3, dtype=np.float64).tobytes())
    if upf.rho_atom_4pir2 is not None:
        h.update(np.ascontiguousarray(upf.rho_atom_4pir2, dtype=np.float64).tobytes())
    return h.digest()


def validate_pp_orb_pair(
    basis: NumericalOrbitalBasis,
    upf: NormConservingUPF,
    *,
    max_s_err_ev: float = 0.05,
    max_occ_err_ev: float = 0.35,
    max_err_per_e_ev: float = 0.15,
) -> PPOrbCompatibilityReport:
    """Strictly verify that an ABACUS `.orb` radial basis matches a norm-conserving pseudopotential.

    Numerical atomic orbitals encode core-region pseudo-wavefunction shapes tailored to the exact
    pseudopotential (`V_loc(r)`, KB projectors `D_ij`, `r_c`, NLCC) they were generated from.
    Pairing an `.orb` from one PP family/version with a different PP (e.g., PseudoDojo `v0.4` `.orb`
    with `v0.5` `.upf`/`.psp8`, or `SG15` with `PseudoDojo`) creates large variational core errors
    (`> 1 eV/atom`) and systematic phonon/stress softening.

    Performs two checks:
      1. Structural invariants: identical element/Z, `basis.lmax >= upf.l_max`, and sufficient
         orbital electron capacity `>= z_valence`.
      2. First-principles 4th-order 1D confined isolated-atom radial Kohn-Sham variational test
         comparing exact grid eigenvalues vs NAO subspace eigenvalues across all occupied shells.

    Raises `PPOrbMismatchError` (subclass of `ValueError`) if any invariant or threshold fails.
    """
    orb_label = basis.source_path or f"{basis.element}({basis.rcut_bohr:g}au,{basis.shell_ls})"
    pp_label = upf.source_path or f"{upf.element}(Z_val={upf.z_valence:g},lmax={upf.l_max})"

    if int(basis.atomic_number) != int(upf.atomic_number) or basis.element != upf.element:
        raise PPOrbMismatchError(
            f"Element mismatch between orbital [{orb_label}: {basis.element}, Z={basis.atomic_number}] "
            f"and pseudopotential [{pp_label}: {upf.element}, Z={upf.atomic_number}]."
        )

    is_openmx_vps = upf.metadata is not None and upf.metadata.format == "openmx_vps"
    if (not is_openmx_vps) and int(basis.lmax) < int(upf.l_max):
        raise PPOrbMismatchError(
            f"Angular-momentum mismatch for {basis.element} (Z={basis.atomic_number}): "
            f"pseudopotential [{pp_label}] has nonlocal projector up to l_max={upf.l_max}, "
            f"but orbital [{orb_label}] only reaches lmax={basis.lmax}."
        )

    elec_cap = sum(2.0 * (2 * s.l + 1) for s in basis.shells)
    if elec_cap + 1.0e-9 < float(upf.z_valence):
        raise PPOrbMismatchError(
            f"Valence capacity mismatch for {basis.element} (Z={basis.atomic_number}): "
            f"pseudopotential [{pp_label}] requires Z_val={upf.z_valence:g} electrons, "
            f"but orbital [{orb_label}] holds at most {elec_cap:g} electrons."
        )

    cache_key = (
        _pp_orb_content_fingerprint(basis, upf),
        round(float(max_s_err_ev), 6),
        round(float(max_occ_err_ev), 6),
        round(float(max_err_per_e_ev), 6),
    )
    cached = _PP_ORB_COMPAT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    r_orb = basis.r_grid_bohr
    step = 2 if len(r_orb) > 650 else 1
    r = r_orb[step:-1:step]
    if len(r) < 16:
        raise PPOrbMismatchError(
            f"Radial grid too coarse ({len(r_orb)} pts) in orbital [{orb_label}] for compatibility check."
        )
    dr = float(r[1] - r[0])
    n = len(r)

    vloc = np.interp(r, upf.r_grid_bohr, upf.v_local_ha)
    if upf.rho_atom_4pir2 is not None and float(np.max(upf.rho_atom_4pir2)) > 0.0:
        rho4pi = np.interp(r, upf.r_grid_bohr, upf.rho_atom_4pir2, right=0.0)
        q_in = float(np.trapezoid(rho4pi, r))
        if q_in > 1.0e-6:
            rho4pi = rho4pi * (float(upf.z_valence) / q_in)
        q_enc = np.cumsum(rho4pi) * dr - 0.5 * rho4pi * dr
        tail_int = np.cumsum((rho4pi / r)[::-1])[::-1] * dr - 0.5 * (rho4pi / r) * dr
        vh = q_enc / r + tail_int
        rho_val = rho4pi / (4.0 * math.pi * r * r)
    else:
        vh = np.zeros_like(r)
        rho_val = np.zeros_like(r)

    rho_c = (
        np.interp(r, upf.r_grid_bohr, upf.rho_core_bohr3, right=0.0)
        if (upf.has_nlcc and upf.rho_core_bohr3 is not None)
        else np.zeros_like(r)
    )
    rho_tot = np.maximum(rho_val + rho_c, 1.0e-18)
    rs = (3.0 / (4.0 * math.pi * rho_tot)) ** (1.0 / 3.0)
    vx = -((3.0 / math.pi) * rho_tot) ** (1.0 / 3.0)
    vc = np.where(
        rs >= 1.0,
        -0.1423
        * (1.0 + (7.0 / 6.0) * 1.0529 * np.sqrt(rs) + (4.0 / 3.0) * 0.3334 * rs)
        / (1.0 + 1.0529 * np.sqrt(rs) + 0.3334 * rs) ** 2,
        0.0311 * np.log(rs)
        - 0.0480
        - 0.0311 / 3.0
        + (2.0 / 3.0) * 0.0020 * rs * np.log(rs)
        + (2.0 * (-0.0116) - 0.0020) * rs / 3.0,
    )
    v_eff = vloc + vh + vx + vc

    # 4th-order finite-difference radial kinetic operator -0.5 d^2/dr^2 on u(r) = r*R(r)
    t_mat = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n)
    t_mat[idx, idx] = 1.25 / (dr * dr)
    t_mat[idx[:-1], idx[1:]] = t_mat[idx[1:], idx[:-1]] = (-2.0 / 3.0) / (dr * dr)
    t_mat[idx[:-2], idx[2:]] = t_mat[idx[2:], idx[:-2]] = (1.0 / 24.0) / (dr * dr)
    t_mat[0, :3] = [1.0 / (dr * dr), -0.5 / (dr * dr), 0.0]
    t_mat[n - 1, n - 3 :] = [0.0, -0.5 / (dr * dr), 1.0 / (dr * dr)]
    t_mat = 0.5 * (t_mat + t_mat.T)

    cand_states: list[tuple[float, int, int, float]] = []
    for l_ch in range(min(int(basis.lmax), 3) + 1):
        sh_l = [s for s in basis.shells if s.l == l_ch]
        if not sh_l:
            continue
        h_l = t_mat.copy()
        h_l[idx, idx] += 0.5 * l_ch * (l_ch + 1) / (r * r) + v_eff
        p_idx = [i for i, p in enumerate(upf.projectors) if p.l == l_ch]
        if p_idx:
            betas = np.stack(
                [np.interp(r, upf.r_grid_bohr, upf.projectors[i].r_beta, right=0.0) for i in p_idx],
                axis=1,
            )
            h_l += (betas @ upf.dij_ha[np.ix_(p_idx, p_idx)] @ betas.T) * dr
        ev_grid = eigh(h_l, eigvals_only=True)
        u_nao = np.stack(
            [r * np.interp(r, r_orb, s.values) * math.sqrt(dr) for s in sh_l], axis=1
        )
        s_nao = u_nao.T @ u_nao
        h_nao = u_nao.T @ h_l @ u_nao
        ev_nao = eigh(h_nao, s_nao, eigvals_only=True)
        if is_openmx_vps and len(ev_nao) > 0:
            # Some OpenMX MBK VPS files with `ghost.check off` (e.g. Na_PBE19) have deep unphysical
            # radial FD ghost eigenvalues well below the lowest physical PAO state; skip those.
            phys_grid = ev_grid[ev_grid >= float(ev_nao[0]) - 0.5]
            if len(phys_grid) >= len(sh_l):
                ev_grid = phys_grid
        for m_i in range(len(sh_l)):
            de_ev = float((ev_nao[m_i] - ev_grid[m_i]) * HARTREE_TO_EV)
            cand_states.append((float(ev_grid[m_i]), l_ch, m_i, de_ev))

    cand_states.sort(key=lambda x: x[0])
    rem = float(upf.z_valence)
    s_err_ev: float | None = None
    max_occ_ev = 0.0
    tot_err_ev = 0.0
    shell_errs: list[tuple[int, float, float]] = []
    for _eg, l_ch, m_i, de_ev in cand_states:
        if rem <= 1.0e-9:
            break
        occ = min(rem, 2.0 * (2 * l_ch + 1))
        if l_ch == 0 and m_i == 0 and s_err_ev is None:
            s_err_ev = de_ev
        max_occ_ev = max(max_occ_ev, de_ev)
        tot_err_ev += occ * de_ev
        shell_errs.append((l_ch, occ, de_ev))
        rem -= occ

    s_val = 0.0 if s_err_ev is None else float(s_err_ev)
    per_e = tot_err_ev / max(float(upf.z_valence), 1.0)
    report = PPOrbCompatibilityReport(
        element=basis.element,
        atomic_number=int(basis.atomic_number),
        s_shell_err_ev=s_val,
        max_occ_err_ev=max_occ_ev,
        err_per_electron_ev=per_e,
        shell_errors_ev=tuple(shell_errs),
    )

    eff_max_s = max(float(max_s_err_ev), 0.25) if is_openmx_vps else float(max_s_err_ev)
    reasons: list[str] = []
    if s_val > eff_max_s:
        reasons.append(f"s-channel core error dE(l=0)={s_val:+.3f} eV > {eff_max_s:.3f} eV")
    if max_occ_ev > max_occ_err_ev:
        reasons.append(f"max occupied shell error={max_occ_ev:+.3f} eV > {max_occ_err_ev:.3f} eV")
    if per_e > max_err_per_e_ev:
        reasons.append(f"variational error/electron={per_e:+.3f} eV/e > {max_err_per_e_ev:.3f} eV/e")

    if reasons:
        shell_str = ", ".join(f"l={l}(occ={o:g}):{de:+.3f}eV" for l, o, de in shell_errs)
        gen_str = f", generator={upf.metadata.generator!r}" if (upf.metadata and upf.metadata.generator) else ""
        raise PPOrbMismatchError(
            f"Pseudopotential/orbital mismatch detected for {basis.element} (Z={basis.atomic_number})!\n"
            f"  Orbital:         {orb_label}\n"
            f"  Pseudopotential: {pp_label}{gen_str}\n"
            f"  Failed checks:   {'; '.join(reasons)}\n"
            f"  Occupied shells: {shell_str}\n"
            f"Each ABACUS `.orb` radial basis must match the exact pseudopotential family/version "
            f"it was generated for (e.g., SG15_v1.0 `.upf` with SG15_v1.0 `.orb`, or PseudoDojo v0.4 "
            f"with Dojo-NC-SR `.orb`). Mixing versions (such as v0.4 `.orb` with v0.5 `.upf`/`.psp8`) "
            f"introduces severe core variational and phonon errors."
        )

    _PP_ORB_COMPAT_CACHE[cache_key] = report
    return report


def validate_pp_orb_maps(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    species: Sequence[int] | None = None,
    max_s_err_ev: float = 0.05,
    max_occ_err_ev: float = 0.35,
    max_err_per_e_ev: float = 0.15,
) -> dict[int, PPOrbCompatibilityReport]:
    """Validate every `(basis_map[Z], upf_map[Z])` pair for `species` (or all shared `Z`)."""
    zs = sorted(set(basis_map.keys()) & set(upf_map.keys())) if species is None else sorted({int(z) for z in species})
    reports: dict[int, PPOrbCompatibilityReport] = {}
    for z in zs:
        if z not in basis_map or z not in upf_map:
            raise FileNotFoundError(
                f"Incomplete PP/ORB maps for Z={z}: in basis_map={z in basis_map}, in upf_map={z in upf_map}."
            )
        reports[z] = validate_pp_orb_pair(
            basis_map[z],
            upf_map[z],
            max_s_err_ev=max_s_err_ev,
            max_occ_err_ev=max_occ_err_ev,
            max_err_per_e_ev=max_err_per_e_ev,
        )
    return reports


def discover_pp_orb_maps(
    pp_orb_dir: str | Path,
    *,
    required_species: Sequence[int] | None = None,
    verify_pp_orb_match: bool = True,
    pao_overrides: Mapping[int, str | object] | None = None,
) -> tuple[dict[int, NumericalOrbitalBasis], dict[int, NormConservingUPF]]:
    """Auto-discover orbital & pseudopotential assets in `pp_orb_dir` keyed by atomic number `Z`.

    Supports both:
      - ABACUS `.orb` + UPF/PSP8 (`.upf`, `.psp8`, optionally `.gz`) directories, and
      - OpenMX `PAO/` + `VPS/` (`.pao` + `.vps`) directories (such as `DFT_DATA19`).

    When `verify_pp_orb_match=True` (default), strictly validates that every discovered orbital
    matches its element's pseudopotential via `validate_pp_orb_maps`, raising `PPOrbMismatchError`
    on any mismatched family/version pair.
    """
    root = Path(pp_orb_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Pseudopotential/orbital directory not found: {root}")

    basis_map: dict[int, NumericalOrbitalBasis] = {}
    upf_map: dict[int, NormConservingUPF] = {}
    req_set = None if required_species is None else {int(z) for z in required_species}

    orb_files = [p for p in sorted(root.rglob("*.orb")) if not p.name.startswith(".")]
    is_openmx_dir = (
        len(orb_files) == 0
        and (
            ((root / "PAO").is_dir() and (root / "VPS").is_dir())
            or (any(root.rglob("*.pao")) and any(root.rglob("*.vps")))
        )
    )

    if is_openmx_dir:
        from dataclasses import replace

        from generative_h.io.openmx import (
            _resolve_pao_file,
            openmx_vps_name,
            resolve_openmx_basis_entry,
        )

        if req_set is None:
            # Infer available species from `.vps` files present in the directory
            vps_dir = root / "VPS" if (root / "VPS").is_dir() else root
            inferred_z: set[int] = set()
            for vf in sorted(vps_dir.rglob("*.vps*")):
                if vf.name.startswith("."):
                    continue
                m_sym = re.match(r"^([A-Z][a-z]?)_", vf.name)
                if m_sym is not None and m_sym.group(1) in PERIODIC_TABLE:
                    inferred_z.add(int(PERIODIC_TABLE[m_sym.group(1)]))
            req_list = sorted(inferred_z)
        else:
            req_list = sorted(req_set)

        vps_dir = root / "VPS" if (root / "VPS").is_dir() else root
        for z in req_list:
            entry = resolve_openmx_basis_entry(z, pao_overrides)  # type: ignore[arg-type]
            pao_path = _resolve_pao_file(entry, root)
            vps_stem = openmx_vps_name(z, pao_overrides, data_path=root)  # type: ignore[arg-type]
            vps_cand = vps_dir / f"{vps_stem}.vps"
            if not vps_cand.is_file():
                vps_cand_gz = vps_dir / f"{vps_stem}.vps.gz"
                if vps_cand_gz.is_file():
                    vps_cand = vps_cand_gz
                else:
                    raise FileNotFoundError(
                        f"OpenMX VPS file `{vps_stem}.vps` for {entry.symbol} (Z={z}) not found in {vps_dir}."
                    )
            bas = parse_openmx_pao_as_nao(pao_path, entry)
            upf = parse_openmx_vps(vps_cand)
            rho4pi = _parse_openmx_pao_valence_density_4pir2(pao_path, upf.r_grid_bohr, upf.z_valence)
            if rho4pi is not None:
                upf = replace(upf, rho_atom_4pir2=rho4pi)
            basis_map[z] = bas
            upf_map[z] = upf

        if verify_pp_orb_match:
            validate_pp_orb_maps(basis_map, upf_map, species=req_list)
        return basis_map, upf_map

    for orb_file in orb_files:
        bas = parse_abacus_orb(orb_file)
        z = int(bas.atomic_number)
        if req_set is not None and z not in req_set:
            continue
        if z in basis_map:
            raise ValueError(
                f"Ambiguous multiple .orb files found for element {bas.element} (Z={z}) in {root}. "
                "Specify explicit --orb-paths or keep one .orb per element in --pp-orb-dir."
            )
        basis_map[z] = bas

    for pp_file in sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not p.name.startswith(".") and _pseudopotential_format(p) is not None
    ):
        upf = parse_pseudopotential(pp_file)
        z = int(upf.atomic_number)
        if req_set is not None and z not in req_set:
            continue
        if z in upf_map:
            raise ValueError(
                f"Ambiguous multiple pseudopotential files found for element {upf.element} (Z={z}) in {root}. "
                "Specify explicit --upf-paths or keep one .upf/.psp8/.vps per element in --pp-orb-dir."
            )
        upf_map[z] = upf

    if req_set is not None:
        missing_orb = sorted(req_set - set(basis_map.keys()))
        missing_upf = sorted(req_set - set(upf_map.keys()))
        if missing_orb or missing_upf:
            raise FileNotFoundError(
                f"Incomplete PP/ORB assets in {root}: missing .orb for Z={missing_orb}, "
                f"missing .upf/.psp8/.vps for Z={missing_upf}."
            )
    if verify_pp_orb_match:
        validate_pp_orb_maps(basis_map, upf_map, species=required_species)
    return basis_map, upf_map


def recommended_cutoff_angstrom(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF] | None = None,
    *,
    species: Sequence[int] | None = None,
    margin_angstrom: float = 0.25,
    include_vnl_support: bool = True,
) -> float:
    """Return a safe periodic graph cutoff in Angstroms.

    - Without `upf_map` (or `include_vnl_support=False`): returns `2 * max_i(r_orb_i) + margin`,
      which guarantees two-center overlap `S` and kinetic `T` matrices are untruncated.
    - With `upf_map` and `include_vnl_support=True`: returns
      `2 * (max_i(r_orb_i) + max_k(r_proj_k)) + margin`, which additionally guarantees
      three-center Kleinman-Bylander nonlocal potential `V_NL` matrix elements
      `sum_k <phi_i | beta_k> D_k <beta_k | phi_j>` are completely untruncated.
    """
    zs = list(basis_map.keys()) if species is None else [int(z) for z in species]
    if not zs:
        raise ValueError("Cannot compute recommended cutoff from an empty basis_map.")
    max_rcut_bohr = max(float(basis_map[int(z)].rcut_bohr) for z in zs)
    max_proj_bohr = 0.0
    if include_vnl_support and upf_map is not None:
        proj_vals = [float(upf_map[int(z)].max_projector_rcut_bohr) for z in zs if int(z) in upf_map]
        if proj_vals:
            max_proj_bohr = max(proj_vals)
    return float(round(2.0 * (max_rcut_bohr + max_proj_bohr) * BOHR_TO_ANGSTROM + float(margin_angstrom), 4))
