"""Parsers for ABACUS Numerical Atomic Orbital (`.orb`) and SG15/PseudoDojo/ONCVPSP
Norm-Conserving Pseudopotential (`.upf` v2.0.1, `.psp8`, and `.gz` compressed) files.
"""

from __future__ import annotations

import gzip
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from generative_h.io.abacus import BOHR_TO_ANGSTROM, PERIODIC_TABLE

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
    )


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
    return None


def parse_pseudopotential(
    path: str | Path,
    *,
    prune_zero_projectors: bool = True,
) -> NormConservingUPF:
    """Auto-dispatch parser for UPF v2.0.1 (`.upf`, `.upf.gz`) and ONCVPSP (`.psp8`, `.psp8.gz`)."""
    pp_path = Path(path)
    fmt = _pseudopotential_format(pp_path)
    if fmt == "upf_v2":
        return parse_upf_v2(pp_path, prune_zero_projectors=prune_zero_projectors)
    if fmt == "psp8":
        return parse_oncvpsp_psp8(pp_path, prune_zero_projectors=prune_zero_projectors)
    raise ValueError(
        f"Unsupported pseudopotential extension for {pp_path}; expected .upf/.upf.gz/.psp8/.psp8.gz."
    )


def discover_pp_orb_maps(
    pp_orb_dir: str | Path,
    *,
    required_species: Sequence[int] | None = None,
) -> tuple[dict[int, NumericalOrbitalBasis], dict[int, NormConservingUPF]]:
    """Auto-discover ABACUS `.orb` and UPF v2 `.upf` files in `pp_orb_dir` keyed by atomic number `Z`."""
    root = Path(pp_orb_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Pseudopotential/orbital directory not found: {root}")

    basis_map: dict[int, NumericalOrbitalBasis] = {}
    upf_map: dict[int, NormConservingUPF] = {}
    req_set = None if required_species is None else {int(z) for z in required_species}

    for orb_file in sorted(root.rglob("*.orb")):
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
        p for p in root.rglob("*") if p.is_file() and _pseudopotential_format(p) is not None
    ):
        upf = parse_pseudopotential(pp_file)
        z = int(upf.atomic_number)
        if req_set is not None and z not in req_set:
            continue
        if z in upf_map:
            raise ValueError(
                f"Ambiguous multiple pseudopotential files found for element {upf.element} (Z={z}) in {root}. "
                "Specify explicit --upf-paths or keep one .upf/.psp8 per element in --pp-orb-dir."
            )
        upf_map[z] = upf

    if req_set is not None:
        missing_orb = sorted(req_set - set(basis_map.keys()))
        missing_upf = sorted(req_set - set(upf_map.keys()))
        if missing_orb or missing_upf:
            raise FileNotFoundError(
                f"Incomplete PP/ORB assets in {root}: missing .orb for Z={missing_orb}, "
                f"missing .upf for Z={missing_upf}."
            )
    return basis_map, upf_map


def recommended_cutoff_angstrom(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    *,
    species: Sequence[int] | None = None,
    margin_angstrom: float = 0.25,
) -> float:
    """Return a safe periodic graph cutoff `>= 2 * max_i(rcut_i)` in Angstroms so `S` and `T` are untruncated."""
    zs = list(basis_map.keys()) if species is None else [int(z) for z in species]
    if not zs:
        raise ValueError("Cannot compute recommended cutoff from an empty basis_map.")
    max_rcut_bohr = max(float(basis_map[int(z)].rcut_bohr) for z in zs)
    return float(round(2.0 * max_rcut_bohr * BOHR_TO_ANGSTROM + float(margin_angstrom), 4))
