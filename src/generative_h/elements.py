"""Complete 118-element IUPAC periodic table (`Z = 1..118`), standard atomic masses (`amu`),
isotope/custom mass resolution, and CODATA physical constants for lattice dynamics & EPC.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Fundamental CODATA Physical Constants (aligned with io.abacus conversions)
# ---------------------------------------------------------------------------
EV_TO_JOULE: float = 1.602176634e-19
ANGSTROM_TO_METER: float = 1.0e-10
AMU_TO_KG: float = 1.66053906660e-27
HBAR_J_S: float = 1.054571817e-34
HBAR_EV_S: float = HBAR_J_S / EV_TO_JOULE  # 6.582119569e-16 eV*s
KB_EV_K: float = 8.617333262e-5  # Boltzmann constant in eV/K
KB_J_K: float = 1.380649e-23
AVOGADRO_MOL_INV: float = 6.02214076e23
SPEED_OF_LIGHT_CM_S: float = 2.99792458e10
EPSILON_0_E_V_ANG: float = 8.8541878128e-12 / EV_TO_JOULE * ANGSTROM_TO_METER  # e / (V * Angstrom)

# Phonon dynamical-matrix eigenvalue [eV / (Angstrom^2 * amu)] -> frequency conversions:
# omega [rad/s] = sqrt(eigval * EV_TO_JOULE / (ANGSTROM_TO_METER^2 * AMU_TO_KG))
# f [THz] = omega / (2 * pi * 1e12) = 15.6333023... * sqrt(eigval)
IFC_EIG_TO_RAD_S2: float = EV_TO_JOULE / (ANGSTROM_TO_METER * ANGSTROM_TO_METER * AMU_TO_KG)
IFC_TO_THZ: float = math.sqrt(IFC_EIG_TO_RAD_S2) / (2.0 * math.pi * 1.0e12)
THZ_TO_MEV: float = 2.0 * math.pi * 1.0e12 * HBAR_EV_S * 1.0e3  # 4.135667696 meV / THz
THZ_TO_EV: float = THZ_TO_MEV * 1.0e-3
THZ_TO_CM1: float = 1.0e12 / SPEED_OF_LIGHT_CM_S  # 33.3564095 cm^-1 / THz

# Zero-point nuclear displacement prefactor:
# hbar / (2 * M * omega) = (hbar^2 / (2 * amu)) / (M [amu] * (hbar * omega [eV])) in Angstrom^2
ZPD_PREFACTOR_EV_ANG2_AMU: float = (
    (HBAR_J_S * HBAR_J_S)
    / (2.0 * AMU_TO_KG * EV_TO_JOULE * ANGSTROM_TO_METER * ANGSTROM_TO_METER)
)  # ~0.0020900878 eV * Angstrom^2 * amu


# ---------------------------------------------------------------------------
# Complete 118-Element Periodic Table (Z = 1..118): (Symbol, IUPAC Mass in amu)
# For synthetic/radioactive elements without standard terrestrial weights, the
# mass number of the longest-lived isotope (IUPAC / NUBASE2020) is used.
# ---------------------------------------------------------------------------
_ELEMENT_DATA_1_TO_118: tuple[tuple[str, float], ...] = (
    ("H", 1.0080),
    ("He", 4.002602),
    ("Li", 6.94),
    ("Be", 9.0121831),
    ("B", 10.81),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("F", 18.998403163),
    ("Ne", 20.1797),
    ("Na", 22.98976928),
    ("Mg", 24.305),
    ("Al", 26.9815384),
    ("Si", 28.085),
    ("P", 30.973761998),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.948),
    ("K", 39.0983),
    ("Ca", 40.078),
    ("Sc", 44.955908),
    ("Ti", 47.867),
    ("V", 50.9415),
    ("Cr", 51.9961),
    ("Mn", 54.938043),
    ("Fe", 55.845),
    ("Co", 58.933194),
    ("Ni", 58.6934),
    ("Cu", 63.546),
    ("Zn", 65.38),
    ("Ga", 69.723),
    ("Ge", 72.630),
    ("As", 74.921595),
    ("Se", 78.971),
    ("Br", 79.904),
    ("Kr", 83.798),
    ("Rb", 85.4678),
    ("Sr", 87.62),
    ("Y", 88.90584),
    ("Zr", 91.224),
    ("Nb", 92.90637),
    ("Mo", 95.95),
    ("Tc", 97.9072),
    ("Ru", 101.07),
    ("Rh", 102.90549),
    ("Pd", 106.42),
    ("Ag", 107.8682),
    ("Cd", 112.414),
    ("In", 114.818),
    ("Sn", 118.710),
    ("Sb", 121.760),
    ("Te", 127.60),
    ("I", 126.90447),
    ("Xe", 131.293),
    ("Cs", 132.90545196),
    ("Ba", 137.327),
    ("La", 138.90547),
    ("Ce", 140.116),
    ("Pr", 140.90766),
    ("Nd", 144.242),
    ("Pm", 144.9128),
    ("Sm", 150.36),
    ("Eu", 151.964),
    ("Gd", 157.25),
    ("Tb", 158.925354),
    ("Dy", 162.500),
    ("Ho", 164.930328),
    ("Er", 167.259),
    ("Tm", 168.934218),
    ("Yb", 173.045),
    ("Lu", 174.9668),
    ("Hf", 178.486),
    ("Ta", 180.94788),
    ("W", 183.84),
    ("Re", 186.207),
    ("Os", 190.23),
    ("Ir", 192.217),
    ("Pt", 195.084),
    ("Au", 196.966570),
    ("Hg", 200.592),
    ("Tl", 204.38),
    ("Pb", 207.2),
    ("Bi", 208.98040),
    ("Po", 208.9824),
    ("At", 209.9871),
    ("Rn", 222.0176),
    ("Fr", 223.0197),
    ("Ra", 226.0254),
    ("Ac", 227.0278),
    ("Th", 232.0377),
    ("Pa", 231.03588),
    ("U", 238.02891),
    ("Np", 237.0482),
    ("Pu", 244.0642),
    ("Am", 243.0614),
    ("Cm", 247.0704),
    ("Bk", 247.0703),
    ("Cf", 251.0796),
    ("Es", 252.0830),
    ("Fm", 257.0951),
    ("Md", 258.0984),
    ("No", 259.1010),
    ("Lr", 266.120),
    ("Rf", 267.122),
    ("Db", 268.126),
    ("Sg", 269.128),
    ("Bh", 270.133),
    ("Hs", 277.152),
    ("Mt", 278.156),
    ("Ds", 281.165),
    ("Rg", 282.169),
    ("Cn", 285.177),
    ("Nh", 286.182),
    ("Fl", 289.190),
    ("Mc", 290.196),
    ("Lv", 293.204),
    ("Ts", 294.211),
    ("Og", 294.214),
)

ELEMENT_SYMBOLS: dict[int, str] = {
    z: sym for z, (sym, _mass) in enumerate(_ELEMENT_DATA_1_TO_118, start=1)
}
PERIODIC_TABLE: dict[str, int] = {
    sym: z for z, (sym, _mass) in enumerate(_ELEMENT_DATA_1_TO_118, start=1)
}
STANDARD_ATOMIC_MASSES_AMU: dict[int, float] = {
    z: mass for z, (_sym, mass) in enumerate(_ELEMENT_DATA_1_TO_118, start=1)
}
# Flat array indexed by atomic number Z (index 0 unused -> 0.0) for O(1) vectorized lookup
ATOMIC_MASS_ARRAY_AMU: np.ndarray = np.array(
    [0.0, *(mass for _sym, mass in _ELEMENT_DATA_1_TO_118)], dtype=np.float64
)


def atomic_symbol(z: int) -> str:
    """Return IUPAC symbol for atomic number `z in [1, 118]`."""
    zi = int(z)
    if zi not in ELEMENT_SYMBOLS:
        raise ValueError(f"Atomic number Z={zi} is outside the periodic table [1, 118].")
    return ELEMENT_SYMBOLS[zi]


def atomic_number(symbol_or_z: str | int) -> int:
    """Resolve an element symbol (e.g. `'Mo'`, `'Cs'`) or integer `Z` to `int` in `[1, 118]`."""
    if isinstance(symbol_or_z, (int, np.integer)):
        zi = int(symbol_or_z)
        if zi not in ELEMENT_SYMBOLS:
            raise ValueError(f"Atomic number Z={zi} is outside [1, 118].")
        return zi
    sym = str(symbol_or_z).strip()
    if sym not in PERIODIC_TABLE:
        raise ValueError(f"Unknown chemical element symbol {symbol_or_z!r}.")
    return PERIODIC_TABLE[sym]


def resolve_atomic_masses_amu(
    atomic_numbers: Sequence[int] | np.ndarray,
    custom_masses: Mapping[int | str, float] | Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Resolve per-atom masses in `amu` (`(N,)` `float64`) for any combination of elements `Z = 1..118`.

    Parameters
    ----------
    atomic_numbers:
        `(N,)` atomic numbers `Z_i in [1, 118]`.
    custom_masses:
        Optional isotope / custom mass override:
        - `None`: use IUPAC standard atomic weights (`STANDARD_ATOMIC_MASSES_AMU`).
        - `Mapping[int | str, float]`: override specific species by `Z` or element symbol (e.g. `{'H': 2.0141}`).
        - `Sequence[float]` / `np.ndarray` of length `N`: explicit per-site masses in `amu`.
    """
    z_arr = np.asarray(atomic_numbers, dtype=np.int32)
    if z_arr.ndim != 1:
        raise ValueError(f"Expected 1D atomic_numbers array, got shape {z_arr.shape}.")
    if np.any((z_arr < 1) | (z_arr > 118)):
        bad = z_arr[(z_arr < 1) | (z_arr > 118)].tolist()
        raise ValueError(f"Atomic numbers outside [1, 118]: {bad}")

    if custom_masses is not None and not isinstance(custom_masses, Mapping):
        m_arr = np.asarray(custom_masses, dtype=np.float64)
        if m_arr.shape != z_arr.shape:
            raise ValueError(
                f"Per-atom custom_masses shape {m_arr.shape} mismatches atomic_numbers shape {z_arr.shape}."
            )
        if np.any(m_arr <= 0.0):
            raise ValueError("All atomic masses must be strictly positive.")
        return m_arr.copy()

    masses = ATOMIC_MASS_ARRAY_AMU[z_arr].copy()
    if isinstance(custom_masses, Mapping):
        for key, val in custom_masses.items():
            m_val = float(val)
            if m_val <= 0.0:
                raise ValueError(f"Mass for {key!r} must be strictly positive, got {m_val}.")
            z_target = atomic_number(key)
            masses[z_arr == z_target] = m_val
    return masses
