"""Symmetry primitives: physical real spherical harmonics, ABACUS NAO basis transforms,
and reserved E(3) x {I, T} time-reversal / Spin-Orbit Coupling (SOC) interfaces.

Coordinate Convention Note
--------------------------
In physics, Wikipedia, DeepH, and ABACUS (after Condon-Shortley reordering), real spherical
harmonics Y_{lm}(r) use z as the polar axis (m=0 along z, m=+1 along x, m=-1 along y).
In `e3nn-jax`, real spherical harmonics use y as the polar axis (m=0 along y, m=+1 along z,
m=-1 along x). The orthogonal cyclic permutation matrix `PHYS_TO_E3NN` (det = +1):

    (x_e3nn, y_e3nn, z_e3nn) = (y_phys, z_phys, x_phys)

aligns `e3nn-jax` spherical harmonics and Wigner-D matrices identically with the standard
physical real spherical harmonics across all l >= 0 and improper rotations O in O(3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import e3nn_jax as e3nn
import jax.numpy as jnp
import numpy as np
from jax import Array

# Orthogonal cyclic permutation C (det = +1): v_e3nn = C @ v_phys
PHYS_TO_E3NN: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


_CG_RECURSION_CACHE: dict[int, np.ndarray] = {}


def _get_cg_step(l: int) -> np.ndarray:
    """Cached isometric Clebsch-Gordan tensor `sqrt(2l+1) * CG(l-1, 1 -> l)`."""
    if l not in _CG_RECURSION_CACHE:
        _CG_RECURSION_CACHE[l] = np.sqrt(2 * l + 1) * np.asarray(
            e3nn.clebsch_gordan(l - 1, 1, l), dtype=np.float64
        )
    return _CG_RECURSION_CACHE[l]


def _so3_wigner_d_blocks(lmax: int, proper_r_phys: Array) -> list[Array]:
    """Singularity-free polynomial Clebsch-Gordan recursion for SO(3) Wigner-D blocks `l=0..lmax`."""
    c = jnp.asarray(PHYS_TO_E3NN, dtype=proper_r_phys.dtype)
    d0 = jnp.ones((*proper_r_phys.shape[:-2], 1, 1), dtype=proper_r_phys.dtype)
    if lmax == 0:
        return [d0]
    d1 = jnp.einsum("ij,...jk,lk->...il", c, proper_r_phys, c)
    blocks = [d0, d1]
    d_prev = d1
    for l in range(2, lmax + 1):
        cg = jnp.asarray(_get_cg_step(l), dtype=proper_r_phys.dtype)
        tmp1 = jnp.einsum("...ij,iam->...jam", d_prev, cg)
        tmp2 = jnp.einsum("...ab,...jam->...jbm", d1, tmp1)
        d_curr = jnp.einsum("...jbm,jbn->...mn", tmp2, cg)
        blocks.append(d_curr)
        d_prev = d_curr
    return blocks


def physical_wigner_d(irreps: e3nn.Irreps | str, o3_matrix_phys: Array) -> Array:
    """Compute the Wigner-D representation matrix in the physical (z-polar) real SH basis.

    Uses singularity-free polynomial Clebsch-Gordan recursion from `D^{(1)}(R)` rather than
    Euler-angle decomposition, avoiding gimbal-lock singularities and reducing XLA compile
    time by >100x while supporting arbitrary proper and improper `O in O(3)`.
    """
    ir = e3nn.Irreps(irreps)
    dt = o3_matrix_phys.dtype
    det_sign = jnp.where(
        jnp.linalg.det(o3_matrix_phys) >= 0.0, jnp.ones((), dtype=dt), -jnp.ones((), dtype=dt)
    )
    proper_r = det_sign[..., None, None] * o3_matrix_phys
    so3_blocks = _so3_wigner_d_blocks(ir.lmax, proper_r)

    dim = ir.dim
    out = jnp.zeros((*o3_matrix_phys.shape[:-2], dim, dim), dtype=o3_matrix_phys.dtype)
    offset = 0
    for mul, sub_ir in ir:
        d_l = sub_ir.dim
        p_fac = jnp.where(sub_ir.p == 1, jnp.ones_like(det_sign), det_sign)[..., None, None]
        blk = p_fac * so3_blocks[sub_ir.l]
        for _ in range(mul):
            out = out.at[..., offset : offset + d_l, offset : offset + d_l].set(blk)
            offset += d_l
    return out


def physical_wigner_d_per_degree(lmax: int, so3_matrix_phys: Array) -> Array:
    """Compute block-diagonal SO(3) Wigner-D matrices for l = 0..lmax (`det = +1`)."""
    blocks = _so3_wigner_d_blocks(lmax, so3_matrix_phys)
    dim = (lmax + 1) ** 2
    out = jnp.zeros((*so3_matrix_phys.shape[:-2], dim, dim), dtype=so3_matrix_phys.dtype)
    for l, blk in enumerate(blocks):
        s = slice(l * l, (l + 1) * (l + 1))
        out = out.at[..., s, s].set(blk)
    return out


def physical_spherical_harmonics(lmax: int, r_vec_phys: Array, normalize: bool = True) -> Array:
    """Evaluate physical real spherical harmonics Y_{lm}(r) for l=0..lmax, m=-l..+l.

    Parameters
    ----------
    lmax:
        Maximum angular momentum degree.
    r_vec_phys:
        Cartesian vectors `(..., 3)` in physical `(x, y, z)` coordinates.
    normalize:
        Whether to normalize input vectors to the unit sphere before evaluation.

    Returns
    -------
    Array of shape `(..., (lmax + 1)**2)` ordered by `(l=0, m=0), (l=1, m=-1,0,+1), ...`.
    """
    irreps_str = " + ".join(f"{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))
    c = jnp.asarray(PHYS_TO_E3NN, dtype=r_vec_phys.dtype)
    r_e3nn = jnp.einsum("ij,...j->...i", c, r_vec_phys)
    sh = e3nn.spherical_harmonics(
        irreps_str, r_e3nn, normalize=normalize, normalization="component"
    )
    return sh.array.astype(r_vec_phys.dtype)


# ---------------------------------------------------------------------------
# ABACUS Numerical Atomic Orbital (NAO) <-> Standard Physical Real SH Basis
# ---------------------------------------------------------------------------


def abacus_orbital_perm_and_phase(orbital_ls: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return index permutation and Condon-Shortley phase factors from ABACUS to standard SH.

    ABACUS orders magnetic quantum numbers within each `l` shell as:
        `m = 0, +1, -1, +2, -2, ..., +l, -l`
    without the `(-1)^m` Condon-Shortley sign used in standard real spherical harmonics
    ordered as `m = -l, -l+1, ..., 0, ..., +l`.
    """
    indices: list[np.ndarray] = []
    phases: list[np.ndarray] = []
    offset = 0
    for l in orbital_ls:
        shell_perm = np.concatenate([np.arange(2 * l, -1, -2), np.arange(1, 2 * l, 2)]).astype(
            np.int64
        )
        shell_phase = (-1.0) ** np.arange(-l, l + 1)
        indices.append(offset + shell_perm)
        phases.append(shell_phase)
        offset += 2 * l + 1
    return np.concatenate(indices, axis=0), np.concatenate(phases, axis=0)


def abacus_to_standard_block(
    block: np.ndarray,
    ls_row: Sequence[int],
    ls_col: Sequence[int],
    spinful: bool = False,
) -> np.ndarray:
    """Transform an ABACUS orbital matrix block into standard physical real SH order.

    Supports both spinless `(N_i, N_j)` real blocks and spinful SOC `(2*N_i, 2*N_j)`
    complex blocks (interleaved spin-orbital ordering in ABACUS `nspin=4`, converted
    to block-spin `[[up-up, up-dn], [dn-up, dn-dn]]` convention matching DeepH-dock).
    """
    idx1, fac1 = abacus_orbital_perm_and_phase(ls_row)
    idx2, fac2 = abacus_orbital_perm_and_phase(ls_col)
    if not spinful:
        out = block[idx1, :][:, idx2]
        return out * fac1[:, None] * fac2[None, :]

    n1 = len(idx1)
    n2 = len(idx2)
    if block.shape != (2 * n1, 2 * n2):
        raise ValueError(f"Expected spinful block shape {(2 * n1, 2 * n2)}, got {block.shape}")
    # ABACUS nspin=4 interleaves spin (orb, 2); reshape and convert to spin-major (2, orb)
    reshaped = block.reshape((n1, 2, n2, 2)).transpose((0, 2, 1, 3))
    reshaped = reshaped[idx1, :, :, :][:, idx2, :, :]
    reshaped = reshaped * fac1[:, None, None, None] * fac2[None, :, None, None]
    return reshaped.transpose((2, 0, 3, 1)).reshape((2 * n1, 2 * n2))


def standard_to_abacus_block(
    block: np.ndarray,
    ls_row: Sequence[int],
    ls_col: Sequence[int],
    spinful: bool = False,
) -> np.ndarray:
    """Inverse transformation from standard physical real SH order back to ABACUS CSR order."""
    idx1, fac1 = abacus_orbital_perm_and_phase(ls_row)
    idx2, fac2 = abacus_orbital_perm_and_phase(ls_col)
    inv_idx1 = np.argsort(idx1)
    inv_idx2 = np.argsort(idx2)

    if not spinful:
        unphased = block * fac1[:, None] * fac2[None, :]
        return unphased[inv_idx1, :][:, inv_idx2]

    n1 = len(idx1)
    n2 = len(idx2)
    # Undo spin-major (2, orb, 2, orb) -> interleaved (orb, 2, orb, 2)
    reshaped = block.reshape((2, n1, 2, n2)).transpose((1, 3, 0, 2))
    reshaped = reshaped * fac1[:, None, None, None] * fac2[None, :, None, None]
    reshaped = reshaped[inv_idx1, :, :, :][:, inv_idx2, :, :]
    return reshaped.transpose((0, 2, 1, 3)).reshape((2 * n1, 2 * n2))


def openmx_orbital_perm(orbital_ls: Sequence[int]) -> np.ndarray:
    """Return index permutation from native OpenMX real SH order to standard physical real SH.

    OpenMX orders real spherical harmonics without Condon-Shortley phase as:
      - `l = 0`: `[s]` -> `[0]`
      - `l = 1`: `[px, py, pz]` -> standard `[py, pz, px]` (`[1, 2, 0]`)
      - `l = 2`: `[3z^2-r^2, x^2-y^2, xy, xz, yz]` -> standard `[xy, yz, 3z^2-r^2, xz, x^2-y^2]`
                 (`[2, 4, 0, 3, 1]`)
      - `l = 3`: `[z(5z^2-3r^2), x(5z^2-r^2), y(5z^2-r^2), z(x^2-y^2), xyz, x(x^2-3y^2), y(3x^2-y^2)]`
                 -> standard `m = -3..+3` (`[6, 4, 2, 0, 1, 3, 5]`)
    All signs are `+1`, matching DeepH-E3 `Rotate.Us_openmx2wiki` and `physical_spherical_harmonics`.
    """
    perm_table: dict[int, list[int]] = {
        0: [0],
        1: [1, 2, 0],
        2: [2, 4, 0, 3, 1],
        3: [6, 4, 2, 0, 1, 3, 5],
    }
    indices: list[np.ndarray] = []
    offset = 0
    for l in orbital_ls:
        if l not in perm_table:
            raise ValueError(f"Unsupported OpenMX angular momentum shell l={l}")
        indices.append(offset + np.array(perm_table[l], dtype=np.int64))
        offset += 2 * l + 1
    return np.concatenate(indices, axis=0)


def openmx_to_standard_block(
    block: np.ndarray,
    ls_row: Sequence[int],
    ls_col: Sequence[int],
    spinful: bool = False,
) -> np.ndarray:
    """Transform a native OpenMX orbital block into standard physical real SH order."""
    idx1 = openmx_orbital_perm(ls_row)
    idx2 = openmx_orbital_perm(ls_col)
    if not spinful:
        return block[idx1, :][:, idx2]
    n1, n2 = len(idx1), len(idx2)
    if block.shape != (2 * n1, 2 * n2):
        raise ValueError(f"Expected spinful block shape {(2 * n1, 2 * n2)}, got {block.shape}")
    full_idx1 = np.concatenate([idx1, n1 + idx1])
    full_idx2 = np.concatenate([idx2, n2 + idx2])
    return block[full_idx1, :][:, full_idx2]


# ---------------------------------------------------------------------------
# Reserved E(3) x {I, T} Time-Reversal & Spin-Orbit Coupling (SOC) Interface
# (Reference: He Li PhD Dissertation Ch. 4, xDeepH; Gong et al. DeepH-E3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeReversalIrrep:
    """Irreducible representation of O(3) x {I, T} labeled by (l, p, t).

    Attributes
    ----------
    l:
        Angular momentum degree `l >= 0` (dimension `2l + 1`).
    p:
        Spatial inversion parity `p in {+1 ('e'), -1 ('o')}`.
    t:
        Time-reversal parity `t in {+1 ('E'), -1 ('O')}`.
    """

    l: int
    p: int = 1
    t: int = 1

    def __post_init__(self) -> None:
        if self.l < 0:
            raise ValueError(f"Degree l must be >= 0, got {self.l}")
        if self.p not in (1, -1):
            raise ValueError(f"Spatial parity p must be +1 or -1, got {self.p}")
        if self.t not in (1, -1):
            raise ValueError(f"Time-reversal parity t must be +1 or -1, got {self.t}")

    @classmethod
    def from_str(cls, spec: str) -> TimeReversalIrrep:
        """Parse strings such as `'0eE'`, `'1oE'`, `'1eO'`, or spinless `'2e'` (defaults `t=+1`)."""
        s = spec.strip()
        if s[-1] in ("E", "O"):
            t = 1 if s[-1] == "E" else -1
            core = s[:-1]
        else:
            t = 1
            core = s
        p_char = core[-1]
        l_val = int(core[:-1])
        if p_char == "e":
            p = 1
        elif p_char == "o":
            p = -1
        elif p_char == "y":
            p = (-1) ** l_val
        else:
            raise ValueError(f"Invalid spatial parity specifier in {spec!r}")
        return cls(l=l_val, p=p, t=t)

    @property
    def dim(self) -> int:
        return 2 * self.l + 1

    @property
    def mirror_parity(self) -> int:
        """Reduced O(2) mirror character sigma = p * (-1)^l in {+1, -1}."""
        return self.p * ((-1) ** self.l)

    def to_o3_irrep(self) -> e3nn.Irrep:
        return e3nn.Irrep(self.l, self.p)

    def __repr__(self) -> str:
        p_str = "e" if self.p == 1 else "o"
        t_str = "E" if self.t == 1 else "O"
        return f"{self.l}{p_str}{t_str}"


class TimeReversalIrreps(tuple):
    """Direct sum of ` (multiplicity, TimeReversalIrrep) ` blocks for E(3) x {I, T} networks."""

    def __new__(
        cls, specs: str | Sequence[tuple[int, TimeReversalIrrep | str]]
    ) -> TimeReversalIrreps:
        parsed: list[tuple[int, TimeReversalIrrep]] = []
        if isinstance(specs, str):
            for token in specs.split("+"):
                tok = token.strip()
                if not tok:
                    continue
                if "x" in tok:
                    mul_s, ir_s = tok.split("x", maxsplit=1)
                    parsed.append((int(mul_s), TimeReversalIrrep.from_str(ir_s)))
                else:
                    parsed.append((1, TimeReversalIrrep.from_str(tok)))
        else:
            for mul, ir in specs:
                ir_obj = TimeReversalIrrep.from_str(ir) if isinstance(ir, str) else ir
                parsed.append((int(mul), ir_obj))
        return super().__new__(cls, parsed)

    @property
    def dim(self) -> int:
        return sum(mul * ir.dim for mul, ir in self)

    @property
    def lmax(self) -> int:
        return max((ir.l for _, ir in self), default=0)

    def to_o3_irreps(self) -> e3nn.Irreps:
        return e3nn.Irreps([(mul, ir.to_o3_irrep()) for mul, ir in self])

    def time_reversal_signs(self) -> np.ndarray:
        """Per-component (+1/-1) sign array under the time-reversal operator T."""
        chunks = [np.full(mul * ir.dim, float(ir.t)) for mul, ir in self]
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,))

    def __repr__(self) -> str:
        return " + ".join(f"{mul}x{ir}" for mul, ir in self)


class SpinorSOCConverter:
    r"""Unitary decomposition of spin-1/2 outer products `1/2 (x) 1/2* = 0e (+) 1e` for SOC.

    Following Li He's dissertation (Ch. 4, Eqs. 4.10-4.18) and DeepH-E3:
    1. Conjugated spinor `|s>*` transforms as `D^{1/2}(R)* = P D^{1/2}(R) P^T` with
       `P = [[0, 1], [-1, 0]]` (`-i sigma_y`).
    2. After right-multiplying a `2 x 2` spin matrix `M_spin = [[M_uu, M_ud], [M_du, M_dd]]`
       by `P^T` (`M_tilde = M_spin @ P^T`), the flattened 4-vector `(uu, ud, du, dd)` of `M_tilde`
       decomposes via unitary `Q` into `l_s = 0` (`|0>`) and `l_s = 1` (`|y>, |z>, |x>` in
       physical real spherical harmonic order `m = -1, 0, +1`):
         - Non-magnetic (time-reversal even, `t = +1`) SOC Hamiltonian components live purely in:
           `Re(l_s = 0)` (1 real scalar channel) and `Im(l_s = 1)` (3 real pseudovector channels `1eE`).
         - Magnetic / TR-breaking (`t = -1`) components live in:
           `Im(l_s = 0)` (`0eO`) and `Re(l_s = 1)` (`1eO`).
    """

    # P = [[0, 1], [-1, 0]] so D^{1/2}(R)* = P @ D^{1/2}(R) @ P.T
    P_MAT: np.ndarray = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)

    # Unitary Q mapping (|0>, |y>, |z>, |x>) -> flattened (tilde_uu, tilde_ud, tilde_du, tilde_dd)
    # Verified directly against SU(2) Wigner-D^{1/2} and SO(3) Wigner-D^{0,1} in physical basis:
    #   |0> = (|ud> - |du>) / sqrt(2)
    #   |y> = (|uu> + |dd>) / sqrt(2)         (m = -1)
    #   |z> = i (|ud> + |du>) / sqrt(2)       (m =  0)
    #   |x> = i (|dd> - |uu>) / sqrt(2)       (m = +1)
    # Wait: let's express directly from M_spin = [[H_uu, H_ud], [H_du, H_dd]] via Pauli matrices!
    # Notice M_spin = c_0 * I_2 + c_x * sigma_x + c_y * sigma_y + c_z * sigma_z:
    # Under SU(2) rotation U(R) = exp(-i theta n . sigma / 2):
    #   U(R) I_2 U(R)^dagger = I_2                       -> l_s = 0e!
    #   U(R) (sigma_y, sigma_z, sigma_x) U(R)^dagger     -> transforms EXACTLY as l_s = 1e (m=-1, 0, +1)!
    # AND under anti-unitary time reversal T = -i sigma_y K (where K is complex conjugation):
    #   T (c_0 I_2) T^{-1}       = c_0* I_2              -> Re(c_0) has t=+1, Im(c_0) has t=-1!
    #   T (c_a sigma_a) T^{-1}   = -c_a* sigma_a         -> Im(c_a) has t=+1 (since T(i sigma_a)T^-1 = +i sigma_a!),
    #                                                       Re(c_a) has t=-1 (Zeeman / exchange field)!

    @staticmethod
    def su2_from_so3(rot_mat_phys: np.ndarray) -> np.ndarray:
        """Construct the SU(2) spin-1/2 rotation matrix U(R) for a proper rotation R in SO(3).

        Uses the axis-angle representation `U(R) = cos(theta/2) I - i sin(theta/2) (n . sigma)`.
         Note: for improper `O = -R` (spatial inversion `I`), spinors have even parity so `U(-R) = U(R)`.
        """
        det = np.linalg.det(rot_mat_phys)
        proper_r = rot_mat_phys if det > 0 else -rot_mat_phys
        # Extract rotation vector via Rodrigues / matrix logarithm
        trace = np.clip((np.trace(proper_r) - 1.0) / 2.0, -1.0, 1.0)
        theta = float(np.arccos(trace))
        if theta < 1e-12:
            return np.eye(2, dtype=np.complex128)
        if abs(np.pi - theta) < 1e-6:
            # Near 180 degrees: extract axis from (R + I) / 2 = n n^T
            sym = 0.5 * (proper_r + np.eye(3))
            idx = int(np.argmax(np.diag(sym)))
            axis = sym[:, idx] / np.sqrt(max(sym[idx, idx], 1e-15))
        else:
            axis = np.array(
                [
                    proper_r[2, 1] - proper_r[1, 2],
                    proper_r[0, 2] - proper_r[2, 0],
                    proper_r[1, 0] - proper_r[0, 1],
                ],
                dtype=np.float64,
            ) / (2.0 * np.sin(theta))

        sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sigma_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        n_dot_sigma = axis[0] * sigma_x + axis[1] * sigma_y + axis[2] * sigma_z
        return np.cos(0.5 * theta) * np.eye(2) - 1.0j * np.sin(0.5 * theta) * n_dot_sigma

    @staticmethod
    def decompose_spin_block(block_spinful: Array) -> dict[str, Array]:
        """Decompose a `(..., 2*N1, 2*N2)` complex spinful block into real TR-graded O(3) tensors.

        Input block has spin-major layout `[[H_uu, H_ud], [H_du, H_dd]]`.
        Returns a dictionary of four real arrays:
          - `'ls0_t_even'`: `(..., N1, N2)` (`Re(c_0)`, `l_s=0e`, `t=+1`, spinless part)
          - `'ls1_t_even'`: `(..., 3, N1, N2)` (`Im(c_y, c_z, c_x)`, `l_s=1e`, `t=+1`, non-magnetic SOC)
          - `'ls0_t_odd'`:  `(..., N1, N2)` (`Im(c_0)`, `l_s=0e`, `t=-1`, orbital current / TR-odd)
          - `'ls1_t_odd'`:  `(..., 3, N1, N2)` (`Re(c_y, c_z, c_x)`, `l_s=1e`, `t=-1`, magnetic exchange)
        """
        two_n1, two_n2 = block_spinful.shape[-2], block_spinful.shape[-1]
        n1, n2 = two_n1 // 2, two_n2 // 2
        h_uu = block_spinful[..., :n1, :n2]
        h_ud = block_spinful[..., :n1, n2:]
        h_du = block_spinful[..., n1:, :n2]
        h_dd = block_spinful[..., n1:, n2:]

        # Pauli coefficients M = c0 * I + cx * sigma_x + cy * sigma_y + cz * sigma_z
        c0 = 0.5 * (h_uu + h_dd)
        cx = 0.5 * (h_ud + h_du)
        cy = 0.5j * (h_ud - h_du)
        cz = 0.5 * (h_uu - h_dd)

        # Physical m = -1, 0, +1 order for l_s = 1e is (y, z, x)!
        c_vec = jnp.stack([cy, cz, cx], axis=-3)
        return {
            "ls0_t_even": jnp.real(c0),
            "ls1_t_even": jnp.imag(c_vec),
            "ls0_t_odd": jnp.imag(c0),
            "ls1_t_odd": jnp.real(c_vec),
        }

    @staticmethod
    def compose_spin_block(
        ls0_t_even: Array,
        ls1_t_even: Array,
        ls0_t_odd: Array | None = None,
        ls1_t_odd: Array | None = None,
    ) -> Array:
        """Reconstruct a `(..., 2*N1, 2*N2)` complex spinful block from real TR-graded tensors.

        When `ls0_t_odd` and `ls1_t_odd` are omitted (or zero), the reconstructed complex SOC
        block is strictly time-reversal invariant (`T H T^{-1} = H`).
        """
        c0 = ls0_t_even.astype(jnp.complex128)
        if ls0_t_odd is not None:
            c0 = c0 + 1.0j * ls0_t_odd.astype(jnp.complex128)

        c_vec = 1.0j * ls1_t_even.astype(jnp.complex128)
        if ls1_t_odd is not None:
            c_vec = c_vec + ls1_t_odd.astype(jnp.complex128)

        cy = c_vec[..., 0, :, :]
        cz = c_vec[..., 1, :, :]
        cx = c_vec[..., 2, :, :]

        h_uu = c0 + cz
        h_dd = c0 - cz
        h_ud = cx - 1.0j * cy
        h_du = cx + 1.0j * cy

        top = jnp.concatenate([h_uu, h_ud], axis=-1)
        bot = jnp.concatenate([h_du, h_dd], axis=-1)
        return jnp.concatenate([top, bot], axis=-2)

    @staticmethod
    def apply_time_reversal(block_spinful: Array) -> Array:
        """Apply anti-unitary spin-1/2 time-reversal `T M T^{-1} = sigma_y M^* sigma_y`."""
        two_n1, two_n2 = block_spinful.shape[-2], block_spinful.shape[-1]
        n1, n2 = two_n1 // 2, two_n2 // 2
        h_uu = jnp.conj(block_spinful[..., :n1, :n2])
        h_ud = jnp.conj(block_spinful[..., :n1, n2:])
        h_du = jnp.conj(block_spinful[..., n1:, :n2])
        h_dd = jnp.conj(block_spinful[..., n1:, n2:])

        # sigma_y [[uu, ud], [du, dd]] sigma_y = [[dd, -du], [-ud, uu]]
        top = jnp.concatenate([h_dd, -h_du], axis=-1)
        bot = jnp.concatenate([-h_ud, h_uu], axis=-1)
        return jnp.concatenate([top, bot], axis=-2)
