"""Geometry-only dataset reader (`info.json` + `splits.json`) and backend option validation (`R1`).

Reads strictly `lattice_angstrom`, `atomic_numbers`, and `cart_coords_angstrom` from each
structure's `info.json` with zero dependency on `hamiltonian.h5`, `overlap.h5`, Fermi energy,
or pretrained weights. Preserves split ordering, enforces ID uniqueness and cross-split
disjointness, supports empty `val` / `test` lists, and provides multi-pass lazy iteration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import numpy as np

from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.graph import CrystalStructure

DFTBackend = Literal["dense", "otf"]
REQUIRED_GEOMETRY_KEYS = ("lattice_angstrom", "atomic_numbers", "cart_coords_angstrom")


def validate_dft_backend_options(
    backend: str,
    *,
    xc_functional: str = "PBE",
    loss_mode: str = "generalized_variational",
    dtype: jnp.dtype | type | str = jnp.float64,
) -> DFTBackend:
    """Validate backend and physical mode combinations upfront before allocating large tensors."""
    if backend not in ("dense", "otf"):
        raise ValueError(f"Unsupported DFT backend {backend!r}; expected 'dense' or 'otf'.")

    resolved_dtype = jnp.dtype(dtype)
    if backend == "otf":
        if resolved_dtype != jnp.float64:
            raise ValueError(
                f"OTF backend requires float64/complex128 precision, got {resolved_dtype}."
            )
        if xc_functional != "PBE":
            raise ValueError(
                f"OTF backend currently supports only xc_functional='PBE', got {xc_functional!r}."
            )
        if loss_mode != "generalized_variational":
            raise ValueError(
                f"OTF backend currently supports only loss_mode='generalized_variational', "
                f"got {loss_mode!r}."
            )
    else:
        if xc_functional not in ("PBE", "LDA"):
            raise ValueError(f"Unsupported xc_functional {xc_functional!r}.")
        if loss_mode not in ("generalized_variational", "full_scf_residual"):
            raise ValueError(f"Unsupported loss_mode {loss_mode!r}.")

    return "otf" if backend == "otf" else "dense"


@dataclass(frozen=True)
class GeometryRecord:
    """Minimal geometry-only crystal structure record loaded from `info.json`."""

    structure_id: str
    structure: CrystalStructure
    info_path: Path


def load_geometry_info_json(
    path: str | Path,
    *,
    structure_id: str | None = None,
) -> GeometryRecord:
    """Load `CrystalStructure` reading ONLY `lattice_angstrom`, `atomic_numbers`, `cart_coords_angstrom`."""
    p = Path(path)
    if p.is_dir():
        sid = p.name if structure_id is None else structure_id
        info_file = p / "info.json"
    else:
        sid = p.parent.name if structure_id is None else structure_id
        info_file = p

    if not info_file.is_file():
        raise FileNotFoundError(f"Geometry info.json not found: {info_file}")

    raw = json.loads(info_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {info_file}, got {type(raw).__name__}.")

    for key in REQUIRED_GEOMETRY_KEYS:
        if key not in raw:
            raise KeyError(f"Missing required geometry key {key!r} in {info_file}.")

    lattice = np.asarray(raw["lattice_angstrom"], dtype=np.float64)
    atomic_numbers = np.asarray(raw["atomic_numbers"], dtype=np.int32)
    cart_coords = np.asarray(raw["cart_coords_angstrom"], dtype=np.float64)

    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError(f"Invalid lattice_angstrom shape/values in {info_file}: {lattice.shape}")
    if abs(float(np.linalg.det(lattice))) < 1e-10:
        raise ValueError(f"Singular lattice_angstrom (det ~ 0) in {info_file}.")
    if atomic_numbers.ndim != 1 or len(atomic_numbers) == 0:
        raise ValueError(f"atomic_numbers must be non-empty 1D array in {info_file}.")
    if np.any(atomic_numbers <= 0):
        raise ValueError(f"atomic_numbers must be positive integers in {info_file}.")
    if cart_coords.shape != (len(atomic_numbers), 3) or not np.all(np.isfinite(cart_coords)):
        raise ValueError(
            f"cart_coords_angstrom shape {cart_coords.shape} mismatches N={len(atomic_numbers)} in {info_file}."
        )

    structure = CrystalStructure(
        lattice=lattice,
        atomic_numbers=atomic_numbers,
        cart_coords=cart_coords,
        fermi_energy_ev=0.0,
    )
    return GeometryRecord(structure_id=str(sid), structure=structure, info_path=info_file)


def _validate_id_list(raw_list: object, split_name: str) -> tuple[str, ...]:
    if not isinstance(raw_list, list):
        raise ValueError(f"Split {split_name!r} in splits.json must be a list.")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid structure ID {item!r} in split {split_name!r}.")
        if item in seen:
            raise ValueError(f"Duplicate structure ID {item!r} inside split {split_name!r}.")
        seen.add(item)
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class GeometryDataset:
    """Lazy, multi-pass geometry-only dataset backed by `splits.json` and per-structure `info.json`."""

    dataset_dir: Path
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    def split_ids(self, split: Literal["train", "val", "test"] = "train") -> tuple[str, ...]:
        if split == "train":
            return self.train_ids
        if split == "val":
            return self.val_ids
        if split == "test":
            return self.test_ids
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'test'.")

    def get_record(self, structure_id: str) -> GeometryRecord:
        return load_geometry_info_json(
            self.dataset_dir / structure_id / "info.json", structure_id=structure_id
        )

    def iter_records(self, split: Literal["train", "val", "test"] = "train") -> Iterator[GeometryRecord]:
        """Yield `GeometryRecord`s lazily in exact split order (safe for repeated multi-pass traversal)."""
        for sid in self.split_ids(split):
            yield self.get_record(sid)

    def compute_split_fingerprint(
        self, split: Literal["train", "val", "test"] = "train"
    ) -> str:
        """Compute deterministic SHA-256 fingerprint over ordered IDs and geometry arrays of `split`."""
        h = hashlib.sha256()
        ids = self.split_ids(split)
        h.update(f"split={split};count={len(ids)};".encode())
        for rec in self.iter_records(split):
            h.update(rec.structure_id.encode("utf-8"))
            h.update(b"\x00")
            h.update(np.ascontiguousarray(rec.structure.lattice, dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(rec.structure.atomic_numbers, dtype=np.int32).tobytes())
            h.update(np.ascontiguousarray(rec.structure.cart_coords, dtype=np.float64).tobytes())
        return h.hexdigest()


def load_geometry_dataset(
    dataset_dir: str | Path,
    *,
    require_non_empty_train: bool = True,
) -> GeometryDataset:
    """Validate `splits.json` (unique, mutually disjoint IDs, optional empty `val`/`test`) and return `GeometryDataset`."""
    root = Path(dataset_dir)
    splits_path = root / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"splits.json not found in {root}")

    raw = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "train" not in raw:
        raise ValueError(f"splits.json in {root} must be a JSON object containing 'train'.")

    train_ids = _validate_id_list(raw["train"], "train")
    if require_non_empty_train and len(train_ids) == 0:
        raise ValueError(f"Split 'train' in {splits_path} must not be empty.")

    val_raw = raw.get("val", raw.get("validation", []))
    test_raw = raw.get("test", [])
    val_ids = _validate_id_list(val_raw, "val")
    test_ids = _validate_id_list(test_raw, "test")

    s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
    overlap_tv = s_tr & s_va
    overlap_tt = s_tr & s_te
    overlap_vt = s_va & s_te
    if overlap_tv or overlap_tt or overlap_vt:
        dup = sorted(overlap_tv | overlap_tt | overlap_vt)
        raise ValueError(f"Splits in {splits_path} must be mutually disjoint; overlapping IDs: {dup}")

    for sid in (*train_ids, *val_ids, *test_ids):
        info_p = root / sid / "info.json"
        if not info_p.is_file():
            raise FileNotFoundError(f"Missing geometry file {info_p} referenced by splits.json.")

    return GeometryDataset(
        dataset_dir=root,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
    )


def hash_basis_and_upf_maps(
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    species_z: Sequence[int] | None = None,
) -> str:
    """Compute content SHA-256 digest of `.orb` radial basis and `.upf` pseudopotential data."""
    zs = sorted({int(z) for z in (basis_map.keys() if species_z is None else species_z)})
    h = hashlib.sha256()
    for z in zs:
        if z not in basis_map:
            raise KeyError(f"Missing NumericalOrbitalBasis for atomic number Z={z}.")
        if z not in upf_map:
            raise KeyError(f"Missing NormConservingUPF for atomic number Z={z}.")
        bas = basis_map[z]
        upf = upf_map[z]
        h.update(f"Z={z};rcut={bas.rcut_bohr:.12g};ecut={bas.ecut_ry:.12g};".encode())
        h.update(np.ascontiguousarray(bas.r_grid_bohr, dtype=np.float64).tobytes())
        for sh in bas.shells:
            h.update(f"l={sh.l};zeta={sh.zeta};".encode())
            h.update(np.ascontiguousarray(sh.values, dtype=np.float64).tobytes())
        h.update(f"zv={upf.z_valence:.12g};xc={upf.functional};nlcc={int(upf.has_nlcc)};".encode())
        h.update(np.ascontiguousarray(upf.r_grid_bohr, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(upf.rab_bohr, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(upf.v_local_ha, dtype=np.float64).tobytes())
        if upf.has_nlcc and upf.rho_core_bohr3 is not None:
            h.update(np.ascontiguousarray(upf.rho_core_bohr3, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(upf.dij_ha, dtype=np.float64).tobytes())
        for pr in upf.projectors:
            h.update(f"pl={pr.l};pc={pr.cutoff_index};".encode())
            h.update(np.ascontiguousarray(pr.r_beta, dtype=np.float64).tobytes())
    return h.hexdigest()
