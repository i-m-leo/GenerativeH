"""Sharded HDF5 multi-material Hamiltonian dataset for scalable streaming training.

Packs heterogeneous periodic crystal samples (spanning arbitrary subsets of elements, orbital
dimensions, and unit-cell sizes) into compact gzip-compressed HDF5 shard files alongside a
lightweight `manifest.json` index. Enables:
  - $O(N_{\\text{samples}})$ metadata-only static bucket planning without reading HDF5 payloads,
  - Bounded-RAM lazy shard caching (`OrderedDict` LRU) for $10^4\\text{--}10^6$-structure corpora,
  - Single-pass streaming calculation of global per-species $L=0$ on-site scalar trace priors.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np

from generative_h.graph import (
    CrystalStructure,
    PeriodicCrystalGraph,
    _cast_overlap_array,
    build_periodic_graph,
)
from generative_h.heads import compute_super_basis_shells
from generative_h.io.abacus import AbacusSample
from generative_h.long_range import enumerate_reciprocal_half_space

SHARD_SCHEMA_VERSION = "generative_h.hamiltonian_shards.v1"


@dataclass(frozen=True)
class ShardSampleMeta:
    """Lightweight manifest metadata for one crystal stored inside an HDF5 shard."""

    sample_id: int
    name: str
    split: str
    shard_file: str
    local_idx: int
    n_atoms: int
    n_edges: int
    d_orb_local: int
    species: tuple[int, ...]
    has_real_overlap: bool


@dataclass(frozen=True)
class ShardedDatasetManifest:
    """Global schema & index metadata for a sharded multi-material Hamiltonian dataset."""

    schema_version: str
    species_table: tuple[int, ...]
    species_shell_ls: tuple[tuple[int, ...], ...]
    super_basis_shells: tuple[int, ...]
    spinful: bool
    cutoff: float
    species_cutoffs: dict[int, float] | None
    shards: tuple[str, ...]
    samples: tuple[ShardSampleMeta, ...]

    @property
    def element_orbitals_map(self) -> dict[int, tuple[int, ...]]:
        return {
            int(z): tuple(shells)
            for z, shells in zip(self.species_table, self.species_shell_ls, strict=True)
        }

    @property
    def max_orbital_dim(self) -> int:
        fac = 2 if self.spinful else 1
        return max(fac * sum(2 * l + 1 for l in sh) for sh in self.species_shell_ls)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "species_table": [int(z) for z in self.species_table],
            "species_shell_ls": [[int(l) for l in sh] for sh in self.species_shell_ls],
            "super_basis_shells": [int(l) for l in self.super_basis_shells],
            "spinful": bool(self.spinful),
            "cutoff": float(self.cutoff),
            "species_cutoffs": (
                {str(int(k)): float(v) for k, v in self.species_cutoffs.items()}
                if self.species_cutoffs is not None
                else None
            ),
            "shards": list(self.shards),
            "samples": [
                {
                    "sample_id": s.sample_id,
                    "name": s.name,
                    "split": s.split,
                    "shard_file": s.shard_file,
                    "local_idx": s.local_idx,
                    "n_atoms": s.n_atoms,
                    "n_edges": s.n_edges,
                    "d_orb_local": s.d_orb_local,
                    "species": list(s.species),
                    "has_real_overlap": s.has_real_overlap,
                }
                for s in self.samples
            ],
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> ShardedDatasetManifest:
        sc_raw = data.get("species_cutoffs")
        sc = {int(k): float(v) for k, v in sc_raw.items()} if sc_raw is not None else None
        samples = tuple(
            ShardSampleMeta(
                sample_id=int(r["sample_id"]),
                name=str(r["name"]),
                split=str(r["split"]),
                shard_file=str(r["shard_file"]),
                local_idx=int(r["local_idx"]),
                n_atoms=int(r["n_atoms"]),
                n_edges=int(r["n_edges"]),
                d_orb_local=int(r["d_orb_local"]),
                species=tuple(int(z) for z in r["species"]),
                has_real_overlap=bool(r.get("has_real_overlap", True)),
            )
            for r in data["samples"]
        )
        return cls(
            schema_version=str(data.get("schema_version", SHARD_SCHEMA_VERSION)),
            species_table=tuple(int(z) for z in data["species_table"]),
            species_shell_ls=tuple(tuple(int(l) for l in sh) for sh in data["species_shell_ls"]),
            super_basis_shells=tuple(int(l) for l in data["super_basis_shells"]),
            spinful=bool(data["spinful"]),
            cutoff=float(data["cutoff"]),
            species_cutoffs=sc,
            shards=tuple(str(x) for x in data["shards"]),
            samples=samples,
        )


def _detect_real_overlap(sample: AbacusSample) -> bool:
    """Return True if off-site overlap contains non-zero entries (real DFT overlap vs identity stub)."""
    if sample.s_offsite.size == 0:
        return True
    return bool(np.max(np.abs(sample.s_offsite)) > 1e-12)


def write_hamiltonian_shards(
    samples: Iterable[AbacusSample | tuple[str, AbacusSample]],
    output_dir: str | Path,
    *,
    shard_size: int = 512,
    species_table: Sequence[int] | None = None,
    species_shell_ls: Sequence[Sequence[int]] | None = None,
    cutoff: float = 8.7,
    species_cutoffs: Mapping[int, float] | None = None,
    storage_dtype: np.dtype | type = np.float64,
    compression: str | None = "gzip",
    compression_opts: int | None = 1,
    default_split: str = "train",
) -> ShardedDatasetManifest:
    """Stream `AbacusSample` items into compressed HDF5 shards + `manifest.json`.

    Accepts either `AbacusSample` items (assigned `default_split`) or `(split_name, AbacusSample)`
    tuples (e.g., `("train", sample)`, `("val", sample)`, `("test", sample)`).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard_cap = max(1, int(shard_size))

    r_dt = np.dtype(storage_dtype)
    c_dt = np.complex64 if r_dt == np.float32 else np.complex128
    comp_kwargs: dict[str, Any] = {}
    if compression is not None:
        comp_kwargs["compression"] = compression
        if compression == "gzip" and compression_opts is not None:
            comp_kwargs["compression_opts"] = int(compression_opts)

    discovered_orbs: dict[int, tuple[int, ...]] = {}
    if species_table is not None and species_shell_ls is not None:
        for z, sh in zip(species_table, species_shell_ls, strict=True):
            discovered_orbs[int(z)] = tuple(int(l) for l in sh)

    spinful_flag: bool | None = None
    shard_files: list[str] = []
    meta_records: list[ShardSampleMeta] = []

    current_shard_idx = 0
    current_local_idx = 0
    hf: h5py.File | None = None
    cur_shard_name = ""

    def _open_new_shard() -> h5py.File:
        nonlocal cur_shard_name, current_local_idx
        cur_shard_name = f"shard_{current_shard_idx:05d}.h5"
        shard_files.append(cur_shard_name)
        current_local_idx = 0
        return h5py.File(out / cur_shard_name, "w")

    sample_id = 0
    try:
        for item in samples:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                split_name, s = item
            else:
                split_name, s = default_split, item  # type: ignore[assignment]

            if spinful_flag is None:
                spinful_flag = bool(s.spinful)
            elif bool(s.spinful) != spinful_flag:
                raise ValueError(
                    f"Mixed spinful={s.spinful} and spinful={spinful_flag} samples cannot share a sharded dataset."
                )

            for z, ls in s.element_orbitals.items():
                zi = int(z)
                ls_t = tuple(int(l) for l in ls)
                if zi in discovered_orbs and discovered_orbs[zi] != ls_t:
                    raise ValueError(
                        f"Conflicting orbital shells for Z={zi}: {discovered_orbs[zi]} vs {ls_t}."
                    )
                discovered_orbs[zi] = ls_t

            if hf is None or current_local_idx >= shard_cap:
                if hf is not None:
                    hf.close()
                    current_shard_idx += 1
                hf = _open_new_shard()

            grp = hf.create_group(f"s_{current_local_idx:06d}")
            grp.attrs["name"] = s.name
            grp.attrs["split"] = split_name
            grp.attrs["fermi_energy_ev"] = float(s.structure.fermi_energy_ev)
            grp.attrs["spinful"] = bool(s.spinful)
            has_real_s = _detect_real_overlap(s)
            grp.attrs["has_real_overlap"] = has_real_s

            grp.create_dataset("lattice", data=np.asarray(s.structure.lattice, dtype=np.float64))
            grp.create_dataset(
                "cart_coords", data=np.asarray(s.structure.cart_coords, dtype=np.float64)
            )
            grp.create_dataset(
                "atomic_numbers", data=np.asarray(s.structure.atomic_numbers, dtype=np.int32)
            )
            if s.structure.magnetic_moments is not None:
                grp.create_dataset(
                    "magnetic_moments",
                    data=np.asarray(s.structure.magnetic_moments, dtype=np.float64),
                )

            edge_src = np.asarray(s.graph.edge_src, dtype=np.int32)
            edge_dst = np.asarray(s.graph.edge_dst, dtype=np.int32)
            cell_shifts = np.asarray(s.graph.cell_shifts, dtype=np.int32)
            conj_idx = np.asarray(s.graph.conj_edge_index, dtype=np.int32)
            grp.create_dataset("edge_src", data=edge_src, **comp_kwargs)
            grp.create_dataset("edge_dst", data=edge_dst, **comp_kwargs)
            grp.create_dataset("cell_shifts", data=cell_shifts, **comp_kwargs)
            grp.create_dataset("conj_edge_index", data=conj_idx, **comp_kwargs)

            mat_dt = c_dt if (s.spinful or np.iscomplexobj(s.h_onsite)) else r_dt
            grp.create_dataset("h_onsite", data=np.asarray(s.h_onsite, dtype=mat_dt), **comp_kwargs)
            grp.create_dataset("h_offsite", data=np.asarray(s.h_offsite, dtype=mat_dt), **comp_kwargs)
            grp.create_dataset("s_onsite", data=np.asarray(s.s_onsite, dtype=mat_dt), **comp_kwargs)
            grp.create_dataset("s_offsite", data=np.asarray(s.s_offsite, dtype=mat_dt), **comp_kwargs)

            meta_records.append(
                ShardSampleMeta(
                    sample_id=sample_id,
                    name=s.name,
                    split=split_name,
                    shard_file=cur_shard_name,
                    local_idx=current_local_idx,
                    n_atoms=int(s.structure.num_atoms),
                    n_edges=int(edge_src.shape[0]),
                    d_orb_local=int(s.h_onsite.shape[-1]),
                    species=tuple(sorted(int(z) for z in np.unique(s.structure.atomic_numbers))),
                    has_real_overlap=has_real_s,
                )
            )
            sample_id += 1
            current_local_idx += 1
    finally:
        if hf is not None:
            hf.close()

    if sample_id == 0:
        raise ValueError("Cannot write sharded dataset from empty sample iterable.")

    resolved_table = (
        tuple(int(z) for z in species_table)
        if species_table is not None
        else tuple(sorted(discovered_orbs.keys()))
    )
    resolved_shells = (
        tuple(tuple(int(l) for l in sh) for sh in species_shell_ls)
        if species_shell_ls is not None
        else tuple(discovered_orbs[z] for z in resolved_table)
    )
    super_shells = compute_super_basis_shells(resolved_shells)
    resolved_sc = (
        {int(k): float(v) for k, v in species_cutoffs.items()}
        if species_cutoffs is not None
        else None
    )

    manifest = ShardedDatasetManifest(
        schema_version=SHARD_SCHEMA_VERSION,
        species_table=resolved_table,
        species_shell_ls=resolved_shells,
        super_basis_shells=super_shells,
        spinful=bool(spinful_flag),
        cutoff=float(cutoff),
        species_cutoffs=resolved_sc,
        shards=tuple(shard_files),
        samples=tuple(meta_records),
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest.to_json_dict(), indent=2), encoding="utf-8"
    )
    return manifest


class ShardedHamiltonianDataset:
    """Lazy, bounded-memory HDF5 shard reader for universal multi-material training."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        max_open_shards: int = 64,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Sharded dataset manifest not found: {manifest_path}")
        self.manifest = ShardedDatasetManifest.from_json_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        self.max_open_shards = max(1, int(max_open_shards))
        self._open_files: OrderedDict[str, h5py.File] = OrderedDict()
        self._z_to_idx = {int(z): i for i, z in enumerate(self.manifest.species_table)}

    def __len__(self) -> int:
        return len(self.manifest.samples)

    def close(self) -> None:
        while self._open_files:
            _, fh = self._open_files.popitem(last=False)
            fh.close()

    def __enter__(self) -> ShardedHamiltonianDataset:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get_shard_file(self, shard_name: str) -> h5py.File:
        if shard_name in self._open_files:
            self._open_files.move_to_end(shard_name)
            return self._open_files[shard_name]
        while len(self._open_files) >= self.max_open_shards:
            _, old_fh = self._open_files.popitem(last=False)
            old_fh.close()
        fh = h5py.File(self.dataset_dir / shard_name, "r")
        self._open_files[shard_name] = fh
        return fh

    def split_indices(self, split: str) -> list[int]:
        """Return manifest indices belonging to `split` (`'train'`, `'val'`, `'test'`)."""
        return [i for i, m in enumerate(self.manifest.samples) if m.split == split]

    def compute_shape_buckets(
        self,
        *,
        splits: Sequence[str] = ("train", "val"),
        num_buckets: int = 6,
    ) -> list[tuple[int, int]]:
        """Plan static `(max_nodes, max_edges)` padding buckets from manifest metadata alone."""
        sel = [m for m in self.manifest.samples if m.split in splits]
        if not sel:
            sel = list(self.manifest.samples)
        n_buckets = max(1, int(num_buckets))

        by_nodes: dict[int, list[int]] = {}
        for m in sel:
            by_nodes.setdefault(m.n_atoms, []).append(m.n_edges)

        if len(by_nodes) <= n_buckets:
            raw = [(n + 1, max(es) + 1) for n, es in sorted(by_nodes.items())]
        else:
            pairs = sorted((m.n_edges, m.n_atoms) for m in sel)
            chunks = np.array_split(np.arange(len(pairs)), n_buckets)
            raw = []
            for ch in chunks:
                if len(ch) == 0:
                    continue
                max_e = max(pairs[int(i)][0] for i in ch) + 1
                max_n = max(pairs[int(i)][1] for i in ch) + 1
                raw.append((max_n, max_e))
        return sorted(set(raw), key=lambda pair: (pair[1], pair[0]))

    def load_sample(
        self,
        index: int,
        *,
        dtype: jnp.dtype = jnp.float64,
        rebuild_graph: bool = False,
    ) -> AbacusSample:
        """Load one crystal sample lazily from its HDF5 shard."""
        meta = self.manifest.samples[int(index)]
        hf = self._get_shard_file(meta.shard_file)
        grp = hf[f"s_{meta.local_idx:06d}"]

        lattice = np.asarray(grp["lattice"][:], dtype=np.float64)
        cart_coords = np.asarray(grp["cart_coords"][:], dtype=np.float64)
        atomic_numbers = np.asarray(grp["atomic_numbers"][:], dtype=np.int32)
        mags = (
            np.asarray(grp["magnetic_moments"][:], dtype=np.float64)
            if "magnetic_moments" in grp
            else None
        )
        fermi_ev = float(grp.attrs.get("fermi_energy_ev", 0.0))
        spinful = bool(grp.attrs.get("spinful", self.manifest.spinful))

        structure = CrystalStructure(
            lattice=lattice,
            atomic_numbers=atomic_numbers,
            cart_coords=cart_coords,
            fermi_energy_ev=fermi_ev,
            magnetic_moments=mags,
        )

        h_onsite = np.asarray(grp["h_onsite"][:])
        h_offsite = np.asarray(grp["h_offsite"][:])
        s_onsite = np.asarray(grp["s_onsite"][:])
        s_offsite = np.asarray(grp["s_offsite"][:])

        if rebuild_graph:
            graph = build_periodic_graph(
                structure=structure,
                cutoff=self.manifest.cutoff,
                species_table=self.manifest.species_table,
                species_cutoffs=self.manifest.species_cutoffs,
                dtype=dtype,
                s_onsite=s_onsite,
                s_offsite=s_offsite,
            )
        else:
            edge_src = np.asarray(grp["edge_src"][:], dtype=np.int32)
            edge_dst = np.asarray(grp["edge_dst"][:], dtype=np.int32)
            cell_shifts = np.asarray(grp["cell_shifts"][:], dtype=np.int32)
            conj_idx = np.asarray(grp["conj_edge_index"][:], dtype=np.int32)
            species_idx = np.array(
                [self._z_to_idx[int(z)] for z in atomic_numbers], dtype=np.int32
            )
            if mags is None:
                mag_np = np.zeros((len(atomic_numbers), 3), dtype=np.float64)
            elif mags.ndim == 1:
                mag_np = np.stack([np.zeros_like(mags), np.zeros_like(mags), mags], axis=-1)
            else:
                mag_np = mags

            if len(edge_src) > 0:
                edge_vec = cart_coords[edge_dst] + cell_shifts @ lattice - cart_coords[edge_src]
                edge_dist = np.linalg.norm(edge_vec, axis=-1)
            else:
                edge_vec = np.zeros((0, 3), dtype=np.float64)
                edge_dist = np.zeros((0,), dtype=np.float64)

            graph = PeriodicCrystalGraph(
                atomic_numbers=jnp.asarray(atomic_numbers, dtype=jnp.int32),
                species_idx=jnp.asarray(species_idx, dtype=jnp.int32),
                magnetic_moments=jnp.asarray(mag_np, dtype=dtype),
                edge_src=jnp.asarray(edge_src, dtype=jnp.int32),
                edge_dst=jnp.asarray(edge_dst, dtype=jnp.int32),
                cell_shifts=jnp.asarray(cell_shifts, dtype=jnp.int32),
                edge_vec=jnp.asarray(edge_vec, dtype=dtype),
                edge_dist=jnp.asarray(edge_dist, dtype=dtype),
                conj_edge_index=jnp.asarray(conj_idx, dtype=jnp.int32),
                node_mask=jnp.ones((len(atomic_numbers),), dtype=bool),
                edge_mask=jnp.ones((len(edge_src),), dtype=bool),
                lattice=jnp.asarray(lattice, dtype=dtype),
                cart_coords=jnp.asarray(cart_coords, dtype=dtype),
                s_onsite=_cast_overlap_array(s_onsite, dtype),
                s_offsite=_cast_overlap_array(s_offsite, dtype),
            )

        elem_orbs_full = self.manifest.element_orbitals_map
        elem_orbs_local = {int(z): elem_orbs_full[int(z)] for z in np.unique(atomic_numbers)}
        return AbacusSample(
            name=meta.name,
            structure=structure,
            element_orbitals=elem_orbs_local,
            spinful=spinful,
            graph=graph,
            h_onsite=h_onsite,
            h_offsite=h_offsite,
            s_onsite=s_onsite,
            s_offsite=s_offsite,
        )

    def load_padded_batch_numpy(
        self,
        indices: Sequence[int],
        batch_size: int,
        max_nodes: int,
        max_edges: int,
        cutoff: float,
        *,
        max_orb_dim: int,
        dtype: jnp.dtype = jnp.float64,
        lr_k_cutoff: float | None = None,
        max_k: int | None = None,
    ) -> tuple[dict[str, np.ndarray | None], np.ndarray, np.ndarray, np.ndarray, int]:
        """Load and statically pad a mini-batch directly in pure NumPy (zero variable-shape XLA ops)."""
        np_r_dt = np.float32 if jnp.dtype(dtype) == jnp.float32 else np.float64
        np_h_dt = (
            (np.complex64 if np_r_dt == np.float32 else np.complex128)
            if self.manifest.spinful
            else np_r_dt
        )
        b_cap = max(len(indices), int(batch_size))
        real_count = len(indices)

        default_z = int(self.manifest.species_table[0]) if self.manifest.species_table else 1
        atomic_numbers = np.full((b_cap, max_nodes), default_z, dtype=np.int32)
        species_idx = np.zeros((b_cap, max_nodes), dtype=np.int32)
        magnetic_moments = np.zeros((b_cap, max_nodes, 3), dtype=np_r_dt)
        node_mask = np.zeros((b_cap, max_nodes), dtype=bool)

        edge_src = np.zeros((b_cap, max_edges), dtype=np.int32)
        edge_dst = np.zeros((b_cap, max_edges), dtype=np.int32)
        cell_shifts = np.zeros((b_cap, max_edges, 3), dtype=np.int32)
        edge_vec = np.zeros((b_cap, max_edges, 3), dtype=np_r_dt)
        edge_vec[:, :, 2] = cutoff + 1.0
        edge_dist = np.full((b_cap, max_edges), cutoff + 1.0, dtype=np_r_dt)
        conj_edge_index = np.broadcast_to(
            np.arange(max_edges, dtype=np.int32)[None, :], (b_cap, max_edges)
        ).copy()
        edge_mask = np.zeros((b_cap, max_edges), dtype=bool)

        lattice = np.broadcast_to(np.eye(3, dtype=np_r_dt)[None, :, :], (b_cap, 3, 3)).copy()
        cart_coords = np.zeros((b_cap, max_nodes, 3), dtype=np_r_dt)

        use_lr = lr_k_cutoff is not None and lr_k_cutoff > 0.0 and max_k is not None
        if use_lr:
            k_miller: np.ndarray | None = np.zeros((b_cap, int(max_k), 3), dtype=np.int32)
            k_miller[:, :, 0] = 1
            k_mask: np.ndarray | None = np.zeros((b_cap, int(max_k)), dtype=bool)
        else:
            k_miller, k_mask = None, None

        s_onsite = np.zeros((b_cap, max_nodes, max_orb_dim, max_orb_dim), dtype=np_h_dt)
        s_offsite = np.zeros((b_cap, max_edges, max_orb_dim, max_orb_dim), dtype=np_h_dt)
        h_onsite = np.zeros((b_cap, max_nodes, max_orb_dim, max_orb_dim), dtype=np_h_dt)
        h_offsite = np.zeros((b_cap, max_edges, max_orb_dim, max_orb_dim), dtype=np_h_dt)
        weights = np.zeros((b_cap,), dtype=np.float32)

        for b, idx in enumerate(indices):
            meta = self.manifest.samples[int(idx)]
            hf = self._get_shard_file(meta.shard_file)
            grp = hf[f"s_{meta.local_idx:06d}"]

            lat_b = np.asarray(grp["lattice"][:], dtype=np.float64)
            coords_b = np.asarray(grp["cart_coords"][:], dtype=np.float64)
            zs_b = np.asarray(grp["atomic_numbers"][:], dtype=np.int32)
            esrc_b = np.asarray(grp["edge_src"][:], dtype=np.int32)
            edst_b = np.asarray(grp["edge_dst"][:], dtype=np.int32)
            shifts_b = np.asarray(grp["cell_shifts"][:], dtype=np.int32)
            conj_b = np.asarray(grp["conj_edge_index"][:], dtype=np.int32)
            hon_b = np.asarray(grp["h_onsite"][:])
            hoff_b = np.asarray(grp["h_offsite"][:])
            son_b = np.asarray(grp["s_onsite"][:])
            soff_b = np.asarray(grp["s_offsite"][:])

            n_real = int(zs_b.shape[0])
            e_real = int(esrc_b.shape[0])
            d_loc = int(hon_b.shape[-1])
            dummy_node = n_real if n_real < max_nodes else 0

            atomic_numbers[b, :n_real] = zs_b
            if n_real < max_nodes:
                atomic_numbers[b, n_real:] = int(zs_b[0])
            species_idx[b, :n_real] = [self._z_to_idx[int(z)] for z in zs_b]
            node_mask[b, :n_real] = True

            if "magnetic_moments" in grp:
                mags_b = np.asarray(grp["magnetic_moments"][:], dtype=np_r_dt)
                if mags_b.ndim == 1:
                    magnetic_moments[b, :n_real, 2] = mags_b
                else:
                    magnetic_moments[b, :n_real] = mags_b

            edge_src[b, :e_real] = esrc_b
            edge_dst[b, :e_real] = edst_b
            if e_real < max_edges:
                edge_src[b, e_real:] = dummy_node
                edge_dst[b, e_real:] = dummy_node
            cell_shifts[b, :e_real] = shifts_b
            if e_real > 0:
                ev_b = coords_b[edst_b] + shifts_b @ lat_b - coords_b[esrc_b]
                edge_vec[b, :e_real] = ev_b.astype(np_r_dt, copy=False)
                edge_dist[b, :e_real] = np.linalg.norm(ev_b, axis=-1).astype(np_r_dt, copy=False)
                conj_edge_index[b, :e_real] = conj_b
                edge_mask[b, :e_real] = True

            lattice[b] = lat_b.astype(np_r_dt, copy=False)
            cart_coords[b, :n_real] = coords_b.astype(np_r_dt, copy=False)

            if use_lr and k_miller is not None and k_mask is not None:
                km_b = enumerate_reciprocal_half_space(lat_b, float(lr_k_cutoff))
                nk_b = int(km_b.shape[0])
                if nk_b > 0:
                    k_miller[b, :nk_b] = km_b
                    k_mask[b, :nk_b] = True

            h_onsite[b, :n_real, :d_loc, :d_loc] = hon_b.astype(np_h_dt, copy=False)
            if e_real > 0:
                h_offsite[b, :e_real, :d_loc, :d_loc] = hoff_b.astype(np_h_dt, copy=False)
            s_onsite[b, :n_real, :d_loc, :d_loc] = son_b.astype(np_h_dt, copy=False)
            if e_real > 0:
                s_offsite[b, :e_real, :d_loc, :d_loc] = soff_b.astype(np_h_dt, copy=False)
            weights[b] = 1.0

        graph_np: dict[str, np.ndarray | None] = {
            "atomic_numbers": atomic_numbers,
            "species_idx": species_idx,
            "magnetic_moments": magnetic_moments,
            "edge_src": edge_src,
            "edge_dst": edge_dst,
            "cell_shifts": cell_shifts,
            "edge_vec": edge_vec,
            "edge_dist": edge_dist,
            "conj_edge_index": conj_edge_index,
            "node_mask": node_mask,
            "edge_mask": edge_mask,
            "lattice": lattice,
            "cart_coords": cart_coords,
            "k_miller": k_miller,
            "k_mask": k_mask,
            "s_onsite": s_onsite,
            "s_offsite": s_offsite,
        }
        return graph_np, h_onsite, h_offsite, weights, real_count

    def compute_species_mean_onsite(
        self,
        *,
        split: str = "train",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Stream shards to compute global per-species `0ee` spatial on-site averages `(S, d_max, d_max)`."""
        indices = self.split_indices(split)
        if not indices:
            indices = list(range(len(self)))

        num_sp = len(self.manifest.species_table)
        sp_dims = tuple(
            sum(2 * l + 1 for l in sh) for sh in self.manifest.species_shell_ls
        )
        d_max = max(sp_dims)
        sums = np.zeros((num_sp, d_max, d_max), dtype=np.float64)
        counts = np.zeros((num_sp,), dtype=np.int64)

        for step, idx in enumerate(indices, start=1):
            meta = self.manifest.samples[idx]
            hf = self._get_shard_file(meta.shard_file)
            grp = hf[f"s_{meta.local_idx:06d}"]
            zs = np.asarray(grp["atomic_numbers"][:], dtype=np.int32)
            h_on = np.asarray(grp["h_onsite"][:])
            spinful = bool(grp.attrs.get("spinful", self.manifest.spinful))

            for ia, z in enumerate(zs):
                sp = self._z_to_idx[int(z)]
                d_sp = sp_dims[sp]
                if spinful:
                    blk = h_on[ia, : 2 * d_sp, : 2 * d_sp]
                    c0_real = 0.5 * np.real(
                        blk[:d_sp, :d_sp] + blk[d_sp : 2 * d_sp, d_sp : 2 * d_sp]
                    )
                else:
                    c0_real = np.real(h_on[ia, :d_sp, :d_sp])
                sums[sp, :d_sp, :d_sp] += c0_real
                counts[sp] += 1

            if progress_cb is not None:
                progress_cb(step, len(indices))

        for sp in range(num_sp):
            if counts[sp] > 0:
                sums[sp] /= float(counts[sp])
        return sums
