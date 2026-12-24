"""Bounded 4-tier caching, decoupled two-loop streaming DFT trainer, dry-run planner, and atomic
resume checkpointing (`R4`).

Implements:
  1. Run-level content-verified shared spline & FFT cache (`RunSharedCache`),
  2. Bounded host-RAM LRU + optional `.npz` disk-shard static cache (`BoundedStaticContextCache`)
     separating inner Bloch metrics (`InnerBlochBundle`, zero orbital grid loading) from outer
     Kohn-Sham grid contexts (`PeriodicOTFContext` / `PeriodicKSContext`),
  3. Host-resident / disk-spilled dynamic target store (`DynamicTargetStore`) keyed strictly by
     stable `structure_id` (eliminating unbounded GPU residency of `w_reg_list`, `damped_targets`,
     and `ht_reg_caches`),
  4. Active outer-context concurrency guard (`ActiveContextTracker`, `live <= 1 + prefetch_depth`),
  5. Exact baseline-equivalent two-loop training scheduler (`run_streaming_unsupervised_schedule`)
     supporting injectable lightweight CPU mock kernels (`T3`) as well as full JAX/Equinox models,
  6. Atomic single-file resume checkpointing (`save_streaming_resume_state` /
     `load_streaming_resume_state`) separate from pure inference `.eqx` best weights.
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import time
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from generative_h.dft.ad_forces import (
    assemble_bloch_overlap_chol_inv_np,
)
from generative_h.dft.ad_forces import (
    compute_one_electron_matrices_cached_np as compute_one_electron_matrices,
)
from generative_h.dft.density_matrix import (
    assemble_bloch_jax,
    build_valid_orbital_indices,
    make_monkhorst_pack_kmesh,
)
from generative_h.dft.geometry_io import (
    DFTBackend,
    GeometryDataset,
    GeometryRecord,
    hash_basis_and_upf_maps,
    load_geometry_dataset,
    validate_dft_backend_options,
)
from generative_h.dft.integrals import compute_ewald_ion_energy_ev
from generative_h.dft.ks_engine import (
    AnyKSContext,
    _choose_fft_grid_shape,
    _jit_diag_density_step,
    _next_smooth_fft_len,
    _pad_periodic_graph_fast_np,
    build_label_free_atomic_density,
    build_periodic_ks_contexts,
    evaluate_ks_energy_and_fock_jit,
)
from generative_h.dft.orb_upf import NormConservingUPF, NumericalOrbitalBasis
from generative_h.dft.otf_blocks import (
    OTFBlockConfig,
    OTFBucketStats,
    PeriodicOTFContext,
    RunSharedCache,
    _NonTriggeringContextMeta,
    compute_vloc_and_nlcc_from_shared_fft,
    get_default_shared_cache,
    partition_active_grid_blocks,
)
from generative_h.dft.unsupervised import (
    UnsupervisedDFTConfig,
    UnsupervisedEpochMetrics,
    _compute_regularized_lowdin_metric,
    _compute_valid_orbital_mae_mev_np,
    _transform_bloch_with_metric,
    _variational_inner_loss_against_target,
    evaluate_against_oracle_samples,
)
from generative_h.graph import PeriodicCrystalGraph, build_periodic_graph
from generative_h.io.abacus import BOHR_TO_ANGSTROM
from generative_h.model import GenerativeHModel

STREAMING_CACHE_SCHEMA_VERSION = "generative_h.streaming_static_cache.v2.0"
RESUME_MAGIC = "GENERATIVE_H_STREAMING_RESUME"
RESUME_SCHEMA_VERSION = "2.0"
FOCK_TARGET_CACHE_MAGIC = "GENERATIVE_H_FOCK_TARGET_CACHE"
FOCK_TARGET_CACHE_SCHEMA_VERSION = "1.0"

ModelT = TypeVar("ModelT")
OptStateT = TypeVar("OptStateT")


class ResumeCheckpointError(ValueError):
    """Raised when a streaming resume checkpoint is missing, corrupted, or incompatible."""


@dataclass
class ActiveContextTracker:
    """Tracks live heavy outer Kohn-Sham grid contexts (`live_count <= 1 + prefetch_depth`)."""

    prefetch_depth: int = 0
    live_count: int = 0
    peak_live_count: int = 0
    total_acquisitions: int = 0
    active_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.prefetch_depth < 0 or self.prefetch_depth > 1:
            raise ValueError(f"prefetch_depth must be 0 or 1, got {self.prefetch_depth}.")

    @property
    def max_allowed(self) -> int:
        return 1 + self.prefetch_depth

    def acquire(self, structure_id: str) -> None:
        self.live_count += 1
        self.total_acquisitions += 1
        self.active_ids.append(structure_id)
        if self.live_count > self.peak_live_count:
            self.peak_live_count = self.live_count
        if self.live_count > self.max_allowed:
            self.live_count -= 1
            self.active_ids.pop()
            raise RuntimeError(
                f"Active heavy KS context limit exceeded while acquiring {structure_id!r}: "
                f"live={self.live_count + 1} > max_allowed={self.max_allowed}."
            )

    def release(self, structure_id: str) -> None:
        if self.live_count <= 0:
            raise RuntimeError(f"Unbalanced ActiveContextTracker.release for {structure_id!r}.")
        self.live_count -= 1
        if structure_id in self.active_ids:
            self.active_ids.remove(structure_id)

    @contextmanager
    def track(self, structure_id: str) -> Iterator[None]:
        self.acquire(structure_id)
        try:
            yield
        finally:
            self.release(structure_id)


@dataclass(frozen=True)
class StaticCacheConfig:
    """Capacity, eviction, and shape-bucketing configuration for `BoundedStaticContextCache`."""

    max_ram_entries: int = 8
    max_ram_bytes: int = 512 * 1024 * 1024
    disk_cache_dir: str | Path | None = None
    max_disk_entries: int = 256
    max_disk_bytes: int = 8 * 1024 * 1024 * 1024
    prefetch_depth: int = 0
    edge_bucket_caps: tuple[int, ...] = (
        64,
        128,
        192,
        256,
        384,
        512,
        768,
        1024,
        2048,
        4096,
        8192,
        11264,
        12288,
        16384,
        24576,
    )
    grid_multiple: int = 4


@dataclass
class StaticCacheStats:
    """Telemetry for static structure cache hit rate, I/O volume, build time, and memory usage (`R4`)."""

    ram_hits: int = 0
    disk_hits: int = 0
    misses: int = 0
    otf_block_builds: int = 0
    vloc_builds: int = 0
    ram_evictions: int = 0
    disk_evictions: int = 0
    bytes_read: int = 0
    bytes_written: int = 0
    ram_bytes_current: int = 0
    disk_bytes_current: int = 0
    ram_entries_current: int = 0
    disk_entries_current: int = 0
    total_build_time_sec: float = 0.0
    inner_bundle_requests: int = 0
    outer_context_checkouts: int = 0
    inner_grid_loads: int = 0
    edge_bucket_promotions: int = 0

    @property
    def total_lookups(self) -> int:
        return self.ram_hits + self.disk_hits + self.misses

    @property
    def hit_rate(self) -> float:
        tot = self.total_lookups
        return float(self.ram_hits + self.disk_hits) / float(tot) if tot > 0 else 0.0


@dataclass(frozen=True)
class InnerBlochBundle:
    """Lightweight Bloch & overlap bundle for inner-loop updates (contains ZERO 3D-FFT or orbital grids)."""

    structure_id: str
    n_real_atoms: int
    n_nodes_pad: int
    d_orb: int
    n_electrons: float
    graph_np: dict[str, np.ndarray]
    s_onsite_np: np.ndarray
    s_offsite_np: np.ndarray
    phases_fwd_np: np.ndarray
    chol_inv_sk_np: np.ndarray
    w_reg_np: np.ndarray
    k_weights_np: np.ndarray
    valid_orb_indices_np: np.ndarray

    def graph_jax(self) -> PeriodicCrystalGraph:
        g = self.graph_np
        has_lr = "lattice" in g and "cart_coords" in g and "k_miller" in g and "k_mask" in g
        return PeriodicCrystalGraph(
            atomic_numbers=jnp.asarray(g["atomic_numbers"], dtype=jnp.int32),
            species_idx=jnp.asarray(g["species_idx"], dtype=jnp.int32),
            magnetic_moments=jnp.asarray(g["magnetic_moments"], dtype=jnp.float64),
            edge_src=jnp.asarray(g["edge_src"], dtype=jnp.int32),
            edge_dst=jnp.asarray(g["edge_dst"], dtype=jnp.int32),
            cell_shifts=jnp.asarray(g["cell_shifts"], dtype=jnp.int32),
            edge_vec=jnp.asarray(g["edge_vec"], dtype=jnp.float64),
            edge_dist=jnp.asarray(g["edge_dist"], dtype=jnp.float64),
            conj_edge_index=jnp.asarray(g["conj_edge_index"], dtype=jnp.int32),
            node_mask=jnp.asarray(g["node_mask"], dtype=bool),
            edge_mask=jnp.asarray(g["edge_mask"], dtype=bool),
            lattice=jnp.asarray(g["lattice"], dtype=jnp.float64) if has_lr else None,
            cart_coords=jnp.asarray(g["cart_coords"], dtype=jnp.float64) if has_lr else None,
            k_miller=jnp.asarray(g["k_miller"], dtype=jnp.int32) if has_lr else None,
            k_mask=jnp.asarray(g["k_mask"], dtype=bool) if has_lr else None,
            s_onsite=jnp.asarray(self.s_onsite_np, dtype=jnp.float64) if has_lr else None,
            s_offsite=jnp.asarray(self.s_offsite_np, dtype=jnp.float64) if has_lr else None,
        )


@dataclass
class _CachedStaticEntry:
    """Host-NumPy static cache payload for a single structure (serializable to `.npz` shard)."""

    cache_key: str
    structure_id: str
    n_real_atoms: int
    n_nodes_pad: int
    n_edges_pad: int
    d_orb: int
    n_electrons: float
    e_ewald_ev: float
    grid_shape: tuple[int, int, int]
    graph_np: dict[str, np.ndarray]
    s_onsite: np.ndarray
    s_offsite: np.ndarray
    h1e_onsite_ev: np.ndarray
    h1e_offsite_ev: np.ndarray
    k_frac: np.ndarray
    k_weights: np.ndarray
    phases_fwd: np.ndarray
    chol_inv_sk: np.ndarray
    w_reg: np.ndarray
    valid_orb_indices: np.ndarray
    # Optional OTF block static arrays populated on first outer-loop checkout
    otf_arrays: dict[str, np.ndarray] | None = None
    otf_bucket_stats: OTFBucketStats | None = None

    def estimate_nbytes(self) -> int:
        total = 256
        for arr in self.graph_np.values():
            total += int(arr.nbytes)
        for arr in (
            self.s_onsite,
            self.s_offsite,
            self.h1e_onsite_ev,
            self.h1e_offsite_ev,
            self.k_frac,
            self.k_weights,
            self.phases_fwd,
            self.chol_inv_sk,
            self.w_reg,
            self.valid_orb_indices,
        ):
            total += int(arr.nbytes)
        if self.otf_arrays is not None:
            for arr in self.otf_arrays.values():
                total += int(arr.nbytes)
        return total

    def to_inner_bundle(self) -> InnerBlochBundle:
        return InnerBlochBundle(
            structure_id=self.structure_id,
            n_real_atoms=self.n_real_atoms,
            n_nodes_pad=self.n_nodes_pad,
            d_orb=self.d_orb,
            n_electrons=self.n_electrons,
            graph_np=self.graph_np,
            s_onsite_np=self.s_onsite,
            s_offsite_np=self.s_offsite,
            phases_fwd_np=self.phases_fwd,
            chol_inv_sk_np=self.chol_inv_sk,
            w_reg_np=self.w_reg,
            k_weights_np=self.k_weights,
            valid_orb_indices_np=self.valid_orb_indices,
        )


def _graph_to_np_dict(graph: PeriodicCrystalGraph) -> dict[str, np.ndarray]:
    out = {
        "atomic_numbers": np.asarray(graph.atomic_numbers, dtype=np.int32),
        "species_idx": np.asarray(graph.species_idx, dtype=np.int32),
        "magnetic_moments": np.asarray(graph.magnetic_moments, dtype=np.float64),
        "edge_src": np.asarray(graph.edge_src, dtype=np.int32),
        "edge_dst": np.asarray(graph.edge_dst, dtype=np.int32),
        "cell_shifts": np.asarray(graph.cell_shifts, dtype=np.int32),
        "edge_vec": np.asarray(graph.edge_vec, dtype=np.float64),
        "edge_dist": np.asarray(graph.edge_dist, dtype=np.float64),
        "conj_edge_index": np.asarray(graph.conj_edge_index, dtype=np.int32),
        "node_mask": np.asarray(graph.node_mask, dtype=bool),
        "edge_mask": np.asarray(graph.edge_mask, dtype=bool),
    }
    if (
        graph.lattice is not None
        and graph.cart_coords is not None
        and graph.k_miller is not None
        and graph.k_mask is not None
    ):
        out["lattice"] = np.asarray(graph.lattice, dtype=np.float64)
        out["cart_coords"] = np.asarray(graph.cart_coords, dtype=np.float64)
        out["k_miller"] = np.asarray(graph.k_miller, dtype=np.int32)
        out["k_mask"] = np.asarray(graph.k_mask, dtype=bool)
    return out


def _select_edge_bucket(
    e_real: int,
    edge_bucket_caps: Sequence[int],
) -> tuple[int, bool]:
    needed = e_real + 1
    caps = sorted(int(c) for c in edge_bucket_caps if c > 0)
    base_cap = caps[0] if caps else needed
    for c in caps:
        if c >= needed:
            return c, c > base_cap
    # Dynamic promotion without neighbor truncation (R2.4)
    promoted = int(math.ceil(needed / 256.0)) * 256
    return promoted, True


def _choose_bucketed_grid_shape(
    lat_bohr: np.ndarray,
    ecut_rho_ry: float,
    grid_multiple: int = 4,
) -> tuple[int, int, int]:
    raw = _choose_fft_grid_shape(lat_bohr, ecut_rho_ry)
    mult = max(2, int(grid_multiple))
    dims = tuple(_next_smooth_fft_len(n, multiple=mult) for n in raw)
    return (dims[0], dims[1], dims[2])


def resolve_supercell_kmesh(
    lattice_angstrom: np.ndarray,
    kmesh: tuple[int, int, int],
    reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
) -> tuple[int, int, int]:
    """Return explicit `kmesh` or inverse-scaled supercell Monkhorst-Pack mesh when `reference_lattice_norms_angstrom` is given."""
    if reference_lattice_norms_angstrom is None:
        return (max(1, int(kmesh[0])), max(1, int(kmesh[1])), max(1, int(kmesh[2])))
    s1 = max(
        1,
        int(round(float(np.linalg.norm(lattice_angstrom[0])) / reference_lattice_norms_angstrom[0])),
    )
    s2 = max(
        1,
        int(round(float(np.linalg.norm(lattice_angstrom[1])) / reference_lattice_norms_angstrom[1])),
    )
    s3 = max(
        1,
        int(round(float(np.linalg.norm(lattice_angstrom[2])) / reference_lattice_norms_angstrom[2])),
    )
    return (
        max(1, int(math.ceil(kmesh[0] / s1))),
        max(1, int(math.ceil(kmesh[1] / s2))),
        max(1, int(math.ceil(kmesh[2] / s3))),
    )


class BoundedStaticContextCache:
    """Content-addressed bounded host-RAM LRU + `.npz` disk-shard cache for static structure tensors (`R4`)."""

    def __init__(
        self,
        basis_map: Mapping[int, NumericalOrbitalBasis],
        upf_map: Mapping[int, NormConservingUPF],
        *,
        backend: DFTBackend = "otf",
        species_table: Sequence[int] = (6,),
        cutoff_angstrom: float = 8.7,
        ecut_rho_ry: float = 140.0,
        kmesh: tuple[int, int, int] = (3, 3, 1),
        reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
        time_reversal_reduce_kmesh: bool = True,
        lowdin_reg_eps: float = 0.25,
        otf_block_config: OTFBlockConfig | None = None,
        cache_config: StaticCacheConfig | None = None,
        shared_cache: RunSharedCache | None = None,
        lr_k_cutoff: float | None = None,
    ) -> None:
        self.backend: DFTBackend = validate_dft_backend_options(
            backend, xc_functional="PBE", dtype=jnp.float64
        )
        self.basis_map = basis_map
        self.upf_map = upf_map
        self.species_table = tuple(int(z) for z in species_table)
        self.cutoff_angstrom = float(cutoff_angstrom)
        self.ecut_rho_ry = float(ecut_rho_ry)
        self.kmesh = (int(kmesh[0]), int(kmesh[1]), int(kmesh[2]))
        self.reference_lattice_norms_angstrom = reference_lattice_norms_angstrom
        self.time_reversal_reduce_kmesh = bool(time_reversal_reduce_kmesh)
        self.lowdin_reg_eps = float(lowdin_reg_eps)
        self.otf_block_config = OTFBlockConfig() if otf_block_config is None else otf_block_config
        self.cache_config = StaticCacheConfig() if cache_config is None else cache_config
        self.shared_cache = get_default_shared_cache() if shared_cache is None else shared_cache
        self.lr_k_cutoff: float | None = None if lr_k_cutoff is None else float(lr_k_cutoff)

        self._basis_upf_digest = hash_basis_and_upf_maps(
            self.basis_map, self.upf_map, self.species_table
        )
        self.tracker = ActiveContextTracker(prefetch_depth=self.cache_config.prefetch_depth)
        self.stats = StaticCacheStats()
        self._ram_lru: OrderedDict[str, tuple[_CachedStaticEntry, int]] = OrderedDict()
        self._disk_lru: OrderedDict[str, tuple[Path, int]] = OrderedDict()

        self._disk_dir: Path | None = (
            Path(self.cache_config.disk_cache_dir)
            if self.cache_config.disk_cache_dir is not None
            else None
        )
        if self._disk_dir is not None:
            self._disk_dir.mkdir(parents=True, exist_ok=True)
            existing = sorted(self._disk_dir.glob("static_*.npz"), key=lambda p: p.stat().st_mtime)
            for p in existing:
                key_part = p.stem[len("static_") :]
                sz = int(p.stat().st_size)
                self._disk_lru[key_part] = (p, sz)
                self.stats.disk_bytes_current += sz
            self.stats.disk_entries_current = len(self._disk_lru)
            self._enforce_disk_budget()

    def compute_cache_key(self, record: GeometryRecord) -> str:
        """Compute full content-addressed SHA-256 key covering geometry, basis/UPF, cutoffs, grid, kmesh, and precision."""
        st = record.structure
        lat_bohr = st.lattice / BOHR_TO_ANGSTROM
        grid_shape = _choose_bucketed_grid_shape(
            lat_bohr, self.ecut_rho_ry, self.cache_config.grid_multiple
        )
        eff_kmesh = resolve_supercell_kmesh(
            st.lattice, self.kmesh, self.reference_lattice_norms_angstrom
        )
        bcfg = self.otf_block_config

        h = hashlib.sha256()
        meta = (
            f"ver={STREAMING_CACHE_SCHEMA_VERSION};backend={self.backend};dtype=float64;"
            f"sp={self.species_table};bupf={self._basis_upf_digest};"
            f"rcut_g={self.cutoff_angstrom:.12g};ecut={self.ecut_rho_ry:.12g};"
            f"grid={grid_shape};kmesh={eff_kmesh};tr={int(self.time_reversal_reduce_kmesh)};"
            f"eps_s={self.lowdin_reg_eps:.12g};ebuckets={self.cache_config.edge_bucket_caps};"
            f"otf_pts={bcfg.target_block_points};pbc={bcfg.point_bucket_caps};"
            f"ibc={bcfg.image_bucket_caps};bcb={bcfg.block_count_buckets};"
            f"mic={bcfg.max_image_cap};bpm={bcfg.block_pad_multiple};"
            f"iepb={int(bcfg.include_empty_padding_block)};sbs={bcfg.shuffle_blocks_seed};"
            + (f"lrk={self.lr_k_cutoff:.12g};" if self.lr_k_cutoff is not None else "")
        )
        h.update(meta.encode("utf-8"))
        h.update(np.ascontiguousarray(st.lattice, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(st.atomic_numbers, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(st.cart_coords, dtype=np.float64).tobytes())
        return h.hexdigest()

    def _enforce_ram_budget(self) -> None:
        max_ent = max(0, int(self.cache_config.max_ram_entries))
        max_b = max(0, int(self.cache_config.max_ram_bytes))
        while self._ram_lru and (
            len(self._ram_lru) > max_ent or self.stats.ram_bytes_current > max_b
        ):
            _, (_, sz) = self._ram_lru.popitem(last=False)
            self.stats.ram_bytes_current -= sz
            self.stats.ram_evictions += 1
        self.stats.ram_entries_current = len(self._ram_lru)

    def _enforce_disk_budget(self) -> None:
        if self._disk_dir is None:
            return
        max_ent = max(0, int(self.cache_config.max_disk_entries))
        max_b = max(0, int(self.cache_config.max_disk_bytes))
        while self._disk_lru and (
            len(self._disk_lru) > max_ent or self.stats.disk_bytes_current > max_b
        ):
            _, (path_ev, sz) = self._disk_lru.popitem(last=False)
            if path_ev.exists():
                path_ev.unlink()
            self.stats.disk_bytes_current -= sz
            self.stats.disk_evictions += 1
        self.stats.disk_entries_current = len(self._disk_lru)

    def _put_ram(self, key: str, entry: _CachedStaticEntry) -> None:
        if key in self._ram_lru:
            _, old_sz = self._ram_lru.pop(key)
            self.stats.ram_bytes_current -= old_sz
        sz = entry.estimate_nbytes()
        if self.cache_config.max_ram_entries > 0 and sz <= self.cache_config.max_ram_bytes:
            self._ram_lru[key] = (entry, sz)
            self.stats.ram_bytes_current += sz
            self._enforce_ram_budget()
        else:
            self.stats.ram_entries_current = len(self._ram_lru)

    def _write_disk_shard(self, key: str, entry: _CachedStaticEntry) -> None:
        if self._disk_dir is None or self.cache_config.max_disk_entries <= 0:
            return
        shard_path = self._disk_dir / f"static_{key}.npz"
        tmp_path = self._disk_dir / f".tmp_static_{key}_{os.getpid()}.npz"

        payload: dict[str, Any] = {
            "meta_json": np.array(
                json.dumps(
                    {
                        "cache_key": entry.cache_key,
                        "structure_id": entry.structure_id,
                        "n_real_atoms": entry.n_real_atoms,
                        "n_nodes_pad": entry.n_nodes_pad,
                        "n_edges_pad": entry.n_edges_pad,
                        "d_orb": entry.d_orb,
                        "n_electrons": entry.n_electrons,
                        "e_ewald_ev": entry.e_ewald_ev,
                        "grid_shape": list(entry.grid_shape),
                        "has_otf": entry.otf_arrays is not None,
                        "otf_bucket_stats": (
                            asdict(entry.otf_bucket_stats)
                            if entry.otf_bucket_stats is not None
                            else None
                        ),
                    }
                )
            ),
            "s_onsite": entry.s_onsite,
            "s_offsite": entry.s_offsite,
            "h1e_onsite_ev": entry.h1e_onsite_ev,
            "h1e_offsite_ev": entry.h1e_offsite_ev,
            "k_frac": entry.k_frac,
            "k_weights": entry.k_weights,
            "phases_fwd": entry.phases_fwd,
            "chol_inv_sk": entry.chol_inv_sk,
            "w_reg": entry.w_reg,
            "valid_orb_indices": entry.valid_orb_indices,
        }
        for gk, gv in entry.graph_np.items():
            payload[f"g_{gk}"] = gv
        if entry.otf_arrays is not None:
            for ok, ov in entry.otf_arrays.items():
                payload[f"otf_{ok}"] = ov

        with tmp_path.open("wb") as f_out:
            np.savez(f_out, **payload)
        os.replace(tmp_path, shard_path)
        sz = int(shard_path.stat().st_size)
        self.stats.bytes_written += sz

        if key in self._disk_lru:
            _, old_sz = self._disk_lru.pop(key)
            self.stats.disk_bytes_current -= old_sz
        if sz <= self.cache_config.max_disk_bytes:
            self._disk_lru[key] = (shard_path, sz)
            self.stats.disk_bytes_current += sz
            self._enforce_disk_budget()
        else:
            shard_path.unlink(missing_ok=True)
            self.stats.disk_entries_current = len(self._disk_lru)

    def _read_disk_shard(self, key: str, structure_id: str) -> _CachedStaticEntry | None:
        if self._disk_dir is None or key not in self._disk_lru:
            return None
        shard_path, sz = self._disk_lru.pop(key)
        if not shard_path.is_file():
            self.stats.disk_bytes_current -= sz
            self.stats.disk_entries_current = len(self._disk_lru)
            return None
        self._disk_lru[key] = (shard_path, sz)
        self.stats.bytes_read += sz

        with np.load(shard_path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            graph_np = {
                k: np.array(data[f"g_{k}"])
                for k in (
                    "atomic_numbers",
                    "species_idx",
                    "magnetic_moments",
                    "edge_src",
                    "edge_dst",
                    "cell_shifts",
                    "edge_vec",
                    "edge_dist",
                    "conj_edge_index",
                    "node_mask",
                    "edge_mask",
                )
            }
            for opt_k in ("lattice", "cart_coords", "k_miller", "k_mask"):
                if f"g_{opt_k}" in data:
                    graph_np[opt_k] = np.array(data[f"g_{opt_k}"])
            otf_arrays: dict[str, np.ndarray] | None = None
            otf_stats: OTFBucketStats | None = None
            if meta.get("has_otf"):
                otf_arrays = {
                    k: np.array(data[f"otf_{k}"])
                    for k in (
                        "blk_grid_idx",
                        "blk_point_mask",
                        "blk_img_centers_bohr",
                        "blk_img_sp_idx",
                        "blk_img_valid",
                        "blk_pair_is_onsite",
                        "blk_pair_is_offsite",
                        "blk_pair_idx",
                    )
                }
                # Older shards have the mapping only. Fill the potential lazily on checkout.
                if "otf_vloc_full_ha" in data:
                    otf_arrays["vloc_full_ha"] = np.array(data["otf_vloc_full_ha"])
                if "otf_rho_core_full_bohr3" in data:
                    otf_arrays["rho_core_full_bohr3"] = np.array(data["otf_rho_core_full_bohr3"])
                raw_st = meta["otf_bucket_stats"]
                raw_st["selected_bucket"] = tuple(raw_st["selected_bucket"])
                otf_stats = OTFBucketStats(**raw_st)

            n_real_m = int(meta["n_real_atoms"])
            d_orb_m = int(meta["d_orb"])
            valid_orb_np = (
                np.array(data["valid_orb_indices"], dtype=np.int32)
                if "valid_orb_indices" in data
                else np.arange(n_real_m * d_orb_m, dtype=np.int32)
            )

            return _CachedStaticEntry(
                cache_key=key,
                structure_id=structure_id,
                n_real_atoms=n_real_m,
                n_nodes_pad=int(meta["n_nodes_pad"]),
                n_edges_pad=int(meta["n_edges_pad"]),
                d_orb=d_orb_m,
                n_electrons=float(meta["n_electrons"]),
                e_ewald_ev=float(meta["e_ewald_ev"]),
                grid_shape=tuple(int(x) for x in meta["grid_shape"]),  # type: ignore[arg-type]
                graph_np=graph_np,
                s_onsite=np.array(data["s_onsite"]),
                s_offsite=np.array(data["s_offsite"]),
                h1e_onsite_ev=np.array(data["h1e_onsite_ev"]),
                h1e_offsite_ev=np.array(data["h1e_offsite_ev"]),
                k_frac=np.array(data["k_frac"]),
                k_weights=np.array(data["k_weights"]),
                phases_fwd=np.array(data["phases_fwd"]),
                chol_inv_sk=np.array(data["chol_inv_sk"]),
                w_reg=np.array(data["w_reg"]),
                valid_orb_indices=valid_orb_np,
                otf_arrays=otf_arrays,
                otf_bucket_stats=otf_stats,
            )

    def _build_base_static_entry(self, key: str, record: GeometryRecord) -> _CachedStaticEntry:
        t0 = time.perf_counter()
        st = record.structure
        raw_graph = build_periodic_graph(
            st, cutoff=self.cutoff_angstrom, species_table=self.species_table
        )
        n_real = len(st.atomic_numbers)
        e_real = int(np.sum(np.asarray(raw_graph.edge_mask)))
        nodes_pad = n_real + 1
        edges_pad, promoted = _select_edge_bucket(e_real, self.cache_config.edge_bucket_caps)
        if promoted:
            self.stats.edge_bucket_promotions += 1

        p_graph = _pad_periodic_graph_fast_np(
            raw_graph,
            nodes_pad,
            edges_pad,
            self.cutoff_angstrom,
            lr_k_cutoff=self.lr_k_cutoff,
        )
        s_on, s_off, h1_on, h1_off = compute_one_electron_matrices(
            st, p_graph, self.basis_map, self.upf_map
        )
        e_ewald = float(compute_ewald_ion_energy_ev(st, self.upf_map))

        lat_bohr = st.lattice / BOHR_TO_ANGSTROM
        grid_shape = _choose_bucketed_grid_shape(
            lat_bohr, self.ecut_rho_ry, self.cache_config.grid_multiple
        )
        eff_kmesh = resolve_supercell_kmesh(
            st.lattice, self.kmesh, self.reference_lattice_norms_angstrom
        )
        k_frac_np, k_weights_np = make_monkhorst_pack_kmesh(
            eff_kmesh[0], eff_kmesh[1], eff_kmesh[2], time_reversal_reduce=self.time_reversal_reduce_kmesh
        )

        graph_np = _graph_to_np_dict(p_graph)
        src_e = graph_np["edge_src"]
        dst_e = graph_np["edge_dst"]
        emask_e = graph_np["edge_mask"]
        shifts_np = graph_np["cell_shifts"].astype(np.float64)
        phases_fwd_np = np.exp(2.0j * np.pi * (k_frac_np @ shifts_np.T))

        struct_species = tuple(sorted({int(z) for z in st.atomic_numbers}))
        d_max = max(self.basis_map[z].num_orbitals for z in struct_species)
        valid_orb_idx_np = build_valid_orbital_indices(st.atomic_numbers, self.basis_map, d_max)
        chol_inv_np = assemble_bloch_overlap_chol_inv_np(
            s_on, s_off, phases_fwd_np, src_e, dst_e, emask_e, valid_orb_idx_np, n_real, d_max
        )
        w_reg_np = np.asarray(
            _compute_regularized_lowdin_metric(
                jnp.asarray(chol_inv_np, dtype=jnp.complex128),
                jnp.asarray(self.lowdin_reg_eps, dtype=jnp.float64),
            ),
            dtype=np.complex128,
        )
        n_elec = sum(float(self.upf_map[int(z)].z_valence) for z in st.atomic_numbers)

        self.stats.total_build_time_sec += time.perf_counter() - t0
        return _CachedStaticEntry(
            cache_key=key,
            structure_id=record.structure_id,
            n_real_atoms=n_real,
            n_nodes_pad=nodes_pad,
            n_edges_pad=edges_pad,
            d_orb=d_max,
            n_electrons=n_elec,
            e_ewald_ev=e_ewald,
            grid_shape=grid_shape,
            graph_np=graph_np,
            s_onsite=np.asarray(s_on, dtype=np.float64),
            s_offsite=np.asarray(s_off, dtype=np.float64),
            h1e_onsite_ev=np.asarray(h1_on, dtype=np.float64),
            h1e_offsite_ev=np.asarray(h1_off, dtype=np.float64),
            k_frac=k_frac_np,
            k_weights=k_weights_np,
            phases_fwd=phases_fwd_np,
            chol_inv_sk=chol_inv_np,
            w_reg=w_reg_np,
            valid_orb_indices=valid_orb_idx_np,
        )

    def _get_or_create_entry(self, record: GeometryRecord) -> _CachedStaticEntry:
        key = self.compute_cache_key(record)
        if key in self._ram_lru:
            entry, sz = self._ram_lru.pop(key)
            self._ram_lru[key] = (entry, sz)
            self.stats.ram_hits += 1
            return entry

        disk_entry = self._read_disk_shard(key, record.structure_id)
        if disk_entry is not None:
            self.stats.disk_hits += 1
            self._put_ram(key, disk_entry)
            return disk_entry

        self.stats.misses += 1
        entry = self._build_base_static_entry(key, record)
        self._put_ram(key, entry)
        self._write_disk_shard(key, entry)
        return entry

    def get_inner_bundle(self, record: GeometryRecord) -> InnerBlochBundle:
        """Retrieve `InnerBlochBundle` for inner updates without loading any 3D-FFT or orbital grid arrays."""
        self.stats.inner_bundle_requests += 1
        entry = self._get_or_create_entry(record)
        return entry.to_inner_bundle()

    @contextmanager
    def checkout_outer_context(self, record: GeometryRecord) -> Iterator[AnyKSContext]:
        """Materialize a single active outer Kohn-Sham context under `ActiveContextTracker` (`<= 1 + prefetch`)."""
        self.stats.outer_context_checkouts += 1
        with self.tracker.track(record.structure_id):
            entry = self._get_or_create_entry(record)
            st = record.structure

            if self.backend == "otf":
                struct_species = tuple(sorted({int(z) for z in st.atomic_numbers}))
                if entry.otf_arrays is None or entry.otf_bucket_stats is None:
                    t0 = time.perf_counter()
                    p_graph = entry.to_inner_bundle().graph_jax()
                    (
                        blk_grid_idx,
                        blk_point_mask,
                        blk_img_centers,
                        blk_img_sp,
                        blk_img_valid,
                        blk_pair_on,
                        blk_pair_off,
                        blk_pair_idx,
                        b_stats,
                    ) = partition_active_grid_blocks(
                        st,
                        p_graph,
                        self.basis_map,
                        struct_species,
                        entry.grid_shape,
                        block_cfg=self.otf_block_config,
                    )
                    entry.otf_arrays = {
                        "blk_grid_idx": blk_grid_idx,
                        "blk_point_mask": blk_point_mask,
                        "blk_img_centers_bohr": blk_img_centers,
                        "blk_img_sp_idx": blk_img_sp,
                        "blk_img_valid": blk_img_valid,
                        "blk_pair_is_onsite": blk_pair_on,
                        "blk_pair_is_offsite": blk_pair_off,
                        "blk_pair_idx": blk_pair_idx,
                    }
                    entry.otf_bucket_stats = b_stats
                    self.stats.otf_block_builds += 1
                    self.stats.total_build_time_sec += time.perf_counter() - t0

                lat_bohr = st.lattice / BOHR_TO_ANGSTROM
                n1, n2, n3 = entry.grid_shape
                omega = abs(float(np.linalg.det(lat_bohr)))
                dv = omega / float(n1 * n2 * n3)
                basis_table = self.shared_cache.get_compiled_basis_table(
                    self.basis_map, self.upf_map, struct_species
                )
                oa = entry.otf_arrays
                assert oa is not None and entry.otf_bucket_stats is not None
                needs_nlcc = any(
                    self.upf_map[z].has_nlcc and self.upf_map[z].rho_core_bohr3 is not None
                    for z in struct_species
                )
                # The local pseudopotential & NLCC density are geometry-only. Keep them in the same
                # bounded host/disk entry as the block map, never in a device list.
                if "vloc_full_ha" not in oa or (needs_nlcc and "rho_core_full_bohr3" not in oa):
                    t0 = time.perf_counter()
                    vloc_r, rho_core_r, g_cart_m, coul_k = compute_vloc_and_nlcc_from_shared_fft(
                        st, self.upf_map, entry.grid_shape, shared_cache=self.shared_cache
                    )
                    oa["vloc_full_ha"] = np.ascontiguousarray(vloc_r)
                    if rho_core_r is not None:
                        oa["rho_core_full_bohr3"] = np.ascontiguousarray(rho_core_r)
                    self.stats.vloc_builds += 1
                    self.stats.total_build_time_sec += time.perf_counter() - t0
                    self._put_ram(entry.cache_key, entry)
                    self._write_disk_shard(entry.cache_key, entry)
                else:
                    vloc_r = oa["vloc_full_ha"]
                    rho_core_r = oa.get("rho_core_full_bohr3", None)
                    _, _, g_cart_m, coul_k, _ = self.shared_cache.get_iso_lattice_fft_constants(
                        lat_bohr, entry.grid_shape, self.upf_map, struct_species
                    )
                ctx: AnyKSContext = PeriodicOTFContext(
                    _meta=_NonTriggeringContextMeta(
                        name=record.structure_id, bucket_stats=entry.otf_bucket_stats
                    ),
                    species_table=self.species_table,
                    n_real_atoms=entry.n_real_atoms,
                    d_orb=entry.d_orb,
                    n_electrons=entry.n_electrons,
                    grid_shape=entry.grid_shape,
                    n_blocks_pad=entry.otf_bucket_stats.num_blocks_padded,
                    pts_cap=entry.otf_bucket_stats.pts_cap,
                    img_cap=entry.otf_bucket_stats.img_cap,
                    atomic_numbers_real=jnp.asarray(st.atomic_numbers, dtype=jnp.int32),
                    fermi_energy_ref_arr=jnp.asarray(float(st.fermi_energy_ev), dtype=jnp.float64),
                    lattice_angstrom=jnp.asarray(st.lattice, dtype=jnp.float64),
                    cart_coords_angstrom=jnp.asarray(st.cart_coords, dtype=jnp.float64),
                    lattice_bohr=jnp.asarray(lat_bohr, dtype=jnp.float64),
                    graph=entry.to_inner_bundle().graph_jax(),
                    e_ewald_ev=jnp.asarray(entry.e_ewald_ev, dtype=jnp.float64),
                    omega_bohr3=jnp.asarray(omega, dtype=jnp.float64),
                    dv_bohr3=jnp.asarray(dv, dtype=jnp.float64),
                    s_onsite=jnp.asarray(entry.s_onsite, dtype=jnp.float64),
                    s_offsite=jnp.asarray(entry.s_offsite, dtype=jnp.float64),
                    h1e_onsite_ev=jnp.asarray(entry.h1e_onsite_ev, dtype=jnp.float64),
                    h1e_offsite_ev=jnp.asarray(entry.h1e_offsite_ev, dtype=jnp.float64),
                    k_frac=jnp.asarray(entry.k_frac, dtype=jnp.float64),
                    k_weights=jnp.asarray(entry.k_weights, dtype=jnp.float64),
                    phases_fwd=jnp.asarray(entry.phases_fwd, dtype=jnp.complex128),
                    chol_inv_sk=jnp.asarray(entry.chol_inv_sk, dtype=jnp.complex128),
                    valid_orb_indices=jnp.asarray(entry.valid_orb_indices, dtype=jnp.int32),
                    basis_table=basis_table,
                    vloc_full_ha=jnp.asarray(vloc_r, dtype=jnp.float64),
                    g_cart_masked=jnp.asarray(g_cart_m, dtype=jnp.float64),
                    coulomb_kernel=jnp.asarray(coul_k, dtype=jnp.float64),
                    blk_grid_idx=jnp.asarray(oa["blk_grid_idx"], dtype=jnp.int32),
                    blk_point_mask=jnp.asarray(oa["blk_point_mask"], dtype=jnp.float64),
                    blk_img_centers_bohr=jnp.asarray(oa["blk_img_centers_bohr"], dtype=jnp.float64),
                    blk_img_sp_idx=jnp.asarray(oa["blk_img_sp_idx"], dtype=jnp.int32),
                    blk_img_valid=jnp.asarray(oa["blk_img_valid"], dtype=bool),
                    blk_pair_is_onsite=jnp.asarray(oa["blk_pair_is_onsite"], dtype=bool),
                    blk_pair_is_offsite=jnp.asarray(oa["blk_pair_is_offsite"], dtype=bool),
                    blk_pair_idx=jnp.asarray(oa["blk_pair_idx"], dtype=jnp.int32),
                    rho_core_full_bohr3=(
                        None if rho_core_r is None else jnp.asarray(rho_core_r, dtype=jnp.float64)
                    ),
                )
            else:
                eff_kmesh = resolve_supercell_kmesh(
                    st.lattice, self.kmesh, self.reference_lattice_norms_angstrom
                )
                raw_g = build_periodic_graph(
                    st, cutoff=self.cutoff_angstrom, species_table=self.species_table
                )
                dense_list = build_periodic_ks_contexts(
                    [(record.structure_id, st, raw_g)],
                    self.basis_map,
                    self.upf_map,
                    cutoff_angstrom=self.cutoff_angstrom,
                    ecut_rho_ry=self.ecut_rho_ry,
                    base_kmesh=eff_kmesh,
                    species_table=self.species_table,
                    backend="dense",
                    lr_k_cutoff=self.lr_k_cutoff,
                )
                ctx = dense_list[0]

            yield ctx
            del ctx


class DynamicTargetStore:
    """Host-RAM / disk-spilled mixed Kohn-Sham Fock target store keyed strictly by `structure_id` (`R4`)."""

    def __init__(
        self,
        *,
        max_host_entries: int | None = None,
        spill_dir: str | Path | None = None,
    ) -> None:
        self.max_host_entries = max_host_entries
        self.spill_dir: Path | None = Path(spill_dir) if spill_dir is not None else None
        if self.spill_dir is not None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
        self._host_lru: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._known_ids: set[str] = set()

    def _spill_path(self, structure_id: str) -> Path:
        assert self.spill_dir is not None
        digest = hashlib.sha256(structure_id.encode("utf-8")).hexdigest()[:24]
        return self.spill_dir / f"target_{digest}.npz"

    def _evict_if_needed(self) -> None:
        if self.max_host_entries is None:
            return
        while len(self._host_lru) > self.max_host_entries:
            sid, (t_on, t_off) = self._host_lru.popitem(last=False)
            if self.spill_dir is not None:
                np.savez(self._spill_path(sid), target_on=t_on, target_off=t_off)
            else:
                raise ValueError(
                    "DynamicTargetStore exceeded max_host_entries without spill_dir configured."
                )

    def has_target(self, structure_id: str) -> bool:
        return structure_id in self._known_ids

    def get_target(self, structure_id: str) -> tuple[np.ndarray, np.ndarray]:
        if structure_id not in self._known_ids:
            raise KeyError(f"No dynamic mixed target recorded for structure_id={structure_id!r}.")
        if structure_id in self._host_lru:
            pair = self._host_lru.pop(structure_id)
            self._host_lru[structure_id] = pair
            return pair
        if self.spill_dir is not None:
            sp = self._spill_path(structure_id)
            with np.load(sp, allow_pickle=False) as d:
                pair = (np.array(d["target_on"]), np.array(d["target_off"]))
            self._host_lru[structure_id] = pair
            self._evict_if_needed()
            return pair
        raise KeyError(f"Target for {structure_id!r} missing from host store.")

    def set_target(
        self,
        structure_id: str,
        target_on: np.ndarray | Array,
        target_off: np.ndarray | Array,
    ) -> tuple[np.ndarray, np.ndarray]:
        on_np = np.array(np.asarray(target_on), dtype=np.float64, copy=True)
        off_np = np.array(np.asarray(target_off), dtype=np.float64, copy=True)
        if structure_id in self._host_lru:
            self._host_lru.pop(structure_id)
        self._host_lru[structure_id] = (on_np, off_np)
        self._known_ids.add(structure_id)
        self._evict_if_needed()
        return (on_np, off_np)

    def update_mixed_target(
        self,
        structure_id: str,
        h_ks_on: np.ndarray | Array,
        h_ks_off: np.ndarray | Array,
        mix_beta: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        on_np = np.asarray(h_ks_on, dtype=np.float64)
        off_np = np.asarray(h_ks_off, dtype=np.float64)
        beta = float(np.clip(mix_beta, 0.05, 1.0))
        if not self.has_target(structure_id) or beta >= 0.999:
            return self.set_target(structure_id, on_np, off_np)
        prev_on, prev_off = self.get_target(structure_id)
        mixed_on = (1.0 - beta) * prev_on + beta * on_np
        mixed_off = (1.0 - beta) * prev_off + beta * off_np
        return self.set_target(structure_id, mixed_on, mixed_off)

    def update_prediction_anchored_target(
        self,
        structure_id: str,
        h_pred_on: np.ndarray | Array,
        h_pred_off: np.ndarray | Array,
        h_ks_on: np.ndarray | Array,
        h_ks_off: np.ndarray | Array,
        mix_beta: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Set `H_target = (1 - beta) * H_pred + beta * H_KS(H_pred)` (no stale-target lag)."""
        pred_on_np = np.asarray(h_pred_on, dtype=np.float64)
        pred_off_np = np.asarray(h_pred_off, dtype=np.float64)
        ks_on_np = np.asarray(h_ks_on, dtype=np.float64)
        ks_off_np = np.asarray(h_ks_off, dtype=np.float64)
        beta = float(np.clip(mix_beta, 0.05, 1.0))
        if beta >= 0.999:
            return self.set_target(structure_id, ks_on_np, ks_off_np)
        mixed_on = (1.0 - beta) * pred_on_np + beta * ks_on_np
        mixed_off = (1.0 - beta) * pred_off_np + beta * ks_off_np
        return self.set_target(structure_id, mixed_on, mixed_off)

    def snapshot_dict(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {sid: self.get_target(sid) for sid in sorted(self._known_ids)}

    def load_snapshot(self, mapping: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self._host_lru.clear()
        self._known_ids.clear()
        for sid, (t_on, t_off) in mapping.items():
            self.set_target(sid, t_on, t_off)


@dataclass(frozen=True)
class OuterEvalOutput:
    """Per-structure Kohn-Sham evaluation result returned by `outer_fock_fn`."""

    e_free_per_atom_ev: float
    h_ks_onsite_np: np.ndarray
    h_ks_offsite_np: np.ndarray
    scf_onsite_mae_mev: float
    scf_offsite_mae_mev: float
    scf_overall_mae_mev: float
    h_pred_onsite_np: np.ndarray | None = None
    h_pred_offsite_np: np.ndarray | None = None


@dataclass(frozen=True)
class FockTargetEntry:
    """Single-structure converged Kohn-Sham Fock target cached for cross-run reuse."""

    h_onsite_np: np.ndarray
    h_offsite_np: np.ndarray
    scf_overall_mae_mev: float
    e_free_per_atom_ev: float
    geom_sha256: str


@dataclass(frozen=True)
class FockTargetCacheLoaded:
    """Verified Fock target cache loaded from disk (model-architecture independent)."""

    entries: dict[str, FockTargetEntry]
    data_fingerprint: str
    physics_signature: dict[str, Any]
    source_path: Path


def _compute_structure_geom_sha256(rec: GeometryRecord) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(rec.structure.lattice, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(rec.structure.atomic_numbers, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(rec.structure.cart_coords, dtype=np.float64).tobytes())
    return h.hexdigest()


def _normalize_physics_signature(sig: Mapping[str, Any] | None) -> dict[str, Any]:
    if sig is None:
        return {}
    out: dict[str, Any] = {}
    for k, v in sorted(sig.items()):
        if isinstance(v, (tuple, list)):
            out[str(k)] = [float(x) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, (int, np.integer)) else x for x in v]
        elif isinstance(v, (float, np.floating)):
            out[str(k)] = round(float(v), 8)
        elif isinstance(v, (int, np.integer)):
            out[str(k)] = int(v)
        else:
            out[str(k)] = v
    return out


def save_fock_target_cache(
    cache_path: str | Path,
    *,
    entries: Mapping[str, FockTargetEntry],
    data_fingerprint: str,
    physics_signature: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save SHA-256-verified per-structure Kohn-Sham Fock targets for cross-run reuse."""
    dest = Path(cache_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.parent / f".tmp_{dest.name}_{os.getpid()}_{time.time_ns()}"

    ids_order = sorted(entries.keys())
    npz_dict: dict[str, np.ndarray] = {"ids_json": np.array(json.dumps(ids_order))}
    meta_entries: dict[str, dict[str, Any]] = {}
    for idx, sid in enumerate(ids_order):
        ent = entries[sid]
        npz_dict[f"on_{idx}"] = np.asarray(ent.h_onsite_np, dtype=np.float64)
        npz_dict[f"off_{idx}"] = np.asarray(ent.h_offsite_np, dtype=np.float64)
        meta_entries[sid] = {
            "scf_overall_mae_mev": float(ent.scf_overall_mae_mev),
            "e_free_per_atom_ev": float(ent.e_free_per_atom_ev),
            "geom_sha256": str(ent.geom_sha256),
        }

    t_buf = io.BytesIO()
    np.savez(t_buf, **npz_dict)
    targets_bytes = t_buf.getvalue()

    manifest = {
        "magic": FOCK_TARGET_CACHE_MAGIC,
        "schema_version": FOCK_TARGET_CACHE_SCHEMA_VERSION,
        "data_fingerprint": str(data_fingerprint),
        "physics_signature": _normalize_physics_signature(physics_signature),
        "n_entries": len(ids_order),
        "entries": meta_entries,
        "checksums": {"targets.npz": hashlib.sha256(targets_bytes).hexdigest()},
    }
    manifest_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")

    with zipfile.ZipFile(tmp_dest, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("targets.npz", targets_bytes)

    os.replace(tmp_dest, dest)
    return dest


def load_fock_target_cache(
    cache_path: str | Path,
    *,
    expected_physics_signature: Mapping[str, Any] | None = None,
) -> FockTargetCacheLoaded:
    """Load and SHA-256-verify a standalone Kohn-Sham Fock target cache archive."""
    src = Path(cache_path)
    if not src.is_file():
        raise FileNotFoundError(f"Fock target cache file not found: {src}")

    with zipfile.ZipFile(src, mode="r") as zf:
        names = set(zf.namelist())
        if not {"manifest.json", "targets.npz"}.issubset(names):
            raise ValueError(f"Corrupted Fock target cache {src}: missing manifest.json or targets.npz.")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("magic") != FOCK_TARGET_CACHE_MAGIC:
            raise ValueError(f"Invalid Fock target cache magic in {src}.")
        if manifest.get("schema_version") != FOCK_TARGET_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported Fock target cache schema_version {manifest.get('schema_version')!r} in {src}."
            )
        saved_sig = _normalize_physics_signature(manifest.get("physics_signature", {}))
        exp_sig = _normalize_physics_signature(expected_physics_signature)
        if exp_sig and saved_sig:
            for k, v_exp in exp_sig.items():
                if k in saved_sig and saved_sig[k] != v_exp:
                    raise ValueError(
                        f"Fock target cache physics mismatch on {k!r} in {src}: "
                        f"cache={saved_sig[k]!r} vs current={v_exp!r}."
                    )
        targets_bytes = zf.read("targets.npz")
        actual_sha = hashlib.sha256(targets_bytes).hexdigest()
        if manifest.get("checksums", {}).get("targets.npz") != actual_sha:
            raise ValueError(f"SHA-256 integrity check failed on targets.npz in {src}.")

    entries_meta = manifest.get("entries", {})
    entries: dict[str, FockTargetEntry] = {}
    with np.load(io.BytesIO(targets_bytes), allow_pickle=False) as d:
        ids_order = json.loads(str(d["ids_json"].item()))
        for idx, sid_raw in enumerate(ids_order):
            sid = str(sid_raw)
            m = entries_meta[sid]
            entries[sid] = FockTargetEntry(
                h_onsite_np=np.array(d[f"on_{idx}"], dtype=np.float64),
                h_offsite_np=np.array(d[f"off_{idx}"], dtype=np.float64),
                scf_overall_mae_mev=float(m["scf_overall_mae_mev"]),
                e_free_per_atom_ev=float(m["e_free_per_atom_ev"]),
                geom_sha256=str(m["geom_sha256"]),
            )
    return FockTargetCacheLoaded(
        entries=entries,
        data_fingerprint=str(manifest.get("data_fingerprint", "")),
        physics_signature=saved_sig,
        source_path=src,
    )


@dataclass(frozen=True)
class StreamingResumeLoaded(Generic[ModelT, OptStateT]):
    """Deserialized state recovered from an atomic streaming resume checkpoint."""

    model: ModelT
    best_model: ModelT
    opt_state: OptStateT
    completed_epoch: int
    global_step: int
    best_metric: float
    rng_state: dict[str, Any]
    targets: dict[str, tuple[np.ndarray, np.ndarray]]
    history: list[UnsupervisedEpochMetrics]
    schedule_metadata: dict[str, Any]
    data_fingerprint: str
    best_epoch: int | None = None
    best_energy_ev_per_atom: float | None = None
    best_selection_tag: str | None = None
    early_stop_reason: str | None = None
    bootstrap_mean_energy: float | None = None
    adaptive_state: dict[str, Any] | None = None


def _serialize_pytree_bytes(tree: Any) -> bytes:
    buf = io.BytesIO()
    eqx.tree_serialise_leaves(buf, tree)
    return buf.getvalue()


def _deserialize_pytree_bytes(payload: bytes, template: ModelT) -> ModelT:
    buf = io.BytesIO(payload)
    return eqx.tree_deserialise_leaves(buf, template)


def save_streaming_resume_state(
    resume_path: str | Path,
    *,
    model: Any,
    best_model: Any,
    opt_state: Any,
    completed_epoch: int,
    global_step: int,
    best_metric: float,
    rng_state: Mapping[str, Any],
    target_store: DynamicTargetStore,
    history: Sequence[UnsupervisedEpochMetrics],
    schedule_metadata: Mapping[str, Any],
    data_fingerprint: str,
    best_epoch: int | None = None,
    best_energy_ev_per_atom: float | None = None,
    best_selection_tag: str | None = None,
    early_stop_reason: str | None = None,
    bootstrap_mean_energy: float | None = None,
    adaptive_state: Mapping[str, Any] | None = None,
    serialize_fn: Callable[[Any], bytes] = _serialize_pytree_bytes,
) -> Path:
    """Atomically write a SHA-256-verified resume checkpoint archive (separate from inference weights)."""
    dest = Path(resume_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.parent / f".tmp_{dest.name}_{os.getpid()}"

    model_bytes = serialize_fn(model)
    best_model_bytes = serialize_fn(best_model)
    opt_bytes = serialize_fn(opt_state)

    targets_snap = target_store.snapshot_dict()
    t_buf = io.BytesIO()
    t_order = sorted(targets_snap.keys())
    npz_dict: dict[str, np.ndarray] = {"ids_json": np.array(json.dumps(t_order))}
    for idx, sid in enumerate(t_order):
        t_on, t_off = targets_snap[sid]
        npz_dict[f"on_{idx}"] = t_on
        npz_dict[f"off_{idx}"] = t_off
    np.savez(t_buf, **npz_dict)
    targets_bytes = t_buf.getvalue()

    checksums = {
        "model.eqx": hashlib.sha256(model_bytes).hexdigest(),
        "best_model.eqx": hashlib.sha256(best_model_bytes).hexdigest(),
        "opt_state.eqx": hashlib.sha256(opt_bytes).hexdigest(),
        "targets.npz": hashlib.sha256(targets_bytes).hexdigest(),
    }
    best_metric_json: float | None = float(best_metric) if math.isfinite(best_metric) else None
    best_energy_json: float | None = (
        float(best_energy_ev_per_atom)
        if best_energy_ev_per_atom is not None and math.isfinite(best_energy_ev_per_atom)
        else None
    )
    boot_e_json: float | None = (
        float(bootstrap_mean_energy)
        if bootstrap_mean_energy is not None and math.isfinite(bootstrap_mean_energy)
        else None
    )
    manifest = {
        "magic": RESUME_MAGIC,
        "schema_version": RESUME_SCHEMA_VERSION,
        "completed_epoch": int(completed_epoch),
        "global_step": int(global_step),
        "best_metric": best_metric_json,
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "best_energy_ev_per_atom": best_energy_json,
        "best_selection_tag": best_selection_tag,
        "early_stop_reason": early_stop_reason,
        "bootstrap_mean_energy": boot_e_json,
        "adaptive_state": dict(adaptive_state) if adaptive_state is not None else {},
        "data_fingerprint": str(data_fingerprint),
        "schedule_metadata": dict(schedule_metadata),
        "rng_state": dict(rng_state),
        "history": [asdict(m) for m in history],
        "checksums": checksums,
    }
    manifest_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")

    with zipfile.ZipFile(tmp_dest, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("model.eqx", model_bytes)
        zf.writestr("best_model.eqx", best_model_bytes)
        zf.writestr("opt_state.eqx", opt_bytes)
        zf.writestr("targets.npz", targets_bytes)

    os.replace(tmp_dest, dest)
    return dest


def load_streaming_resume_state(
    resume_path: str | Path,
    *,
    template_model: ModelT,
    template_opt_state: OptStateT,
    expected_data_fingerprint: str,
    expected_schedule_metadata: Mapping[str, Any] | None = None,
    deserialize_fn: Callable[[bytes, Any], Any] = _deserialize_pytree_bytes,
) -> StreamingResumeLoaded[ModelT, OptStateT]:
    """Load and cryptographically verify a streaming resume archive, raising `ResumeCheckpointError` on mismatch."""
    src = Path(resume_path)
    if not src.is_file():
        raise ResumeCheckpointError(f"Resume checkpoint file not found: {src}")

    try:
        with zipfile.ZipFile(src, mode="r") as zf:
            names = set(zf.namelist())
            required = {"manifest.json", "model.eqx", "best_model.eqx", "opt_state.eqx", "targets.npz"}
            missing = required - names
            if missing:
                raise ResumeCheckpointError(
                    f"Corrupted resume checkpoint {src}: missing archive members {sorted(missing)}."
                )
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            if manifest.get("magic") != RESUME_MAGIC:
                raise ResumeCheckpointError(f"Invalid resume checkpoint magic in {src}.")
            if manifest.get("schema_version") != RESUME_SCHEMA_VERSION:
                raise ResumeCheckpointError(
                    f"Unsupported resume schema_version {manifest.get('schema_version')!r} in {src}."
                )
            if manifest.get("data_fingerprint") != expected_data_fingerprint:
                raise ResumeCheckpointError(
                    f"Dataset fingerprint mismatch in {src}: checkpoint={manifest.get('data_fingerprint')} "
                    f"vs current={expected_data_fingerprint}."
                )

            if expected_schedule_metadata is not None:
                saved_sched = manifest.get("schedule_metadata", {})
                for k, v_exp in expected_schedule_metadata.items():
                    if k in saved_sched and saved_sched[k] != v_exp:
                        raise ResumeCheckpointError(
                            f"Schedule parameter mismatch on {k!r} in {src}: "
                            f"checkpoint={saved_sched[k]!r} vs requested={v_exp!r}."
                        )

            checksums = manifest.get("checksums", {})
            raw_blobs: dict[str, bytes] = {}
            for member in ("model.eqx", "best_model.eqx", "opt_state.eqx", "targets.npz"):
                blob = zf.read(member)
                actual_sha = hashlib.sha256(blob).hexdigest()
                if checksums.get(member) != actual_sha:
                    raise ResumeCheckpointError(
                        f"SHA-256 integrity check failed on {member!r} in {src}."
                    )
                raw_blobs[member] = blob
    except ResumeCheckpointError:
        raise
    except Exception as exc:
        raise ResumeCheckpointError(f"Failed to read resume checkpoint {src}: {exc}") from exc

    try:
        model = deserialize_fn(raw_blobs["model.eqx"], template_model)
        best_model = deserialize_fn(raw_blobs["best_model.eqx"], template_model)
        opt_state = deserialize_fn(raw_blobs["opt_state.eqx"], template_opt_state)

        with np.load(io.BytesIO(raw_blobs["targets.npz"]), allow_pickle=False) as d:
            ids_order = json.loads(str(d["ids_json"].item()))
            targets = {
                str(sid): (np.array(d[f"on_{idx}"]), np.array(d[f"off_{idx}"]))
                for idx, sid in enumerate(ids_order)
            }
        history = [UnsupervisedEpochMetrics(**rec) for rec in manifest.get("history", [])]
    except Exception as exc:
        raise ResumeCheckpointError(
            f"Incompatible model/optimizer/target structure in resume checkpoint {src}: {exc}"
        ) from exc

    raw_bm = manifest.get("best_metric")
    loaded_bm = float("inf") if raw_bm is None else float(raw_bm)
    raw_be = manifest.get("best_energy_ev_per_atom")
    raw_bep = manifest.get("best_epoch")
    raw_boot = manifest.get("bootstrap_mean_energy")
    return StreamingResumeLoaded(
        model=model,
        best_model=best_model,
        opt_state=opt_state,
        completed_epoch=int(manifest["completed_epoch"]),
        global_step=int(manifest["global_step"]),
        best_metric=loaded_bm,
        rng_state=dict(manifest["rng_state"]),
        targets=targets,
        history=history,
        schedule_metadata=dict(manifest["schedule_metadata"]),
        data_fingerprint=str(manifest["data_fingerprint"]),
        best_epoch=int(raw_bep) if raw_bep is not None else None,
        best_energy_ev_per_atom=float(raw_be) if raw_be is not None else None,
        best_selection_tag=manifest.get("best_selection_tag"),
        early_stop_reason=manifest.get("early_stop_reason"),
        bootstrap_mean_energy=float(raw_boot) if raw_boot is not None else None,
        adaptive_state=dict(manifest.get("adaptive_state", {})),
    )


def _compute_records_fingerprint(records: Iterable[GeometryRecord]) -> tuple[tuple[str, ...], str]:
    h = hashlib.sha256()
    seen: set[str] = set()
    ordered_ids: list[str] = []
    for rec in records:
        if rec.structure_id in seen:
            raise ValueError(f"Duplicate structure_id {rec.structure_id!r} in training records.")
        seen.add(rec.structure_id)
        ordered_ids.append(rec.structure_id)
        h.update(rec.structure_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(np.ascontiguousarray(rec.structure.lattice, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(rec.structure.atomic_numbers, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(rec.structure.cart_coords, dtype=np.float64).tobytes())
    if not ordered_ids:
        raise ValueError("Training structure source must be non-empty.")
    return tuple(ordered_ids), h.hexdigest()


def run_streaming_unsupervised_schedule(
    *,
    train_source: GeometryDataset | Iterable[GeometryRecord],
    initial_model: ModelT,
    initial_opt_state: OptStateT,
    config: UnsupervisedDFTConfig,
    species_table: Sequence[int],
    species_orbital_dims: Mapping[int, int],
    apply_onsite_init_fn: Callable[[ModelT, np.ndarray], ModelT],
    atomic_init_fn: Callable[[GeometryRecord, ActiveContextTracker], tuple[Any, ...]],
    outer_fock_fn: Callable[[ModelT, GeometryRecord, ActiveContextTracker], OuterEvalOutput],
    inner_step_fn: Callable[
        [ModelT, OptStateT, GeometryRecord, np.ndarray, np.ndarray, int],
        tuple[ModelT, OptStateT, float, float],
    ],
    tracker: ActiveContextTracker | None = None,
    target_store: DynamicTargetStore | None = None,
    resume_from: str | Path | None = None,
    save_resume_path: str | Path | None = None,
    stop_after_epoch: int | None = None,
    save_best_weights_fn: Callable[[Path, ModelT], None] | None = None,
    serialize_state_fn: Callable[[Any], bytes] = _serialize_pytree_bytes,
    deserialize_state_fn: Callable[[bytes, Any], Any] = _deserialize_pytree_bytes,
    val_eval_fn: Callable[[ModelT], float] | None = None,
    physics_signature: Mapping[str, Any] | None = None,
    run_summary: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[ModelT, list[UnsupervisedEpochMetrics]]:
    """Execute the exact baseline-equivalent two-loop streaming DFT training schedule (`R4.1-R4.4`).

    Decouples orchestration from JAX kernels so unit tests (`T3`) can inject lightweight mock
    callbacks while production runs execute full OTF/dense Kohn-Sham DFT.
    """
    if isinstance(train_source, Iterator):
        raise TypeError(
            "train_source must be a multi-pass re-iterable GeometryDataset or collection, "
            "not a one-shot Iterator."
        )
    if config.loss_mode != "generalized_variational":
        raise ValueError(
            f"Streaming two-loop schedule supports loss_mode='generalized_variational', "
            f"got {config.loss_mode!r}."
        )

    def _iter_train() -> Iterator[GeometryRecord]:
        if isinstance(train_source, GeometryDataset):
            return train_source.iter_records("train")
        return iter(train_source)

    def _get_by_id_map() -> Callable[[str], GeometryRecord]:
        if isinstance(train_source, GeometryDataset):
            return train_source.get_record
        by_id = {rec.structure_id: rec for rec in _iter_train()}
        return lambda sid: by_id[sid]

    train_ids, data_fp = _compute_records_fingerprint(_iter_train())
    n_train = len(train_ids)
    get_record = _get_by_id_map()

    act_tracker = ActiveContextTracker() if tracker is None else tracker
    dyn_targets = DynamicTargetStore() if target_store is None else target_store

    n_inner = max(1, int(config.inner_steps))
    steps_per_epoch = n_train * n_inner
    total_steps = max(1, int(config.epochs) * steps_per_epoch)
    warmup_steps = min(int(config.warmup_epochs) * steps_per_epoch, max(1, total_steps // 3))
    mix_beta = float(np.clip(config.target_mix_beta, 0.05, 1.0))

    refresh_every = max(1, int(config.refresh_every_epochs))
    res_thresh_mev = max(0.0, float(config.residual_refresh_threshold_mev))
    max_skip_streak = max(0, int(config.residual_skip_max_epochs))
    cached_sup_epochs = max(0, int(config.cached_target_supervised_epochs))

    schedule_meta: dict[str, Any] = {
        "epochs": int(config.epochs),
        "inner_steps": n_inner,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "learning_rate": float(config.learning_rate),
        "min_learning_rate": float(config.min_learning_rate),
        "weight_decay": float(config.weight_decay),
        "grad_clip_norm": float(config.grad_clip_norm),
        "target_mix_beta": mix_beta,
        "target_mixing_mode": config.target_mixing_mode,
        "bootstrap_from_atomic_fock": bool(config.bootstrap_from_atomic_fock),
        "bootstrap_epochs": int(max(1, config.bootstrap_epochs)) if config.bootstrap_from_atomic_fock else 0,
        "refresh_every_epochs": refresh_every,
        "residual_refresh_threshold_mev": res_thresh_mev,
        "residual_skip_max_epochs": max_skip_streak,
        "cached_target_supervised_epochs": cached_sup_epochs,
        "select_best_by": config.select_best_by,
        "energy_gate_ev_per_atom": float(config.energy_gate_ev_per_atom),
        "loss_mode": config.loss_mode,
        "xc_functional": config.xc_functional,
        "smearing_ev": float(config.smearing_ev),
        "lowdin_reg_eps": float(config.lowdin_reg_eps),
        "spectral_band_weight": float(config.spectral_band_weight),
        "spectral_extra_bands": int(config.spectral_extra_bands),
        "n_train": n_train,
    }

    # Segment a long run without shortening warmup/decay or triggering the
    # final SCF recomputation at every intermediate Slurm job boundary.
    end_epoch = int(config.epochs) if stop_after_epoch is None else stop_after_epoch
    if not 1 <= end_epoch <= config.epochs:
        raise ValueError("stop_after_epoch must be in [1, epochs].")
    if end_epoch < config.epochs and save_resume_path is None:
        raise ValueError("An intermediate stop requires save_resume_path.")

    rng = np.random.default_rng(config.seed)
    model = initial_model
    best_model = initial_model
    opt_state = initial_opt_state
    start_epoch = 1
    global_step = 0
    best_metric = float("inf")
    best_epoch: int | None = None
    best_energy_ev_per_atom: float | None = None
    best_selection_tag: str | None = None
    early_stop_reason: str | None = None
    history: list[UnsupervisedEpochMetrics] = []
    bootstrap_targets_ready = False
    bootstrap_mean_energy: float | None = None
    bootstrap_ep_end = max(1, int(config.bootstrap_epochs)) if config.bootstrap_from_atomic_fock else 0
    energy_gate = max(0.0, float(config.energy_gate_ev_per_atom))

    # Per-structure adaptive refresh state & lowest-residual Fock target cache
    geom_sha_by_id: dict[str, str] = {rec.structure_id: _compute_structure_geom_sha256(rec) for rec in _iter_train()}
    last_scf_mae: dict[str, float] = {}
    last_scf_on: dict[str, float] = {}
    last_scf_off: dict[str, float] = {}
    last_energy: dict[str, float] = {}
    skipped_refresh_streak: dict[str, int] = {}
    best_fock_targets: dict[str, FockTargetEntry] = {}
    cached_hit_ids: set[str] = set()
    cached_targets_all_ready = False
    total_fock_evals = 0
    total_fock_skips = 0
    target_cache_saved_path: str | None = None

    def _record_best_fock_target(sid: str, out_ev: OuterEvalOutput) -> None:
        if config.target_cache_save_path is None:
            return
        prev = best_fock_targets.get(sid)
        if prev is None or float(out_ev.scf_overall_mae_mev) < prev.scf_overall_mae_mev:
            best_fock_targets[sid] = FockTargetEntry(
                h_onsite_np=np.array(out_ev.h_ks_onsite_np, dtype=np.float64, copy=True),
                h_offsite_np=np.array(out_ev.h_ks_offsite_np, dtype=np.float64, copy=True),
                scf_overall_mae_mev=float(out_ev.scf_overall_mae_mev),
                e_free_per_atom_ev=float(out_ev.e_free_per_atom_ev),
                geom_sha256=geom_sha_by_id[sid],
            )

    def _flush_fock_target_cache() -> None:
        nonlocal target_cache_saved_path
        if config.target_cache_save_path is not None and best_fock_targets:
            saved_p = save_fock_target_cache(
                config.target_cache_save_path,
                entries=best_fock_targets,
                data_fingerprint=data_fp,
                physics_signature=physics_signature,
            )
            target_cache_saved_path = str(saved_p)

    def _commit_best(
        candidate: ModelT,
        metric_val: float,
        cand_epoch: int,
        tag: str,
        cand_energy: float | None = None,
    ) -> bool:
        nonlocal best_metric, best_model, best_epoch, best_energy_ev_per_atom, best_selection_tag
        if not math.isfinite(metric_val):
            return False
        accept = False
        reason = "lower_metric"
        if best_epoch is None or not math.isfinite(best_metric):
            accept = True
            reason = "initial"
        elif config.select_best_by == "scf_residual" and cand_energy is not None and best_energy_ev_per_atom is not None and energy_gate > 0.0:
            if cand_energy < best_energy_ev_per_atom - energy_gate:
                # Escaped a ghost-state / elevated-energy basin into a genuinely lower physical energy basin
                accept = True
                reason = "lower_energy_basin"
            elif cand_energy > best_energy_ev_per_atom + energy_gate:
                # Reject ghost-state or energy-blowup candidate even if raw SCF MAE looks smaller
                accept = False
            else:
                accept = metric_val < best_metric
        else:
            accept = metric_val < best_metric

        if accept:
            best_metric = float(metric_val)
            best_model = candidate
            best_epoch = int(cand_epoch)
            best_energy_ev_per_atom = float(cand_energy) if cand_energy is not None else best_energy_ev_per_atom
            best_selection_tag = tag
            if config.checkpoint_path is not None and save_best_weights_fn is not None:
                ckpt_p = Path(config.checkpoint_path)
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                save_best_weights_fn(ckpt_p, best_model)
            if verbose:
                e_str = f", E={cand_energy:.6f} eV/at" if cand_energy is not None else ""
                print(
                    f"Saved new best_model ({tag}, epoch={cand_epoch}, {reason}): "
                    f"metric={metric_val:.4f} meV{e_str}",
                    flush=True,
                )
        return accept

    if resume_from is not None:
        loaded = load_streaming_resume_state(
            resume_from,
            template_model=initial_model,
            template_opt_state=initial_opt_state,
            expected_data_fingerprint=data_fp,
            expected_schedule_metadata=schedule_meta,
            deserialize_fn=deserialize_state_fn,
        )
        model = loaded.model
        best_model = loaded.best_model
        opt_state = loaded.opt_state
        start_epoch = loaded.completed_epoch + 1
        global_step = loaded.global_step
        best_metric = loaded.best_metric
        best_epoch = loaded.best_epoch
        best_energy_ev_per_atom = loaded.best_energy_ev_per_atom
        best_selection_tag = loaded.best_selection_tag
        early_stop_reason = None
        bootstrap_mean_energy = loaded.bootstrap_mean_energy
        rng.bit_generator.state = loaded.rng_state
        dyn_targets.load_snapshot(loaded.targets)
        history = list(loaded.history)
        if loaded.adaptive_state:
            ast = loaded.adaptive_state
            last_scf_mae.update({str(k): float(v) for k, v in ast.get("last_scf_mae", {}).items()})
            last_scf_on.update({str(k): float(v) for k, v in ast.get("last_scf_on", {}).items()})
            last_scf_off.update({str(k): float(v) for k, v in ast.get("last_scf_off", {}).items()})
            last_energy.update({str(k): float(v) for k, v in ast.get("last_energy", {}).items()})
            skipped_refresh_streak.update(
                {str(k): int(v) for k, v in ast.get("skipped_refresh_streak", {}).items()}
            )
            total_fock_evals = int(ast.get("total_fock_evals", 0))
            total_fock_skips = int(ast.get("total_fock_skips", 0))
            cached_targets_all_ready = bool(ast.get("cached_targets_all_ready", False))
        # Materialize loaded best_model into the active checkpoint_path immediately so resuming
        # into a new output directory always delivers weights matching best_epoch even if no
        # subsequent epoch improves best_metric.
        if config.checkpoint_path is not None and save_best_weights_fn is not None:
            ckpt_p = Path(config.checkpoint_path)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            save_best_weights_fn(ckpt_p, best_model)
        if config.bootstrap_from_atomic_fock and len(loaded.targets) == n_train:
            bootstrap_targets_ready = True
            if bootstrap_mean_energy is None and history:
                bootstrap_mean_energy = float(history[0].mean_total_energy_ev_per_atom)
        if start_epoch > end_epoch and stop_after_epoch is not None:
            raise ValueError("stop_after_epoch must exceed the completed checkpoint epoch.")
        if verbose:
            print(
                f"Resumed epoch {loaded.completed_epoch}, step {global_step}, "
                f"{len(loaded.targets)} targets, best_epoch={best_epoch}, best_metric={best_metric}",
                flush=True,
            )
    else:
        # Optional: warmstart targets from a standalone converged Fock target cache (cross-architecture reuse!)
        if config.target_cache_load_path is not None:
            loaded_tc = load_fock_target_cache(
                config.target_cache_load_path,
                expected_physics_signature=physics_signature,
            )
            for sid in train_ids:
                ent = loaded_tc.entries.get(sid)
                if ent is not None and ent.geom_sha256 == geom_sha_by_id[sid]:
                    dyn_targets.set_target(sid, ent.h_onsite_np, ent.h_offsite_np)
                    best_fock_targets[sid] = ent
                    last_scf_mae[sid] = float(ent.scf_overall_mae_mev)
                    last_scf_on[sid] = float(ent.scf_overall_mae_mev)
                    last_scf_off[sid] = float(ent.scf_overall_mae_mev)
                    last_energy[sid] = float(ent.e_free_per_atom_ev)
                    cached_hit_ids.add(sid)
            cached_targets_all_ready = len(cached_hit_ids) == n_train
            if verbose:
                mean_c_scf = (
                    float(np.mean([last_scf_mae[s] for s in cached_hit_ids]))
                    if cached_hit_ids
                    else float("nan")
                )
                print(
                    f"Loaded Fock target cache from {loaded_tc.source_path}: "
                    f"{len(cached_hit_ids)}/{n_train} geometry hits (mean cached SCF={mean_c_scf:.3f} meV, "
                    f"supervised_epochs={cached_sup_epochs if cached_targets_all_ready else 0})",
                    flush=True,
                )

        if config.init_from_atomic_fock or config.bootstrap_from_atomic_fock:
            # Step 1: Stream weighted species atomic-Fock average once over `train`, skipping
            # expensive `atomic_init_fn` calls for any structure already loaded from target cache!
            sp_tuple = tuple(int(z) for z in species_table)
            z_to_sp = {z: i for i, z in enumerate(sp_tuple)}
            d_max = max(int(species_orbital_dims[z]) for z in sp_tuple)
            sums = np.zeros((len(sp_tuple), d_max, d_max), dtype=np.float64)
            counts = np.zeros((len(sp_tuple),), dtype=np.int64)
            boot_e_list: list[float] = []

            seen_init = 0
            for rec in _iter_train():
                seen_init += 1
                sid = rec.structure_id
                if sid in cached_hit_ids:
                    ent = best_fock_targets[sid]
                    z_arr = np.asarray(rec.structure.atomic_numbers, dtype=np.int32)
                    h0_np = ent.h_onsite_np
                    if config.bootstrap_from_atomic_fock:
                        boot_e_list.append(float(ent.e_free_per_atom_ev))
                else:
                    init_out = atomic_init_fn(rec, act_tracker)
                    z_arr = init_out[0]
                    h0_np = init_out[1]
                    if config.bootstrap_from_atomic_fock and len(init_out) >= 4:
                        h0_off_np = init_out[2]
                        e0_per_atom = float(init_out[3])
                        dyn_targets.set_target(sid, h0_np, h0_off_np)
                        boot_e_list.append(e0_per_atom)
                    if verbose and (seen_init == 1 or seen_init % 20 == 0 or seen_init == n_train):
                        print(f"Atomic init {seen_init}/{n_train} {sid}", flush=True)
                for ia, z_val in enumerate(z_arr):
                    z_int = int(z_val)
                    sp_i = z_to_sp[z_int]
                    di = int(species_orbital_dims[z_int])
                    sums[sp_i, :di, :di] += h0_np[ia, :di, :di]
                    counts[sp_i] += 1
            if seen_init != n_train:
                raise RuntimeError(
                    f"Multi-pass source exhausted or changed length during atomic init: "
                    f"got {seen_init}, expected {n_train}."
                )
            if config.init_from_atomic_fock:
                for sp_i in range(len(sp_tuple)):
                    if counts[sp_i] > 0:
                        sums[sp_i] /= float(counts[sp_i])
                model = apply_onsite_init_fn(model, sums)
                best_model = model
            if config.bootstrap_from_atomic_fock and len(boot_e_list) == n_train:
                bootstrap_targets_ready = True
                bootstrap_mean_energy = float(np.mean(boot_e_list))
                if verbose and not cached_targets_all_ready:
                    print(
                        f"Bootstrap targets initialized from H_KS[rho^(0)] for {n_train} structures "
                        f"(bootstrap_epochs={bootstrap_ep_end}, mean E0/atom={bootstrap_mean_energy:.6f} eV)",
                        flush=True,
                    )

    t_start = time.perf_counter()
    last_completed_epoch = start_epoch - 1

    for ep in range(start_epoch, end_epoch + 1):
        # Preserve baseline epoch-start RNG draw (`unsupervised.py` line 852)
        _ = rng.permutation(n_train)

        # Step 2: Freeze epoch-start model and refresh training targets (periodic + residual-gated!)
        frozen_epoch_model = model
        ep_energies: list[float] = []
        ep_on_maes: list[float] = []
        ep_off_maes: list[float] = []
        ep_all_maes: list[float] = []
        scf_after_ep: int | None = None
        fock_refreshes_ep = 0
        fock_skips_ep = 0

        is_cached_sup_epoch = cached_targets_all_ready and cached_sup_epochs > 0 and ep <= cached_sup_epochs
        used_bootstrap_this_epoch = (
            (not is_cached_sup_epoch) and bootstrap_targets_ready and ep <= bootstrap_ep_end
        )
        warmup_target_end = max(
            cached_sup_epochs if (cached_targets_all_ready and cached_sup_epochs > 0) else 0,
            bootstrap_ep_end if bootstrap_targets_ready else 0,
        )
        first_online_ep = warmup_target_end + 1
        all_targets_present = all(dyn_targets.has_target(s) for s in train_ids)
        is_periodic_refresh_ep = (
            (ep <= first_online_ep)
            or ((ep - first_online_ep) % refresh_every == 0)
            or (not all_targets_present)
        )

        if is_cached_sup_epoch:
            fock_skips_ep = n_train
            total_fock_skips += n_train
            ep_energies = [last_energy[s] for s in train_ids if s in last_energy] or [0.0]
            if verbose and (ep == 1 or ep == cached_sup_epochs or ep % int(config.log_every) == 0):
                print(
                    f"Epoch {ep}/{cached_sup_epochs} using loaded Fock target cache (0 Fock evals)",
                    flush=True,
                )
        elif used_bootstrap_this_epoch:
            assert bootstrap_mean_energy is not None
            fock_skips_ep = n_train
            total_fock_skips += n_train
            ep_energies = [bootstrap_mean_energy]
            if verbose:
                print(
                    f"Epoch {ep}/{bootstrap_ep_end} using H_KS[rho^(0)] bootstrap targets "
                    f"(skipping untrained H_off=0 diag)",
                    flush=True,
                )
        elif not is_periodic_refresh_ep:
            fock_skips_ep = n_train
            total_fock_skips += n_train
            ep_energies = (
                [last_energy[s] for s in train_ids if s in last_energy]
                or ([bootstrap_mean_energy] if bootstrap_mean_energy is not None else [0.0])
            )
            if verbose and (ep % int(config.log_every) == 0):
                print(
                    f"Epoch {ep} reusing cached Fock targets (refresh_every={refresh_every}, 0 Fock evals)",
                    flush=True,
                )
        else:
            traversed_count = 0
            all_fresh_this_epoch = True
            for rec in _iter_train():
                traversed_count += 1
                sid = rec.structure_id
                can_skip_residual = (
                    res_thresh_mev > 0.0
                    and dyn_targets.has_target(sid)
                    and sid in last_scf_mae
                    and last_scf_mae[sid] <= res_thresh_mev
                    and skipped_refresh_streak.get(sid, 0) < max_skip_streak
                )
                if can_skip_residual:
                    all_fresh_this_epoch = False
                    fock_skips_ep += 1
                    total_fock_skips += 1
                    skipped_refresh_streak[sid] = skipped_refresh_streak.get(sid, 0) + 1
                    ep_energies.append(float(last_energy[sid]))
                    ep_on_maes.append(float(last_scf_on[sid]))
                    ep_off_maes.append(float(last_scf_off[sid]))
                    ep_all_maes.append(float(last_scf_mae[sid]))
                    continue

                out_ev = outer_fock_fn(frozen_epoch_model, rec, act_tracker)
                fock_refreshes_ep += 1
                total_fock_evals += 1
                skipped_refresh_streak[sid] = 0
                if not math.isfinite(out_ev.scf_overall_mae_mev) or not math.isfinite(out_ev.e_free_per_atom_ev):
                    raise FloatingPointError(f"Non-finite outer result at epoch {ep}, {sid}")
                if verbose and (traversed_count == 1 or traversed_count % 20 == 0 or traversed_count == n_train):
                    print(f"Epoch {ep} refresh {traversed_count}/{n_train} {sid} "
                          f"SCF={out_ev.scf_overall_mae_mev:.4f} meV", flush=True)
                if (
                    config.target_mixing_mode == "prediction_anchored"
                    and out_ev.h_pred_onsite_np is not None
                    and out_ev.h_pred_offsite_np is not None
                ):
                    dyn_targets.update_prediction_anchored_target(
                        sid,
                        out_ev.h_pred_onsite_np,
                        out_ev.h_pred_offsite_np,
                        out_ev.h_ks_onsite_np,
                        out_ev.h_ks_offsite_np,
                        mix_beta,
                    )
                else:
                    dyn_targets.update_mixed_target(
                        sid, out_ev.h_ks_onsite_np, out_ev.h_ks_offsite_np, mix_beta
                    )
                _record_best_fock_target(sid, out_ev)
                last_energy[sid] = float(out_ev.e_free_per_atom_ev)
                last_scf_on[sid] = float(out_ev.scf_onsite_mae_mev)
                last_scf_off[sid] = float(out_ev.scf_offsite_mae_mev)
                last_scf_mae[sid] = float(out_ev.scf_overall_mae_mev)
                ep_energies.append(float(out_ev.e_free_per_atom_ev))
                ep_on_maes.append(float(out_ev.scf_onsite_mae_mev))
                ep_off_maes.append(float(out_ev.scf_offsite_mae_mev))
                ep_all_maes.append(float(out_ev.scf_overall_mae_mev))

            if traversed_count != n_train:
                raise RuntimeError(
                    f"Outer refresh traversed {traversed_count} structures, expected {n_train}."
                )

            scf_after_ep = ep - 1
            pre_scf_mae = float(np.mean(ep_all_maes))
            pre_energy = float(np.mean(ep_energies))
            if config.select_best_by == "scf_residual" and ep >= 2 and all_fresh_this_epoch:
                _commit_best(
                    frozen_epoch_model,
                    pre_scf_mae,
                    ep - 1,
                    f"after_epoch_{ep - 1}_scf",
                    cand_energy=pre_energy,
                )
            if all_fresh_this_epoch:
                _flush_fock_target_cache()
            if (
                config.divergence_factor is not None
                and config.divergence_factor > 1.0
                and config.select_best_by == "scf_residual"
                and all_fresh_this_epoch
                and ep > max(warmup_target_end + 1, int(config.warmup_epochs) + 1)
                and best_epoch is not None
                and math.isfinite(best_metric)
                and pre_scf_mae > float(config.divergence_factor) * best_metric
            ):
                early_stop_reason = (
                    f"divergence_guard before epoch {ep}: SCF={pre_scf_mae:.4f} meV > "
                    f"{config.divergence_factor:.2f}x best={best_metric:.4f} meV (best_epoch={best_epoch})"
                )
                if verbose:
                    print(f"Stopping cleanly ({early_stop_reason}); retaining best_model.", flush=True)
                break

        # Step 3: Inner loop over `n_inner` RNG permutations (zero orbital grid loading!)
        ep_losses: list[float] = []
        ep_ortho_maes: list[float] = []
        for _ in range(n_inner):
            inner_perm = rng.permutation(n_train)
            for idx_c in inner_perm:
                sid = train_ids[int(idx_c)]
                rec = get_record(sid)
                t_on_np, t_off_np = dyn_targets.get_target(sid)
                model, opt_state, loss_f, ortho_rms_mev = inner_step_fn(
                    model, opt_state, rec, t_on_np, t_off_np, global_step
                )
                if not math.isfinite(loss_f) or not math.isfinite(ortho_rms_mev):
                    raise FloatingPointError(f"Non-finite inner result at step {global_step}, {sid}")
                global_step += 1
                if verbose and (global_step % 60 == 0 or global_step % steps_per_epoch == 0 or global_step == 1):
                    print(f"Epoch {ep} step {global_step}/{total_steps} {sid} loss={loss_f:.6g}", flush=True)
                ep_losses.append(float(loss_f))
                ep_ortho_maes.append(float(ortho_rms_mev))

        # Step 4a: Final-epoch recompute of physical energy & SCF Fock residuals
        if ep == int(config.epochs):
            post_e, post_on, post_off, post_all = [], [], [], []
            for rec in _iter_train():
                out_fin = outer_fock_fn(model, rec, act_tracker)
                fock_refreshes_ep += 1
                total_fock_evals += 1
                _record_best_fock_target(rec.structure_id, out_fin)
                last_energy[rec.structure_id] = float(out_fin.e_free_per_atom_ev)
                last_scf_on[rec.structure_id] = float(out_fin.scf_onsite_mae_mev)
                last_scf_off[rec.structure_id] = float(out_fin.scf_offsite_mae_mev)
                last_scf_mae[rec.structure_id] = float(out_fin.scf_overall_mae_mev)
                post_e.append(float(out_fin.e_free_per_atom_ev))
                post_on.append(float(out_fin.scf_onsite_mae_mev))
                post_off.append(float(out_fin.scf_offsite_mae_mev))
                post_all.append(float(out_fin.scf_overall_mae_mev))
            if not np.isfinite(post_e + post_all).all():
                raise FloatingPointError(f"Non-finite final SCF result at epoch {ep}")
            ep_energies = post_e
            ep_on_maes = post_on
            ep_off_maes = post_off
            ep_all_maes = post_all
            scf_after_ep = ep
            _flush_fock_target_cache()

        # Step 4b: Model selection
        mean_energy_ev = float(np.mean(ep_energies))
        mean_on_mae: float | None = float(np.mean(ep_on_maes)) if ep_on_maes else None
        mean_off_mae: float | None = float(np.mean(ep_off_maes)) if ep_off_maes else None
        mean_scf_mae: float | None = float(np.mean(ep_all_maes)) if ep_all_maes else None
        mean_ortho_rms = float(np.mean(ep_ortho_maes)) if ep_ortho_maes else 0.0
        if config.select_best_by == "scf_residual":
            if ep == int(config.epochs) and mean_scf_mae is not None:
                _commit_best(
                    model,
                    mean_scf_mae,
                    ep,
                    f"after_epoch_{ep}_final_scf",
                    cand_energy=mean_energy_ev,
                )
        else:
            select_metric = (
                mean_ortho_rms
                if (config.ortho_kspace_weight > 0.0 and ep_ortho_maes)
                else (mean_scf_mae if mean_scf_mae is not None else float("inf"))
            )
            if math.isfinite(select_metric):
                _commit_best(model, select_metric, ep, f"epoch_{ep}_ortho", cand_energy=mean_energy_ev)

        oracle_mae: float | None = None
        if val_eval_fn is not None and (
            ep == 1 or ep % int(config.log_every) == 0 or ep == int(config.epochs)
        ):
            oracle_mae = float(val_eval_fn(model))

        rec_metrics = UnsupervisedEpochMetrics(
            epoch=ep,
            loss=float(np.mean(ep_losses)),
            mean_total_energy_ev_per_atom=mean_energy_ev,
            scf_onsite_mae_mev=mean_on_mae,
            scf_offsite_mae_mev=mean_off_mae,
            scf_overall_mae_mev=mean_scf_mae,
            oracle_val_mae_mev=oracle_mae,
            ortho_kspace_mae_mev=mean_ortho_rms,
            scf_after_epoch=scf_after_ep,
            is_bootstrap_epoch=used_bootstrap_this_epoch or is_cached_sup_epoch,
            fock_refreshes=int(fock_refreshes_ep),
            fock_skips=int(fock_skips_ep),
        )
        history.append(rec_metrics)
        last_completed_epoch = ep

        if save_resume_path is not None:
            save_streaming_resume_state(
                save_resume_path,
                model=model,
                best_model=best_model,
                opt_state=opt_state,
                completed_epoch=ep,
                global_step=global_step,
                best_metric=best_metric,
                rng_state=rng.bit_generator.state,
                target_store=dyn_targets,
                history=history,
                schedule_metadata=schedule_meta,
                data_fingerprint=data_fp,
                best_epoch=best_epoch,
                best_energy_ev_per_atom=best_energy_ev_per_atom,
                best_selection_tag=best_selection_tag,
                early_stop_reason=early_stop_reason,
                bootstrap_mean_energy=bootstrap_mean_energy,
                adaptive_state={
                    "last_scf_mae": last_scf_mae,
                    "last_scf_on": last_scf_on,
                    "last_scf_off": last_scf_off,
                    "last_energy": last_energy,
                    "skipped_refresh_streak": skipped_refresh_streak,
                    "total_fock_evals": total_fock_evals,
                    "total_fock_skips": total_fock_skips,
                    "cached_targets_all_ready": cached_targets_all_ready,
                },
                serialize_fn=serialize_state_fn,
            )

        if verbose and (ep == 1 or ep % int(config.log_every) == 0 or ep == end_epoch):
            elapsed = time.perf_counter() - t_start
            orc_str = f" | Val MAE: {oracle_mae:.3f} meV" if oracle_mae is not None else ""
            ortho_str = (
                f" | Lowdin-Bloch RMS: {rec_metrics.ortho_kspace_mae_mev:.2f} meV"
                if rec_metrics.ortho_kspace_mae_mev > 0.0
                else ""
            )
            if mean_scf_mae is None:
                if is_cached_sup_epoch:
                    scf_str = "SCF Residual MAE: N/A (cached_supervised)"
                elif used_bootstrap_this_epoch:
                    scf_str = "SCF Residual MAE: N/A (bootstrap)"
                else:
                    scf_str = "SCF Residual MAE: N/A (cached_refresh_skip)"
            else:
                skip_str = f", skip={fock_skips_ep}" if fock_skips_ep > 0 else ""
                scf_str = (
                    f"SCF Residual MAE: {mean_scf_mae:.3f} meV "
                    f"(on={mean_on_mae:.2f}, off={mean_off_mae:.2f}, after_ep={scf_after_ep}{skip_str})"
                )
            print(
                f"[Epoch {ep:03d}/{config.epochs:03d} | streaming | {elapsed:5.1f}s] "
                f"E_KS/atom: {rec_metrics.mean_total_energy_ev_per_atom:.6f} eV | "
                f"{scf_str}{ortho_str}{orc_str}",
                flush=True,
            )

    _flush_fock_target_cache()

    if early_stop_reason is not None:
        termination_status = "early_stopped_divergence"
    elif last_completed_epoch >= int(config.epochs):
        termination_status = "completed"
    elif stop_after_epoch is not None and last_completed_epoch == int(stop_after_epoch):
        termination_status = "stopped_for_resume"
    else:
        termination_status = "incomplete"

    if run_summary is not None:
        run_summary.clear()
        run_summary.update(
            {
                "completed_epoch": int(last_completed_epoch),
                "last_resumable_epoch": int(last_completed_epoch) if save_resume_path is not None else None,
                "global_step": int(global_step),
                "best_epoch": best_epoch,
                "best_metric": float(best_metric) if math.isfinite(best_metric) else None,
                "best_energy_ev_per_atom": best_energy_ev_per_atom,
                "best_selection_tag": best_selection_tag,
                "termination_status": termination_status,
                "early_stop_reason": early_stop_reason,
                "total_fock_evals": int(total_fock_evals),
                "total_fock_skips": int(total_fock_skips),
                "target_cache_hits": len(cached_hit_ids),
                "target_cache_saved_path": target_cache_saved_path,
            }
        )

    return best_model, history


def train_unsupervised_dft_streaming(
    model: GenerativeHModel,
    train_source: GeometryDataset | Iterable[GeometryRecord],
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    config: UnsupervisedDFTConfig | None = None,
    *,
    backend: DFTBackend = "otf",
    cutoff_angstrom: float = 8.7,
    ecut_rho_ry: float = 140.0,
    kmesh: tuple[int, int, int] = (3, 3, 1),
    reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
    otf_block_config: OTFBlockConfig | None = None,
    static_cache_config: StaticCacheConfig | None = None,
    static_cache: BoundedStaticContextCache | None = None,
    dynamic_target_store: DynamicTargetStore | None = None,
    resume_from: str | Path | None = None,
    save_resume_path: str | Path | None = None,
    stop_after_epoch: int | None = None,
    cache_lowdin_reg_eps: float | None = None,
    val_oracle: Sequence[tuple[PeriodicCrystalGraph, np.ndarray, np.ndarray]] | None = None,
    run_summary: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[GenerativeHModel, list[UnsupervisedEpochMetrics], BoundedStaticContextCache]:
    """End-to-end streaming unsupervised Kohn-Sham DFT trainer over geometry-only `info.json` inputs."""
    cfg = UnsupervisedDFTConfig() if config is None else config
    resolved_backend = validate_dft_backend_options(
        backend,
        xc_functional=cfg.xc_functional,
        loss_mode=cfg.loss_mode,
        dtype=jnp.float64,
    )

    if isinstance(train_source, Iterator):
        raise TypeError("train_source must be a multi-pass collection/GeometryDataset, not an Iterator.")

    lr_k_cut = float(model.config.lr_k_cutoff) if model.config.long_range else None
    cache = (
        BoundedStaticContextCache(
            basis_map,
            upf_map,
            backend=resolved_backend,
            species_table=model.config.species_table,
            cutoff_angstrom=cutoff_angstrom,
            ecut_rho_ry=ecut_rho_ry,
            kmesh=kmesh,
            reference_lattice_norms_angstrom=reference_lattice_norms_angstrom,
            lowdin_reg_eps=(
                cfg.lowdin_reg_eps if cache_lowdin_reg_eps is None else float(cache_lowdin_reg_eps)
            ),
            otf_block_config=otf_block_config,
            cache_config=static_cache_config,
            lr_k_cutoff=lr_k_cut,
        )
        if static_cache is None
        else static_cache
    )

    train_records_iter = (
        train_source.iter_records("train")
        if isinstance(train_source, GeometryDataset)
        else iter(train_source)
    )
    train_ids, _ = _compute_records_fingerprint(train_records_iter)
    n_train = len(train_ids)

    n_inner = max(1, int(cfg.inner_steps))
    steps_per_epoch = n_train * n_inner
    total_steps = max(1, int(cfg.epochs) * steps_per_epoch)
    warmup_steps = min(int(cfg.warmup_epochs) * steps_per_epoch, max(1, total_steps // 3))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=min(1e-4, cfg.learning_rate * 0.2),
        peak_value=cfg.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=cfg.min_learning_rate,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adamw(learning_rate=schedule, weight_decay=cfg.weight_decay),
    )
    init_opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def _predict_forward(m: GenerativeHModel, g: PeriodicCrystalGraph) -> tuple[Array, Array]:
        return m(g)

    @eqx.filter_jit
    def _inner_step_jit(
        m: GenerativeHModel,
        o_state: optax.OptState,
        graph: PeriodicCrystalGraph,
        target_on: Array,
        target_off: Array,
        w_reg: Array,
        s_on: Array,
        s_off: Array,
        phases_fwd: Array,
        chol_inv_sk: Array,
        k_weights: Array,
        valid_orb_indices: Array,
        n_real: int,
        n_pad: int,
        n_elec: float,
    ) -> tuple[GenerativeHModel, optax.OptState, Array, Array]:
        # Recompute k-space regularized target `ht_reg` on demand without persistent GPU caching (`R4`)
        hk_t = assemble_bloch_jax(
            target_on,
            target_off,
            phases_fwd,
            graph.edge_src,
            graph.edge_dst,
            n_real,
            edge_mask=graph.edge_mask,
            valid_orb_indices=valid_orb_indices,
        )
        ht_reg = _transform_bloch_with_metric(hk_t, w_reg)
        if cfg.spectral_band_weight > 0.0:
            w_chol_dag = jnp.conj(jnp.swapaxes(chol_inv_sk, -1, -2))
            ht_chol = chol_inv_sk @ hk_t @ w_chol_dag
            ht_chol = 0.5 * (ht_chol + jnp.conj(jnp.swapaxes(ht_chol, -1, -2)))
            eig_target_low_sg = jax.lax.stop_gradient(jax.vmap(jnp.linalg.eigvalsh)(ht_chol))
        else:
            eig_target_low_sg = None
        (loss_val, (_, _, _, ortho_rms)), grads = eqx.filter_value_and_grad(
            _variational_inner_loss_against_target, has_aux=True
        )(
            m,
            graph,
            target_on,
            target_off,
            ht_reg,
            w_reg,
            s_on,
            s_off,
            phases_fwd,
            chol_inv_sk,
            k_weights,
            n_real_atoms=n_real,
            n_nodes_pad=n_pad,
            n_electrons=n_elec,
            smearing_ev=cfg.smearing_ev,
            variational_weight=cfg.variational_weight,
            fock_weight=cfg.fock_weight,
            ortho_kspace_weight=cfg.ortho_kspace_weight,
            project_constant_shift=cfg.project_constant_shift,
            huber_delta=cfg.huber_delta,
            mae_loss_weight=cfg.mae_loss_weight,
            onsite_loss_weight=cfg.onsite_loss_weight,
            spectral_band_weight=cfg.spectral_band_weight,
            spectral_extra_bands=cfg.spectral_extra_bands,
            eig_target_low_sg=eig_target_low_sg,
            valid_orb_indices=valid_orb_indices,
            smearing_type=cfg.smearing_type,
        )
        updates, new_o_state = optimizer.update(
            grads, o_state, eqx.filter(m, eqx.is_inexact_array)
        )
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_o_state, loss_val, ortho_rms

    def _atomic_init_cb(
        rec: GeometryRecord, _tracker: ActiveContextTracker
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        with cache.checkout_outer_context(rec) as ctx:
            r0_on, r0_off = build_label_free_atomic_density(ctx, basis_map, upf_map)
            e0_tot, h0_on, h0_off = evaluate_ks_energy_and_fock_jit(
                ctx, r0_on, r0_off, xc_functional=cfg.xc_functional
            )
            return (
                np.asarray(rec.structure.atomic_numbers, dtype=np.int32),
                np.asarray(h0_on, dtype=np.float64),
                np.asarray(h0_off, dtype=np.float64),
                float(e0_tot) / float(ctx.n_real_atoms),
            )

    def _outer_fock_cb(
        m_curr: GenerativeHModel, rec: GeometryRecord, _tracker: ActiveContextTracker
    ) -> OuterEvalOutput:
        with cache.checkout_outer_context(rec) as ctx:
            p_on, p_off = _predict_forward(m_curr, ctx.graph)
            d_ctx = int(ctx.d_orb)
            if int(p_on.shape[-1]) > d_ctx:
                p_on = p_on[:, :d_ctx, :d_ctx]
                p_off = p_off[:, :d_ctx, :d_ctx]
            n_pad = int(ctx.s_onsite.shape[0])
            r_on, r_off, minus_ts, _ = _jit_diag_density_step(
                p_on,
                p_off,
                ctx.phases_fwd,
                ctx.chol_inv_sk,
                ctx.k_weights,
                ctx.graph.edge_src,
                ctx.graph.edge_dst,
                ctx.graph.edge_mask,
                ctx.n_real_atoms,
                n_pad,
                ctx.n_electrons,
                cfg.smearing_ev,
                ctx.valid_orb_indices,
                ctx.d_orb,
                cfg.smearing_type,
            )
            e_tot, ht_on, ht_off = evaluate_ks_energy_and_fock_jit(
                ctx, r_on, r_off, xc_functional=cfg.xc_functional
            )
            e_free_atom = float(e_tot + minus_ts) / float(ctx.n_real_atoms)
            p_on_np = np.asarray(p_on, dtype=np.float64)
            p_off_np = np.asarray(p_off, dtype=np.float64)
            ht_on_np = np.asarray(ht_on, dtype=np.float64)
            ht_off_np = np.asarray(ht_off, dtype=np.float64)
            m_on_mev, m_off_mev, m_all_mev = _compute_valid_orbital_mae_mev_np(
                p_on_np,
                p_off_np,
                ht_on_np,
                ht_off_np,
                ctx.graph,
                m_curr.config.species_orbital_dims,
            )
            return OuterEvalOutput(
                e_free_per_atom_ev=e_free_atom,
                h_ks_onsite_np=ht_on_np,
                h_ks_offsite_np=ht_off_np,
                scf_onsite_mae_mev=m_on_mev,
                scf_offsite_mae_mev=m_off_mev,
                scf_overall_mae_mev=m_all_mev,
                h_pred_onsite_np=p_on_np,
                h_pred_offsite_np=p_off_np,
            )

    override_w_reg = (
        cache_lowdin_reg_eps is not None
        and not math.isclose(float(cache_lowdin_reg_eps), float(cfg.lowdin_reg_eps), rel_tol=1e-12, abs_tol=1e-12)
    )
    w_reg_override_lru: OrderedDict[str, np.ndarray] = OrderedDict()
    w_reg_override_max = max(8, int(cache.cache_config.max_ram_entries))
    eps_override_arr = jnp.asarray(cfg.lowdin_reg_eps, dtype=jnp.float64)

    def _get_inner_w_reg_np(sid: str, ib: InnerBlochBundle) -> np.ndarray:
        if not override_w_reg:
            return ib.w_reg_np
        if sid in w_reg_override_lru:
            arr = w_reg_override_lru.pop(sid)
            w_reg_override_lru[sid] = arr
            return arr
        w_j = _compute_regularized_lowdin_metric(
            jnp.asarray(ib.chol_inv_sk_np, dtype=jnp.complex128), eps_override_arr
        )
        arr = np.asarray(w_j, dtype=np.complex128)
        w_reg_override_lru[sid] = arr
        while len(w_reg_override_lru) > w_reg_override_max:
            w_reg_override_lru.popitem(last=False)
        return arr

    def _inner_step_cb(
        m_curr: GenerativeHModel,
        o_curr: optax.OptState,
        rec: GeometryRecord,
        t_on_np: np.ndarray,
        t_off_np: np.ndarray,
        _step: int,
    ) -> tuple[GenerativeHModel, optax.OptState, float, float]:
        ib = cache.get_inner_bundle(rec)
        w_reg_np = _get_inner_w_reg_np(rec.structure_id, ib)
        new_m, new_o, l_val, o_rms = _inner_step_jit(
            m_curr,
            o_curr,
            ib.graph_jax(),
            jnp.asarray(t_on_np, dtype=jnp.float64),
            jnp.asarray(t_off_np, dtype=jnp.float64),
            jnp.asarray(w_reg_np, dtype=jnp.complex128),
            jnp.asarray(ib.s_onsite_np, dtype=jnp.float64),
            jnp.asarray(ib.s_offsite_np, dtype=jnp.float64),
            jnp.asarray(ib.phases_fwd_np, dtype=jnp.complex128),
            jnp.asarray(ib.chol_inv_sk_np, dtype=jnp.complex128),
            jnp.asarray(ib.k_weights_np, dtype=jnp.float64),
            jnp.asarray(ib.valid_orb_indices_np, dtype=jnp.int32),
            ib.n_real_atoms,
            ib.n_nodes_pad,
            ib.n_electrons,
        )
        return new_m, new_o, float(l_val), float(o_rms) * 1e3

    sp_dims = {int(z): basis_map[int(z)].num_orbitals for z in model.config.species_table}
    val_fn = (
        (lambda m_eval: evaluate_against_oracle_samples(m_eval, val_oracle)[2])
        if val_oracle is not None
        else None
    )
    physics_sig = {
        "species_table": tuple(int(z) for z in model.config.species_table),
        "basis_upf_hash": hash_basis_and_upf_maps(basis_map, upf_map, model.config.species_table),
        "cutoff_angstrom": float(cutoff_angstrom),
        "ecut_rho_ry": float(ecut_rho_ry),
        "kmesh": tuple(int(k) for k in kmesh),
        "reference_lattice_norms_angstrom": (
            tuple(float(x) for x in reference_lattice_norms_angstrom)
            if reference_lattice_norms_angstrom is not None
            else None
        ),
        "xc_functional": cfg.xc_functional,
        "smearing_ev": float(cfg.smearing_ev),
        "smearing_type": cfg.smearing_type,
    }

    best_m, hist = run_streaming_unsupervised_schedule(
        train_source=train_source,
        initial_model=model,
        initial_opt_state=init_opt_state,
        config=cfg,
        species_table=model.config.species_table,
        species_orbital_dims=sp_dims,
        apply_onsite_init_fn=lambda m_in, blocks: m_in.with_onsite_trace_init(blocks),
        atomic_init_fn=_atomic_init_cb,
        outer_fock_fn=_outer_fock_cb,
        inner_step_fn=_inner_step_cb,
        tracker=cache.tracker,
        target_store=dynamic_target_store,
        resume_from=resume_from,
        save_resume_path=save_resume_path,
        stop_after_epoch=stop_after_epoch,
        save_best_weights_fn=lambda path, m_best: eqx.tree_serialise_leaves(path, m_best),
        val_eval_fn=val_fn,
        physics_signature=physics_sig,
        run_summary=run_summary,
        verbose=verbose,
    )
    gc.collect()
    return best_m, hist, cache


@dataclass(frozen=True)
class DryRunSummary:
    """Lightweight pre-flight summary of splits, geometries, shape buckets, and cache budgets (`T4`)."""

    backend: DFTBackend
    jax_backend: str
    devices: tuple[str, ...]
    precision: str
    loss_mode: str
    xc_functional: str
    train_count: int
    val_count: int
    test_count: int
    data_fingerprint: str
    atom_counts_observed: tuple[int, ...]
    directed_edges_min: int
    directed_edges_max: int
    edge_buckets_selected: tuple[int, ...]
    grid_shapes_selected: tuple[tuple[int, int, int], ...]
    kmeshes_selected: tuple[tuple[int, int, int], ...]
    target_block_points: int
    point_bucket_caps: tuple[int, ...]
    image_bucket_caps: tuple[int, ...]
    static_ram_budget_entries: int
    static_ram_budget_mb: float
    static_disk_cache_dir: str | None
    static_disk_budget_mb: float
    max_active_contexts: int


def inspect_streaming_dataset_dry_run(
    dataset_dir: str | Path,
    basis_map: Mapping[int, NumericalOrbitalBasis],
    upf_map: Mapping[int, NormConservingUPF],
    *,
    backend: str = "otf",
    loss_mode: str = "generalized_variational",
    xc_functional: str = "PBE",
    dtype: jnp.dtype | type | str = jnp.float64,
    species_table: Sequence[int] = (6,),
    cutoff_angstrom: float = 8.7,
    ecut_rho_ry: float = 140.0,
    kmesh: tuple[int, int, int] = (3, 3, 1),
    reference_lattice_norms_angstrom: tuple[float, float, float] | None = None,
    otf_block_config: OTFBlockConfig | None = None,
    static_cache_config: StaticCacheConfig | None = None,
) -> DryRunSummary:
    """Validate backend/options, splits, and geometry metadata without allocating orbital grids or running SCF (`T4`)."""
    resolved_backend = validate_dft_backend_options(
        backend, xc_functional=xc_functional, loss_mode=loss_mode, dtype=dtype
    )
    _ = hash_basis_and_upf_maps(basis_map, upf_map, species_table)

    ds = load_geometry_dataset(dataset_dir, require_non_empty_train=True)
    data_fp = ds.compute_split_fingerprint("train")

    bcfg = OTFBlockConfig() if otf_block_config is None else otf_block_config
    ccfg = StaticCacheConfig() if static_cache_config is None else static_cache_config
    _ = ActiveContextTracker(prefetch_depth=ccfg.prefetch_depth)

    atom_counts: set[int] = set()
    edge_counts: list[int] = []
    edge_buckets: set[int] = set()
    grid_shapes: set[tuple[int, int, int]] = set()
    kmeshes: set[tuple[int, int, int]] = set()
    sp_tuple = tuple(int(z) for z in species_table)

    for split_name in ("train", "val", "test"):
        for rec in ds.iter_records(split_name):  # type: ignore[arg-type]
            st = rec.structure
            atom_counts.add(len(st.atomic_numbers))
            g_raw = build_periodic_graph(st, cutoff=cutoff_angstrom, species_table=sp_tuple)
            e_real = int(np.sum(np.asarray(g_raw.edge_mask)))
            edge_counts.append(e_real)
            eb, _ = _select_edge_bucket(e_real, ccfg.edge_bucket_caps)
            edge_buckets.add(eb)
            lat_bohr = st.lattice / BOHR_TO_ANGSTROM
            grid_shapes.add(_choose_bucketed_grid_shape(lat_bohr, ecut_rho_ry, ccfg.grid_multiple))
            kmeshes.add(resolve_supercell_kmesh(st.lattice, kmesh, reference_lattice_norms_angstrom))

    return DryRunSummary(
        backend=resolved_backend,
        jax_backend=str(jax.default_backend()),
        devices=tuple(str(d) for d in jax.devices()),
        precision="float64/complex128",
        loss_mode=loss_mode,
        xc_functional=xc_functional,
        train_count=len(ds.train_ids),
        val_count=len(ds.val_ids),
        test_count=len(ds.test_ids),
        data_fingerprint=data_fp,
        atom_counts_observed=tuple(sorted(atom_counts)),
        directed_edges_min=min(edge_counts) if edge_counts else 0,
        directed_edges_max=max(edge_counts) if edge_counts else 0,
        edge_buckets_selected=tuple(sorted(edge_buckets)),
        grid_shapes_selected=tuple(sorted(grid_shapes)),
        kmeshes_selected=tuple(sorted(kmeshes)),
        target_block_points=bcfg.target_block_points,
        point_bucket_caps=bcfg.point_bucket_caps,
        image_bucket_caps=bcfg.image_bucket_caps,
        static_ram_budget_entries=ccfg.max_ram_entries,
        static_ram_budget_mb=float(ccfg.max_ram_bytes) / (1024.0 * 1024.0),
        static_disk_cache_dir=str(ccfg.disk_cache_dir) if ccfg.disk_cache_dir is not None else None,
        static_disk_budget_mb=float(ccfg.max_disk_bytes) / (1024.0 * 1024.0),
        max_active_contexts=1 + ccfg.prefetch_depth,
    )


def format_dry_run_report(summary: DryRunSummary) -> str:
    """Format human- and machine-readable dry-run report for CLI output (`T4`)."""
    lines = [
        "=== GenerativeH Streaming DFT Dry-Run Report ===",
        f"backend: {summary.backend}",
        f"jax_backend: {summary.jax_backend} | devices: {', '.join(summary.devices)}",
        f"precision: {summary.precision} | xc: {summary.xc_functional} | loss_mode: {summary.loss_mode}",
        f"splits: train={summary.train_count}, val={summary.val_count}, test={summary.test_count}",
        f"train_fingerprint: {summary.data_fingerprint}",
        f"atoms_per_structure: {summary.atom_counts_observed}",
        f"directed_edges_range: [{summary.directed_edges_min}, {summary.directed_edges_max}]",
        f"edge_buckets: {summary.edge_buckets_selected}",
        f"fft_grid_shapes: {summary.grid_shapes_selected}",
        f"kmeshes: {summary.kmeshes_selected}",
        f"otf_target_block_points: {summary.target_block_points}",
        f"otf_point_buckets: {summary.point_bucket_caps}",
        f"otf_image_buckets: {summary.image_bucket_caps}",
        (
            f"static_cache_budget: ram_entries={summary.static_ram_budget_entries} "
            f"({summary.static_ram_budget_mb:.1f} MB), "
            f"disk_dir={summary.static_disk_cache_dir} ({summary.static_disk_budget_mb:.1f} MB)"
        ),
        f"active_context_window: {summary.max_active_contexts}",
    ]
    return "\n".join(lines)
