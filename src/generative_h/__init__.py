"""GenerativeH: Periodic DFT Hamiltonian Construction via O(2)/SO(2) Local-Coordinate Transformers."""

from generative_h.graph import (
    CrystalStructure,
    OrbitalBasisSpec,
    PeriodicCrystalGraph,
    build_periodic_graph,
    pad_periodic_graph,
)
from generative_h.io.abacus import (
    AbacusSample,
    export_deeph_hdf5,
    load_abacus_directory,
    load_deeph_hdf5,
    load_sample_auto,
)
from generative_h.model import GenerativeHConfig, GenerativeHModel
from generative_h.physics.band import (
    BandPathResult,
    compute_band_structure,
    make_kpath,
    plot_band_comparison,
    solve_bloch_bands_jax,
)
from generative_h.symmetry import (
    SpinorSOCConverter,
    TimeReversalIrrep,
    TimeReversalIrreps,
    abacus_to_standard_block,
    physical_spherical_harmonics,
    physical_wigner_d,
    standard_to_abacus_block,
)
from generative_h.train import (
    EvaluationMetrics,
    TrainConfig,
    evaluate_samples,
    train_generative_h,
)

__version__ = "0.1.0"

__all__ = [
    "AbacusSample",
    "BandPathResult",
    "CrystalStructure",
    "EvaluationMetrics",
    "GenerativeHConfig",
    "GenerativeHModel",
    "OrbitalBasisSpec",
    "PeriodicCrystalGraph",
    "SpinorSOCConverter",
    "TimeReversalIrrep",
    "TimeReversalIrreps",
    "TrainConfig",
    "abacus_to_standard_block",
    "build_periodic_graph",
    "compute_band_structure",
    "evaluate_samples",
    "export_deeph_hdf5",
    "load_abacus_directory",
    "load_deeph_hdf5",
    "load_sample_auto",
    "make_kpath",
    "pad_periodic_graph",
    "physical_spherical_harmonics",
    "physical_wigner_d",
    "plot_band_comparison",
    "solve_bloch_bands_jax",
    "standard_to_abacus_block",
    "train_generative_h",
]
