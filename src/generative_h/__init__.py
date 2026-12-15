"""GenerativeH: Periodic DFT Hamiltonian Construction, Differentiable Lattice Dynamics &
Moving-NAO Electron-Phonon Coupling via O(2) x Z_2^T Local-Coordinate Transformers.
"""

import jax

# Enable float64 support on package import so library-mode float64 models and complex128
# Bloch generalized eigensolvers never silently truncate to float32.
jax.config.update("jax_enable_x64", True)

from generative_h.graph import (  # noqa: E402
    CrystalStructure,
    OrbitalBasisSpec,
    PeriodicCrystalGraph,
    attach_reciprocal_grid,
    build_periodic_graph,
    pad_periodic_graph,
)
from generative_h.heads import (  # noqa: E402
    UniversalOrbitalProjection,
    build_super_basis_slot_map,
    compute_super_basis_shells,
)
from generative_h.io.abacus import (  # noqa: E402
    AbacusSample,
    export_deeph_hdf5,
    load_abacus_directory,
    load_deeph_hdf5,
    load_sample_auto,
)
from generative_h.long_range import (  # noqa: E402
    COULOMB_KE_EV_ANG,
    EquivariantEwaldFieldBlock,
    LongRangeElectrostaticHead,
    compute_ewald_long_range_potential,
    compute_ewald_potential_and_field,
    enumerate_reciprocal_half_space,
    neutralize_charges,
)
from generative_h.magnetic import (  # noqa: E402
    ChebyshevMagneticRadialBasis,
    MagneticNodeEdgeInjector,
    magnetic_regular_solid_harmonics,
    non_soc_exchange_edge_invariants,
)
from generative_h.model import GenerativeHConfig, GenerativeHModel  # noqa: E402
from generative_h.physics.band import (  # noqa: E402
    BandPathResult,
    compute_band_structure,
    make_kpath,
    plot_band_comparison,
    solve_bloch_bands_jax,
)
from generative_h.physics.elements import (  # noqa: E402
    ELEMENT_SYMBOLS,
    PERIODIC_TABLE,
    STANDARD_ATOMIC_MASSES_AMU,
    resolve_atomic_masses_amu,
)
from generative_h.physics.epc import (  # noqa: E402
    CarrierTransportResult,
    ElectronSelfEnergyResult,
    EPCMatrixResult,
    RealSpaceEPCTensor,
    SuperconductivityResult,
    build_epc_tensor_from_ad_result,
    build_epc_tensor_from_ml_model,
    build_realspace_epc_tensor,
    compute_carrier_mobility_serta,
    compute_electron_self_energy,
    compute_eliashberg_and_superconductivity,
    compute_epc_matrix_elements,
    plot_epc_summary,
)
from generative_h.physics.phonon import (  # noqa: E402
    ForceConstantModel,
    PhononBandResult,
    PhononThermodynamicsResult,
    PolarNACConfig,
    SupercellMapping,
    build_force_constant_model,
    build_supercell,
    compute_phonon_band_structure,
    compute_phonon_dos_and_thermodynamics,
    compute_potential_ad_ifc_jax,
    enforce_acoustic_sum_rule,
    enforce_born_huang_invariance,
    export_phonopy_force_constants,
    import_phonopy_force_constants,
    plot_phonon_dispersion_and_dos,
)
from generative_h.symmetry import (  # noqa: E402
    SpinorSOCConverter,
    TimeReversalIrrep,
    TimeReversalIrreps,
    abacus_to_standard_block,
    openmx_orbital_perm,
    openmx_to_standard_block,
    physical_spherical_harmonics,
    physical_wigner_d,
    standard_to_abacus_block,
)
from generative_h.train import (  # noqa: E402
    EvaluationMetrics,
    TrainConfig,
    evaluate_samples,
    evaluate_species_pairs,
    optimal_overlap_gauge_shift,
    train_generative_h,
)

__version__ = "0.3.0"

__all__ = [
    "COULOMB_KE_EV_ANG",
    "AbacusSample",
    "BandPathResult",
    "CarrierTransportResult",
    "ChebyshevMagneticRadialBasis",
    "CrystalStructure",
    "ELEMENT_SYMBOLS",
    "EPCMatrixResult",
    "ElectronSelfEnergyResult",
    "EquivariantEwaldFieldBlock",
    "EvaluationMetrics",
    "ForceConstantModel",
    "GenerativeHConfig",
    "GenerativeHModel",
    "LongRangeElectrostaticHead",
    "MagneticNodeEdgeInjector",
    "OrbitalBasisSpec",
    "PERIODIC_TABLE",
    "PeriodicCrystalGraph",
    "PhononBandResult",
    "PhononThermodynamicsResult",
    "PolarNACConfig",
    "RealSpaceEPCTensor",
    "STANDARD_ATOMIC_MASSES_AMU",
    "SpinorSOCConverter",
    "SupercellMapping",
    "SuperconductivityResult",
    "TimeReversalIrrep",
    "TimeReversalIrreps",
    "TrainConfig",
    "UniversalOrbitalProjection",
    "abacus_to_standard_block",
    "attach_reciprocal_grid",
    "build_epc_tensor_from_ad_result",
    "build_epc_tensor_from_ml_model",
    "build_force_constant_model",
    "build_periodic_graph",
    "build_realspace_epc_tensor",
    "build_super_basis_slot_map",
    "build_supercell",
    "compute_band_structure",
    "compute_carrier_mobility_serta",
    "compute_electron_self_energy",
    "compute_eliashberg_and_superconductivity",
    "compute_epc_matrix_elements",
    "compute_ewald_long_range_potential",
    "compute_ewald_potential_and_field",
    "compute_phonon_band_structure",
    "compute_phonon_dos_and_thermodynamics",
    "compute_potential_ad_ifc_jax",
    "compute_super_basis_shells",
    "enforce_acoustic_sum_rule",
    "enforce_born_huang_invariance",
    "enumerate_reciprocal_half_space",
    "evaluate_samples",
    "evaluate_species_pairs",
    "export_deeph_hdf5",
    "export_phonopy_force_constants",
    "import_phonopy_force_constants",
    "load_abacus_directory",
    "load_deeph_hdf5",
    "load_sample_auto",
    "magnetic_regular_solid_harmonics",
    "make_kpath",
    "neutralize_charges",
    "non_soc_exchange_edge_invariants",
    "openmx_orbital_perm",
    "openmx_to_standard_block",
    "optimal_overlap_gauge_shift",
    "pad_periodic_graph",
    "physical_spherical_harmonics",
    "physical_wigner_d",
    "plot_band_comparison",
    "plot_epc_summary",
    "plot_phonon_dispersion_and_dos",
    "resolve_atomic_masses_amu",
    "solve_bloch_bands_jax",
    "standard_to_abacus_block",
    "train_generative_h",
]
