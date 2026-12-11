"""Pure-JAX Periodic Numerical Atomic Orbital (NAO) Differentiable Kohn-Sham DFT & Unsupervised
Training Subpackage for `GenerativeH`.
"""

from generative_h.dft.density_matrix import (
    assemble_bloch_jax,
    bloch_to_real_space_density_jax,
    make_monkhorst_pack_kmesh,
    solve_bloch_density_matrix_jax,
)
from generative_h.dft.integrals import (
    compute_ewald_ion_energy_ev,
    compute_one_electron_matrices,
    evaluate_two_center_pair,
    get_real_gaunt_table,
    real_ylm_quantum,
)
from generative_h.dft.ks_engine import (
    PeriodicKSContext,
    SCFResult,
    build_label_free_atomic_density,
    build_periodic_ks_contexts,
    evaluate_ks_energy_and_fock_jax,
    evaluate_ks_energy_and_fock_jit,
    run_nao_scf,
)
from generative_h.dft.orb_upf import (
    KBProjectorRadial,
    NormConservingUPF,
    NumericalOrbitalBasis,
    OrbitalShellRadial,
    parse_abacus_orb,
    parse_upf_v2,
)
from generative_h.dft.unsupervised import (
    UnsupervisedDFTConfig,
    UnsupervisedEpochMetrics,
    UnsupervisedLossMode,
    compute_label_free_species_onsite_init,
    compute_unsupervised_dft_loss,
    evaluate_against_oracle_samples,
    train_unsupervised_dft,
)
from generative_h.dft.xc import XCFunctionalName, lda_pw92_exc_density, pbe_exc_density

__all__ = [
    "KBProjectorRadial",
    "NormConservingUPF",
    "NumericalOrbitalBasis",
    "OrbitalShellRadial",
    "PeriodicKSContext",
    "SCFResult",
    "UnsupervisedDFTConfig",
    "UnsupervisedEpochMetrics",
    "UnsupervisedLossMode",
    "XCFunctionalName",
    "assemble_bloch_jax",
    "bloch_to_real_space_density_jax",
    "build_label_free_atomic_density",
    "build_periodic_ks_contexts",
    "compute_ewald_ion_energy_ev",
    "compute_label_free_species_onsite_init",
    "compute_one_electron_matrices",
    "compute_unsupervised_dft_loss",
    "evaluate_against_oracle_samples",
    "evaluate_ks_energy_and_fock_jax",
    "evaluate_ks_energy_and_fock_jit",
    "evaluate_two_center_pair",
    "get_real_gaunt_table",
    "lda_pw92_exc_density",
    "make_monkhorst_pack_kmesh",
    "parse_abacus_orb",
    "parse_upf_v2",
    "pbe_exc_density",
    "real_ylm_quantum",
    "run_nao_scf",
    "solve_bloch_density_matrix_jax",
    "train_unsupervised_dft",
]
