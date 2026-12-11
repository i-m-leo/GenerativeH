# GenerativeH Roadmap & TODO

This document outlines the engineering and research roadmap for **GenerativeH**, organized across short-term milestones, mid-term physical extensions, and long-term platform goals.

## Short-Term Plan

- [ ] **Spin-Orbit Coupling (SOC) Benchmarking & Validation *(High Priority)***
  Systematically benchmark the complex spinor $O(3)_{\text{space+spin}}$ readout, Kramers degeneracy preservation, and band-splitting accuracy on heavy-element 2D/3D crystals, topological materials, and moiré superlattices (e.g., twisted transition-metal dichalcogenides).
- [ ] **Unified DFT Interface & Data Schema**
  Design a clean, solver-agnostic frontend and basis-convention adapter layer unifying localized-orbital outputs across ABACUS, OpenMX, PySCF (PBC), SIESTA, CP2K, and standard DeepH/DeepX HDF5 datasets.
- [ ] **Electronic-Structure Post-Processing Suite**
  Build out-of-the-box post-processing tools for sparse large-supercell Bloch diagonalization, orbital- and spin-projected band structures, density of states (DOS/PDOS), band unfolding, and Fermi-surface visualization.
- [ ] **Equivariant Architecture Upgrades**
  Continue refining local $O(2) \times \mathbb{Z}_2^{\mathcal{T}}$ frame operators, higher-order radial/angular expressivity, long-range electrostatic/dielectric screening, and memory/throughput scaling for thousand-atom periodic superstructures.

## Mid-Term Plan

- [ ] **Collinear & Noncollinear Magnetic Spin Benchmarking**
  Validate both decoupled non-SOC ($O(3)_{\text{space}} \times SO(3)_{\text{spin}} \times \mathbb{Z}_2^{\mathcal{T}}$) and locked SOC ($O(3)_{\text{space+spin}} \times \mathbb{Z}_2^{\mathcal{T}}$) magnetic models across collinear (`nspin=2`), noncollinear (`nspin=4`), spin-spiral, and proximity-coupled magnetic systems.
- [ ] **Hubbard `DFT+U` Representation Design**
  Formulate an equivariant representation for correlated $d/f$-shell on-site occupation matrices and Hubbard $+U / +J$ corrective potentials to capture strongly correlated electronic structures consistently.
- [ ] **Total Energy & Autodiff Force / Stress Prediction**
  Introduce coupled total-energy prediction to obtain conservative atomic forces ($\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{tot}}$) and lattice virial stress tensors directly via JAX automatic differentiation.
- [ ] **Real-Space Charge Density Prediction via Virtual Probe Nodes**
  Predict real-space charge and spin densities $\rho(\mathbf{r})$ at arbitrary query coordinates by message passing from atomic environments onto virtual probe nodes, bypassing auxiliary density-fitting basis bottlenecks.

## Long-Term Plan

- [ ] **Universal Periodic Foundation Model *(Compute Sponsorship Welcome)***
  Train a transferable, cross-element electronic-structure foundation model covering the periodic table. *We actively welcome GPU/TPU compute sponsorships and collaborative dataset contributions from academia and industry.*
- [ ] **Plane-Wave DFT Adaptation & Downfolding Bridge**
  Extend applicability to plane-wave and PAW DFT packages (e.g., VASP, Quantum ESPRESSO) through automated localized projection, Wannierization, and tight-binding downfolding pipelines.
- [ ] **Real-Space Grid & Finite-Difference DFT Adaptation**
  Extend electronic-structure learning to real-space mesh, finite-difference, and finite-element DFT solvers (e.g., Octopus, GPAW real-space mode, PARSEC, RESCU) via continuous Kohn-Sham effective potential $V_{\text{eff}}(\mathbf{r})$ and real-space operator representations alongside plane-wave and localized-orbital frameworks.
- [ ] **Electron-Phonon Coupling**
  Compute real-space Hamiltonian gradients ($\partial H_{ij}(\mathbf{R}) / \partial \mathbf{r}_k$) and electron-phonon coupling matrix elements directly via JAX forward- and reverse-mode automatic differentiation.
- [ ] **Differentiable DFT Integration**
  Couple `GenerativeH` with end-to-end differentiable Kohn-Sham DFT solvers to provide high-accuracy SCF warm starts, learned nonlocal potentials, and hybrid ML-DFT self-consistent workflows.
- [ ] **On-Demand Differentiable Post-Processing**
  Implement JAX-differentiable downstream transport and response observables (e.g., Berry curvature, anomalous Hall conductivity, optical spectra, and nonlinear response tensors) on demand for gradient-based inverse materials design.
- [ ] **Autonomous Materials Agent Workflows**
  Embed `GenerativeH` into AI-for-Science agentic loops for automated DFT workflow orchestration, uncertainty-driven active learning, and closed-loop electronic-structure discovery.