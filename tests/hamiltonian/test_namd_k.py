"""Physics-theorem and integration tests for Momentum-Space NAMD (NAMD_k)."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from generative_h.graph import CrystalStructure, build_periodic_graph
from generative_h.physics import (
    HBAR_EV_FS,
    MomentumSpaceNAMDConfig,
    MomentumSpaceNAMDSystem,
    build_force_constant_model,
    build_momentum_space_namd_system,
    build_realspace_epc_tensor,
    build_supercell,
    plot_namd_k_summary,
    run_momentum_space_namd,
)
from generative_h.physics.elements import KB_EV_K
from generative_h.physics.namd_k import (
    _build_epc_effective_coupling_matrix,
    _compute_bose_einstein,
    _estimate_dish_dephasing_rates_fs_inv,
    _eval_hamiltonian_t_jax,
    _sample_phonon_amplitudes,
)

jax.config.update("jax_enable_x64", True)


def _make_synthetic_two_atom_epc_tensor():
    """Build a self-consistent 2-atom periodic crystal RealSpaceEPCTensor with acoustic + optical modes."""
    a = 3.2
    prim = CrystalStructure(
        lattice=np.diag([a, a, 10.0]),
        atomic_numbers=np.array([6, 14], dtype=np.int32),
        cart_coords=np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.4]], dtype=np.float64),
        fermi_energy_ev=0.0,
    )
    sc_map = build_supercell(prim, (2, 2, 1))
    n_sc = sc_map.n_sc
    n_prim = sc_map.n_prim

    # Positive-definite spring-network IFC satisfying ASR and symmetry
    ifc_full = np.zeros((n_sc, 3, n_sc, 3), dtype=np.float64)
    lat = sc_map.supercell.lattice
    inv_lat = np.linalg.inv(lat)
    coords = sc_map.supercell.cart_coords
    for i in range(n_sc):
        for j in range(i + 1, n_sc):
            df = (coords[j] - coords[i]) @ inv_lat
            df -= np.round(df)
            dr = df @ lat
            r = float(np.linalg.norm(dr))
            if 0.5 < r < 3.5:
                u = dr / r
                k_long = 8.0 * math.exp(-0.5 * (r - 2.2))
                k_trans = 2.0 * math.exp(-0.5 * (r - 2.2))
                blk = -(k_long * np.outer(u, u) + k_trans * (np.eye(3) - np.outer(u, u)))
                ifc_full[i, :, j, :] = blk
                ifc_full[j, :, i, :] = blk
        ifc_full[i, :, i, :] = -np.sum(ifc_full[i, :, :, :], axis=1)

    ifc_central = ifc_full[:n_prim]
    fc_model = build_force_constant_model(sc_map, ifc_central, custom_masses=np.array([12.011, 28.085]))

    sc_graph = build_periodic_graph(sc_map.supercell, cutoff=3.6, species_table=(6, 14))
    n_e = int(sc_graph.edge_src.shape[0])
    d_orb = 2  # 2 orbitals per atom for fast exact verification
    rng = np.random.default_rng(7)

    # Symmetric real H_on, H_off, S_on, S_off and physically consistent dH/du, dS/dd
    h_on = np.zeros((n_sc, d_orb, d_orb), dtype=np.float64)
    s_on = np.broadcast_to(np.eye(d_orb)[None, :, :], (n_sc, d_orb, d_orb)).copy()
    for ia in range(n_sc):
        kp = int(sc_map.sc_to_prim_atom[ia])
        h_on[ia] = np.diag([-0.3 + 0.6 * kp, 0.4 + 0.5 * kp])

    e_src = np.asarray(sc_graph.edge_src, dtype=np.int32)
    e_dst = np.asarray(sc_graph.edge_dst, dtype=np.int32)
    e_sh = np.asarray(sc_graph.cell_shifts, dtype=np.int32)
    edge_vecs = coords[e_dst] + e_sh @ lat - coords[e_src]
    edge_dists = np.linalg.norm(edge_vecs, axis=-1)

    h_off = np.zeros((n_e, d_orb, d_orb), dtype=np.float64)
    s_off = np.zeros((n_e, d_orb, d_orb), dtype=np.float64)
    ds_dd = np.zeros((n_e, 3, d_orb, d_orb), dtype=np.float64)
    for ee in range(n_e):
        r = max(float(edge_dists[ee]), 1.0e-6)
        u = edge_vecs[ee] / r
        t_val = -0.35 * math.exp(-0.7 * (r - 2.2))
        s_val = 0.04 * math.exp(-0.9 * (r - 2.2))
        h_off[ee] = t_val * np.array([[1.0, 0.25], [0.25, -0.8]])
        s_off[ee] = s_val * np.eye(d_orb)
        ds_dd[ee] = (-0.9 * s_val) * u[:, None, None] * np.eye(d_orb)[None, :, :]

    # dH/du_{kappa(0), s} from two-center pair derivative (automatically Hermitian & translation-covariant!)
    dh_on = np.zeros((n_prim, 3, n_sc, d_orb, d_orb), dtype=np.float64)
    dh_off = np.zeros((n_prim, 3, n_e, d_orb, d_orb), dtype=np.float64)
    for kp in range(n_prim):
        # Diagonal onsite optical-phonon modulation on the moved atom
        for s in range(3):
            dh_on[kp, s, kp] = (0.12 * (s + 1)) * np.array([[1.0, 0.0], [0.0, -0.7]])
        for ee in range(n_e):
            r = max(float(edge_dists[ee]), 1.0e-6)
            u = edge_vecs[ee] / r
            dt_dr = 0.7 * 0.35 * math.exp(-0.7 * (r - 2.2))
            mat_dir = np.array([[1.0, 0.25], [0.25, -0.8]])
            # d(r_dst - r_src)/d r_kp = (delta_{dst, kp} - delta_{src, kp}) * I
            sign = (1.0 if int(e_dst[ee]) == kp else 0.0) - (1.0 if int(e_src[ee]) == kp else 0.0)
            if sign != 0.0:
                dh_off[kp, :, ee] = sign * dt_dr * u[:, None, None] * mat_dir[None, :, :]

    # Add a tiny symmetric random perturbation on central onsite to exercise non-diagonal elements
    _ = rng
    epc = build_realspace_epc_tensor(
        fc_model=fc_model,
        sc_graph=sc_graph,
        h_onsite_ev=h_on,
        h_offsite_ev=h_off,
        dh_onsite_central_ev_ang=dh_on,
        dh_offsite_central_ev_ang=dh_off,
        s_onsite=s_on,
        s_offsite=s_off,
        ds_dd_offsite_ang_inv=ds_dd,
        site_spatial_norbs=[d_orb, d_orb],
        fermi_energy_ev=0.0,
    )
    return epc


def test_namd_k_exact_hermiticity_tr_gauge_and_end_to_end_real_epc(tmp_path: Path):
    """Verify TR phonon gauge, exact H(t)=H^dag(t) Hermiticity, norm conservation & plotting on a real 2-atom crystal."""
    epc = _make_synthetic_two_atom_epc_tensor()
    sys_namd = build_momentum_space_namd_system(
        epc,
        kmesh=(3, 3, 1),
        fermi_window_ev=2.5,
        include_pulay_overlap=True,
        include_diagonal_eph=True,
    )

    assert sys_namd.n_states >= 8
    assert sys_namd.n_q == 9
    assert sys_namd.n_modes == 6
    # Reciprocal Hermiticity g_{mn,nu}^*(k, q) == g_{nm,nu}(k+q, -q) under TR phonon gauge
    assert sys_namd.hermiticity_max_err_ev < 1.0e-12

    # Explicitly verify H(t) == H(t)^dag to machine precision at arbitrary t > 0
    cfg = MomentumSpaceNAMDConfig(
        temperature_k=300.0,
        dt_fs=0.5,
        n_steps=60,
        n_substeps=6,
        method="fssh",
        decoherence="none",
        n_phonon_trajectories=4,
        n_sh_per_phonon=32,
        seed=123,
    )
    rng = np.random.default_rng(cfg.seed)
    alphas = _sample_phonon_amplitudes(sys_namd, cfg, rng)
    omega_fs = jnp.asarray(sys_namd.phonon_freqs_ev / HBAR_EV_FS)
    for t_val in [0.0, 1.37, 17.42]:
        h_t = np.asarray(
            _eval_hamiltonian_t_jax(
                jnp.asarray(t_val, dtype=jnp.float64),
                jnp.asarray(sys_namd.state_energies_ev - np.mean(sys_namd.state_energies_ev)),
                jnp.asarray(sys_namd.g_scaled_ev),
                jnp.asarray(sys_namd.q_idx_mat),
                jnp.asarray(sys_namd.minus_q_idx),
                omega_fs,
                jnp.asarray(alphas[0]),
            )
        )
        assert np.max(np.abs(h_t - np.conj(h_t.T))) < 1.0e-13

    # End-to-end FSSH run + DISH run + plotting
    res_fssh = run_momentum_space_namd(sys_namd, config=cfg)
    assert res_fssh.max_norm_drift < 1.0e-8
    np.testing.assert_allclose(np.sum(res_fssh.sh_populations, axis=-1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.sum(res_fssh.tdse_populations, axis=-1), 1.0, atol=1.0e-7)
    # Hot carrier starting from the highest active state cools down under detailed balance
    assert res_fssh.mean_energy_sh_ev[-1] < res_fssh.mean_energy_sh_ev[0]

    cfg_dish = MomentumSpaceNAMDConfig(
        temperature_k=300.0,
        dt_fs=0.5,
        n_steps=40,
        n_substeps=6,
        method="fssh",
        decoherence="dish",
        n_phonon_trajectories=4,
        n_sh_per_phonon=16,
        seed=123,
    )
    res_dish = run_momentum_space_namd(sys_namd, config=cfg_dish)
    assert res_dish.dephasing_time_fs_used is not None and res_dish.dephasing_time_fs_used > 0.0
    np.testing.assert_allclose(np.sum(res_dish.sh_populations, axis=-1), 1.0, atol=1.0e-12)

    out_png = plot_namd_k_summary(
        res_fssh,
        tmp_path / "namd_k_demo.png",
        title="2-Atom Crystal NAMD_k Test",
        fermi_energy_ev=sys_namd.fermi_energy_ev,
    )
    assert out_png.exists() and out_png.stat().st_size > 1000


def _make_quasicontinuum_fgr_system(
    *,
    e_init_ev: float,
    e_cont_center_ev: float,
    hw_ev: float,
    g_coupling_ev: float,
    n_cont: int = 41,
    cont_half_width_ev: float = 0.04,
) -> tuple[MomentumSpaceNAMDSystem, float]:
    """Construct a 1-to-N_cont Fermi Golden Rule benchmark with exact analytic rate."""
    e_cont = np.linspace(
        e_cont_center_ev - cont_half_width_ev,
        e_cont_center_ev + cont_half_width_ev,
        n_cont,
        dtype=np.float64,
    )
    de_grid = float(e_cont[1] - e_cont[0])
    energies = np.concatenate([[e_init_ev], e_cont])
    n_st = len(energies)

    # Single TRIM phonon mode at q = 0 with frequency hw_ev
    q_frac = np.zeros((1, 3), dtype=np.float64)
    minus_q = np.array([0], dtype=np.int32)
    ph_freqs = np.array([[hw_ev]], dtype=np.float64)
    ph_valid = np.array([[True]], dtype=bool)
    q_idx_mat = np.zeros((n_st, n_st), dtype=np.int32)

    g_scaled = np.zeros((n_st, n_st, 1), dtype=np.complex128)
    g_scaled[0, 1:, 0] = g_coupling_ev
    g_scaled[1:, 0, 0] = g_coupling_ev

    sys_fgr = MomentumSpaceNAMDSystem(
        kmesh=(1, 1, 1),
        fermi_energy_ev=0.0,
        state_k_idx=np.zeros(n_st, dtype=np.int32),
        state_band_idx=np.arange(n_st, dtype=np.int32),
        state_k_frac=np.zeros((n_st, 3), dtype=np.float64),
        state_energies_ev=energies,
        q_frac=q_frac,
        minus_q_idx=minus_q,
        phonon_freqs_ev=ph_freqs,
        phonon_valid_mask=ph_valid,
        q_idx_mat=q_idx_mat,
        g_scaled_ev=g_scaled,
        hermiticity_max_err_ev=0.0,
    )
    return sys_fgr, de_grid


def test_namd_k_exact_quantum_fermi_golden_rule_emission_and_absorption():
    """Verify quantitative FGR transition rate match at T=0 K (pure emission, zero absorption) & T=300 K."""
    hw = 0.05  # 50 meV optical phonon
    g_val = 0.0018  # Weak-coupling regime so FGR holds cleanly

    # 1. Spontaneous emission at T = 0 K: E_init = +hw -> continuum centered at 0
    sys_emit, de_grid = _make_quasicontinuum_fgr_system(
        e_init_ev=hw, e_cont_center_ev=0.0, hw_ev=hw, g_coupling_ev=g_val
    )
    gamma_fgr_t0 = (2.0 * math.pi / HBAR_EV_FS) * (g_val**2 / de_grid) * 1.0  # n_B(0 K) + 1 == 1

    res_t0 = run_momentum_space_namd(
        sys_emit,
        initial_state_idx=0,
        config=MomentumSpaceNAMDConfig(
            temperature_k=0.0,
            dt_fs=1.0,
            n_steps=160,
            n_substeps=6,
            method="fssh",
            decoherence="none",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=16,
            n_sh_per_phonon=256,
            enforce_detailed_balance=True,
            seed=11,
        ),
    )
    assert res_t0.max_norm_drift < 1.0e-9
    gamma_sim_t0 = res_t0.fit_initial_decay_rate_fs_inv(fit_window_fs=80.0)
    rel_err_t0 = abs(gamma_sim_t0 - gamma_fgr_t0) / gamma_fgr_t0
    assert rel_err_t0 < 0.12, f"T=0 K emission rate mismatch: sim={gamma_sim_t0:.5e}, FGR={gamma_fgr_t0:.5e}"

    # 2. Absorption at T = 0 K MUST BE STRICTLY ZERO (no thermally populated phonons!)
    sys_abs, _ = _make_quasicontinuum_fgr_system(
        e_init_ev=0.0, e_cont_center_ev=hw, hw_ev=hw, g_coupling_ev=g_val
    )
    res_abs_t0 = run_momentum_space_namd(
        sys_abs,
        initial_state_idx=0,
        config=MomentumSpaceNAMDConfig(
            temperature_k=0.0,
            dt_fs=1.0,
            n_steps=120,
            n_substeps=6,
            method="fssh",
            decoherence="none",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=8,
            n_sh_per_phonon=128,
            enforce_detailed_balance=True,
            seed=12,
        ),
    )
    assert float(res_abs_t0.sh_populations[-1, 0]) == 1.0

    # 3. Finite-temperature (T = 400 K) absorption matches exact quantum FGR n_B(hw, T)!
    hw_abs = 0.08  # 80 meV optical phonon (cleanly separated from E=0 counter-rotating pole)
    g_abs = 0.0007  # Weak-coupling regime so coherent |c_0(t)|^2 stays > 0.5 during fit window
    sys_abs_hi, de_grid_hi = _make_quasicontinuum_fgr_system(
        e_init_ev=0.0,
        e_cont_center_ev=hw_abs,
        hw_ev=hw_abs,
        g_coupling_ev=g_abs,
        n_cont=41,
        cont_half_width_ev=0.025,
    )
    temp_k = 400.0
    n_b = float(_compute_bose_einstein(np.array([hw_abs]), np.array([True]), temp_k)[0])
    gamma_fgr_abs = (2.0 * math.pi / HBAR_EV_FS) * (g_abs**2 / de_grid_hi) * n_b

    res_abs_t400 = run_momentum_space_namd(
        sys_abs_hi,
        initial_state_idx=0,
        config=MomentumSpaceNAMDConfig(
            temperature_k=temp_k,
            dt_fs=1.0,
            n_steps=200,
            n_substeps=6,
            method="fssh",
            decoherence="none",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=16,
            n_sh_per_phonon=256,
            enforce_detailed_balance=True,
            seed=13,
        ),
    )
    gamma_sim_abs = res_abs_t400.fit_initial_decay_rate_fs_inv(fit_window_fs=160.0)
    rel_err_abs = abs(gamma_sim_abs - gamma_fgr_abs) / gamma_fgr_abs
    assert rel_err_abs < 0.10, (
        f"T=400 K absorption rate mismatch: sim={gamma_sim_abs:.5e}, FGR={gamma_fgr_abs:.5e}"
    )


def test_namd_k_detailed_balance_boltzmann_equilibrium_and_edc():
    """Verify FSSH with detailed balance relaxes to Boltzmann equilibrium (unlike unscaled TDSE)."""
    hw = 0.030  # 30 meV phonon resonant with ladder spacing
    energies = np.array([0.0, hw, 2.0 * hw], dtype=np.float64)
    n_st = 3
    g_scaled = np.zeros((n_st, n_st, 1), dtype=np.complex128)
    g_val = 0.008
    g_scaled[0, 1, 0] = g_val
    g_scaled[1, 0, 0] = g_val
    g_scaled[1, 2, 0] = g_val
    g_scaled[2, 1, 0] = g_val

    sys_ladder = MomentumSpaceNAMDSystem(
        kmesh=(1, 1, 1),
        fermi_energy_ev=0.0,
        state_k_idx=np.zeros(n_st, dtype=np.int32),
        state_band_idx=np.arange(n_st, dtype=np.int32),
        state_k_frac=np.zeros((n_st, 3), dtype=np.float64),
        state_energies_ev=energies,
        q_frac=np.zeros((1, 3), dtype=np.float64),
        minus_q_idx=np.array([0], dtype=np.int32),
        phonon_freqs_ev=np.array([[hw]], dtype=np.float64),
        phonon_valid_mask=np.array([[True]], dtype=bool),
        q_idx_mat=np.zeros((n_st, n_st), dtype=np.int32),
        g_scaled_ev=g_scaled,
        hermiticity_max_err_ev=0.0,
    )

    temp_k = 300.0
    kbt = KB_EV_K * temp_k
    p_boltz = np.exp(-energies / kbt)
    p_boltz /= np.sum(p_boltz)
    e_boltz = float(np.dot(p_boltz, energies))

    res_fssh = run_momentum_space_namd(
        sys_ladder,
        initial_state_idx=2,
        config=MomentumSpaceNAMDConfig(
            temperature_k=temp_k,
            dt_fs=0.5,
            n_steps=600,
            n_substeps=6,
            method="fssh",
            decoherence="none",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=24,
            n_sh_per_phonon=256,
            enforce_detailed_balance=True,
            seed=99,
        ),
    )
    # 1. Pure FSSH-CPA cools strongly relative to unscaled coherent TDSE (while exhibiting known
    #    monochromatic Rabi over-coherence on a tiny 3-level ladder)
    p_eq_fssh = np.mean(res_fssh.sh_populations[400:], axis=0)
    e_eq_fssh = float(np.mean(res_fssh.mean_energy_sh_ev[400:]))
    e_tdse_end = float(np.mean(res_fssh.mean_energy_tdse_ev[400:]))
    assert p_eq_fssh[0] > p_eq_fssh[1] > p_eq_fssh[2]
    assert e_eq_fssh < e_tdse_end - 0.012

    # 2. EDC decoherence suppresses over-coherence and relaxes closely to Boltzmann equilibrium
    res_edc = run_momentum_space_namd(
        sys_ladder,
        initial_state_idx=2,
        config=MomentumSpaceNAMDConfig(
            temperature_k=temp_k,
            dt_fs=0.5,
            n_steps=600,
            n_substeps=6,
            method="fssh",
            decoherence="edc",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=16,
            n_sh_per_phonon=64,
            enforce_detailed_balance=True,
            seed=101,
        ),
    )
    np.testing.assert_allclose(np.sum(res_edc.sh_populations, axis=-1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.sum(res_edc.tdse_populations, axis=-1), 1.0, atol=1.0e-8)
    p_eq_edc = np.mean(res_edc.sh_populations[400:], axis=0)
    e_eq_edc = float(np.mean(res_edc.mean_energy_sh_ev[400:]))
    assert p_eq_edc[0] > p_eq_edc[1] > p_eq_edc[2]
    assert abs(e_eq_edc - e_boltz) < 0.004, f"EDC expected E_boltz={e_boltz:.4f} eV, got {e_eq_edc:.4f} eV"

    # 3. DISH (Decoherence-Induced Surface Hopping) converges quantitatively to exact Boltzmann equilibrium
    res_dish = run_momentum_space_namd(
        sys_ladder,
        initial_state_idx=2,
        config=MomentumSpaceNAMDConfig(
            temperature_k=temp_k,
            dt_fs=0.5,
            n_steps=2600,
            n_substeps=6,
            method="fssh",
            decoherence="dish",
            phonon_amplitude_mode="quantum_fgr",
            n_phonon_trajectories=12,
            n_sh_per_phonon=64,
            dish_dephasing_fs=20.0,
            enforce_detailed_balance=True,
            seed=102,
        ),
    )
    np.testing.assert_allclose(np.sum(res_dish.sh_populations, axis=-1), 1.0, atol=1.0e-12)
    p_eq_dish = np.mean(res_dish.sh_populations[1800:], axis=0)
    e_eq_dish = float(np.mean(res_dish.mean_energy_sh_ev[1800:]))
    assert np.max(np.abs(p_eq_dish - p_boltz)) < 0.05, f"DISH P={p_eq_dish} vs Boltzmann {p_boltz}"
    assert abs(e_eq_dish - e_boltz) < 0.002, f"DISH expected E_boltz={e_boltz:.4f} eV, got {e_eq_dish:.4f} eV"


def test_namd_k_fssh_epc_ring_init_and_per_pair_dish():
    """Verify Zheng et al. (2023) Gaussian-filtered fssh_epc, multi-state ring init, and per-pair DISH tau_IJ."""
    hw = 0.16  # 160 meV optical phonon (graphene-like)
    # States: 0 (0.0 eV, off-resonant from 0.32 eV), 1 (0.16 eV, resonant!), 2 & 3 (0.32 eV degenerate ring)
    energies = np.array([0.0, hw, 2.0 * hw, 2.0 * hw], dtype=np.float64)
    n_st = 4
    g_sc = np.zeros((n_st, n_st, 1), dtype=np.complex128)
    for i in range(n_st):
        for j in range(i + 1, n_st):
            g_sc[i, j, 0] = 0.025
            g_sc[j, i, 0] = 0.025

    sys_ring = MomentumSpaceNAMDSystem(
        kmesh=(1, 1, 1),
        fermi_energy_ev=0.0,
        state_k_idx=np.zeros(n_st, dtype=np.int32),
        state_band_idx=np.arange(n_st, dtype=np.int32),
        state_k_frac=np.zeros((n_st, 3), dtype=np.float64),
        state_energies_ev=energies,
        q_frac=np.zeros((1, 3), dtype=np.float64),
        minus_q_idx=np.array([0], dtype=np.int32),
        phonon_freqs_ev=np.array([[hw]], dtype=np.float64),
        phonon_valid_mask=np.array([[True]], dtype=bool),
        q_idx_mat=np.zeros((n_st, n_st), dtype=np.int32),
        g_scaled_ev=g_sc,
        hermiticity_max_err_ev=0.0,
    )

    cfg_epc = MomentumSpaceNAMDConfig(
        temperature_k=300.0,
        dt_fs=1.0,
        n_steps=200,
        n_substeps=6,
        method="fssh_epc",
        decoherence="none",
        phonon_amplitude_mode="harmonic_zpe",
        n_phonon_trajectories=12,
        n_sh_per_phonon=64,
        enforce_detailed_balance=True,
        seed=77,
    )

    # 1. Verify calcEPC Gaussian energy conservation: resonant (2->1) >> off-resonant (2->0)
    h_eff = _build_epc_effective_coupling_matrix(sys_ring, cfg_epc)
    assert h_eff[2, 1] > 1.0e5 * h_eff[2, 0]
    assert np.allclose(h_eff, h_eff.T)

    # 2. Verify multi-state ring initialization & fssh_epc cascade cooling
    res_epc = run_momentum_space_namd(sys_ring, initial_state_indices=[2, 3], config=cfg_epc)
    assert res_epc.initial_state_indices == (2, 3)
    np.testing.assert_allclose(res_epc.tdse_populations[0], [0.0, 0.0, 0.5, 0.5], atol=1.0e-12)
    np.testing.assert_allclose(res_epc.sh_populations[0], [0.0, 0.0, 0.5, 0.5], atol=1.0e-12)
    np.testing.assert_allclose(np.sum(res_epc.sh_populations, axis=-1), 1.0, atol=1.0e-12)
    assert res_epc.mean_energy_sh_ev[-1] < res_epc.mean_energy_sh_ev[0] - 0.05

    # 3. Verify per-pair optical-response autocorrelation DISH produces distinct pairwise r_{IJ}
    cfg_dish = MomentumSpaceNAMDConfig(
        temperature_k=300.0,
        dt_fs=1.0,
        n_steps=60,
        n_substeps=6,
        method="fssh",
        decoherence="dish",
        phonon_amplitude_mode="harmonic_zpe",
        n_phonon_trajectories=6,
        n_sh_per_phonon=16,
        seed=78,
    )
    r_mat, mean_tau = _estimate_dish_dephasing_rates_fs_inv(sys_ring, cfg_dish)
    assert np.allclose(r_mat, r_mat.T)
    assert np.allclose(np.diag(r_mat), 0.0)
    off = r_mat[np.triu_indices(n_st, k=1)]
    # Symmetry-identical states (2, 3) have zero relative gap fluctuation; non-degenerate pairs are positive & distinct
    assert r_mat[2, 3] < 1.0e-12
    assert np.all(off >= 0.0) and int(np.sum(off > 0.0)) == 5 and float(np.std(off)) > 0.0
    assert math.isfinite(mean_tau) and mean_tau > 0.0
    res_dish = run_momentum_space_namd(sys_ring, initial_state_indices=[2, 3], config=cfg_dish)
    np.testing.assert_allclose(np.sum(res_dish.sh_populations, axis=-1), 1.0, atol=1.0e-12)
