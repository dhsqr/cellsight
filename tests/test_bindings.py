import math
import numpy as np
import pytest

import cellsight


def test_lut2d_and_derivative_parity():
    x = [0.0, 0.5, 1.0]
    y = [0.0, 25.0]
    table = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 10.0]], dtype=float)
    lut = cellsight.Lut2D(x, y, table)

    assert lut(0.0, 0.0) == pytest.approx(1.0)
    assert lut(0.5, 25.0) == pytest.approx(5.0)
    assert lut(0.25, 12.5) == pytest.approx(2.75)
    assert lut.d_dx(0.25, 0.0) == pytest.approx((3.0 - 1.0) / 0.5)
    assert np.array_equal(lut.table, table)

    with pytest.raises(ValueError):
        lut(float("nan"), 25.0)


def test_ecm_step_and_terminal_voltage_parity():
    cell = cellsight.make_nmc_cell(q_ah=3.0, eta_charge=0.99)
    s0 = cellsight.EcmState(soc=0.72, v1=0.015, v2=0.008)
    i_a = 4.5
    temp_c = 25.0
    dt_s = 2.0

    # Expected pure-Python math for exact parity check.
    ocv = cell.ocv(s0.soc, temp_c)
    r0 = cell.r0(s0.soc, temp_c)
    r1 = cell.r1(s0.soc, temp_c)
    c1 = cell.c1(s0.soc, temp_c)
    r2 = cell.r2(s0.soc, temp_c)
    c2 = cell.c2(s0.soc, temp_c)

    v_expected = ocv - r0 * 1.2 * i_a - s0.v1 - s0.v2
    assert cellsight.terminal_voltage(cell, s0, i_a, temp_c, 1.0, 1.2) == pytest.approx(
        v_expected, abs=1e-12
    )

    s1 = cellsight.ecm_step(cell, s0, i_a, temp_c, dt_s, cap_scale=0.9)
    soc_expected = s0.soc - i_a * dt_s / (3600.0 * 3.0 * 0.9)
    a1 = math.exp(-dt_s / (r1 * c1))
    g1 = -math.expm1(-dt_s / (r1 * c1))
    a2 = math.exp(-dt_s / (r2 * c2))
    g2 = -math.expm1(-dt_s / (r2 * c2))

    assert s1.soc == pytest.approx(soc_expected, abs=1e-12)
    assert s1.v1 == pytest.approx(a1 * s0.v1 + r1 * g1 * i_a, abs=1e-12)
    assert s1.v2 == pytest.approx(a2 * s0.v2 + r2 * g2 * i_a, abs=1e-12)


def test_simulate_matches_single_cell_loop():
    cell = cellsight.make_nmc_cell()
    current = np.array([2.0, 2.0, 0.0, -1.5, 3.0, 1.0], dtype=float)
    temp = np.full_like(current, 25.0)
    soc0 = np.array([0.8, 0.6], dtype=float)
    cap_scale = np.array([1.0, 0.85], dtype=float)
    r0_scale = np.array([1.0, 1.3], dtype=float)

    res = cellsight.simulate(cell, current, temp, soc0, cap_scale, r0_scale, dt_s=1.0, record_every=2)
    assert res.voltage.shape == (3, 2)
    assert res.final_state.shape == (2, 3)

    for c in range(2):
        st = cellsight.EcmState(soc=float(soc0[c]))
        rec = 0
        for k, i_a in enumerate(current):
            if k % 2 == 0:
                v = cellsight.terminal_voltage(cell, st, float(i_a), 25.0, float(cap_scale[c]), float(r0_scale[c]))
                assert res.voltage[rec, c] == pytest.approx(v, abs=1e-12)
                rec += 1
            st = cellsight.ecm_step(cell, st, float(i_a), 25.0, 1.0, float(cap_scale[c]), float(r0_scale[c]))
        assert res.final_state[c, 0] == pytest.approx(st.soc, abs=1e-12)
        assert res.final_state[c, 1] == pytest.approx(st.v1, abs=1e-12)
        assert res.final_state[c, 2] == pytest.approx(st.v2, abs=1e-12)


def test_ekf_recovers_from_wrong_initial_soc_and_beats_biased_cc():
    cell = cellsight.make_nmc_cell()
    rng = np.random.default_rng(42)
    n_steps = 2400
    dt_s = 1.0

    t = np.arange(n_steps)
    current_true = np.where((t % 180) < 100, 2.2, np.where((t % 180) < 135, 0.0, -1.2))
    temp = np.full(n_steps, 25.0)

    sim = cellsight.simulate(
        cell, current_true, temp,
        soc0=np.array([0.80]), cap_scale=np.array([1.0]), r0_scale=np.array([1.0]),
        dt_s=dt_s, record_every=1,
    )
    v_meas = sim.voltage[:, 0] + rng.normal(0.0, 0.008, size=n_steps)

    # Biased current sensor (+50 mA) and 30% wrong initial SOC guess (0.50 vs 0.80).
    current_biased = current_true + 0.050
    cc_sim = cellsight.simulate(
        cell, current_biased, temp,
        soc0=np.array([0.50]), cap_scale=np.array([1.0]), r0_scale=np.array([1.0]),
        dt_s=dt_s, record_every=1,
    )

    cfg = cellsight.EkfConfig(Q=np.diag([1e-6, 1e-6, 1e-6]), R=6.4e-5)
    init = cellsight.EkfState(x=cellsight.EcmState(soc=0.50), P=np.diag([0.10, 1e-3, 1e-3]))
    ekf_res = cellsight.run_ekf(cell, cfg, init, current_biased, temp, v_meas, dt_s)

    true_final_soc = sim.final_state[0, 0]
    ekf_final_err = abs(ekf_res.states[-1, 0] - true_final_soc)
    cc_final_err = abs(cc_sim.final_state[0, 0] - true_final_soc)

    assert ekf_res.states.shape == (n_steps, 3)
    assert ekf_res.p_diag.shape == (n_steps, 3)
    assert ekf_final_err < 0.015
    assert ekf_final_err < 0.1 * cc_final_err


def test_nmc_vs_lfp_plateau_observability_in_python():
    nmc = cellsight.make_nmc_cell()
    lfp = cellsight.make_lfp_cell()
    rng_nmc = np.random.default_rng(7)
    rng_lfp = np.random.default_rng(7)

    n_steps = 3600
    dt_s = 1.0
    current = np.full(n_steps, 2.0)
    temp = np.full(n_steps, 25.0)

    v_nmc = cellsight.simulate(nmc, current, temp, [0.75], [1.0], [1.0], dt_s, 1).voltage[:, 0]
    v_lfp = cellsight.simulate(lfp, current, temp, [0.75], [1.0], [1.0], dt_s, 1).voltage[:, 0]
    v_nmc = v_nmc + rng_nmc.normal(0.0, 0.008, size=n_steps)
    v_lfp = v_lfp + rng_lfp.normal(0.0, 0.008, size=n_steps)

    cfg = cellsight.EkfConfig(Q=np.diag([1e-7, 1e-6, 1e-6]), R=6.4e-5)
    init = cellsight.EkfState(x=cellsight.EcmState(soc=0.60), P=np.diag([0.04, 1e-4, 1e-4]))

    res_nmc = cellsight.run_ekf(nmc, cfg, init, current, temp, v_nmc, dt_s)
    res_lfp = cellsight.run_ekf(lfp, cfg, init, current, temp, v_lfp, dt_s)

    nmc_plateau_std = math.sqrt(res_nmc.p_diag[1500, 0])
    lfp_plateau_std = math.sqrt(res_lfp.p_diag[1500, 0])
    lfp_knee_std = math.sqrt(res_lfp.p_diag[-1, 0])

    assert lfp_plateau_std > 2.5 * nmc_plateau_std
    assert lfp_knee_std < 0.5 * lfp_plateau_std
