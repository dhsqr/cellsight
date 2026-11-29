"""CellSight v0.1.0 demonstration:
1. Closed-loop C++17 EKF recovering from 30% wrong initial SOC + +50 mA current bias
   vs. open-loop Coulomb counting drifting away.
2. Steep NMC vs. flat-plateau LFP observability (why LFP SOC uncertainty stays wide on
   the 20-80% plateau and tightens at the steep knee).
3. Apples-to-apples speed benchmark: identical 2-RC EKF in Python/NumPy vs. CellSight
   C++17 zero-malloc stack-allocated Eigen (verified to < 1e-11 parity).
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import cellsight


class _PyLut2D:
    """Reference Python/NumPy implementation of Lut2D for apples-to-apples timing."""

    def __init__(self, x: np.ndarray, y: np.ndarray, table: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.table = np.asarray(table, dtype=float)

    def _locate(self, x: float, y: float) -> tuple[int, int, float, float]:
        xc = float(np.clip(x, self.x[0], self.x[-1]))
        yc = float(np.clip(y, self.y[0], self.y[-1]))
        ix = int(np.searchsorted(self.x, xc, side="right")) - 1
        iy = int(np.searchsorted(self.y, yc, side="right")) - 1
        ix = max(0, min(ix, len(self.x) - 2))
        iy = max(0, min(iy, len(self.y) - 2))
        return ix, iy, xc, yc

    def __call__(self, x: float, y: float) -> float:
        i, j, xc, yc = self._locate(x, y)
        fx = (xc - self.x[i]) / (self.x[i + 1] - self.x[i])
        fy = (yc - self.y[j]) / (self.y[j + 1] - self.y[j])
        b = self.table[i, j] * (1.0 - fx) + self.table[i + 1, j] * fx
        t = self.table[i, j + 1] * (1.0 - fx) + self.table[i + 1, j + 1] * fx
        return b * (1.0 - fy) + t * fy

    def d_dx(self, x: float, y: float) -> float:
        i, j, _, yc = self._locate(x, y)
        fy = (yc - self.y[j]) / (self.y[j + 1] - self.y[j])
        df_bot = self.table[i + 1, j] - self.table[i, j]
        df_top = self.table[i + 1, j + 1] - self.table[i, j + 1]
        return ((1.0 - fy) * df_bot + fy * df_top) / (self.x[i + 1] - self.x[i])


def _py_nmc_luts(cell: cellsight.EcmParams):
    soc = np.array(
        [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0],
        dtype=float,
    )
    temp = np.array([0.0, 25.0, 45.0], dtype=float)
    return (
        _PyLut2D(soc, temp, cell.ocv.table),
        _PyLut2D(soc, temp, cell.r0.table),
        _PyLut2D(soc, temp, cell.r1.table),
        _PyLut2D(soc, temp, cell.c1.table),
        _PyLut2D(soc, temp, cell.r2.table),
        _PyLut2D(soc, temp, cell.c2.table),
    )


def run_ekf_python_numpy(
    cell: cellsight.EcmParams,
    Q: np.ndarray,
    R: float,
    soc0: float,
    P0: np.ndarray,
    current_a: np.ndarray,
    temp_c: np.ndarray,
    voltage_v: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Identical 2-RC analytical-Jacobian Joseph-form EKF written in Python + NumPy."""
    ocv_lut, r0_lut, r1_lut, c1_lut, r2_lut, c2_lut = _py_nmc_luts(cell)
    q_ah = cell.q_ah
    eta_charge = cell.eta_charge

    n = len(current_a)
    states = np.empty((n, 3), dtype=float)
    soc, v1, v2 = float(soc0), 0.0, 0.0
    P = P0.copy()
    I3 = np.eye(3)

    for k in range(n):
        i_k = float(current_a[k])
        t_k = float(temp_c[k])
        v_k = float(voltage_v[k])

        # Update
        v_pred = ocv_lut(soc, t_k) - r0_lut(soc, t_k) * i_k - v1 - v2
        y = v_k - v_pred
        h0 = ocv_lut.d_dx(soc, t_k) - r0_lut.d_dx(soc, t_k) * i_k
        H = np.array([[h0, -1.0, -1.0]])
        S = float((H @ P @ H.T)[0, 0]) + R
        K = (P @ H.T) / S

        soc += float(K[0, 0]) * y
        v1 += float(K[1, 0]) * y
        v2 += float(K[2, 0]) * y

        A = I3 - K @ H
        P = A @ P @ A.T + (K @ K.T) * R
        P = 0.5 * (P + P.T)

        states[k, 0] = soc
        states[k, 1] = v1
        states[k, 2] = v2

        # Predict
        if k + 1 < n:
            r1 = r1_lut(soc, t_k)
            c1 = c1_lut(soc, t_k)
            r2 = r2_lut(soc, t_k)
            c2 = c2_lut(soc, t_k)
            dr1 = r1_lut.d_dx(soc, t_k)
            dc1 = c1_lut.d_dx(soc, t_k)
            dr2 = r2_lut.d_dx(soc, t_k)
            dc2 = c2_lut.d_dx(soc, t_k)

            tau1 = r1 * c1
            a1 = math.exp(-dt_s / tau1)
            g1 = -math.expm1(-dt_s / tau1)
            da1 = a1 * (dt_s / (tau1 * tau1)) * (dr1 * c1 + r1 * dc1)
            dv1_dsoc = da1 * (v1 - r1 * i_k) + dr1 * g1 * i_k

            tau2 = r2 * c2
            a2 = math.exp(-dt_s / tau2)
            g2 = -math.expm1(-dt_s / tau2)
            da2 = a2 * (dt_s / (tau2 * tau2)) * (dr2 * c2 + r2 * dc2)
            dv2_dsoc = da2 * (v2 - r2 * i_k) + dr2 * g2 * i_k

            F = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [dv1_dsoc, a1, 0.0],
                    [dv2_dsoc, 0.0, a2],
                ]
            )
            eta = eta_charge if i_k < 0.0 else 1.0
            soc = soc - eta * i_k * dt_s / (3600.0 * q_ah)
            v1 = a1 * v1 + r1 * g1 * i_k
            v2 = a2 * v2 + r2 * g2 * i_k

            P = F @ P @ F.T + Q
            P = 0.5 * (P + P.T)

    return states


def run_experiments() -> dict:
    nmc = cellsight.make_nmc_cell()
    lfp = cellsight.make_lfp_cell()

    # ------------------------------------------------------------------
    # Experiment 1: 30% wrong start + +50 mA bias vs. Coulomb counting
    # ------------------------------------------------------------------
    n1 = 7200  # 2 hours at 1 Hz
    dt = 1.0
    t1 = np.arange(n1, dtype=float)
    phase = t1 % 300.0
    i_true1 = np.where(phase < 150.0, 1.8, np.where(phase < 210.0, 0.0, -1.1))
    temp1 = np.full(n1, 25.0)

    # Track true SOC trajectory and noisy measured voltage
    true_soc1 = np.empty(n1, dtype=float)
    v_true1 = np.empty(n1, dtype=float)
    st = cellsight.EcmState(soc=0.82)
    for k in range(n1):
        true_soc1[k] = st.soc
        v_true1[k] = cellsight.terminal_voltage(nmc, st, float(i_true1[k]), 25.0)
        st = cellsight.ecm_step(nmc, st, float(i_true1[k]), 25.0, dt)

    rng1 = np.random.default_rng(42)
    v_meas1 = v_true1 + rng1.normal(0.0, 0.010, size=n1)
    i_biased1 = i_true1 + 0.050  # +50 mA current sensor bias

    # Open-loop Coulomb counting (even starting at the EXACT true 82% SOC!)
    cc_soc1 = np.empty(n1, dtype=float)
    st_cc = cellsight.EcmState(soc=0.82)
    for k in range(n1):
        cc_soc1[k] = st_cc.soc
        st_cc = cellsight.ecm_step(nmc, st_cc, float(i_biased1[k]), 25.0, dt)

    cfg1 = cellsight.EkfConfig(Q=np.diag([1e-6, 1e-6, 1e-6]), R=1e-4)
    init1 = cellsight.EkfState(
        x=cellsight.EcmState(soc=0.52),  # 30% wrong start (52% vs 82%)
        P=np.diag([0.12, 1e-3, 1e-3]),
    )
    ekf1 = cellsight.run_ekf(nmc, cfg1, init1, i_biased1, temp1, v_meas1, dt)

    # ------------------------------------------------------------------
    # Experiment 2: Steep NMC vs. Flat-Plateau LFP observability
    # ------------------------------------------------------------------
    n2 = 4200
    i2 = np.full(n2, 2.0)
    temp2 = np.full(n2, 25.0)

    true_soc2 = np.empty(n2, dtype=float)
    v_nmc2 = np.empty(n2, dtype=float)
    v_lfp2 = np.empty(n2, dtype=float)
    st_n = cellsight.EcmState(soc=0.82)
    st_l = cellsight.EcmState(soc=0.82)
    for k in range(n2):
        true_soc2[k] = st_n.soc
        v_nmc2[k] = cellsight.terminal_voltage(nmc, st_n, float(i2[k]), 25.0)
        v_lfp2[k] = cellsight.terminal_voltage(lfp, st_l, float(i2[k]), 25.0)
        st_n = cellsight.ecm_step(nmc, st_n, float(i2[k]), 25.0, dt)
        st_l = cellsight.ecm_step(lfp, st_l, float(i2[k]), 25.0, dt)

    rng_n = np.random.default_rng(7)
    rng_l = np.random.default_rng(7)
    v_nmc2_noisy = v_nmc2 + rng_n.normal(0.0, 0.008, size=n2)
    v_lfp2_noisy = v_lfp2 + rng_l.normal(0.0, 0.008, size=n2)

    cfg2 = cellsight.EkfConfig(Q=np.diag([1e-7, 1e-6, 1e-6]), R=6.4e-5)
    init2 = cellsight.EkfState(
        x=cellsight.EcmState(soc=0.67),  # 15% initial error
        P=np.diag([0.04, 1e-4, 1e-4]),
    )
    ekf_nmc2 = cellsight.run_ekf(nmc, cfg2, init2, i2, temp2, v_nmc2_noisy, dt)
    ekf_lfp2 = cellsight.run_ekf(lfp, cfg2, init2, i2, temp2, v_lfp2_noisy, dt)

    # ------------------------------------------------------------------
    # Experiment 3: Apples-to-apples C++17 vs. Python/NumPy benchmark
    # ------------------------------------------------------------------
    n_bench = 10_000
    t_b = np.arange(n_bench, dtype=float)
    i_b = np.where((t_b % 200.0) < 120.0, 1.5, -1.0)
    temp_b = np.full(n_bench, 25.0)
    sim_b = cellsight.simulate(nmc, i_b, temp_b, [0.80], [1.0], [1.0], dt, 1)
    v_b = sim_b.voltage[:, 0]

    Q_b = np.diag([1e-7, 1e-6, 1e-6])
    R_b = 1e-4
    P0_b = np.diag([0.05, 1e-4, 1e-4])
    cfg_b = cellsight.EkfConfig(Q=Q_b, R=R_b)
    init_b = cellsight.EkfState(x=cellsight.EcmState(soc=0.50), P=P0_b)

    # Warm-up and exact parity verification
    cpp_res = cellsight.run_ekf(nmc, cfg_b, init_b, i_b, temp_b, v_b, dt)
    py_states = run_ekf_python_numpy(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)
    max_parity_diff = float(np.max(np.abs(cpp_res.states[:, 0] - py_states[:, 0])))
    assert max_parity_diff < 1e-11, f"Parity mismatch: {max_parity_diff}"

    # Time C++ (best of 20 runs for clean measurement)
    cpp_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        cellsight.run_ekf(nmc, cfg_b, init_b, i_b, temp_b, v_b, dt)
        cpp_times.append(time.perf_counter() - t0)
    cpp_sec = float(np.median(cpp_times))

    # Time Python + NumPy (median of 3 runs)
    py_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        run_ekf_python_numpy(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)
        py_times.append(time.perf_counter() - t0)
    py_sec = float(np.median(py_times))

    return {
        "nmc": nmc,
        "lfp": lfp,
        "t1_min": t1 / 60.0,
        "true_soc1": true_soc1,
        "cc_soc1": cc_soc1,
        "ekf_soc1": ekf1.states[:, 0],
        "ekf_std1": np.sqrt(ekf1.p_diag[:, 0]),
        "true_soc2": true_soc2,
        "nmc_std2": np.sqrt(ekf_nmc2.p_diag[:, 0]),
        "lfp_std2": np.sqrt(ekf_lfp2.p_diag[:, 0]),
        "n_bench": n_bench,
        "cpp_us_per_step": (cpp_sec / n_bench) * 1e6,
        "py_us_per_step": (py_sec / n_bench) * 1e6,
        "cpp_ms_10k": cpp_sec * 1e3,
        "py_ms_10k": py_sec * 1e3,
        "speedup": py_sec / cpp_sec,
        "max_parity_diff": max_parity_diff,
    }


def make_figure(res: dict, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )

    fig = plt.figure(figsize=(14.4, 8.8), facecolor="#FFFFFF")
    gs_top = fig.add_gridspec(
        1, 2, wspace=0.22, left=0.065, right=0.975, top=0.87, bottom=0.39,
    )
    gs_bot = fig.add_gridspec(
        1, 1, left=0.21, right=0.975, top=0.285, bottom=0.08,
    )

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): EKF Recovery vs. Drifting Coulomb Counting
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs_top[0, 0])
    t_min = res["t1_min"]
    true_pct = res["true_soc1"] * 100.0
    cc_pct = res["cc_soc1"] * 100.0
    ekf_pct = res["ekf_soc1"] * 100.0
    band_pct = 2.0 * res["ekf_std1"] * 100.0

    ax1.fill_between(
        t_min,
        ekf_pct - band_pct,
        ekf_pct + band_pct,
        color="#2563EB",
        alpha=0.16,
        label="EKF ±2σ Confidence Band",
    )
    ax1.plot(t_min, true_pct, color="#0F172A", lw=2.2, label="True SOC")
    ax1.plot(
        t_min,
        cc_pct,
        color="#DC2626",
        lw=1.8,
        ls="--",
        label="Open-Loop Coulomb Counting (+50 mA bias)",
    )
    ax1.plot(
        t_min,
        ekf_pct,
        color="#2563EB",
        lw=2.0,
        label="CellSight C++17 EKF (30% wrong start)",
    )
    ax1.scatter([0.0], [52.0], color="#2563EB", s=45, zorder=6)

    cc_final_err = abs(cc_pct[-1] - true_pct[-1])
    ekf_final_err = abs(ekf_pct[-1] - true_pct[-1])
    ax1.annotate(
        "EKF starts 30% wrong\n(52% guess vs 82% true)",
        xy=(0.8, 52.5),
        xytext=(16.0, 50.0),
        fontsize=8.8,
        color="#1E40AF",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#EFF6FF", "ec": "#93C5FD"},
        arrowprops={"arrowstyle": "->", "color": "#2563EB", "lw": 1.3},
    )
    ax1.annotate(
        f"After 2 hr (+50 mA bias):\nCC drift: {cc_final_err:.2f}% err\nEKF err:  {ekf_final_err:.2f}%",
        xy=(t_min[-1] - 0.5, cc_pct[-1]),
        xytext=(64.0, 41.2),
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FEF2F2", "ec": "#FCA5A5"},
        color="#7F1D1D",
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
    )

    ax1.set_title(
        "1. Closed-Loop EKF Recovery vs. Biased Coulomb Counting (NMC)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Time (minutes)", fontsize=10, color="#334155")
    ax1.set_ylabel("State of Charge (%)", fontsize=10, color="#334155")
    ax1.set_xlim(-1.5, t_min[-1] + 1.5)
    ax1.set_ylim(37, 89)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.96, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): NMC vs. LFP Observability (2-sigma uncertainty)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs_top[0, 1])
    soc_pct = res["true_soc2"] * 100.0
    nmc_2sig = 2.0 * res["nmc_std2"] * 100.0
    lfp_2sig = 2.0 * res["lfp_std2"] * 100.0

    ax2.axvspan(20.0, 80.0, color="#FEF3C7", alpha=0.55, label="LFP Flat OCV Plateau (20–80%)")
    ax2.plot(soc_pct, lfp_2sig, color="#D97706", lw=2.3, label="LFP EKF Uncertainty (2σ)")
    ax2.plot(soc_pct, nmc_2sig, color="#0D9488", lw=2.3, label="NMC EKF Uncertainty (2σ)")

    ax2.invert_xaxis()  # Discharge moves left-to-right from 82% down to ~5%
    ax2.set_title(
        "2. Why LFP Is Harder Than NMC: Flat-Plateau Observability",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_xlabel("True State of Charge during Discharge (% →)", fontsize=10, color="#334155")
    ax2.set_ylabel("EKF SOC Uncertainty 2σ (% SOC)", fontsize=10, color="#334155")
    ax2.set_xlim(82, 4)
    ax2.set_ylim(0, max(lfp_2sig[200:]) * 1.38)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.96, edgecolor="#CBD5E1")

    # Clean inset showing NMC vs. LFP OCV curves
    inset = ax2.inset_axes([0.55, 0.50, 0.42, 0.44])
    soc_grid = np.linspace(0.0, 1.0, 101)
    ocv_nmc = [res["nmc"].ocv(float(s), 25.0) for s in soc_grid]
    ocv_lfp = [res["lfp"].ocv(float(s), 25.0) for s in soc_grid]
    inset.plot(soc_grid * 100.0, ocv_nmc, color="#0D9488", lw=1.7, label="NMC")
    inset.plot(soc_grid * 100.0, ocv_lfp, color="#D97706", lw=1.7, label="LFP")
    inset.set_title("OCV(SOC) @ 25 °C", fontsize=8.2, fontweight="bold", color="#334155")
    inset.set_xlabel("SOC (%)", fontsize=7.5)
    inset.set_ylabel("OCV (V)", fontsize=7.5)
    inset.tick_params(labelsize=7.2)
    inset.set_facecolor("#FFFFFF")
    inset.grid(True, alpha=0.6)
    inset.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Annotate steep lower knee recovery cleanly in open whitespace
    knee_idx = int(np.argmin(np.abs(soc_pct - 9.0)))
    ax2.annotate(
        "Steep knee restores\ndOCV/dSOC observability",
        xy=(soc_pct[knee_idx], lfp_2sig[knee_idx] + 0.15),
        xytext=(54.0, 4.6),
        fontsize=8.5,
        color="#92400E",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#FFFBEB", "ec": "#FCD34D"},
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.3, "connectionstyle": "arc3,rad=0.12"},
    )

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Span): C++17 vs. Pure Python/NumPy EKF Speedup
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs_bot[0, 0])
    labels = [
        "Python + NumPy EKF\n(identical 2-RC math)",
        "CellSight C++17 EKF\n(0-malloc stack Eigen)",
    ]
    us_vals = [res["py_us_per_step"], res["cpp_us_per_step"]]
    colors = ["#94A3B8", "#2563EB"]

    bars = ax3.barh(labels, us_vals, color=colors, height=0.54, edgecolor="none")
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(us_vals) * 1.42)
    ax3.set_xlabel("Latency per EKF Step (µs/step — lower is faster)", fontsize=10, color="#334155")
    ax3.set_title(
        f"3. Sequential EKF Speed Benchmark ({res['n_bench']:,} Steps, Exact Parity max ΔSOC = {res['max_parity_diff']:.1e})",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax3.grid(True, axis="x")
    ax3.tick_params(axis="y", labelsize=9.8)

    ax3.text(
        us_vals[0] + max(us_vals) * 0.015,
        bars[0].get_y() + bars[0].get_height() / 2.0,
        f"{us_vals[0]:.2f} µs/step  ({res['py_ms_10k']:.1f} ms / 10k steps)",
        va="center",
        fontsize=9.5,
        color="#334155",
        fontweight="bold",
    )
    ax3.text(
        us_vals[1] + max(us_vals) * 0.015,
        bars[1].get_y() + bars[1].get_height() / 2.0,
        f"{us_vals[1]:.3f} µs/step  ({res['cpp_ms_10k']:.2f} ms / 10k steps)  —  {res['speedup']:.0f}× FASTER  •  0 heap allocs",
        va="center",
        fontsize=9.7,
        color="#1D4ED8",
        fontweight="bold",
    )

    fig.suptitle(
        "CellSight v0.1.0 — Zero-Malloc C++17 Lithium-Ion EKF (Analytical Jacobians + Joseph Form)",
        fontsize=14.2,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "2-RC Thevenin ECM  •  Exact Lut2D::d_dx Jacobians (<1e-7 FD check)  •  Stack Eigen::Matrix3d  •  ASan/UBSan Verified",
        ha="center",
        fontsize=9.8,
        color="#475569",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    res = run_experiments()
    out_path = Path(__file__).resolve().parent.parent / "docs" / "assets" / "ekf_v0_1_hero.png"
    make_figure(res, out_path)

    cc_final_err = abs(res["cc_soc1"][-1] - res["true_soc1"][-1]) * 100.0
    ekf_final_err = abs(res["ekf_soc1"][-1] - res["true_soc1"][-1]) * 100.0
    mid_idx = int(np.argmin(np.abs(res["true_soc2"] - 0.50)))
    knee_idx = int(np.argmin(np.abs(res["true_soc2"] - 0.08)))

    print(f"Saved hero figure to: {out_path}")
    print(f"Exp 1 — Final SOC error: Coulomb Counting = {cc_final_err:.2f}%, CellSight EKF = {ekf_final_err:.2f}%")
    print(
        f"Exp 2 — 2σ SOC uncertainty @ 50% SOC: NMC = {2*res['nmc_std2'][mid_idx]*100:.2f}%, "
        f"LFP = {2*res['lfp_std2'][mid_idx]*100:.2f}% "
        f"(LFP @ 8% knee = {2*res['lfp_std2'][knee_idx]*100:.2f}%)"
    )
    print(
        f"Exp 3 — 10,000-step EKF benchmark (max ΔSOC = {res['max_parity_diff']:.2e}):\n"
        f"  Python + NumPy : {res['py_us_per_step']:.2f} µs/step ({res['py_ms_10k']:.1f} ms)\n"
        f"  CellSight C++17: {res['cpp_us_per_step']:.3f} µs/step ({res['cpp_ms_10k']:.2f} ms)\n"
        f"  Speedup        : {res['speedup']:.1f}x"
    )


if __name__ == "__main__":
    main()
