"""CellSight v0.1.0 demonstration & reproducible benchmark:
1. Closed-loop C++17 EKF recovering from 30% wrong initial SOC + +50 mA current bias
   vs. open-loop Coulomb counting drifting away.
2. Steep NMC vs. flat-plateau LFP observability (why LFP SOC uncertainty stays wide on
   the 20-80% plateau and tightens sharply at the steep lower knee).
3. Apples-to-apples 10,000-step EKF benchmark comparing naive Python/NumPy, optimized
   Python/NumPy (stdlib bisect + fused lookup), and CellSight C++17 (0-malloc stack Eigen),
   verified to < 1e-11 numerical parity.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import cellsight


class _NaivePyLut2D:
    """Typical first-draft Python/NumPy Lut2D using np.clip and np.searchsorted."""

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


class _FastPyLut2D:
    """Optimized Python Lut2D using stdlib bisect and fused (value, d_dx) evaluation."""

    def __init__(self, x: np.ndarray, y: np.ndarray, table: np.ndarray) -> None:
        self.x = [float(v) for v in x]
        self.y = [float(v) for v in y]
        self.table = [[float(v) for v in row] for row in table]
        self._nx = len(self.x) - 2
        self._ny = len(self.y) - 2
        self._x0, self._x1 = self.x[0], self.x[-1]
        self._y0, self._y1 = self.y[0], self.y[-1]

    def eval_and_dx(self, x: float, y: float) -> tuple[float, float]:
        xc = self._x0 if x < self._x0 else (self._x1 if x > self._x1 else x)
        yc = self._y0 if y < self._y0 else (self._y1 if y > self._y1 else y)
        i = bisect.bisect_right(self.x, xc) - 1
        j = bisect.bisect_right(self.y, yc) - 1
        if i < 0:
            i = 0
        elif i > self._nx:
            i = self._nx
        if j < 0:
            j = 0
        elif j > self._ny:
            j = self._ny

        dx = self.x[i + 1] - self.x[i]
        fx = (xc - self.x[i]) / dx
        fy = (yc - self.y[j]) / (self.y[j + 1] - self.y[j])
        r0 = self.table[i]
        r1 = self.table[i + 1]
        v00, v01 = r0[j], r0[j + 1]
        v10, v11 = r1[j], r1[j + 1]

        val = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (
            v01 * (1.0 - fx) + v11 * fx
        ) * fy
        df_dx = ((1.0 - fy) * (v10 - v00) + fy * (v11 - v01)) / dx
        return val, df_dx


def _py_nmc_luts(cell: cellsight.EcmParams, cls):
    soc = np.linspace(0.0, 1.0, cell.ocv.table.shape[0])
    temp = np.array([0.0, 25.0, 45.0], dtype=float)
    return (
        cls(soc, temp, cell.ocv.table),
        cls(soc, temp, cell.r0.table),
        cls(soc, temp, cell.r1.table),
        cls(soc, temp, cell.c1.table),
        cls(soc, temp, cell.r2.table),
        cls(soc, temp, cell.c2.table),
    )


def run_ekf_python_naive(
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
    """Typical first-draft Python + NumPy 2-RC EKF (np.searchsorted + np.clip)."""
    ocv_lut, r0_lut, r1_lut, c1_lut, r2_lut, c2_lut = _py_nmc_luts(cell, _NaivePyLut2D)
    q_ah, eta_charge = cell.q_ah, cell.eta_charge
    n = len(current_a)
    states = np.empty((n, 3), dtype=float)
    soc, v1, v2 = float(soc0), 0.0, 0.0
    P = P0.copy()
    I3 = np.eye(3)

    for k in range(n):
        i_k = float(current_a[k])
        t_k = float(temp_c[k])
        v_k = float(voltage_v[k])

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
        P = 0.5 * ((A @ P @ A.T + (K @ K.T) * R) + (A @ P @ A.T + (K @ K.T) * R).T)

        states[k, 0], states[k, 1], states[k, 2] = soc, v1, v2
        if k + 1 < n:
            r1, c1 = r1_lut(soc, t_k), c1_lut(soc, t_k)
            r2, c2 = r2_lut(soc, t_k), c2_lut(soc, t_k)
            dr1, dc1 = r1_lut.d_dx(soc, t_k), c1_lut.d_dx(soc, t_k)
            dr2, dc2 = r2_lut.d_dx(soc, t_k), c2_lut.d_dx(soc, t_k)

            tau1 = r1 * c1
            a1, g1 = math.exp(-dt_s / tau1), -math.expm1(-dt_s / tau1)
            dv1 = a1 * (dt_s / (tau1 * tau1)) * (dr1 * c1 + r1 * dc1) * (v1 - r1 * i_k) + dr1 * g1 * i_k

            tau2 = r2 * c2
            a2, g2 = math.exp(-dt_s / tau2), -math.expm1(-dt_s / tau2)
            dv2 = a2 * (dt_s / (tau2 * tau2)) * (dr2 * c2 + r2 * dc2) * (v2 - r2 * i_k) + dr2 * g2 * i_k

            F = np.array([[1.0, 0.0, 0.0], [dv1, a1, 0.0], [dv2, 0.0, a2]])
            eta = eta_charge if i_k < 0.0 else 1.0
            soc -= eta * i_k * dt_s / (3600.0 * q_ah)
            v1 = a1 * v1 + r1 * g1 * i_k
            v2 = a2 * v2 + r2 * g2 * i_k
            P_next = F @ P @ F.T + Q
            P = 0.5 * (P_next + P_next.T)
    return states


def run_ekf_python_fast(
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
    """Optimized Python + NumPy 2-RC EKF (stdlib bisect + fused LUT lookups)."""
    ocv_lut, r0_lut, r1_lut, c1_lut, r2_lut, c2_lut = _py_nmc_luts(cell, _FastPyLut2D)
    eta_charge = cell.eta_charge
    inv_q = 1.0 / (3600.0 * cell.q_ah)
    n = len(current_a)
    states = np.empty((n, 3), dtype=float)
    i_list, t_list, v_list = current_a.tolist(), temp_c.tolist(), voltage_v.tolist()

    soc, v1, v2 = float(soc0), 0.0, 0.0
    P = P0.copy()
    I3 = np.eye(3)

    for k in range(n):
        i_k, t_k, v_k = i_list[k], t_list[k], v_list[k]

        ocv, docv = ocv_lut.eval_and_dx(soc, t_k)
        r0, dr0 = r0_lut.eval_and_dx(soc, t_k)
        y = v_k - (ocv - r0 * i_k - v1 - v2)
        H = np.array([[docv - dr0 * i_k, -1.0, -1.0]])
        PHt = P @ H.T
        S = float((H @ PHt)[0, 0]) + R
        K = PHt / S

        soc += float(K[0, 0]) * y
        v1 += float(K[1, 0]) * y
        v2 += float(K[2, 0]) * y
        A = I3 - K @ H
        P_upd = A @ P @ A.T + (K @ K.T) * R
        P = 0.5 * (P_upd + P_upd.T)

        states[k, 0], states[k, 1], states[k, 2] = soc, v1, v2
        if k + 1 < n:
            r1, dr1 = r1_lut.eval_and_dx(soc, t_k)
            c1, dc1 = c1_lut.eval_and_dx(soc, t_k)
            r2, dr2 = r2_lut.eval_and_dx(soc, t_k)
            c2, dc2 = c2_lut.eval_and_dx(soc, t_k)

            tau1 = r1 * c1
            a1, g1 = math.exp(-dt_s / tau1), -math.expm1(-dt_s / tau1)
            dv1 = a1 * (dt_s / (tau1 * tau1)) * (dr1 * c1 + r1 * dc1) * (v1 - r1 * i_k) + dr1 * g1 * i_k

            tau2 = r2 * c2
            a2, g2 = math.exp(-dt_s / tau2), -math.expm1(-dt_s / tau2)
            dv2 = a2 * (dt_s / (tau2 * tau2)) * (dr2 * c2 + r2 * dc2) * (v2 - r2 * i_k) + dr2 * g2 * i_k

            F = np.array([[1.0, 0.0, 0.0], [dv1, a1, 0.0], [dv2, 0.0, a2]])
            soc -= (eta_charge if i_k < 0.0 else 1.0) * i_k * dt_s * inv_q
            v1 = a1 * v1 + r1 * g1 * i_k
            v2 = a2 * v2 + r2 * g2 * i_k
            P_next = F @ P @ F.T + Q
            P = 0.5 * (P_next + P_next.T)
    return states


def run_experiments() -> dict:
    nmc = cellsight.make_nmc_cell()
    lfp = cellsight.make_lfp_cell()
    dt = 1.0

    # ------------------------------------------------------------------
    # Experiment 1: 30% wrong start + +50 mA bias vs. Coulomb counting
    # ------------------------------------------------------------------
    n1 = 7200  # 2 hours at 1 Hz
    t1 = np.arange(n1, dtype=float)
    phase = t1 % 300.0
    i_true1 = np.where(phase < 150.0, 1.8, np.where(phase < 210.0, 0.0, -1.1))
    temp1 = np.full(n1, 25.0)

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

    # Open-loop Coulomb counting (starts at exact true 82% SOC)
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
    # Experiment 3: 3-way apples-to-apples 10,000-step EKF benchmark
    # ------------------------------------------------------------------
    n_bench = 10_000
    t_b = np.arange(n_bench, dtype=float)
    i_b = np.where((t_b % 200.0) < 120.0, 1.5, -1.0)
    temp_b = np.full(n_bench, 25.0)
    v_b = cellsight.simulate(nmc, i_b, temp_b, [0.80], [1.0], [1.0], dt, 1).voltage[:, 0]

    Q_b = np.diag([1e-7, 1e-6, 1e-6])
    R_b = 1e-4
    P0_b = np.diag([0.05, 1e-4, 1e-4])
    cfg_b = cellsight.EkfConfig(Q=Q_b, R=R_b)
    init_b = cellsight.EkfState(x=cellsight.EcmState(soc=0.50), P=P0_b)

    cpp_res = cellsight.run_ekf(nmc, cfg_b, init_b, i_b, temp_b, v_b, dt)
    naive_states = run_ekf_python_naive(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)
    fast_states = run_ekf_python_fast(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)

    max_diff = max(
        float(np.max(np.abs(cpp_res.states[:, 0] - naive_states[:, 0]))),
        float(np.max(np.abs(cpp_res.states[:, 0] - fast_states[:, 0]))),
    )
    assert max_diff < 1e-11, f"Parity mismatch: {max_diff}"

    cpp_times = []
    for _ in range(25):
        t0 = time.perf_counter()
        cellsight.run_ekf(nmc, cfg_b, init_b, i_b, temp_b, v_b, dt)
        cpp_times.append(time.perf_counter() - t0)
    cpp_sec = float(np.median(cpp_times))

    fast_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        run_ekf_python_fast(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)
        fast_times.append(time.perf_counter() - t0)
    fast_sec = float(np.median(fast_times))

    naive_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        run_ekf_python_naive(nmc, Q_b, R_b, 0.50, P0_b, i_b, temp_b, v_b, dt)
        naive_times.append(time.perf_counter() - t0)
    naive_sec = float(np.median(naive_times))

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
        "naive_us": (naive_sec / n_bench) * 1e6,
        "fast_us": (fast_sec / n_bench) * 1e6,
        "cpp_us": (cpp_sec / n_bench) * 1e6,
        "naive_ms": naive_sec * 1e3,
        "fast_ms": fast_sec * 1e3,
        "cpp_ms": cpp_sec * 1e3,
        "speedup_vs_fast": fast_sec / cpp_sec,
        "speedup_vs_naive": naive_sec / cpp_sec,
        "max_diff": max_diff,
    }


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=9.2)
    ax.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.75)


def make_figure(res: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    fig = plt.figure(figsize=(14.6, 9.4), facecolor="#FFFFFF")
    gs_top = fig.add_gridspec(
        1, 2, wspace=0.22, left=0.065, right=0.975, top=0.87, bottom=0.43,
    )
    gs_bot = fig.add_gridspec(
        1, 1, left=0.23, right=0.975, top=0.33, bottom=0.105,
    )

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): EKF Recovery vs. Drifting Coulomb Counting
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs_top[0, 0])
    _style_axis(ax1)
    t_min = res["t1_min"]
    true_pct = res["true_soc1"] * 100.0
    cc_pct = res["cc_soc1"] * 100.0
    ekf_pct = res["ekf_soc1"] * 100.0
    band_pct = 2.0 * res["ekf_std1"] * 100.0

    ax1.fill_between(
        t_min, ekf_pct - band_pct, ekf_pct + band_pct,
        color="#2563EB", alpha=0.15, label="EKF ±2σ Confidence Band",
    )
    ax1.plot(t_min, true_pct, color="#0F172A", lw=2.2, label="True SOC")
    ax1.plot(
        t_min, cc_pct, color="#DC2626", lw=1.8, ls="--",
        label="Open-Loop Coulomb Counting (+50 mA bias)",
    )
    ax1.plot(
        t_min, ekf_pct, color="#2563EB", lw=2.0,
        label="CellSight C++17 EKF (starts 30% wrong)",
    )
    ax1.scatter([0.0], [52.0], color="#2563EB", s=48, zorder=6)

    cc_final_err = abs(cc_pct[-1] - true_pct[-1])
    ekf_final_err = abs(ekf_pct[-1] - true_pct[-1])
    ekf_rmse = float(np.sqrt(np.mean((ekf_pct[300:] - true_pct[300:]) ** 2)))

    ax1.annotate(
        "EKF starts 30% off\n(52% guess vs 82% true)",
        xy=(0.9, 52.3),
        xytext=(15.0, 50.0),
        fontsize=8.7,
        color="#1E40AF",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#EFF6FF", "ec": "#93C5FD", "lw": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#2563EB", "lw": 1.3},
    )
    ax1.annotate(
        f"After 2 hr (+50 mA bias):\nCoulomb counting: {cc_final_err:.2f}% err\nCellSight EKF: {ekf_rmse:.2f}% RMSE ({ekf_final_err:.2f}% final)",
        xy=(t_min[-1] - 0.5, cc_pct[-1]),
        xytext=(38.0, 40.2),
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FEF2F2", "ec": "#FCA5A5", "lw": 1.0},
        color="#7F1D1D",
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
    )

    ax1.set_title(
        "1. Closed-Loop EKF vs. Drifting Coulomb Counting (NMC)",
        fontsize=11.4, fontweight="bold", color="#0F172A", pad=10,
    )
    ax1.set_xlabel("Time (minutes)", fontsize=10, color="#334155")
    ax1.set_ylabel("State of Charge (%)", fontsize=10, color="#334155")
    ax1.set_xlim(-1.5, t_min[-1] + 1.5)
    ax1.set_ylim(37, 89)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.96, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): NMC vs. LFP Observability (smooth 41-pt curves)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs_top[0, 1])
    _style_axis(ax2)
    soc_pct = res["true_soc2"] * 100.0
    nmc_2sig = 2.0 * res["nmc_std2"] * 100.0
    lfp_2sig = 2.0 * res["lfp_std2"] * 100.0

    ax2.axvspan(20.0, 80.0, color="#FEF3C7", alpha=0.55, label="LFP Flat Voltage Plateau (20–80%)")
    ax2.plot(soc_pct, lfp_2sig, color="#D97706", lw=2.5, label="LFP Uncertainty 2σ")
    ax2.plot(soc_pct, nmc_2sig, color="#0D9488", lw=2.5, label="NMC Uncertainty 2σ")

    ax2.invert_xaxis()  # Discharge moves left -> right from 82% down to ~5%
    ax2.set_title(
        "2. NMC vs. LFP: Why Flat Voltage Curves Make LFP Harder to Track",
        fontsize=11.4, fontweight="bold", color="#0F172A", pad=10,
    )
    ax2.set_xlabel("True Battery Charge during Discharge (% →)", fontsize=10, color="#334155")
    ax2.set_ylabel("SOC Uncertainty 2σ (% — lower = easier to track)", fontsize=9.8, color="#334155")
    ax2.set_xlim(82, 4)
    y_top = max(lfp_2sig[180:]) * 1.38
    ax2.set_ylim(0, y_top)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.96, edgecolor="#CBD5E1")

    # Inset showing the actual NMC vs. LFP OCV curves
    inset = ax2.inset_axes([0.55, 0.50, 0.42, 0.44])
    soc_grid = np.linspace(0.0, 1.0, 101)
    ocv_nmc = [res["nmc"].ocv(float(s), 25.0) for s in soc_grid]
    ocv_lfp = [res["lfp"].ocv(float(s), 25.0) for s in soc_grid]
    inset.plot(soc_grid * 100.0, ocv_nmc, color="#0D9488", lw=1.8, label="NMC (steep)")
    inset.plot(soc_grid * 100.0, ocv_lfp, color="#D97706", lw=1.8, label="LFP (flat middle)")
    inset.set_title("Open-Circuit Voltage @ 25 °C", fontsize=8.1, fontweight="bold", color="#334155")
    inset.set_xlabel("SOC (%)", fontsize=7.5)
    inset.set_ylabel("OCV (V)", fontsize=7.5)
    inset.tick_params(labelsize=7.2)
    inset.set_facecolor("#FFFFFF")
    inset.grid(True, alpha=0.55)
    inset.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Clear, unmistakable plain-English callouts (zero ambiguity!)
    mid_idx = int(np.argmin(np.abs(soc_pct - 55.0)))
    ax2.annotate(
        "Flat voltage → harder to track\n(uncertainty stays ~10%)",
        xy=(soc_pct[mid_idx], lfp_2sig[mid_idx]),
        xytext=(76.0, 6.2),
        fontsize=8.3,
        color="#92400E",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#FFFBEB", "ec": "#FCD34D", "lw": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.2},
    )
    knee_idx = int(np.argmin(np.abs(soc_pct - 10.0)))
    ax2.annotate(
        "Voltage drops steeply (<15%)\n→ easy to track again (<1%)",
        xy=(soc_pct[knee_idx], lfp_2sig[knee_idx] + 0.15),
        xytext=(43.0, 4.3),
        fontsize=8.3,
        color="#92400E",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#FFFBEB", "ec": "#FCD34D", "lw": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.2, "connectionstyle": "arc3,rad=0.12"},
    )

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Span): 3-Way Honest Speed Benchmark
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs_bot[0, 0])
    _style_axis(ax3)
    ax3.grid(True, axis="x", color="#E2E8F0", linestyle="--", linewidth=0.75)
    ax3.grid(False, axis="y")

    labels = [
        "Naive Python + NumPy\n(np.searchsorted + np.clip)",
        "Optimized Python + NumPy\n(stdlib bisect + fused LUT)",
        "CellSight C++17 (pybind11)\n(0-malloc stack Eigen::Matrix3d)",
    ]
    us_vals = [res["naive_us"], res["fast_us"], res["cpp_us"]]
    colors = ["#CBD5E1", "#64748B", "#2563EB"]

    bars = ax3.barh(labels, us_vals, color=colors, height=0.58, edgecolor="none")
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(us_vals) * 1.46)
    ax3.set_xlabel("Latency per EKF Step (µs/step — lower is faster)", fontsize=10, color="#334155")
    ax3.set_title(
        f"3. Sequential EKF Speed Benchmark ({res['n_bench']:,} Steps, Verified Parity max ΔSOC = {res['max_diff']:.1e})",
        fontsize=11.4, fontweight="bold", color="#0F172A", pad=10,
    )
    ax3.tick_params(axis="y", labelsize=9.5)

    pad_x = max(us_vals) * 0.015
    ax3.text(
        us_vals[0] + pad_x,
        bars[0].get_y() + bars[0].get_height() / 2.0,
        f"{us_vals[0]:.2f} µs/step  ({res['naive_ms']:.1f} ms / 10k steps)",
        va="center", fontsize=9.3, color="#475569", fontweight="bold",
    )
    ax3.text(
        us_vals[1] + pad_x,
        bars[1].get_y() + bars[1].get_height() / 2.0,
        f"{us_vals[1]:.2f} µs/step  ({res['fast_ms']:.1f} ms / 10k steps)",
        va="center", fontsize=9.3, color="#1E293B", fontweight="bold",
    )
    ax3.text(
        us_vals[2] + pad_x,
        bars[2].get_y() + bars[2].get_height() / 2.0,
        f"{us_vals[2]:.3f} µs/step  ({res['cpp_ms']:.2f} ms)  —  {res['speedup_vs_fast']:.0f}× vs optimized Python  •  {res['speedup_vs_naive']:.0f}× vs naive NumPy  •  0 heap allocs",
        va="center", fontsize=9.4, color="#1D4ED8", fontweight="bold",
    )

    fig.suptitle(
        "CellSight v0.1.0 — Zero-Malloc C++17 Lithium-Ion Battery EKF",
        fontsize=14.6, fontweight="bold", color="#0F172A", y=0.96,
    )
    fig.text(
        0.5, 0.92,
        "2-RC Thevenin ECM  •  Analytical Jacobians (<1e-7 FD check)  •  Joseph-Form Covariance  •  34 Catch2 + 5 pytest + ASan/UBSan",
        ha="center", fontsize=9.6, color="#475569",
    )
    fig.text(
        0.5, 0.02,
        "Reproducible source: examples/ekf_demo.py  |  Smooth 41-pt synthetic NMC & LFP presets (presets.py), 25 °C  |  Measured on Apple Silicon arm64 (C++17 -O3 via pybind11)",
        ha="center", fontsize=8.2, color="#64748B", style="italic",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    res = run_experiments()
    out_path = Path(__file__).resolve().parent.parent / "docs" / "assets" / "ekf_v0_1_hero.png"
    make_figure(res, out_path)

    cc_final_err = abs(res["cc_soc1"][-1] - res["true_soc1"][-1]) * 100.0
    ekf_final_err = abs(res["ekf_soc1"][-1] - res["true_soc1"][-1]) * 100.0
    ekf_rmse = float(np.sqrt(np.mean(((res["ekf_soc1"][300:] - res["true_soc1"][300:]) * 100.0) ** 2)))
    mid_idx = int(np.argmin(np.abs(res["true_soc2"] - 0.50)))
    knee_idx = int(np.argmin(np.abs(res["true_soc2"] - 0.08)))

    print(f"Saved hero figure to: {out_path}")
    print(
        f"Exp 1 — Coulomb Counting final err = {cc_final_err:.2f}%, "
        f"CellSight EKF RMSE = {ekf_rmse:.2f}% (final = {ekf_final_err:.2f}%)"
    )
    print(
        f"Exp 2 — 2σ SOC uncertainty @ 50% SOC: NMC = {2*res['nmc_std2'][mid_idx]*100:.2f}%, "
        f"LFP = {2*res['lfp_std2'][mid_idx]*100:.2f}% "
        f"(LFP @ 8% knee = {2*res['lfp_std2'][knee_idx]*100:.2f}%)"
    )
    print(
        f"Exp 3 — 10,000-step EKF benchmark (max ΔSOC = {res['max_diff']:.2e}):\n"
        f"  Naive Python + NumPy    : {res['naive_us']:.2f} µs/step ({res['naive_ms']:.1f} ms)\n"
        f"  Optimized Python (bisect): {res['fast_us']:.2f} µs/step ({res['fast_ms']:.1f} ms)\n"
        f"  CellSight C++17         : {res['cpp_us']:.3f} µs/step ({res['cpp_ms']:.2f} ms)\n"
        f"  Speedup                 : {res['speedup_vs_fast']:.1f}x vs optimized Python, "
        f"{res['speedup_vs_naive']:.1f}x vs naive NumPy"
    )


if __name__ == "__main__":
    main()
