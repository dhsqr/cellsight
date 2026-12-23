# CellSight

A zero-malloc C++17 Extended Kalman Filter and 2-RC equivalent-circuit model for lithium-ion battery state estimation, with Python bindings.

![How CellSight works](docs/assets/ekf_mindmap.png)

*Closed-loop EKF estimation flow.*

## Core equations

You can't put a fuel gauge inside a cell. Simple Coulomb counting integrates current over time, so any small sensor bias (even `+50 mA`) drifts every second. CellSight closes the loop against the voltmeter every step `k`:

**1. Terminal voltage** (`terminal_voltage`):

```math
V_k = \mathrm{OCV}(\mathrm{soc}_k, T_k) - R_0 \cdot s_R \cdot I_k - v_{1,k} - v_{2,k}
```

**2. Predict step** (`ekf_predict`, Coulomb counting + 2-RC polarization + covariance):

```math
\mathrm{soc}^- = \mathrm{soc} - \frac{\eta I \Delta t}{3600 Q_{\mathrm{Ah}} s_Q}, \qquad v_i^- = a_i v_i + R_i (1 - a_i) I \quad \left(a_i = e^{-\Delta t / (R_i C_i)}, \quad i = 1, 2\right)
```

```math
P^- = F_k P F_k^T + Q
```

**3. Update step** (`ekf_update`, voltmeter error, Kalman gain, state updates, Joseph covariance):

```math
y = V_{\mathrm{meas}} - \hat{V}, \qquad H_k = \left[\frac{\partial \mathrm{OCV}}{\partial \mathrm{soc}} - \frac{\partial R_0}{\partial \mathrm{soc}} s_R I, \quad -1, \quad -1\right], \qquad K = \frac{P^- H_k^T}{H_k P^- H_k^T + R}
```

```math
\mathrm{soc}^+ = \mathrm{soc}^- + K_{\mathrm{soc}} y, \qquad v_1^+ = v_1^- + K_{v1} y, \qquad v_2^+ = v_2^- + K_{v2} y
```

```math
P^+ = (I - K H_k) P^- (I - K H_k)^T + K R K^T
```

Where `I > 0` is discharge current, `s_Q` and `s_R` are capacity and resistance scale factors (`cap_scale`, `r0_scale`), `v1, v2` capture fast and slow chemical polarization lag, `y` is the voltmeter surprise (`V_meas - V_hat`), and `P` is the `3x3` state uncertainty covariance. After each update, `soc` is limited to the range 0 to 1 (0 to 100% charge), because a real cell cannot go outside it.

## Results & benchmark

![CellSight v0.1.0 benchmark and EKF plots](docs/assets/ekf_v0_1_hero.png)

*Generated directly by [`examples/ekf_demo.py`](examples/ekf_demo.py) using synthetic NMC/LFP cell presets at 25 °C.*

1. **Fixes drift (top left):** With a +50 mA current sensor bias and 10 mV voltage noise over 2 hours, Coulomb counting starts at the exact true charge (82%) and still drifts to **3.33% error**. CellSight starts 30 points off (guessing 52%), and its typical error (RMSE) over the full 2 hours is **0.52%**. That includes the first 5 minutes, while it recovers from the wrong start. After those 5 minutes the error is 0.26%, which is the number printed in the figure, and it ends at 0.05%. This is a simulated test: the same cell model makes the data and runs inside the filter, so expect larger errors on a real cell.
2. **NMC vs. LFP (top right):** LFP cells have an almost flat voltage curve between 20% and 80% charge, so voltage gives very little clue in the middle. The filter reflects that honestly: 2-sigma uncertainty stays near **10.6%** on LFP's flat plateau (vs. **1.8%** for NMC) and drops to **0.77%** once voltage falls sharply below 15%.
3. **C++ vs. Python speed (bottom):** Because step `k` depends on step `k-1`, NumPy can't vectorize an EKF across time. Over 10,000 steps of identical math (`max diff = 1.0e-15`) on Apple Silicon, naive Python/NumPy (`np.searchsorted`) takes **635.9 ms** (`63.6 us/step`), an optimized Python/NumPy loop (`bisect` + fused lookup) takes **96.1 ms** (`9.61 us/step`), and CellSight's C++17 loop takes **2.37 ms** (`0.24 us/step`) with zero heap allocations: **~40x faster** than optimized Python and **~268x faster** than naive NumPy.

<details>
<summary>Under the hood (C++ / BMS details)</summary>

- **Lookup tables (`Lut2D`):** 2D bilinear interpolation over `(soc, temp)` with edge clamping and exact `d_dx`.
- **Circuit model (`ecm_step`, `terminal_voltage`, `simulate`):** Discrete 2-RC Thevenin model using `std::expm1` for small timesteps.
- **EKF (`ekf_predict`, `ekf_update`, `run_ekf`):** Analytical state and measurement Jacobians checked against central finite differences (`< 1e-7`), symmetric Joseph-form covariance update so `P` stays positive-definite, and `0` heap allocations across 10,000 steps verified via `EIGEN_RUNTIME_NO_MALLOC`.
- **Python bridge (`bindings/module.cpp`):** `pybind11` + Eigen bindings exposing the compiled C++ library directly to NumPy.
- **Verification:** 35 Catch2 C++ tests (`-Wall -Wextra -Wpedantic`, clean under `ASan + UBSan`) and 5 `pytest` parity tests.

</details>

## Run it yourself

**C++ tests (no Python needed):**
```bash
cmake -S . -B build -DCELLSIGHT_BUILD_PYTHON=OFF -DCELLSIGHT_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

**Python package and benchmark plots:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .
pip install pytest matplotlib
pytest -v
python examples/ekf_demo.py
```

## Current scope (`v0.1.0`)

Temperature is currently an input rather than simulated from internal heat, and the NMC/LFP tables are synthetic presets. Next up: thermal modeling (internal heating + cell-to-cell conduction), aging/SOH tracking, and fitting tables to real public battery lab data.
