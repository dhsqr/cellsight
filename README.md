# CellSight

A C++17 library (with a Python wrapper) for estimating how much charge is left in a lithium-ion battery.

![CellSight v0.1.0 benchmark and EKF plots](docs/assets/ekf_v0_1_hero.png)
*Generated directly by [`examples/ekf_demo.py`](examples/ekf_demo.py) using synthetic NMC/LFP cell presets at 25 °C.*

## Why this exists

You can't put a fuel gauge inside a lithium-ion cell. On a real battery pack, you only get current, temperature, and voltage from sensors.

Adding up current over time (Coulomb counting) drifts whenever the current sensor has even a tiny bias, and it can never recover from a wrong starting guess. CellSight uses an **Extended Kalman Filter (EKF)** instead: every second it predicts what the battery's voltage should be, compares that to the real voltmeter reading, and nudges its charge estimate back on track.

## What the plots show

1. **Fixes drift (top left):** With a +50 mA current sensor bias and 10 mV voltage noise over 2 hours, Coulomb counting starts at the exact true charge (82%) and still drifts to **3.33% error**. CellSight starts 30% off (guessing 52%) and tracks within **0.26% RMSE** (0.05% final error).
2. **NMC vs. LFP (top right):** LFP cells have an almost flat voltage curve between 20% and 80% charge, so voltage gives very little clue in the middle. The filter reflects that honestly: 2-sigma uncertainty stays near **10.6%** on LFP's flat plateau (vs. **1.8%** for NMC) and drops to **0.77%** once voltage falls sharply below 15%.
3. **C++ vs. Python speed (bottom):** Because step `k` depends on step `k-1`, NumPy can't vectorize an EKF across time. Over 10,000 steps of identical math (`max diff = 1.0e-15`) on Apple Silicon, naive Python/NumPy (`np.searchsorted`) takes **635.9 ms** (`63.6 us/step`), an optimized Python/NumPy loop (`bisect` + fused lookup) takes **96.1 ms** (`9.61 us/step`), and CellSight's C++17 loop takes **2.37 ms** (`0.24 us/step`) with zero heap allocations: **~40x faster** than optimized Python and **~268x faster** than naive NumPy.

<details>
<summary>Under the hood (C++ / BMS details)</summary>

- **Lookup tables (`Lut2D`):** 2D bilinear interpolation over `(soc, temp)` with edge clamping and exact `d_dx`.
- **Circuit model (`ecm_step`, `terminal_voltage`, `simulate`):** Discrete 2-RC Thevenin model using `std::expm1` for small timesteps.
- **EKF (`ekf_predict`, `ekf_update`, `run_ekf`):** Analytical state and measurement Jacobians checked against central finite differences (`< 1e-7`), symmetric Joseph-form covariance update so `P` stays positive-definite, and `0` heap allocations across 10,000 steps verified via `EIGEN_RUNTIME_NO_MALLOC`.
- **Python bridge (`bindings/module.cpp`):** `pybind11` + Eigen bindings exposing the compiled C++ library directly to NumPy.
- **Verification:** 34 Catch2 C++ tests (`-Wall -Wextra -Wpedantic`, clean under `ASan + UBSan`) and 5 `pytest` parity tests.

</details>

## Run it yourself

**C++ tests (no Python needed):**
```bash
cmake -S . -B build -DCELLSIGHT_BUILD_PYTHON=OFF -DCELLSIGHT_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

**Python package + plots:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --no-build-isolation -e .
pip install pytest matplotlib
pytest -v
python examples/ekf_demo.py
```

## Current scope (`v0.1.0`)

Temperature is currently an input rather than simulated from internal heat, and the NMC/LFP tables are synthetic presets. Next up: thermal modeling (internal heating + cell-to-cell conduction), aging/SOH tracking, and fitting tables to real public battery lab data.
