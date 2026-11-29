# CellSight

A C++17 lithium-ion battery equivalent-circuit model (2-RC Thevenin) and zero-heap-allocation Extended Kalman Filter (EKF), with a thin `pybind11` wrapper so you can drive it from Python and NumPy.

I started building this because most battery-modeling code I came across was written in pure Python loops. For a sequential state estimator like an EKF, step `k` depends on step `k-1`, so NumPy cannot vectorize across time. Moving the core math to stack-allocated C++17 (`Eigen::Matrix3d`) keeps the hot loop completely off the heap while still letting you plot, test, and plug into Python workflows.

![CellSight v0.1.0 EKF recovery, NMC vs LFP observability, and C++ vs Python speed](docs/assets/ekf_v0_1_hero.png)

## What Is in `v0.1.0`

- **2D Bilinear Lookup Tables (`Lut2D`):** Maps `(soc, temp_c)` to cell parameters (`OCV`, `R0`, `R1`, `C1`, `R2`, `C2`) with edge clamping and exact piecewise partial derivative `d_dx(soc, temp_c)`.
- **2-RC Thevenin Cell (`ecm_step`, `terminal_voltage`, `simulate`):** Discrete-time exponential updates using `std::expm1` to avoid cancellation error on small `dt / (R*C)` steps, plus multi-cell batch simulation with overflow checks.
- **Zero-Malloc Analytical EKF (`ekf_predict`, `ekf_update`, `run_ekf`):**
  - Tracks $x = [\mathrm{soc}, v_1, v_2]^T$ and its $3 \times 3$ error covariance $P$.
  - Computes exact analytical Jacobians $F_k$ (including the off-diagonal $\partial v_i / \partial \mathrm{soc}$ terms from `Lut2D::d_dx`) and $H_k$, checked against central finite differences to `< 1e-7`.
  - Uses the symmetric **Joseph-form** covariance update $P^+ = (I - K H) P^- (I - K H)^T + K R K^T$ instead of $(I - K H) P^-$ so $P$ stays symmetric positive-definite.
  - Runs purely on stack-allocated `Eigen::Matrix3d` / `Eigen::Vector3d` — verified with `EIGEN_RUNTIME_NO_MALLOC` (`0` heap allocations over 10,000 predict/update steps).
- **Python Bindings & Presets:** Full `pybind11` + Eigen bindings (`cellsight._core`) plus nonlinear `make_nmc_cell()` and `make_lfp_cell()` presets.

## Measured Results (`examples/ekf_demo.py`)

Measured on Apple Silicon (arm64, C++17 `-O3` via `scikit-build-core`, Python 3.15 + NumPy 2.5):

| Check | Result |
| :--- | :--- |
| 2-hr NMC drive cycle with `+50 mA` current bias + `10 mV` noise | Open-loop Coulomb counting (perfect start): **3.33% error** <br> CellSight EKF (**30% wrong start**): **0.38% error** |
| Mid-plateau `2σ` SOC uncertainty at `50%` SOC (`8 mV` noise) | NMC: **1.73%** vs. LFP: **10.11%** (drops to **0.58%** on LFP's lower knee at `8%` SOC) |
| 10,000-step sequential EKF (identical math, `max ΔSOC = 1.0e-15`) | Python + NumPy: **62.26 µs/step** (`622.6 ms`) <br> CellSight C++17 via `pybind11`: **0.195 µs/step** (`1.95 ms`) — **~320× faster** |
| Heap allocations in `ekf_predict` / `ekf_update` (10,000 steps) | **0 bytes** (`EIGEN_RUNTIME_NO_MALLOC`) |
| Test suite (`Catch2` + `pytest` + `ASan/UBSan`) | **34/34** C++ tests, **5/5** Python parity tests, **0** compiler warnings (`-Wall -Wextra -Wpedantic`) |

## Current Limitations

- **Temperature is an input, not a state yet:** `v0.1.0` queries temperature-dependent tables, but assumes temperature is given (or constant) rather than solving the internal heat balance.
- **Synthetic presets, not lab-fitted parameters yet:** `make_nmc_cell()` and `make_lfp_cell()` use representative nonlinear curves rather than parameters fitted from experimental HPPC data.

## Quickstart

### Build and Run C++ Tests (Pure C++, No Python Needed)

```bash
cmake -S . -B build -DCELLSIGHT_BUILD_PYTHON=OFF -DCELLSIGHT_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To run under AddressSanitizer + UndefinedBehaviorSanitizer (Clang/GCC):

```bash
cmake -S . -B build-san -DCMAKE_CXX_COMPILER=clang++ \
  -DCELLSIGHT_BUILD_PYTHON=OFF -DCELLSIGHT_BUILD_TESTS=ON -DCELLSIGHT_ENABLE_SANITIZERS=ON
cmake --build build-san -j
ctest --test-dir build-san --output-on-failure
```

### Install Python Bindings & Reproduce the Plot

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-build-isolation -e .
pip install pytest matplotlib
pytest -v
python examples/ekf_demo.py
```

### Minimal Python Example

```python
import numpy as np
import cellsight

cell = cellsight.make_nmc_cell()
n = 1800
current = np.full(n, 2.0)
temp_c = np.full(n, 25.0)

# Generate synthetic voltmeter data from a cell starting at 80% SOC
sim = cellsight.simulate(cell, current, temp_c, [0.80], [1.0], [1.0], dt_s=1.0)
v_meas = sim.voltage[:, 0] + np.random.default_rng(0).normal(0.0, 0.01, size=n)

# Run EKF starting from a 30% wrong SOC guess (50%)
cfg = cellsight.EkfConfig(Q=np.diag([1e-7, 1e-6, 1e-6]), R=1e-4)
init = cellsight.EkfState(x=cellsight.EcmState(soc=0.50), P=np.diag([0.10, 1e-3, 1e-3]))
res = cellsight.run_ekf(cell, cfg, init, current, temp_c, v_meas, dt_s=1.0)

print(f"Estimated final SOC: {res.states[-1, 0]:.4f} (true: {sim.final_state[0, 0]:.4f})")
```

## Repo Layout

```text
cpp/
  include/cellsight/   lut2d.hpp, ecm.hpp, simulate.hpp, ekf.hpp
  src/                 lut2d.cpp, ecm.cpp, simulate.cpp, ekf.cpp
  tests/               Catch2 unit tests (finite-diff Jacobians, 0-malloc, NMC vs LFP)
bindings/module.cpp    pybind11 + Eigen bridge (_core)
python/cellsight/      Python package exports + NMC/LFP cell presets
examples/ekf_demo.py   Reproduces the 3-panel plot and C++ vs Python benchmark
tests/                 pytest C++/Python parity suite
```

## Roadmap

- **`v0.2.0`** — Coupled Bernardi (1985) electro-thermal energy balance (Joule + polarization + reversible entropic heat), 1D cell-to-cell conduction across a 96-cell EV module, and excitation-gated Dual-EKF for online SOH (`cap_scale`, `r0_scale`).
- **`v0.3.0`** — Shared-grid LUT fast path, `std::thread` multithreaded Monte Carlo safety-cone forecaster (`P5 / P50 / P95` voltage & temperature bounds), and standalone C++ benchmark binary.
- **`v1.0.0`** — C++ Levenberg–Marquardt parameter fitter validated on public Li-ion drive-cycle lab data, GitHub Actions CI, and animated digital-twin replay.
