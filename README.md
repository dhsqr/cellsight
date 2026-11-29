# CellSight

A C++17 library with a Python interface for estimating how much charge is left in a lithium-ion battery.

![CellSight v0.1.0 plots](docs/assets/ekf_v0_1_hero.png)

## What this does

You can't put a fuel gauge inside a lithium-ion cell. On a real EV or battery pack, the only things you can measure directly are current, temperature, and terminal voltage.

The simplest way to track charge is Coulomb counting: start with a guess and integrate the current going in and out over time. The problem is that even a small current-sensor bias (say +50 mA) adds up every second, and if your starting guess is off, it stays off forever.

CellSight tracks charge in a closed loop instead. It models how a battery's voltage reacts to current using 2D lookup tables (for open-circuit voltage and internal resistances across charge and temperature) and a 2-RC circuit for the fast and slow chemical lags. Every second, an Extended Kalman Filter (EKF) predicts what the terminal voltage should read, compares that to the actual voltmeter measurement, and nudges the charge estimate back toward reality.

## What's in the plots

**1. EKF vs. Coulomb counting (top left)**
Over a 2-hour dynamic load with a +50 mA current bias and 10 mV of voltage noise, open-loop Coulomb counting starts at the exact true charge (82%) and still drifts to 3.33% error. CellSight starts 30% off (guessing 52% instead of 82%), locks onto the true curve, and finishes at 0.38% error.

**2. Why LFP is harder than NMC (top right)**
LFP batteries have an almost flat voltage curve between 20% and 80% charge, so the voltmeter barely changes as the cell drains. The filter reflects that honestly: its 2-sigma uncertainty stays around 10% across LFP's flat middle (compared to 1.7% for NMC), then drops sharply to 0.58% once the battery reaches the steep voltage knee near empty.

**3. C++ vs. Python speed (bottom)**
A Kalman filter has to run step by step because step `k` depends on step `k-1`. NumPy can't vectorize that loop over time, so Python pays interpreter overhead and allocates small arrays on the heap on every tick. Running the exact same 10,000-step math on Apple Silicon in C++17 with fixed-size stack matrices (`Eigen::Matrix3d`, zero heap allocations) drops runtime from 623 ms in Python/NumPy (`62.3 us/step`) to 1.95 ms in C++ (`0.20 us/step`), roughly 320x faster while matching Python to `1e-15`.

## Technical notes

If you want to dig into the C++ side:
- `Lut2D` does bilinear interpolation over `(soc, temp)` with edge clamping and exact `d_dx`.
- `ecm_step` and `terminal_voltage` solve the discrete 2-RC circuit using `std::expm1` so small timesteps don't lose precision.
- `ekf_predict`, `ekf_update`, and `run_ekf` use analytical Jacobians checked against finite differences (`< 1e-7`), symmetric Joseph-form covariance updates so `P` stays positive-definite, and `0` heap allocations verified via `EIGEN_RUNTIME_NO_MALLOC` across 10,000 steps.
- `bindings/module.cpp` wraps the C++ library with `pybind11` so you can install and call it from Python like any regular package.
- Verified with 34 Catch2 C++ tests (0 warnings under `-Wall -Wextra -Wpedantic`, clean under ASan + UBSan) and 5 pytest parity tests.

## Limitations and what's next

This is `v0.1.0`, so two big simplifications are still in place: temperature is treated as a given input instead of being simulated from internal heating, and the NMC/LFP tables are synthetic presets rather than fitted to lab tests.

Next up: a thermal model (internal heat generation + cell-to-cell heat conduction across a pack), online aging estimation (capacity fade and resistance growth), and fitting the lookup tables to public battery test data.

## Build and run

C++ tests only (no Python needed):

```bash
cmake -S . -B build -DCELLSIGHT_BUILD_PYTHON=OFF -DCELLSIGHT_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Install the Python package (compiles the C++ core automatically) and reproduce the plots:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-build-isolation -e .
pip install pytest matplotlib
pytest -v
python examples/ekf_demo.py
```
