"""Realistic nonlinear NMC and LFP lithium-ion cell presets for CellSight."""

from __future__ import annotations

import numpy as np

from ._core import EcmParams, Lut2D, validate


def _pchip_interp(xk: np.ndarray, yk: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Monotone cubic Hermite (Fritsch-Carlson) interpolation using NumPy only."""
    h = np.diff(xk)
    delta = np.diff(yk) / h
    n = len(xk)
    d = np.zeros(n, dtype=float)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0.0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    d[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d[0] * delta[0] <= 0.0:
        d[0] = 0.0
    elif abs(d[0]) > 3.0 * abs(delta[0]):
        d[0] = 3.0 * delta[0]
    d[-1] = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if d[-1] * delta[-1] <= 0.0:
        d[-1] = 0.0
    elif abs(d[-1]) > 3.0 * abs(delta[-1]):
        d[-1] = 3.0 * delta[-1]

    idx = np.clip(np.searchsorted(xk, x, side="right") - 1, 0, n - 2)
    t = (x - xk[idx]) / h[idx]
    h00 = (2.0 * t**3) - (3.0 * t**2) + 1.0
    h10 = (t**3) - (2.0 * t**2) + t
    h01 = (-2.0 * t**3) + (3.0 * t**2)
    h11 = (t**3) - (t**2)
    return h00 * yk[idx] + h10 * h[idx] * d[idx] + h01 * yk[idx + 1] + h11 * h[idx] * d[idx + 1]


def make_nmc_cell(q_ah: float = 3.0, eta_charge: float = 0.995) -> EcmParams:
    """Build a smooth nonlinear 2-RC NMC cell (3.0-4.2 V, steep OCV slope)."""
    soc_knots = np.array(
        [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0],
        dtype=float,
    )
    ocv_knots = np.array(
        [3.00, 3.30, 3.44, 3.55, 3.62, 3.68, 3.75, 3.83, 3.92, 4.01, 4.10, 4.15, 4.20],
        dtype=float,
    )
    soc = np.linspace(0.0, 1.0, 41)
    ocv_25 = _pchip_interp(soc_knots, ocv_knots, soc)
    temp_c = np.array([0.0, 25.0, 45.0], dtype=float)

    temp_ocv_shift = np.array([-0.012, 0.0, 0.008], dtype=float)
    temp_r_scale = np.array([1.85, 1.0, 0.72], dtype=float)
    soc_r_mult = 1.0 + 0.55 * (1.0 - soc) ** 2 + 0.15 * soc**3

    ocv = ocv_25[:, None] + temp_ocv_shift[None, :]
    r0 = 0.022 * soc_r_mult[:, None] * temp_r_scale[None, :]
    r1 = 0.012 * soc_r_mult[:, None] * temp_r_scale[None, :]
    c1 = 1600.0 / (soc_r_mult[:, None] * temp_r_scale[None, :])
    r2 = 0.018 * soc_r_mult[:, None] * temp_r_scale[None, :]
    c2 = 14000.0 / (soc_r_mult[:, None] * temp_r_scale[None, :])

    params = EcmParams(
        ocv=Lut2D(soc.tolist(), temp_c.tolist(), ocv),
        r0=Lut2D(soc.tolist(), temp_c.tolist(), r0),
        r1=Lut2D(soc.tolist(), temp_c.tolist(), r1),
        c1=Lut2D(soc.tolist(), temp_c.tolist(), c1),
        r2=Lut2D(soc.tolist(), temp_c.tolist(), r2),
        c2=Lut2D(soc.tolist(), temp_c.tolist(), c2),
        q_ah=q_ah,
        eta_charge=eta_charge,
    )
    validate(params)
    return params


def make_lfp_cell(q_ah: float = 3.0, eta_charge: float = 0.995) -> EcmParams:
    """Build a smooth nonlinear 2-RC LFP cell (flat 20-80% plateau, steep knees)."""
    soc_knots = np.array(
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.75, 0.85, 0.92, 0.96, 1.0],
        dtype=float,
    )
    ocv_knots = np.array(
        [2.50, 3.04, 3.19, 3.255, 3.275, 3.283, 3.292, 3.302, 3.312, 3.326, 3.375, 3.45, 3.60],
        dtype=float,
    )
    soc = np.linspace(0.0, 1.0, 41)
    ocv_25 = _pchip_interp(soc_knots, ocv_knots, soc)
    temp_c = np.array([0.0, 25.0, 45.0], dtype=float)

    temp_ocv_shift = np.array([-0.006, 0.0, 0.004], dtype=float)
    temp_r_scale = np.array([1.85, 1.0, 0.72], dtype=float)
    soc_r_mult = 1.0 + 0.45 * (1.0 - soc) ** 2 + 0.12 * soc**3

    ocv = ocv_25[:, None] + temp_ocv_shift[None, :]
    r0 = 0.022 * soc_r_mult[:, None] * temp_r_scale[None, :]
    r1 = 0.012 * soc_r_mult[:, None] * temp_r_scale[None, :]
    c1 = 1600.0 / (soc_r_mult[:, None] * temp_r_scale[None, :])
    r2 = 0.018 * soc_r_mult[:, None] * temp_r_scale[None, :]
    c2 = 14000.0 / (soc_r_mult[:, None] * temp_r_scale[None, :])

    params = EcmParams(
        ocv=Lut2D(soc.tolist(), temp_c.tolist(), ocv),
        r0=Lut2D(soc.tolist(), temp_c.tolist(), r0),
        r1=Lut2D(soc.tolist(), temp_c.tolist(), r1),
        c1=Lut2D(soc.tolist(), temp_c.tolist(), c1),
        r2=Lut2D(soc.tolist(), temp_c.tolist(), r2),
        c2=Lut2D(soc.tolist(), temp_c.tolist(), c2),
        q_ah=q_ah,
        eta_charge=eta_charge,
    )
    validate(params)
    return params
