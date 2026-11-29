"""Realistic nonlinear NMC and LFP lithium-ion cell presets for CellSight."""

from __future__ import annotations

import numpy as np

from ._core import EcmParams, Lut2D, validate


def make_nmc_cell(q_ah: float = 3.0, eta_charge: float = 0.995) -> EcmParams:
    """Build a realistic nonlinear 2-RC NMC cell (3.0–4.2 V, steep OCV slope)."""
    soc = np.array(
        [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0],
        dtype=float,
    )
    temp_c = np.array([0.0, 25.0, 45.0], dtype=float)

    ocv_25 = np.array(
        [3.00, 3.30, 3.44, 3.55, 3.62, 3.68, 3.75, 3.83, 3.92, 4.01, 4.10, 4.15, 4.20],
        dtype=float,
    )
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
    """Build a realistic nonlinear 2-RC LFP cell (flat 20–80% plateau, steep knees)."""
    soc = np.array(
        [0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.80, 0.88, 0.94, 1.0],
        dtype=float,
    )
    temp_c = np.array([0.0, 25.0, 45.0], dtype=float)

    ocv_25 = np.array(
        [2.50, 3.04, 3.19, 3.255, 3.278, 3.288, 3.298, 3.308, 3.318, 3.338, 3.41, 3.60],
        dtype=float,
    )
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
