"""Broad-beam scatter estimate.

Scatter is not a Monte Carlo transport result. The model is the standard
area-detector approximation

    SPR(T) = SPR_ref * (T / T_ref) ** exponent
    S = SPR * ((1 - f) G_narrow + f G_wide) * P

where T is a water-equivalent thickness inferred from the broadband
primary-to-open-beam ratio and an effective attenuation coefficient, P is the
primary detector signal, and the two Gaussians are a narrow plus a broad
scatter kernel. This is still a kernel estimate, not a Monte Carlo transport
result.

An anti-scatter grid, when enabled, is a scalar primary transmission and a
scalar scatter transmission. It does not draw grid lines; line artifacts are a
separate, explicitly parameterized module.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def water_equivalent_cm(primary: np.ndarray, open_beam: np.ndarray, mu_eff_per_cm: float) -> np.ndarray:
    ratio = np.clip(primary / np.maximum(open_beam, 1e-8), 1e-6, 1.5)
    thickness = -np.log(np.clip(ratio, 1e-6, None)) / max(mu_eff_per_cm, 1e-6)
    return np.clip(thickness, 0.0, 80.0).astype(np.float32)


def _blur_mm(image: np.ndarray, sigma_mm: float, pixel_spacing_mm: tuple[float, float]) -> np.ndarray:
    if sigma_mm <= 0:
        return image.astype(np.float64, copy=True)
    sigma_px = (sigma_mm / pixel_spacing_mm[1], sigma_mm / pixel_spacing_mm[0])
    return ndimage.gaussian_filter(image.astype(np.float64), sigma=sigma_px, mode="nearest")


def scatter_signal(
    primary: np.ndarray,
    open_beam: np.ndarray,
    mu_eff_per_cm: float,
    spr_at_reference: float,
    reference_thickness_cm: float,
    exponent: float,
    sigma_mm: float,
    pixel_spacing_mm: tuple[float, float],
    wide_sigma_mm: float = 0.0,
    wide_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scatter ADU, SPR map)."""
    if spr_at_reference < 0:
        raise ValueError("SPR must be non-negative.")
    if not 0.0 <= wide_fraction <= 1.0:
        raise ValueError("wide_fraction must be between 0 and 1.")
    thickness = water_equivalent_cm(primary, open_beam, mu_eff_per_cm)
    spr = spr_at_reference * (thickness / max(reference_thickness_cm, 1e-3)) ** exponent
    narrow = _blur_mm(primary, sigma_mm, pixel_spacing_mm)
    if wide_fraction > 0 and wide_sigma_mm > 0:
        wide = _blur_mm(primary, wide_sigma_mm, pixel_spacing_mm)
        blurred = (1.0 - wide_fraction) * narrow + wide_fraction * wide
    else:
        blurred = narrow
    scatter = (spr * blurred).astype(np.float32)
    return scatter, spr.astype(np.float32)
