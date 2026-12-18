"""Detector-plane composition: grid, scatter, blur, quantum and electronic noise.

Physical order used here
------------------------
1. Scatter is estimated from the sharp primary with a two-Gaussian kernel.
2. The anti-scatter grid scales primary and scatter before detection.
3. Quantum noise is drawn on the sharp primary. Counts below a few hundred
   quanta use a Poisson draw so the signal cannot go negative. Larger counts
   use a normal draw with the polychromatic variance.
4. Focal-spot and scintillator blur are applied to that noisy primary, which
   correlates the quantum noise. Scatter noise is drawn at the scatter
   variance and then blurred by the wide kernel, so it does not add salt.
5. Electronic noise is additive, after blur, and independent of dose.

Negative noisy values are clipped to zero. Values above ``full_well_adu`` are
clipped, which is the saturation model for overexposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cxrsim.physics.scatter import scatter_signal


@dataclass
class DetectorImage:
    primary_adu: np.ndarray
    scatter_adu: np.ndarray
    expected_adu: np.ndarray
    variance_adu2: np.ndarray
    noisy_adu: np.ndarray
    open_beam_adu: np.ndarray
    spr: np.ndarray


def _gaussian_blur_mm(image: np.ndarray, sigma_mm: float, pixel_spacing_mm: tuple[float, float]) -> np.ndarray:
    if sigma_mm <= 0:
        return image.astype(np.float32, copy=True)
    sigma_px = (sigma_mm / pixel_spacing_mm[1], sigma_mm / pixel_spacing_mm[0])
    blurred = ndimage.gaussian_filter(image.astype(np.float64), sigma=sigma_px, mode="nearest")
    return blurred.astype(np.float32)


def _draw_quantum(mean: np.ndarray, variance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Poisson at low expected counts, normal when the count is large.

    The effective count is mean² / variance, which includes the Swank factor
    already baked into ``variance``. A normal draw is a poor match once that
    count is small enough to hit zero, which is what made the upper abdomen salt-and-pepper.
    """
    mean64 = np.maximum(mean, 0.0).astype(np.float64)
    var64 = np.maximum(variance, 0.0).astype(np.float64)
    noisy = mean64.copy()
    active = var64 > 1e-8
    n_eff = np.zeros_like(mean64)
    np.divide(np.square(mean64), var64, out=n_eff, where=active)
    low = active & (n_eff < 200.0)
    high = active & ~low
    if np.any(low):
        lam = n_eff[low]
        counts = rng.poisson(lam).astype(np.float64)
        scale = mean64[low] / np.maximum(lam, 1e-8)
        noisy[low] = counts * scale
    if np.any(high):
        noisy[high] = mean64[high] + rng.standard_normal(int(np.count_nonzero(high))) * np.sqrt(var64[high])
    return noisy.astype(np.float32)


def blur_sigma_mm(cfg: dict, sid_mm: float, sod_mm: float) -> float:
    """Combine detector blur and an approximate focal-spot penumbra, in mm at the detector."""
    detector = cfg["detector"]
    scint = float(detector.get("blur_sigma_mm", 0.35))
    focal = float(detector.get("focal_spot_mm", 1.2))
    magnification = sid_mm / sod_mm
    # Penumbra width on the detector is f*(M-1). Convert a rectangular penumbra
    # to a Gaussian sigma with the usual FWHM ≈ 2.355 σ approximation, treating
    # the penumbra width as a FWHM. This is an order-of-magnitude geometric blur.
    penumbra = focal * max(magnification - 1.0, 0.0)
    focal_sigma = penumbra / 2.355
    return float(np.hypot(scint, focal_sigma))


def compose_detector(
    primary_adu: np.ndarray,
    primary_var: np.ndarray,
    open_beam_adu: np.ndarray,
    mu_eff_per_cm: float,
    cfg: dict,
    rng: np.random.Generator,
    apply_quantum_noise: bool = True,
    apply_electronic_noise: bool = True,
    exposure_scale: float = 1.0,
    spr_scale: float = 1.0,
    extra_blur_mm: float = 0.0,
) -> DetectorImage:
    scatter_cfg = cfg["scatter"]
    detector = cfg["detector"]
    geometry = cfg["geometry"]
    spacing = detector["pixel_spacing_mm"]
    if isinstance(spacing, (int, float)):
        spacing_uv = (float(spacing), float(spacing))
    else:
        spacing_uv = (float(spacing[0]), float(spacing[1]))

    pixel_blur = blur_sigma_mm(cfg, float(geometry["sid_mm"]), float(geometry["sod_mm"]))
    total_blur = float(np.hypot(pixel_blur, extra_blur_mm))

    if scatter_cfg.get("enabled", True):
        scatter, spr = scatter_signal(
            primary_adu,
            open_beam_adu,
            mu_eff_per_cm,
            spr_at_reference=float(scatter_cfg["spr_at_reference"]) * spr_scale,
            reference_thickness_cm=float(scatter_cfg["reference_thickness_cm"]),
            exponent=float(scatter_cfg["thickness_exponent"]),
            sigma_mm=float(scatter_cfg["kernel_sigma_mm"]),
            pixel_spacing_mm=spacing_uv,
            wide_sigma_mm=float(scatter_cfg.get("wide_kernel_sigma_mm", 0.0)),
            wide_fraction=float(scatter_cfg.get("wide_kernel_fraction", 0.0)),
        )
    else:
        scatter = np.zeros_like(primary_adu)
        spr = np.zeros_like(primary_adu)

    primary_transmission = float(scatter_cfg.get("grid_primary_transmission", 1.0))
    scatter_transmission = float(scatter_cfg.get("grid_scatter_transmission", 1.0))
    primary_grid = primary_adu * primary_transmission
    var_grid = primary_var * primary_transmission
    scatter_grid = scatter * scatter_transmission
    with np.errstate(divide="ignore", invalid="ignore"):
        quantum = np.divide(var_grid, primary_grid, out=np.zeros_like(var_grid), where=primary_grid > 1e-3)
    var_scatter = scatter_grid * quantum

    dose = float(exposure_scale)
    if dose <= 0:
        raise ValueError("exposure_scale must be positive.")
    mean_primary = dose * primary_grid
    var_primary = dose * var_grid
    mean_scatter = dose * scatter_grid
    var_scatter = dose * var_scatter

    if apply_quantum_noise:
        noisy_primary = _draw_quantum(mean_primary, var_primary, rng)
        scatter_residual = rng.standard_normal(mean_scatter.shape).astype(np.float64)
        scatter_residual *= np.sqrt(np.maximum(var_scatter, 0.0))
        wide = float(scatter_cfg.get("wide_kernel_sigma_mm", scatter_cfg.get("kernel_sigma_mm", 0.0)))
        scatter_residual = _gaussian_blur_mm(scatter_residual, wide, spacing_uv)
        noisy_scatter = mean_scatter + scatter_residual
    else:
        noisy_primary = mean_primary.astype(np.float32)
        noisy_scatter = mean_scatter.astype(np.float32)

    noisy_primary = _gaussian_blur_mm(noisy_primary, total_blur, spacing_uv)
    expected_primary = _gaussian_blur_mm(mean_primary, total_blur, spacing_uv)
    noisy = noisy_primary + noisy_scatter
    if apply_electronic_noise:
        sigma = float(detector.get("electronic_noise_adu", 0.0))
        if sigma > 0:
            noisy = noisy + rng.normal(0.0, sigma, size=noisy.shape).astype(np.float32)

    full_well = float(detector.get("full_well_adu", 0.0))
    noisy = np.maximum(noisy, 0.0)
    if full_well > 0:
        noisy = np.minimum(noisy, full_well)
    expected = np.maximum(expected_primary + mean_scatter, 0.0)
    if full_well > 0:
        expected = np.minimum(expected, full_well)
    variance = var_primary + var_scatter

    return DetectorImage(
        primary_adu=expected_primary.astype(np.float32),
        scatter_adu=mean_scatter.astype(np.float32),
        expected_adu=expected.astype(np.float32),
        variance_adu2=variance.astype(np.float32),
        noisy_adu=noisy.astype(np.float32),
        open_beam_adu=open_beam_adu.astype(np.float32),
        spr=spr.astype(np.float32),
    )


def attenuation_from_signal(signal: np.ndarray, open_beam: np.ndarray) -> np.ndarray:
    """−ln(signal / open beam). Higher means more attenuation (bone-bright when displayed)."""
    ratio = signal / np.maximum(open_beam, 1e-6)
    return (-np.log(np.clip(ratio, 1e-6, 5.0))).astype(np.float32)


def window_attenuation(
    attenuation: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.5,
    gamma: float = 0.9,
) -> tuple[np.ndarray, float, float]:
    """Map attenuation to a display image in [0, 1], bone white, air black."""
    body = attenuation[attenuation > 0.05]
    if body.size < 10:
        body = attenuation.ravel()
    lo, hi = np.percentile(body, [p_low, p_high])
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((attenuation - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        scaled = np.power(scaled, gamma)
    return scaled.astype(np.float32), float(lo), float(hi)
