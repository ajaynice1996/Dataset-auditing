"""Artifact operators.

Each operator is applied to a noiseless baseline unless the artifact itself is
a noise or dose effect. Dose changes include the Poisson consequence of the
new fluence; a pure brightness rescale is not labeled as underexposure.

Patient rotation is not a 2D warp. The caller passes a ``reproject`` callback
that runs the cone-beam model at a new pose. Motion blur is a 2D approximation
of in-plane displacement during the exposure, not a time-resolved re-projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from cxrsim.detector.model import attenuation_from_signal, compose_detector, window_attenuation


@dataclass
class ArtifactResult:
    name: str
    enabled: bool
    clean: np.ndarray
    image: np.ndarray
    difference: np.ndarray
    metrics: dict
    parameters: dict = field(default_factory=dict)
    notes: str = ""


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def _contrast(image: np.ndarray) -> float:
    """Michelson-like contrast between the central column band and the lateral bands."""
    nv, nu = image.shape
    mid = image[:, int(0.4 * nu) : int(0.6 * nu)]
    left = image[:, int(0.15 * nu) : int(0.30 * nu)]
    a = float(np.mean(mid))
    b = float(np.mean(left))
    return abs(a - b) / max(abs(a) + abs(b), 1e-6)


def _rng(block: dict, name: str) -> np.random.Generator:
    """Independent stream so one artifact's draws do not depend on the others."""
    seed = int(block.get("seed", 1))
    token = int(np.frombuffer(name.encode("utf-8"), dtype=np.uint8).sum()) + 1
    return np.random.default_rng([seed, token])


def _base_metrics(clean: np.ndarray, dirty: np.ndarray) -> dict:
    diff = dirty.astype(np.float64) - clean.astype(np.float64)
    pinned = (dirty <= 0.001) | (dirty >= 0.999)
    return {
        "rmse": float(_rmse(clean, dirty)),
        "mae": float(np.mean(np.abs(diff))),
        "difference_std": float(diff.std()),
        "contrast_clean": _contrast(clean),
        "contrast_artifact": _contrast(dirty),
        "display_pinned_fraction": float(np.mean(pinned)),
    }


def _display(signal: np.ndarray, open_beam: np.ndarray, processing: dict) -> np.ndarray:
    attenuation = attenuation_from_signal(signal, open_beam)
    image, _, _ = window_attenuation(
        attenuation,
        p_low=float(processing.get("window_low_percentile", 1.0)),
        p_high=float(processing.get("window_high_percentile", 99.5)),
        gamma=float(processing.get("gamma", 0.9)),
    )
    return image


def motion_blur(image: np.ndarray, length_px: float, angle_deg: float) -> np.ndarray:
    """Linear motion kernel. ``length_px`` is the displacement during exposure."""
    length = max(1, int(round(length_px)))
    if length == 1:
        return image.copy()
    kernel = np.zeros((length, length), dtype=np.float64)
    kernel[length // 2, :] = 1.0
    kernel = ndimage.rotate(kernel, angle_deg, reshape=False, order=1)
    total = kernel.sum()
    if total <= 0:
        return image.copy()
    kernel /= total
    return ndimage.convolve(image.astype(np.float64), kernel, mode="nearest").astype(np.float32)


def stationary_grid(image: np.ndarray, pixel_mm: float, frequency_per_mm: float, depth: float, phase: float) -> np.ndarray:
    """Aperture-averaged stationary grid lines.

    The pattern is integrated across each pixel, so a frequency far above the
    pixel Nyquist is averaged down instead of being drawn as arbitrary stripes.
    ``depth`` is the peak-to-mean transmission loss, in [0, 1).
    """
    if frequency_per_mm <= 0 or depth <= 0:
        return image.copy()
    nv, nu = image.shape
    taps = 9
    offsets = (np.arange(taps) + 0.5) / taps - 0.5
    columns = np.arange(nu, dtype=np.float64)
    samples = []
    for offset in offsets:
        x_mm = (columns + offset) * pixel_mm
        wave = np.sin(2.0 * np.pi * frequency_per_mm * x_mm + phase)
        samples.append(wave)
    modulation = np.mean(samples, axis=0)
    gain = 1.0 - float(depth) * 0.5 * (1.0 + modulation)
    gain = np.clip(gain, 0.05, 1.5)
    return (image * gain[None, :]).astype(np.float32)


def dead_pixel_mask(shape: tuple[int, int], fraction: float, cluster: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    count = int(round(fraction * shape[0] * shape[1]))
    if count <= 0:
        return mask
    flat = rng.choice(shape[0] * shape[1], size=min(count, shape[0] * shape[1]), replace=False)
    mask.ravel()[flat] = True
    if cluster > 1:
        mask = ndimage.binary_dilation(mask, iterations=cluster - 1)
    return mask


def gain_map(shape: tuple[int, int], severity: float, rng: np.random.Generator, sigma_px: float = 12.0) -> np.ndarray:
    """Low-frequency multiplicative gain. ``severity`` is the standard deviation of the gain."""
    coarse = rng.normal(0.0, 1.0, size=(max(4, shape[0] // 16), max(4, shape[1] // 16)))
    zoomed = ndimage.zoom(coarse, (shape[0] / coarse.shape[0], shape[1] / coarse.shape[1]), order=1)
    smooth = np.zeros(shape, dtype=np.float64)
    h = min(shape[0], zoomed.shape[0])
    w = min(shape[1], zoomed.shape[1])
    smooth[:h, :w] = zoomed[:h, :w]
    smooth = ndimage.gaussian_filter(smooth, sigma_px)
    smooth = smooth / (smooth.std() + 1e-8)
    return (1.0 + severity * smooth).astype(np.float32)


def run_artifact_gallery(bundle, cfg: dict, rng: np.random.Generator, reproject) -> list[ArtifactResult]:
    """Apply each configured artifact independently to the baseline acquisition."""
    art = cfg["artifacts"]
    processing = cfg["processing"]
    detector = cfg["detector"]
    spacing = detector["pixel_spacing_mm"]
    pixel_u = float(spacing[0] if not isinstance(spacing, (int, float)) else spacing)
    open_beam = bundle.open_beam_adu
    results: list[ArtifactResult] = []

    def add(name: str, enabled: bool, clean_signal, dirty_signal, parameters: dict, notes: str) -> None:
        clean = _display(clean_signal, open_beam, processing)
        dirty = _display(dirty_signal, open_beam, processing)
        metrics = _base_metrics(clean, dirty)
        metrics["rmse_adu"] = _rmse(clean_signal, dirty_signal)
        results.append(
            ArtifactResult(
                name=name,
                enabled=enabled,
                clean=clean,
                image=dirty,
                difference=(dirty - clean).astype(np.float32),
                metrics=metrics,
                parameters=parameters,
                notes=notes,
            )
        )

    baseline = bundle.expected_adu
    # Quantum noise is defined on the noiseless expected signal.
    q = art["quantum_noise"]
    if q.get("enabled", True):
        noisy = compose_detector(
            bundle.sharp_primary_adu,
            bundle.sharp_primary_var,
            open_beam,
            bundle.mu_eff_per_cm,
            cfg,
            _rng(q, "quantum_noise"),
            apply_quantum_noise=True,
            apply_electronic_noise=False,
            exposure_scale=float(q.get("exposure_scale", 1.0)),
        ).noisy_adu
        add(
            "quantum_noise",
            True,
            baseline,
            noisy,
            {"exposure_scale": float(q.get("exposure_scale", 1.0)), "seed": int(q.get("seed", 0))},
            "Poisson (normal approximation) on primary plus scatter quanta. Electronic noise is off.",
        )

    e = art["electronic_noise"]
    if e.get("enabled", True):
        sigma = float(e["sigma_adu"])
        dirty = baseline + _rng(e, "electronic_noise").normal(0.0, sigma, size=baseline.shape).astype(np.float32)
        dirty = np.maximum(dirty, 0.0)
        add(
            "electronic_noise",
            True,
            baseline,
            dirty,
            {"sigma_adu": sigma},
            "Additive Gaussian readout noise in detector units. Not a detector-defect map.",
        )

    m = art["motion_blur"]
    if m.get("enabled", True):
        length_mm = float(m["length_mm"])
        length_px = length_mm / pixel_u
        dirty = motion_blur(baseline, length_px, float(m["angle_deg"]))
        add(
            "motion_blur",
            True,
            baseline,
            dirty,
            {"length_mm": length_mm, "angle_deg": float(m["angle_deg"])},
            "In-plane linear motion during exposure. This is not a 3D re-projection.",
        )

    p = art["patient_rotation"]
    if p.get("enabled", True):
        dirty_bundle = reproject(
            yaw_deg=float(p.get("yaw_deg", 0.0)),
            pitch_deg=float(p.get("pitch_deg", 0.0)),
            roll_deg=float(p.get("roll_deg", 0.0)),
        )
        # Compare attenuation displays directly; open beam differs only by heel/geometry.
        clean = _display(baseline, open_beam, processing)
        dirty = _display(dirty_bundle.expected_adu, dirty_bundle.open_beam_adu, processing)
        metrics = _base_metrics(clean, dirty)
        results.append(
            ArtifactResult(
                name="patient_rotation",
                enabled=True,
                clean=clean,
                image=dirty,
                difference=(dirty - clean).astype(np.float32),
                metrics=metrics,
                parameters={
                    "yaw_deg": float(p.get("yaw_deg", 0.0)),
                    "pitch_deg": float(p.get("pitch_deg", 0.0)),
                    "roll_deg": float(p.get("roll_deg", 0.0)),
                },
                notes="Rigid patient rotation inside the cone-beam projector. Not a 2D image rotation.",
            )
        )

    for name, key, note in (
        (
            "underexposure",
            "underexposure",
            "Fluence scale below 1, including the resulting Poisson noise and without calling the image 'noisier' for any other reason.",
        ),
        (
            "overexposure",
            "overexposure",
            "Fluence scale above 1. Pixels that reach full_well_adu are clipped.",
        ),
    ):
        block = art[key]
        if block.get("enabled", True):
            scale = float(block["exposure_scale"])
            dirty = compose_detector(
                bundle.sharp_primary_adu,
                bundle.sharp_primary_var,
                open_beam,
                bundle.mu_eff_per_cm,
                cfg,
                _rng(block, name),
                apply_quantum_noise=True,
                apply_electronic_noise=False,
                exposure_scale=scale,
            ).noisy_adu
            add(name, True, baseline, dirty, {"exposure_scale": scale}, note)

    s = art["scatter_contrast"]
    if s.get("enabled", True):
        dirty = compose_detector(
            bundle.sharp_primary_adu,
            bundle.sharp_primary_var,
            open_beam,
            bundle.mu_eff_per_cm,
            cfg,
            _rng(s, "scatter_contrast"),
            apply_quantum_noise=False,
            apply_electronic_noise=False,
            spr_scale=float(s["spr_scale"]),
        ).expected_adu
        add(
            "scatter_contrast",
            True,
            baseline,
            dirty,
            {"spr_scale": float(s["spr_scale"])},
            "Same primary, scatter-to-primary ratio multiplied by spr_scale. Reduces subject contrast.",
        )

    nuf = art["detector_nonuniformity"]
    if nuf.get("enabled", True):
        gain = gain_map(baseline.shape, float(nuf["gain_std"]), _rng(nuf, "detector_nonuniformity"))
        dirty = baseline * gain
        add(
            "detector_nonuniformity",
            True,
            baseline,
            dirty,
            {"gain_std": float(nuf["gain_std"])},
            "Low-frequency multiplicative gain residual. Not quantum noise.",
        )

    dead = art["dead_pixels"]
    if dead.get("enabled", True):
        mask = dead_pixel_mask(
            baseline.shape,
            float(dead["fraction"]),
            int(dead.get("cluster", 1)),
            _rng(dead, "dead_pixels"),
        )
        dirty = baseline.copy()
        value = float(dead.get("signal_value", 0.0))
        dirty[mask] = value
        add(
            "dead_pixels",
            True,
            baseline,
            dirty,
            {"fraction": float(dead["fraction"]), "cluster": int(dead.get("cluster", 1)), "signal_value": value},
            "Uncorrected pixels forced to a constant signal. Zero signal is bright on a bone-white display.",
        )

    blur = art["resolution_blur"]
    if blur.get("enabled", True):
        dirty = _gaussian_display_blur(baseline, float(blur["sigma_mm"]), pixel_u)
        add(
            "resolution_blur",
            True,
            baseline,
            dirty,
            {"sigma_mm": float(blur["sigma_mm"])},
            "Additional isotropic Gaussian blur in the detector plane, beyond the nominal focal-spot and scintillator blur.",
        )

    grid = art["grid_lines"]
    if grid.get("enabled", True):
        dirty = stationary_grid(
            baseline,
            pixel_u,
            float(grid["frequency_per_mm"]),
            float(grid["depth"]),
            float(grid.get("phase_rad", 0.0)),
        )
        add(
            "grid_lines",
            True,
            baseline,
            dirty,
            {
                "frequency_per_mm": float(grid["frequency_per_mm"]),
                "depth": float(grid["depth"]),
            },
            "Stationary grid lines after integration over the pixel aperture. A high line rate averages toward a flat transmission loss.",
        )

    proc = art["processing_contrast"]
    if proc.get("enabled", True):
        clean = _display(baseline, open_beam, processing)
        alt = dict(processing)
        alt["gamma"] = float(proc["gamma"])
        alt["window_low_percentile"] = float(proc.get("window_low_percentile", processing.get("window_low_percentile", 1)))
        alt["window_high_percentile"] = float(proc.get("window_high_percentile", processing.get("window_high_percentile", 99.5)))
        dirty = _display(baseline, open_beam, alt)
        metrics = _base_metrics(clean, dirty)
        results.append(
            ArtifactResult(
                name="processing_contrast",
                enabled=True,
                clean=clean,
                image=dirty,
                difference=(dirty - clean).astype(np.float32),
                metrics=metrics,
                parameters={"gamma": alt["gamma"]},
                notes="Display window and gamma only. The detector signal is unchanged.",
            )
        )
    return results


def _gaussian_display_blur(image: np.ndarray, sigma_mm: float, pixel_mm: float) -> np.ndarray:
    sigma_px = sigma_mm / pixel_mm
    return ndimage.gaussian_filter(image.astype(np.float64), sigma=sigma_px, mode="nearest").astype(np.float32)
