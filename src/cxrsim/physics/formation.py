"""Polychromatic primary signal from mass thickness.

The detector-plane open-beam fluence already includes filtration, mAs, and air
attenuation along the SID. Tissue replaces air inside the patient, so the
exponent uses

    ∫ μ ds − μ_air L = Σ (μ/ρ)_m R_m − μ_air L

where R_m is the projected partial density (g/cm²) and L is the chord length.
Photons that miss the volume keep the open-beam fluence.

The detector is energy-integrating. With gain g and absorption η(E),

    S = Σ_E N(E) g (E / E_ref) η(E)
    Var(S) = Σ_E N(E) [g (E / E_ref) η(E)]² / Swank

N(E) is the expected absorbed-count precursor: incident photons in the bin
times η is folded into the weight, and the Poisson variance is taken on
incident quanta that are absorbed (weight includes η, and N is the incident
count, so each incident photon contributes a Bernoulli-absorbed energy). The
implemented variance uses incident photon count times (g E/E_ref η)², which
treats η as the deposited-energy fraction rather than a Bernoulli trial. That
matches an energy-integrating model in which the mean deposit per incident
photon is η E and the variance is approximated as N (η E g)². A Swank factor
below 1 increases the variance further.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxrsim.physics.attenuation import (
    DENSITIES_G_PER_CM3,
    detector_absorption,
    mass_attenuation,
    material_mu_over_rho,
)
from cxrsim.physics.spectrum import Spectrum


@dataclass
class PrimaryImage:
    """Absolute detector units before scatter and noise.

    ``adu`` and ``open_beam_adu`` are transmitted energy-weighted signal.
    Higher values mean more photons reached the pixel. ``variance_adu2`` is the
    Poisson variance in the same units, before scatter.
    """

    adu: np.ndarray
    variance_adu2: np.ndarray
    open_beam_adu: np.ndarray
    excess_mean: np.ndarray
    gain: float


def fluence_per_mm2(cfg: dict, sid_mm: float) -> float:
    technique = cfg["technique"]
    reference = float(technique["reference_photons_per_mm2_per_mas"])
    mas = float(technique["mas"])
    sid_ref = float(technique.get("reference_sid_mm", sid_mm))
    return reference * mas * (sid_ref / sid_mm) ** 2


def primary_from_mass_thickness(
    mass_thickness: np.ndarray,
    chord_cm: np.ndarray,
    ray_length_mm: np.ndarray,
    spectrum: Spectrum,
    material_names: list[str] | tuple[str, ...],
    sid_mm: float,
    pixel_area_mm2: float,
    photons_per_mm2: float,
    target_open_beam_adu: float,
    swank_factor: float,
    detector_thickness_scale: float,
    heel_strength: float = 0.0,
    heel_axis: str = "v",
) -> PrimaryImage:
    """Convert projected mass thickness into an energy-integrated primary image."""
    if swank_factor <= 0 or swank_factor > 1:
        raise ValueError("Swank factor must be in (0, 1].")
    energies = spectrum.energies_keV
    mu = material_mu_over_rho(list(material_names), energies)
    mu_air = mass_attenuation("air", energies) * DENSITIES_G_PER_CM3["air"]
    eta = detector_absorption(energies, detector_thickness_scale)

    n_mat, nv, nu = mass_thickness.shape
    if mu.shape[1] != n_mat:
        raise ValueError("Attenuation table does not match phantom materials.")
    flat_mass = mass_thickness.reshape(n_mat, -1).astype(np.float64)
    chord = chord_cm.reshape(-1).astype(np.float64)
    # mu is (E, M) and flat_mass is (M, N), so the product is excess path (E, N).
    excess = mu @ flat_mass
    excess = excess - mu_air[:, None] * chord[None, :]
    excess = np.clip(excess, -0.25, 80.0)
    transmission = np.exp(-excess)

    inv_sq = (sid_mm / np.maximum(ray_length_mm, 1.0)) ** 2
    heel = _heel_map(nv, nu, heel_strength, heel_axis)
    field = (inv_sq * heel).reshape(-1)

    incident = photons_per_mm2 * pixel_area_mm2 * spectrum.photons_per_bin
    # Provisional weight at gain=1: deposited relative energy.
    e_ref = float(np.sum(energies * spectrum.photons_per_bin))
    weight = (energies / e_ref) * eta
    open_per_photon_field = float(np.sum(incident * weight))
    if open_per_photon_field <= 0:
        raise ValueError("Open-beam detector signal is zero. Check spectrum and detector efficiency.")
    gain = float(target_open_beam_adu) / open_per_photon_field

    weighted_t = transmission * weight[:, None]
    mean_unit = (incident[:, None] * weighted_t).sum(axis=0) * field
    var_unit = (incident[:, None] * (weighted_t**2)).sum(axis=0) * field / swank_factor
    adu = (mean_unit * gain).reshape(nv, nu).astype(np.float32)
    var = (var_unit * gain**2).reshape(nv, nu).astype(np.float32)
    open_beam = (open_per_photon_field * gain * field).reshape(nv, nu).astype(np.float32)
    return PrimaryImage(
        adu=adu,
        variance_adu2=var,
        open_beam_adu=open_beam,
        excess_mean=excess.mean(axis=0).reshape(nv, nu).astype(np.float32),
        gain=gain,
    )


def _heel_map(nv: int, nu: int, strength: float, axis: str) -> np.ndarray:
    """Smooth anode-heel intensity factor. 1 at the central ray.

    ``strength`` is the fractional drop from the center to the edge of the
    chosen axis. This is a cosine-free linear ramp, not a measured heel curve.
    """
    if strength == 0:
        return np.ones((nv, nu), dtype=np.float64)
    if axis == "u":
        coord = np.linspace(-1.0, 1.0, nu, dtype=np.float64)[None, :]
        ramp = np.repeat(coord, nv, axis=0)
    elif axis == "v":
        coord = np.linspace(-1.0, 1.0, nv, dtype=np.float64)[:, None]
        ramp = np.repeat(coord, nu, axis=1)
    else:
        raise ValueError("heel_axis must be 'u' or 'v'.")
    factor = 1.0 - float(strength) * ramp
    return np.clip(factor, 0.2, 2.0)


def polychromatic_transmission(
    thickness_cm: float,
    spectrum: Spectrum,
    linear_mu: np.ndarray,
    linear_mu_air: np.ndarray,
    eta: np.ndarray,
) -> float:
    """Energy-weighted transmission through a slab that replaces air."""
    excess = (linear_mu - linear_mu_air) * thickness_cm
    transmission = np.exp(-np.clip(excess, -0.25, 80.0))
    weight = spectrum.energies_keV * eta * spectrum.photons_per_bin
    open_signal = float(np.sum(weight))
    return float(np.sum(weight * transmission) / open_signal)


def effective_water_mu(spectrum: Spectrum, eta: np.ndarray, thickness_cm: float = 15.0) -> float:
    """μ_eff such that exp(-μ_eff T) matches the polychromatic water signal ratio."""
    mu_water = mass_attenuation("water", spectrum.energies_keV) * DENSITIES_G_PER_CM3["water"]
    mu_air = mass_attenuation("air", spectrum.energies_keV) * DENSITIES_G_PER_CM3["air"]
    transmission = polychromatic_transmission(thickness_cm, spectrum, mu_water, mu_air, eta)
    transmission = min(max(transmission, 1e-8), 1.0)
    return float(-np.log(transmission) / thickness_cm)
