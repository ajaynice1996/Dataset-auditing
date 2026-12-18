"""Physics self-checks for the forward model.

Passing these checks means the numerical projector agrees with Beer–Lambert
for a uniform slab and that the spectrum and noise models have the expected
qualitative behavior. It does not mean the chest phantom is anatomically real.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxrsim.physics.attenuation import DENSITIES_G_PER_CM3, linear_attenuation, mass_attenuation
from cxrsim.physics.formation import primary_from_mass_thickness
from cxrsim.physics.spectrum import Spectrum, kramers_tungsten_spectrum
from cxrsim.projector.cone_beam import integrate_maps, project_mass_thickness
from cxrsim.projector.geometry import AcquisitionGeometry


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def beer_lambert_slab(device: str = "cpu") -> Check:
    """20 mm muscle slab at 60 keV versus the analytical transmission."""
    nx = nz = 24
    ny = 40
    spacing = (1.0, 1.0, 1.0)
    origin = (
        -0.5 * (nx - 1) * spacing[0],
        -0.5 * (ny - 1) * spacing[1],
        -0.5 * (nz - 1) * spacing[2],
    )
    partial = np.zeros((7, nz, ny, nx), dtype=np.float32)
    partial[0] = DENSITIES_G_PER_CM3["air"]
    y0, y1 = 10, 30
    partial[0, :, y0:y1, :] = 0.0
    partial[2, :, y0:y1, :] = DENSITIES_G_PER_CM3["muscle"]

    geometry = AcquisitionGeometry(
        projection="PA",
        sid_mm=3000.0,
        sod_mm=2500.0,
        detector_nu=9,
        detector_nv=9,
        pixel_spacing_u_mm=1.0,
        pixel_spacing_v_mm=1.0,
    )
    paths = project_mass_thickness(
        partial,
        spacing,
        origin,
        geometry,
        step_mm=0.5,
        batch_size=128,
        device=device,
    )
    center = paths.mass_thickness[2, 4, 4]
    expected_mass = DENSITIES_G_PER_CM3["muscle"] * 2.0
    spectrum = Spectrum(np.array([60.0]), np.array([1.0]), kvp=120.0, mean_energy_keV=60.0, description="60 keV")
    primary = primary_from_mass_thickness(
        paths.mass_thickness,
        paths.chord_cm,
        paths.ray_length_mm,
        spectrum,
        ["air", "adipose", "soft_tissue", "lung", "blood", "liver", "cortical_bone"],
        sid_mm=geometry.sid_mm,
        pixel_area_mm2=1.0,
        photons_per_mm2=1000.0,
        target_open_beam_adu=1000.0,
        swank_factor=1.0,
        detector_thickness_scale=1.0,
        heel_strength=0.0,
    )
    mu = linear_attenuation("muscle", np.array([60.0]))[0]
    mu_air = linear_attenuation("air", np.array([60.0]))[0]
    expected_t = float(np.exp(-((mu - mu_air) * 2.0)))
    measured_t = float(primary.adu[4, 4] / primary.open_beam_adu[4, 4])
    mass_ok = abs(center - expected_mass) / expected_mass < 0.05
    signal_ok = abs(measured_t - expected_t) / expected_t < 0.05
    detail = (
        f"mass thickness {center:.3f} g/cm² (expected {expected_mass:.3f}); "
        f"transmission {measured_t:.4f} (expected {expected_t:.4f})"
    )
    return Check("beer_lambert_slab", bool(mass_ok and signal_ok), detail)


def projector_is_differentiable() -> Check:
    """Increasing density along a ray must increase the line integral."""
    import torch

    nz, ny, nx = 8, 16, 8
    spacing = (1.0, 1.0, 1.0)
    origin = (
        -0.5 * (nx - 1),
        -0.5 * (ny - 1),
        -0.5 * (nz - 1),
    )
    maps = torch.zeros((1, nz, ny, nx), dtype=torch.float32)
    maps[0, :, 4:12, :] = 1.0
    maps.requires_grad_(True)
    source = np.array([0.0, -400.0, 0.0])
    points = np.array([[0.0, 400.0, 0.0]])
    integrals, _, _, _ = integrate_maps(maps, spacing, origin, source, points, step_mm=0.5, batch_size=4)
    integrals[0, 0].backward()
    grad = maps.grad
    integral_value = float(integrals[0, 0].detach())
    gradient_sum = float(grad[0, :, 4:12, :].sum().detach())
    passed = grad is not None and gradient_sum > 0 and integral_value > 0
    detail = f"line integral {integral_value:.3f}; slab gradient sum {gradient_sum:.3f}"
    return Check("projector_differentiable", passed, detail)


def spectrum_is_filtered_and_bounded() -> Check:
    raw = kramers_tungsten_spectrum(120, aluminum_mm=0.0, copper_mm=0.0, energy_min_keV=15, bin_keV=2)
    filtered = kramers_tungsten_spectrum(120, aluminum_mm=2.5, copper_mm=0.1, energy_min_keV=15, bin_keV=2)
    low = kramers_tungsten_spectrum(60, aluminum_mm=2.5, copper_mm=0.0, energy_min_keV=15, bin_keV=2)
    passed = (
        filtered.mean_energy_keV > raw.mean_energy_keV
        and float(filtered.energies_keV.max()) < 120
        and low.mean_energy_keV < filtered.mean_energy_keV
        and np.all(filtered.photons_per_bin >= 0)
        and abs(float(filtered.photons_per_bin.sum()) - 1.0) < 1e-6
    )
    detail = (
        f"mean energy unfiltered {raw.mean_energy_keV:.1f} keV, "
        f"2.5 mm Al + 0.1 mm Cu {filtered.mean_energy_keV:.1f} keV, "
        f"60 kVp filtered {low.mean_energy_keV:.1f} keV"
    )
    return Check("spectrum_filtration", passed, detail)


def bone_attenuates_more_than_muscle() -> Check:
    energy = np.array([40.0, 60.0])
    bone = linear_attenuation("bone_cortical", energy)
    muscle = linear_attenuation("muscle", energy)
    passed = bool(np.all(bone > muscle * 1.5))
    detail = f"μ_bone {bone.round(3).tolist()} cm⁻¹, μ_muscle {muscle.round(3).tolist()} cm⁻¹"
    return Check("bone_versus_muscle", passed, detail)


def air_attenuation_is_small() -> Check:
    mu = linear_attenuation("air", np.array([60.0]))[0]
    # 180 cm of air should remove only a few percent of 60 keV photons.
    transmission = float(np.exp(-mu * 180.0))
    passed = 0.90 < transmission < 0.995
    return Check("air_path", passed, f"60 keV transmission through 180 cm of air is {transmission:.4f}")


def run_self_checks(device: str = "cpu") -> list[Check]:
    return [
        bone_attenuates_more_than_muscle(),
        air_attenuation_is_small(),
        spectrum_is_filtered_and_bounded(),
        beer_lambert_slab(device=device),
        projector_is_differentiable(),
    ]


def attenuation_table_decreases() -> None:
    """Imported by tests that want the raw table monotonicity at diagnostic energies."""
    for name in ("water", "muscle", "adipose", "lung", "bone_cortical"):
        mu = mass_attenuation(name, np.array([30.0, 50.0, 80.0, 100.0]))
        if np.any(np.diff(mu) > 0):
            raise AssertionError(f"{name} μ/ρ is not decreasing across 30–100 keV: {mu}")
