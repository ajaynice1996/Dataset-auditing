from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cxrsim.artifacts.catalog import dead_pixel_mask, stationary_grid
from cxrsim.config import load_config
from cxrsim.phantom.analytical import build_analytical_phantom
from cxrsim.phantom.volume_loader import hu_to_partial_density
from cxrsim.physics.attenuation import mass_attenuation
from cxrsim.physics.spectrum import kramers_tungsten_spectrum
from cxrsim.validation.self_checks import attenuation_table_decreases, run_self_checks

ROOT = Path(__file__).resolve().parents[1]


def test_identity_direction_points_anterior_toward_high_y():
    from cxrsim.phantom.volume_loader import orient_to_patient_axes

    volume = np.zeros((4, 6, 8), dtype=np.float32)
    volume[:, 0, :] = 1.0
    oriented, spacing = orient_to_patient_axes(volume, (1.0, 2.0, 3.0), np.eye(3))
    assert oriented.shape == volume.shape
    assert spacing == (1.0, 2.0, 3.0)
    assert oriented[:, -1, :].min() == 1.0
    assert oriented[:, 0, :].max() == 0.0


def test_low_count_quantum_noise_stays_non_negative():
    from cxrsim.detector.model import compose_detector

    cfg = {
        "scatter": {
            "enabled": False,
            "grid_primary_transmission": 1.0,
            "grid_scatter_transmission": 1.0,
            "kernel_sigma_mm": 1.0,
        },
        "detector": {
            "pixel_spacing_mm": [1.0, 1.0],
            "blur_sigma_mm": 0.0,
            "focal_spot_mm": 0.0,
            "electronic_noise_adu": 0.0,
            "full_well_adu": 0.0,
        },
        "geometry": {"sid_mm": 1800.0, "sod_mm": 1500.0},
    }
    primary = np.full((32, 32), 4.0, dtype=np.float32)
    variance = np.full((32, 32), 4.0, dtype=np.float32)
    open_beam = np.full((32, 32), 1000.0, dtype=np.float32)
    image = compose_detector(
        primary,
        variance,
        open_beam,
        mu_eff_per_cm=0.2,
        cfg=cfg,
        rng=np.random.default_rng(3),
        apply_quantum_noise=True,
        apply_electronic_noise=False,
    )
    assert image.noisy_adu.min() >= 0.0
    assert float(np.std(image.noisy_adu)) > 0.2


def test_mass_attenuation_decreases_with_energy():
    attenuation_table_decreases()
    water_low = mass_attenuation("water", np.array([20.0]))[0]
    water_high = mass_attenuation("water", np.array([80.0]))[0]
    assert water_low > water_high


def test_filtered_spectrum_hardens_and_stays_below_kvp():
    soft = kramers_tungsten_spectrum(100, aluminum_mm=0.0, copper_mm=0.0, bin_keV=5)
    hard = kramers_tungsten_spectrum(100, aluminum_mm=2.5, copper_mm=0.2, bin_keV=5)
    assert hard.mean_energy_keV > soft.mean_energy_keV
    assert hard.energies_keV.max() < 100
    below_edge = kramers_tungsten_spectrum(60, aluminum_mm=1.0, bin_keV=5)
    assert below_edge.energies_keV.max() < 60


def test_self_checks_pass():
    checks = run_self_checks("cpu")
    failed = [check for check in checks if not check.passed]
    assert not failed, "; ".join(f"{c.name}: {c.detail}" for c in failed)


def test_analytical_phantom_is_labeled_simplified_and_contains_core_tissues():
    cfg = load_config(ROOT / "configs" / "fast.yaml")
    phantom = build_analytical_phantom(cfg)
    assert phantom.realism == "simplified_analytical"
    assert "SIMPLIFIED" in phantom.description
    labels = set(np.unique(phantom.labels).tolist())
    # air, soft tissue, lung, blood, bone
    assert {0, 2, 3, 4, 6}.issubset(labels)
    assert np.all(np.isfinite(phantom.partial_density))
    occupied = phantom.partial_density.sum(axis=0)
    assert occupied.mean() > 0


def test_hu_classifier_separates_air_lung_and_bone():
    hu = np.array([[-1000.0, -700.0], [40.0, 800.0]], dtype=np.float32)
    partial, labels = hu_to_partial_density(hu)
    assert labels[0, 0] == 0
    assert labels[0, 1] == 3
    assert labels[1, 0] == 2
    assert labels[1, 1] == 6
    assert partial[3, 0, 1] > 0.1
    assert partial[6, 1, 1] > 1.0


def test_dead_pixels_are_reproducible_and_not_just_noise():
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    rng_c = np.random.default_rng(6)
    mask_a = dead_pixel_mask((40, 40), 0.02, 1, rng_a)
    mask_b = dead_pixel_mask((40, 40), 0.02, 1, rng_b)
    mask_c = dead_pixel_mask((40, 40), 0.02, 1, rng_c)
    assert np.array_equal(mask_a, mask_b)
    assert not np.array_equal(mask_a, mask_c)
    assert mask_a.sum() == pytest.approx(0.02 * 1600, abs=1)


def test_grid_lines_average_down_when_frequency_exceeds_the_pixel():
    image = np.ones((8, 32), dtype=np.float32)
    # One cycle across many pixels remains visible.
    coarse = stationary_grid(image, pixel_mm=1.0, frequency_per_mm=0.1, depth=0.5, phase=0.0)
    # Many cycles per pixel collapse toward the mean transmission.
    fine = stationary_grid(image, pixel_mm=1.0, frequency_per_mm=8.0, depth=0.5, phase=0.2)
    assert coarse.std() > 0.05
    assert fine.std() < coarse.std() * 0.35
