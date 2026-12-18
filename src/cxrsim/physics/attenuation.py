"""Mass attenuation coefficients for diagnostic X-ray energies.

Values are μ/ρ in cm²/g, transcribed from the NIST X-ray mass attenuation
tables (Hubbell and Seltzer) at selected diagnostic energies:

https://physics.nist.gov/PhysRefData/XrayMassCoef/tab4.html

Tissue compositions follow ICRU Report 44. Densities below are the values used
by the analytical phantom; a loaded CT volume may override density voxel-wise.

Blood and liver are not given separate NIST compositions here. They use the
skeletal-muscle μ/ρ table with their own densities. That is a composition
approximation, not a measured blood or liver spectrum.

Interpolation in energy is logarithmic in both energy and μ/ρ.
"""

from __future__ import annotations

import numpy as np

# keV
_ENERGIES_KEV = np.array(
    [10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0],
    dtype=np.float64,
)

# cm^2/g
_MU_RHO: dict[str, np.ndarray] = {
    "water": np.array(
        [5.329, 1.673, 0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505]
    ),
    "air": np.array(
        [5.120, 1.614, 0.7779, 0.3538, 0.2485, 0.2080, 0.1875, 0.1662, 0.1541, 0.1356]
    ),
    "adipose": np.array(
        [3.268, 1.083, 0.5677, 0.3063, 0.2396, 0.2123, 0.1974, 0.1800, 0.1688, 0.1500]
    ),
    "muscle": np.array(
        [5.356, 1.693, 0.8205, 0.3783, 0.2685, 0.2262, 0.2048, 0.1823, 0.1693, 0.1492]
    ),
    "lung": np.array(
        [5.459, 1.721, 0.8316, 0.3815, 0.2699, 0.2270, 0.2053, 0.1826, 0.1695, 0.1493]
    ),
    "bone_cortical": np.array(
        [28.51, 9.032, 4.001, 1.331, 0.6655, 0.4242, 0.3148, 0.2229, 0.1855, 0.1480]
    ),
    "aluminum": np.array(
        [26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378]
    ),
    "copper": np.array(
        [215.9, 74.05, 33.79, 10.92, 4.862, 2.613, 1.593, 0.7659, 0.4584, 0.2217]
    ),
}

# g/cm^3. Lung density is inflated lung (ICRU 44), not the ~1.05 g/cm^3
# tissue-only density sometimes quoted with the NIST composition table.
DENSITIES_G_PER_CM3: dict[str, float] = {
    "air": 0.001205,
    "water": 1.0,
    "adipose": 0.95,
    "muscle": 1.05,
    "soft_tissue": 1.05,
    "lung": 0.26,
    "blood": 1.06,
    "liver": 1.06,
    "bone_cortical": 1.92,
    "aluminum": 2.699,
    "copper": 8.96,
}

# Phantom channel name -> NIST μ/ρ table.
MU_TABLE_FOR_MATERIAL: dict[str, str] = {
    "air": "air",
    "adipose": "adipose",
    "soft_tissue": "muscle",
    "lung": "lung",
    "blood": "muscle",
    "liver": "muscle",
    "cortical_bone": "bone_cortical",
}

MATERIAL_NAMES: tuple[str, ...] = tuple(MU_TABLE_FOR_MATERIAL.keys())

# Approximate quantum absorption probability for a 0.6 mm CsI:Tl screen.
# This is not a Monte Carlo detector model: K-fluorescence escape, optical
# Swank noise, and depth-dependent blur are omitted. A scalar Swank factor in
# the detector config inflates variance separately.
_CSI_ENERGY_KEV = np.array(
    [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 120.0, 150.0]
)
_CSI_ABSORPTION = np.array(
    [0.98, 0.95, 0.90, 0.80, 0.70, 0.58, 0.48, 0.40, 0.34, 0.26, 0.18]
)


def mass_attenuation(material: str, energies_keV: np.ndarray) -> np.ndarray:
    """Return μ/ρ (cm²/g) at the requested energies."""
    if material not in _MU_RHO:
        raise KeyError(f"No attenuation table for {material!r}. Known: {sorted(_MU_RHO)}")
    energy = np.asarray(energies_keV, dtype=np.float64)
    if np.any(energy <= 0):
        raise ValueError("Photon energy must be positive.")
    table_e = _ENERGIES_KEV
    table_mu = _MU_RHO[material]
    log_mu = np.interp(np.log(energy), np.log(table_e), np.log(table_mu))
    return np.exp(log_mu)


def linear_attenuation(material: str, energies_keV: np.ndarray, density: float | None = None) -> np.ndarray:
    """Return μ (cm⁻¹) = (μ/ρ) × density."""
    if density is None:
        if material not in DENSITIES_G_PER_CM3:
            raise KeyError(material)
        density = DENSITIES_G_PER_CM3[material]
    return mass_attenuation(material, energies_keV) * float(density)


def material_mu_over_rho(material_names: list[str], energies_keV: np.ndarray) -> np.ndarray:
    """Stack μ/ρ for phantom channels. Shape (n_energy, n_materials)."""
    columns = []
    for name in material_names:
        table = MU_TABLE_FOR_MATERIAL.get(name, name)
        columns.append(mass_attenuation(table, energies_keV))
    return np.stack(columns, axis=1)


def detector_absorption(energies_keV: np.ndarray, thickness_scale: float = 1.0) -> np.ndarray:
    """Approximate CsI absorption probability in [0, 1).

    ``thickness_scale`` multiplies the optical depth relative to the 0.6 mm
    reference curve: η' = 1 - (1-η)^scale.
    """
    energy = np.asarray(energies_keV, dtype=np.float64)
    eta = np.interp(energy, _CSI_ENERGY_KEV, _CSI_ABSORPTION, left=_CSI_ABSORPTION[0], right=_CSI_ABSORPTION[-1])
    eta = np.clip(eta, 1e-4, 1 - 1e-6)
    scale = float(thickness_scale)
    if scale == 1.0:
        return eta
    if scale <= 0:
        raise ValueError("Detector thickness scale must be positive.")
    return 1.0 - np.power(1.0 - eta, scale)
