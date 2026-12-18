"""Semi-empirical diagnostic X-ray tube spectrum.

The continuum follows Kramers' thin-target form, Φ(E) ∝ Z (Emax − E) / E,
multiplied by Beer–Lambert transmission through aluminum and copper filtration.
Tungsten K-characteristic lines are added when kVp is above the K-edge and are
filtered by the same added filtration.

This is not TASMIP, SpekPy, or a measured tube spectrum. It is a documented,
configurable approximation. A two-column CSV (energy_keV, relative_photons)
can replace it.

The returned photon weights are normalized to sum to 1 over bins. Absolute
fluence is applied later by the detector technique factors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cxrsim.physics.attenuation import DENSITIES_G_PER_CM3, mass_attenuation

# Tungsten K lines (keV) and relative intensities, normalized below.
_W_K_EDGE_KEV = 69.525
_W_LINES_KEV = (57.982, 59.318, 67.244)
_W_LINES_REL = (0.50, 0.28, 0.22)
_Z_TUNGSTEN = 74.0


@dataclass
class Spectrum:
    energies_keV: np.ndarray
    photons_per_bin: np.ndarray
    kvp: float
    mean_energy_keV: float
    description: str

    def __post_init__(self) -> None:
        self.energies_keV = np.asarray(self.energies_keV, dtype=np.float64)
        self.photons_per_bin = np.asarray(self.photons_per_bin, dtype=np.float64)
        total = float(self.photons_per_bin.sum())
        if total <= 0:
            raise ValueError("Spectrum contains no photons.")
        self.photons_per_bin = self.photons_per_bin / total
        self.mean_energy_keV = float(np.sum(self.energies_keV * self.photons_per_bin))


def filtration_transmission(
    energies_keV: np.ndarray,
    aluminum_mm: float,
    copper_mm: float,
) -> np.ndarray:
    """Transmission through Al and Cu filters. Thicknesses are mm."""
    energy = np.asarray(energies_keV, dtype=np.float64)
    trans = np.ones_like(energy)
    for material, thickness_mm, key in (
        ("aluminum", aluminum_mm, "aluminum"),
        ("copper", copper_mm, "copper"),
    ):
        if thickness_mm < 0:
            raise ValueError(f"{material} filtration cannot be negative.")
        if thickness_mm == 0:
            continue
        mu = mass_attenuation(material, energy) * DENSITIES_G_PER_CM3[key]
        thickness_cm = thickness_mm / 10.0
        trans *= np.exp(-mu * thickness_cm)
    return trans


def kramers_tungsten_spectrum(
    kvp: float,
    energy_min_keV: float = 15.0,
    bin_keV: float = 5.0,
    aluminum_mm: float = 2.5,
    copper_mm: float = 0.0,
    characteristic_fraction_at_120: float = 0.08,
) -> Spectrum:
    """Build a filtered tungsten spectrum on uniform energy bins.

    ``characteristic_fraction_at_120`` is the fraction of *filtered* photons
    that sit in the K lines at 120 kVp. It scales as ((kVp − K-edge)/(120 − K-edge))^1.6
    and is zero below the K-edge. The constant is a model parameter, not a
    measured tube yield.
    """
    if kvp <= energy_min_keV:
        raise ValueError("kVp must be above the minimum photon energy.")
    if bin_keV <= 0:
        raise ValueError("bin_keV must be positive.")
    if not 0 <= characteristic_fraction_at_120 < 0.5:
        raise ValueError("characteristic fraction must be in [0, 0.5).")

    edges = np.arange(energy_min_keV, kvp + 1e-6, bin_keV, dtype=np.float64)
    if edges[-1] < kvp:
        edges = np.append(edges, kvp)
    # Drop a trailing bin that would extend above kVp.
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    centers = centers[centers < kvp]
    widths = widths[: centers.size]

    continuum = _Z_TUNGSTEN * np.clip(kvp - centers, 0.0, None) / centers * widths
    trans = filtration_transmission(centers, aluminum_mm, copper_mm)
    continuum *= trans

    lines = np.zeros_like(continuum)
    if kvp > _W_K_EDGE_KEV and characteristic_fraction_at_120 > 0:
        rel = ((kvp - _W_K_EDGE_KEV) / (120.0 - _W_K_EDGE_KEV)) ** 1.6
        fraction = min(0.35, characteristic_fraction_at_120 * rel)
        cont_sum = float(continuum.sum())
        char_sum = cont_sum * fraction / max(1.0 - fraction, 1e-6)
        for energy, weight in zip(_W_LINES_KEV, _W_LINES_REL, strict=True):
            # Deposit the line in the nearest bin below kVp, then filter.
            if energy >= kvp:
                continue
            index = int(np.argmin(np.abs(centers - energy)))
            lines[index] += weight
        if lines.sum() > 0:
            line_trans = filtration_transmission(centers, aluminum_mm, copper_mm)
            lines *= line_trans
            lines *= char_sum / lines.sum()

    photons = continuum + lines
    photons[centers >= kvp] = 0.0
    description = (
        f"Kramers tungsten continuum + K lines, {kvp:.0f} kVp, "
        f"{aluminum_mm:.2f} mm Al + {copper_mm:.2f} mm Cu"
    )
    return Spectrum(centers, photons, float(kvp), 0.0, description)


def load_spectrum_csv(path: str | Path, kvp: float) -> Spectrum:
    """Load energy_keV, relative_photon columns. Photons at or above kVp are dropped.

    A leading ``#`` comment becomes the spectrum description. A text header row is ignored.
    """
    description = f"Tabulated spectrum {path}"
    rows: list[tuple[float, float]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            note = stripped[1:].strip()
            if note and description.startswith("Tabulated"):
                description = note
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    if not rows:
        raise ValueError("Spectrum CSV must have two columns: energy_keV, relative_photons.")
    data = np.asarray(rows, dtype=np.float64)
    energy = data[:, 0]
    weights = data[:, 1]
    keep = (energy > 0) & (energy < kvp) & (weights > 0)
    if not np.any(keep):
        raise ValueError("CSV spectrum has no positive weights below kVp.")
    return Spectrum(
        energy[keep],
        weights[keep],
        float(kvp),
        0.0,
        description,
    )


def build_spectrum(cfg: dict) -> Spectrum:
    spec = cfg.get("spectrum", cfg)
    csv_path = spec.get("csv_path")
    if csv_path:
        return load_spectrum_csv(csv_path, float(spec["kvp"]))
    return kramers_tungsten_spectrum(
        kvp=float(spec["kvp"]),
        energy_min_keV=float(spec.get("energy_min_keV", 15.0)),
        bin_keV=float(spec.get("bin_keV", 5.0)),
        aluminum_mm=float(spec.get("aluminum_mm", 2.5)),
        copper_mm=float(spec.get("copper_mm", 0.0)),
        characteristic_fraction_at_120=float(spec.get("characteristic_fraction_at_120", 0.08)),
    )
