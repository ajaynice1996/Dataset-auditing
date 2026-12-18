"""Export SpekPy tungsten spectra used by the CT radiograph config.

SpekPy is not required to run a simulation. It is required only to refresh
``data/spectra/*.csv``. The simulator reads those files directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import spekpy as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spectra"
KVPS = (110, 115, 120, 125, 130)


def export(kvp: int) -> Path:
    spectrum = sp.Spek(kvp=kvp, th=12, dk=1)
    spectrum.filter("Al", 2.5)
    spectrum.filter("Cu", 0.1)
    energy, fluence = spectrum.get_spectrum(edges=False)
    energy = np.asarray(energy, dtype=np.float64)
    fluence = np.asarray(fluence, dtype=np.float64)
    keep = energy >= 20
    energy, fluence = energy[keep], fluence[keep]
    bin_id = np.floor((energy - 20.0) / 5.0).astype(int)
    rows = []
    for bin_index in range(int(bin_id.max()) + 1):
        mask = bin_id == bin_index
        if not np.any(mask):
            continue
        center = 20.0 + bin_index * 5.0 + 2.5
        total = float(fluence[mask].sum())
        if center < kvp and total > 0:
            rows.append((center, total))
    path = OUT / f"w{kvp}_al2.5_cu0.1.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            f"# SpekPy 2.5 tungsten, 12 deg anode, {kvp} kVp, 2.5 mm Al + 0.1 mm Cu, rebinned to 5 keV\n"
        )
        handle.write("energy_keV,relative_photons\n")
        for center, total in rows:
            handle.write(f"{center:.1f},{total:.8e}\n")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kvp in KVPS:
        print(export(kvp))


if __name__ == "__main__":
    main()
