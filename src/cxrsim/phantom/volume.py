"""Shared phantom container.

partial_density has shape (materials, z, y, x) and units g/cm³. A voxel's
channels are partial densities of a volume mixture: sum_m (ρ_m / ρ_pure,m)
should be about 1 inside the volume, including the air channel outside the body.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cxrsim.physics.attenuation import MATERIAL_NAMES


@dataclass
class PhantomVolume:
    partial_density: np.ndarray
    labels: np.ndarray
    spacing_mm: tuple[float, float, float]
    origin_mm: tuple[float, float, float]
    realism: str
    description: str
    material_names: tuple[str, ...] = MATERIAL_NAMES

    def __post_init__(self) -> None:
        self.partial_density = np.asarray(self.partial_density, dtype=np.float32)
        self.labels = np.asarray(self.labels)
        if self.partial_density.ndim != 4:
            raise ValueError("partial_density must have shape (materials, z, y, x).")
        if self.partial_density.shape[0] != len(self.material_names):
            raise ValueError("Material axis does not match material_names.")
        if self.labels.shape != self.partial_density.shape[1:]:
            raise ValueError("Label volume shape does not match density volume.")
        if np.any(~np.isfinite(self.partial_density)):
            raise ValueError("Phantom density contains non-finite values.")

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.labels.shape)

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        nz, ny, nx = self.labels.shape
        return (nx, ny, nz)
