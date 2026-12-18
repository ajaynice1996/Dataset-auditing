"""Source, detector, and patient-rotation geometry.

Coordinate system, millimeters, fixed to the beam when rotation is zero:

- +x : patient left
- +y : anterior
- +z : superior

The volume isocenter is the origin. Returned images are flipped so that row 0
is superior. Column 0 is the patient's right, which matches the usual
radiologic display (patient right on the viewer's left) for both PA and AP.

PA: source is posterior, detector is anterior, photons travel +y.
AP: source is anterior, detector is posterior, photons travel −y.
Magnification of the heart is therefore larger for AP than for PA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AcquisitionGeometry:
    projection: str
    sid_mm: float
    sod_mm: float
    detector_nu: int
    detector_nv: int
    pixel_spacing_u_mm: float
    pixel_spacing_v_mm: float
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    central_ray_offset_u_mm: float = 0.0
    central_ray_offset_v_mm: float = 0.0

    def __post_init__(self) -> None:
        projection = self.projection.upper()
        if projection not in {"PA", "AP"}:
            raise ValueError("projection must be PA or AP.")
        self.projection = projection
        if self.sid_mm <= self.sod_mm:
            raise ValueError("SID must be greater than source-to-isocenter distance.")
        if min(self.detector_nu, self.detector_nv) < 2:
            raise ValueError("Detector must have at least 2 pixels on each axis.")
        if min(self.pixel_spacing_u_mm, self.pixel_spacing_v_mm) <= 0:
            raise ValueError("Pixel spacing must be positive.")

    @property
    def detector_y_mm(self) -> float:
        if self.projection == "PA":
            return -self.sod_mm + self.sid_mm
        return self.sod_mm - self.sid_mm

    @property
    def source_xyz_mm(self) -> np.ndarray:
        y = -self.sod_mm if self.projection == "PA" else self.sod_mm
        return np.array([0.0, y, 0.0], dtype=np.float64)


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Patient rotation R = Rz(yaw) @ Rx(pitch) @ Ry(roll).

    The projector samples the phantom at Rᵀ p, which is the material a fixed
    beam ray sees after the patient has been rotated by R.
    """
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    return rz @ rx @ ry


def detector_points(geometry: AcquisitionGeometry) -> np.ndarray:
    """Pixel-center coordinates in beam space, shape (nv, nu, 3), before display flip.

    Index [0, 0] is the inferior-most, patient-right corner (negative v, negative u).
    """
    nu, nv = geometry.detector_nu, geometry.detector_nv
    u = (np.arange(nu) - 0.5 * (nu - 1)) * geometry.pixel_spacing_u_mm
    v = (np.arange(nv) - 0.5 * (nv - 1)) * geometry.pixel_spacing_v_mm
    u = u + geometry.central_ray_offset_u_mm
    v = v + geometry.central_ray_offset_v_mm
    uu, vv = np.meshgrid(u, v, indexing="xy")
    points = np.zeros((nv, nu, 3), dtype=np.float64)
    points[..., 0] = uu
    points[..., 1] = geometry.detector_y_mm
    points[..., 2] = vv
    return points


def geometry_from_config(cfg: dict, overrides: dict | None = None) -> AcquisitionGeometry:
    det = cfg["detector"]
    geo = cfg["geometry"]
    spacing = det["pixel_spacing_mm"]
    if isinstance(spacing, (int, float)):
        spacing = (float(spacing), float(spacing))
    size = det["size_uv"]
    values = dict(
        projection=str(geo.get("projection", "PA")),
        sid_mm=float(geo["sid_mm"]),
        sod_mm=float(geo["sod_mm"]),
        detector_nu=int(size[0]),
        detector_nv=int(size[1]),
        pixel_spacing_u_mm=float(spacing[0]),
        pixel_spacing_v_mm=float(spacing[1]),
        yaw_deg=float(geo.get("yaw_deg", 0.0)),
        pitch_deg=float(geo.get("pitch_deg", 0.0)),
        roll_deg=float(geo.get("roll_deg", 0.0)),
        central_ray_offset_u_mm=float(geo.get("central_ray_offset_mm", [0.0, 0.0])[0]),
        central_ray_offset_v_mm=float(geo.get("central_ray_offset_mm", [0.0, 0.0])[1]),
    )
    if overrides:
        values.update(overrides)
    return AcquisitionGeometry(**values)
