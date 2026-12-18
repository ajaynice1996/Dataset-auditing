"""Simplified analytical thoracic phantom.

Schematic ellipsoids and tubes. Not a clinical anatomical model.
Coordinates: +x patient left, +y anterior, +z superior, millimeters.
"""

from __future__ import annotations

import numpy as np

from cxrsim.phantom.volume import PhantomVolume
from cxrsim.physics.attenuation import DENSITIES_G_PER_CM3, MATERIAL_NAMES

AIR, ADIPOSE, SOFT, LUNG, BLOOD, LIVER, BONE = range(7)

_PURE_DENSITY = {
    AIR: DENSITIES_G_PER_CM3["air"],
    ADIPOSE: DENSITIES_G_PER_CM3["adipose"],
    SOFT: DENSITIES_G_PER_CM3["soft_tissue"],
    LUNG: DENSITIES_G_PER_CM3["lung"],
    BLOOD: DENSITIES_G_PER_CM3["blood"],
    LIVER: DENSITIES_G_PER_CM3["liver"],
    BONE: DENSITIES_G_PER_CM3["bone_cortical"],
}


def _anatomy(cfg: dict) -> dict:
    defaults = {
        "body_rx_mm": 155.0,
        "body_ry_mm": 100.0,
        "body_hz_mm": 175.0,
        "fat_scale_x": 0.86,
        "fat_scale_y": 0.84,
        "right_lung_center_mm": [-72.0, 2.0, 28.0],
        "right_lung_radii_mm": [82.0, 74.0, 118.0],
        "left_lung_center_mm": [78.0, 6.0, 42.0],
        "left_lung_radii_mm": [68.0, 68.0, 104.0],
        "heart_center_mm": [42.0, 24.0, -18.0],
        "heart_radii_mm": [60.0, 48.0, 58.0],
        "diaphragm_apex_z_mm": -55.0,
        "diaphragm_height_mm": 78.0,
        "diaphragm_rx_mm": 150.0,
        "diaphragm_ry_mm": 130.0,
        "diaphragm_right_slope": 0.12,
        "rib_pairs": 10,
        "rib_radius_mm": 6.0,
        "rib_bone_fraction": 0.80,
        "spine_bone_fraction_min": 0.25,
        "spine_bone_fraction_max": 0.62,
        "include_scapulae": False,
        "nodule_enabled": False,
        "nodule_center_mm": [-78.0, 0.0, 85.0],
        "nodule_radius_mm": 8.0,
    }
    user = cfg.get("phantom", {}).get("anatomy", {}) or {}
    defaults.update(user)
    return defaults


def _mesh(shape_xyz, spacing_mm):
    nx, ny, nz = shape_xyz
    sx, sy, sz = spacing_mm
    origin = (
        -0.5 * (nx - 1) * sx,
        -0.5 * (ny - 1) * sy,
        -0.5 * (nz - 1) * sz,
    )
    xs = origin[0] + np.arange(nx, dtype=np.float32) * sx
    ys = origin[1] + np.arange(ny, dtype=np.float32) * sy
    zs = origin[2] + np.arange(nz, dtype=np.float32) * sz
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    return origin, xx, yy, zz


def _inside_ellipsoid(xx, yy, zz, center, radii) -> np.ndarray:
    cx, cy, cz = center
    rx, ry, rz = radii
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2 <= 1.0


def _paint_tube(labels, bone_mix, polyline, radius, fraction, spacing, origin) -> None:
    nz, ny, nx = labels.shape
    mins = polyline.min(axis=0) - radius
    maxs = polyline.max(axis=0) + radius
    bounds = []
    for axis, n in enumerate((nx, ny, nz)):
        i0 = max(0, int(np.floor((mins[axis] - origin[axis]) / spacing[axis])))
        i1 = min(n, int(np.ceil((maxs[axis] - origin[axis]) / spacing[axis])) + 1)
        bounds.append((i0, i1))
    (x0, x1), (y0, y1), (z0, z1) = bounds
    if x0 >= x1 or y0 >= y1 or z0 >= z1:
        return
    xs = origin[0] + np.arange(x0, x1, dtype=np.float32) * spacing[0]
    ys = origin[1] + np.arange(y0, y1, dtype=np.float32) * spacing[1]
    zs = origin[2] + np.arange(z0, z1, dtype=np.float32) * spacing[2]
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    poly = np.asarray(polyline, dtype=np.float32)
    nearest = np.full(pts.shape[0], np.inf, dtype=np.float32)
    for start in range(0, len(poly), 32):
        segment = poly[start : start + 32]
        delta = pts[:, None, :] - segment[None, :, :]
        dist2 = np.einsum("kci,kci->kc", delta, delta).min(axis=1)
        nearest = np.minimum(nearest, dist2)
    hit = nearest <= (radius * radius)
    if not np.any(hit):
        return
    mask = hit.reshape(zz.shape)
    slab = labels[z0:z1, y0:y1, x0:x1]
    mix = bone_mix[z0:z1, y0:y1, x0:x1]
    slab[mask] = BONE
    mix[mask] = np.maximum(mix[mask], np.float32(fraction))


def _rib_polyline(side: float, index: int, n: int = 90) -> np.ndarray:
    """Posterior end high and lateral end lower, so the projection is not a closed ring."""
    phi_max = 2.50 + 0.035 * index
    phi = np.linspace(0.20, phi_max, n)
    z0 = 152.0 - index * 22.0
    drop = 42.0 + index * 8.0
    x = side * 116.0 * np.sin(phi)
    y = -66.0 + 60.0 * (1.0 - np.cos(phi))
    progress = (phi - phi[0]) / (phi[-1] - phi[0])
    z = z0 - drop * np.power(progress, 1.05)
    return np.stack([x, y, z], axis=1)


def _clavicle_polyline(side: float, n: int = 60) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    x = side * (18.0 + 112.0 * t)
    y = 62.0 - 78.0 * t
    z = 148.0 + 16.0 * np.sin(np.pi * t)
    return np.stack([x, y, z], axis=1)


def build_analytical_phantom(cfg: dict) -> PhantomVolume:
    """Rasterize the schematic thorax described by ``cfg['phantom']``."""
    phantom_cfg = cfg.get("phantom", {})
    shape = tuple(int(v) for v in phantom_cfg.get("shape_xyz", [120, 72, 128]))
    spacing_list = phantom_cfg.get("spacing_mm", [3.2, 3.2, 3.2])
    if isinstance(spacing_list, (int, float)):
        spacing = (float(spacing_list),) * 3
    else:
        spacing = tuple(float(v) for v in spacing_list)
    anatomy = _anatomy(cfg)
    origin, xx, yy, zz = _mesh(shape, spacing)

    labels = np.full(zz.shape, AIR, dtype=np.uint8)
    bone_mix = np.zeros(zz.shape, dtype=np.float32)

    rx = float(anatomy["body_rx_mm"])
    ry = float(anatomy["body_ry_mm"])
    hz = float(anatomy["body_hz_mm"])
    outer = (xx / rx) ** 2 + (yy / ry) ** 2 <= 1.0
    outer &= np.abs(zz) <= hz
    inner = (xx / (anatomy["fat_scale_x"] * rx)) ** 2 + (yy / (anatomy["fat_scale_y"] * ry)) ** 2 <= 1.0
    inner &= np.abs(zz) <= (hz - 6.0)
    labels[outer] = SOFT
    labels[outer & ~inner] = ADIPOSE

    right_lung = _inside_ellipsoid(
        xx, yy, zz, anatomy["right_lung_center_mm"], anatomy["right_lung_radii_mm"]
    )
    left_lung = _inside_ellipsoid(
        xx, yy, zz, anatomy["left_lung_center_mm"], anatomy["left_lung_radii_mm"]
    )
    labels[inner & (right_lung | left_lung)] = LUNG

    for center, radii in (
        ((-28.0, 0.0, 20.0), (16.0, 16.0, 26.0)),
        ((30.0, 0.0, 28.0), (15.0, 15.0, 24.0)),
    ):
        labels[_inside_ellipsoid(xx, yy, zz, center, radii) & outer] = SOFT
    aorta = _inside_ellipsoid(xx, yy, zz, (24.0, -8.0, 88.0), (16.0, 16.0, 30.0))
    labels[aorta & outer] = BLOOD

    mediastinum = (np.abs(xx) < (26.0 + 0.04 * np.clip(zz, 0, None))) & (np.abs(yy) < 55.0) & (zz > -10.0)
    lung_or_air = (labels == LUNG) | (labels == AIR)
    labels[mediastinum & outer & lung_or_air] = SOFT

    heart = _inside_ellipsoid(xx, yy, zz, anatomy["heart_center_mm"], anatomy["heart_radii_mm"])
    labels[heart & outer] = BLOOD

    z_dome = (
        float(anatomy["diaphragm_apex_z_mm"])
        + float(anatomy["diaphragm_height_mm"])
        * (1.0 - (xx / anatomy["diaphragm_rx_mm"]) ** 2 - (yy / anatomy["diaphragm_ry_mm"]) ** 2)
        - float(anatomy["diaphragm_right_slope"]) * xx
    )
    abdomen = outer & (zz < z_dome) & (zz > -hz)
    labels[abdomen & (xx < 12.0)] = LIVER
    labels[abdomen & (xx >= 12.0)] = SOFT
    bubble = _inside_ellipsoid(xx, yy, zz, (62.0, 8.0, -95.0), (34.0, 28.0, 24.0))
    labels[bubble & abdomen] = AIR

    trachea = (xx**2 + (yy + 8.0) ** 2 <= 8.0**2) & (zz > 45.0) & (zz < hz - 8.0) & outer
    labels[trachea] = AIR

    spine = ((xx / 16.0) ** 2 + ((yy + 72.0) / 22.0) ** 2 <= 1.0) & (np.abs(zz) < hz - 8.0) & outer
    vertebral = 0.5 + 0.5 * np.cos(2.0 * np.pi * zz / 23.0)
    lo = float(anatomy["spine_bone_fraction_min"])
    hi = float(anatomy["spine_bone_fraction_max"])
    fraction = lo + (hi - lo) * vertebral
    labels[spine] = BONE
    bone_mix[spine] = fraction[spine]

    sternum = (np.abs(xx) <= 13.0) & (yy >= 52.0) & (yy <= 82.0) & (zz >= -15.0) & (zz <= 145.0) & outer
    labels[sternum] = BONE
    bone_mix[sternum] = np.maximum(bone_mix[sternum], np.float32(0.55))

    rib_radius = float(anatomy["rib_radius_mm"])
    rib_fraction = float(anatomy["rib_bone_fraction"])
    for index in range(int(anatomy["rib_pairs"])):
        for side in (-1.0, 1.0):
            _paint_tube(
                labels,
                bone_mix,
                _rib_polyline(side, index),
                rib_radius,
                rib_fraction,
                spacing,
                origin,
            )
    for side in (-1.0, 1.0):
        _paint_tube(labels, bone_mix, _clavicle_polyline(side), 7.5, 0.75, spacing, origin)

    if anatomy.get("include_scapulae"):
        for side in (-1.0, 1.0):
            scapula = _inside_ellipsoid(xx, yy, zz, (side * 125.0, -78.0, 30.0), (40.0, 10.0, 75.0))
            hit = scapula & outer
            labels[hit] = BONE
            bone_mix[hit] = np.maximum(bone_mix[hit], np.float32(0.55))

    if anatomy.get("nodule_enabled"):
        nodule = _inside_ellipsoid(
            xx,
            yy,
            zz,
            anatomy["nodule_center_mm"],
            [float(anatomy["nodule_radius_mm"])] * 3,
        )
        labels[nodule & (labels == LUNG)] = SOFT

    partial = np.zeros((len(MATERIAL_NAMES),) + labels.shape, dtype=np.float32)
    mixed = bone_mix > 0
    for material, density in _PURE_DENSITY.items():
        mask = (labels == material) & ~mixed
        partial[material, mask] = density
    partial[BONE, mixed] = bone_mix[mixed] * _PURE_DENSITY[BONE]
    partial[SOFT, mixed] = (1.0 - bone_mix[mixed]) * _PURE_DENSITY[SOFT]

    description = (
        "SIMPLIFIED ANALYTICAL PHANTOM. Ellipsoidal lungs, heart, liver, "
        "diaphragm, spine, ribs, and clavicles with ICRU-style densities. "
        "Not a clinical anatomical model and not derived from a patient CT."
    )
    return PhantomVolume(
        partial_density=partial,
        labels=labels,
        spacing_mm=spacing,
        origin_mm=origin,
        realism="simplified_analytical",
        description=description,
        material_names=MATERIAL_NAMES,
    )
