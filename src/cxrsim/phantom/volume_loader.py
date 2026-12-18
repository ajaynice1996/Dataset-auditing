"""Load a NIfTI, NRRD, or MetaImage volume as a phantom.

Two interpretations are supported.

``hu``
    The voxel values are CT Hounsfield units. They are converted with a
    piecewise material rule and a water-referenced density
    ρ = clip((HU + 1000) / 1000). This is not a stoichiometric HU-to-material
    calibration (Schneider). CT numbers already contain the CT scanner's beam
    hardening, so the mapping is an approximation.

``labels``
    Integer labels are mapped through ``phantom.label_materials``.

Large volumes can be subsampled with ``phantom.downsample``.
``phantom.scale_xyz`` multiplies the voxel spacing, which changes adult body
size without changing the CT's anatomy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cxrsim.phantom.volume import PhantomVolume
from cxrsim.physics.attenuation import DENSITIES_G_PER_CM3, MATERIAL_NAMES

_NAME_TO_INDEX = {name: index for index, name in enumerate(MATERIAL_NAMES)}


def hu_to_partial_density(hu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classify a HU volume into partial densities and a label volume."""
    hu = np.asarray(hu, dtype=np.float32)
    labels = np.zeros(hu.shape, dtype=np.uint8)
    partial = np.zeros((len(MATERIAL_NAMES),) + hu.shape, dtype=np.float32)
    density = np.clip((hu + 1000.0) / 1000.0, 0.0, 3.0)

    air = hu <= -950
    lung = (hu > -950) & (hu <= -200)
    adipose = (hu > -200) & (hu <= -30)
    soft = (hu > -30) & (hu < 150)
    bone = hu >= 150

    labels[air] = _NAME_TO_INDEX["air"]
    labels[lung] = _NAME_TO_INDEX["lung"]
    labels[adipose] = _NAME_TO_INDEX["adipose"]
    labels[soft] = _NAME_TO_INDEX["soft_tissue"]
    labels[bone] = _NAME_TO_INDEX["cortical_bone"]

    partial[_NAME_TO_INDEX["air"], air] = DENSITIES_G_PER_CM3["air"]
    partial[_NAME_TO_INDEX["lung"], lung] = np.clip(density[lung], 0.05, 0.80)
    partial[_NAME_TO_INDEX["adipose"], adipose] = np.clip(density[adipose], 0.85, 1.00)
    partial[_NAME_TO_INDEX["soft_tissue"], soft] = np.clip(density[soft], 0.95, 1.20)
    partial[_NAME_TO_INDEX["cortical_bone"], bone] = np.clip(density[bone], 1.10, 1.92)
    return partial, labels


def labels_to_partial_density(labels: np.ndarray, label_materials: dict) -> tuple[np.ndarray, np.ndarray]:
    """Map integer labels to pure materials at their reference densities."""
    labels = np.asarray(labels)
    out_labels = np.zeros(labels.shape, dtype=np.uint8)
    partial = np.zeros((len(MATERIAL_NAMES),) + labels.shape, dtype=np.float32)
    # Unlisted labels stay air so the volume is not an empty μ=0 hole.
    partial[_NAME_TO_INDEX["air"]] = DENSITIES_G_PER_CM3["air"]
    for key, name in label_materials.items():
        if name not in _NAME_TO_INDEX:
            raise KeyError(f"Unknown material {name!r} for label {key}.")
        mask = labels == int(key)
        index = _NAME_TO_INDEX[name]
        partial[:, mask] = 0.0
        density_name = "soft_tissue" if name == "soft_tissue" else name
        if name == "cortical_bone":
            density_name = "bone_cortical"
        partial[index, mask] = DENSITIES_G_PER_CM3[density_name]
        out_labels[mask] = index
    return partial, out_labels


def _as_xyz_triple(value, name: str) -> tuple[float, float, float] | tuple[int, int, int]:
    if isinstance(value, (int, float)):
        return (value, value, value)
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(value)
    raise ValueError(f"{name} must be a number or a length-3 [x, y, z] list.")


def _orient_ct_array(array: np.ndarray, flip_xyz: tuple[bool, bool, bool]) -> np.ndarray:
    """Apply an extra flip after anatomical orientation.

    ``array`` is (z, y, x). ``flip_xyz`` is (x, y, z).
    """
    oriented = array
    for xyz_index, array_axis in ((0, 2), (1, 1), (2, 0)):
        if flip_xyz[xyz_index]:
            oriented = np.flip(oriented, axis=array_axis)
    return np.ascontiguousarray(oriented)


def orient_to_patient_axes(
    array_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    direction: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Permute a SimpleITK array into +x patient left, +y anterior, +z superior.

    ``direction`` is the 3×3 row-major LPS direction matrix. Its columns are
    the physical directions of the x, y, and z index axes. Nearest-axis
    assignment handles RAI/LPS/RAS headers. Oblique acquisitions are snapped
    to the nearest patient axis.
    """
    matrix = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    # SimpleITK array axis order is (z, y, x), so sitk axis i lives on numpy axis (2, 1, 0)[i].
    numpy_axis_of_sitk = (2, 1, 0)
    targets = (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )
    used: set[int] = set()
    source_numpy = [0, 0, 0]
    flips = [False, False, False]
    for out_numpy, target in ((2, targets[0]), (1, targets[1]), (0, targets[2])):
        best_sitk = 0
        best_abs = -1.0
        best_dot = 0.0
        for sitk_axis in range(3):
            if sitk_axis in used:
                continue
            dot = float(np.dot(matrix[:, sitk_axis], target))
            if abs(dot) > best_abs:
                best_abs = abs(dot)
                best_dot = dot
                best_sitk = sitk_axis
        used.add(best_sitk)
        source_numpy[out_numpy] = numpy_axis_of_sitk[best_sitk]
        flips[out_numpy] = best_dot < 0
    oriented = np.transpose(array_zyx, axes=tuple(source_numpy))
    for axis, do_flip in enumerate(flips):
        if do_flip:
            oriented = np.flip(oriented, axis=axis)
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    new_spacing_zyx = tuple(spacing_zyx[source_numpy[axis]] for axis in range(3))
    new_spacing_xyz = (new_spacing_zyx[2], new_spacing_zyx[1], new_spacing_zyx[0])
    return np.ascontiguousarray(oriented), (float(new_spacing_xyz[0]), float(new_spacing_xyz[1]), float(new_spacing_xyz[2]))


def _center_origin(labels: np.ndarray, spacing_xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """Place the centroid of non-air voxels at the isocenter."""
    body = labels != 0
    if not np.any(body):
        body = np.ones(labels.shape, dtype=bool)
    zz, yy, xx = np.nonzero(body)
    center_index = (float(xx.mean()), float(yy.mean()), float(zz.mean()))
    return tuple(-center_index[axis] * spacing_xyz[axis] for axis in range(3))


def load_volume_phantom(cfg: dict) -> PhantomVolume:
    path = cfg.get("phantom", {}).get("volume_path")
    if not path:
        raise ValueError("phantom.volume_path is required when phantom.source is 'volume'.")
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError("SimpleITK is required to load NIfTI, NRRD, or MetaImage volumes.") from exc

    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    spacing_xyz = tuple(float(v) for v in image.GetSpacing())
    phantom_cfg = cfg.get("phantom", {})
    direction = np.array(image.GetDirection(), dtype=np.float64)
    array, spacing_xyz = orient_to_patient_axes(array, spacing_xyz, direction)
    flip_xyz = tuple(bool(v) for v in _as_xyz_triple(phantom_cfg.get("flip_xyz", [False, False, False]), "flip_xyz"))
    array = _orient_ct_array(array, flip_xyz)
    downsample = _as_xyz_triple(phantom_cfg.get("downsample", 1), "downsample")
    downsample = tuple(max(1, int(v)) for v in downsample)
    if downsample != (1, 1, 1):
        dx, dy, dz = downsample
        array = array[::dz, ::dy, ::dx]
        spacing_xyz = tuple(spacing_xyz[axis] * downsample[axis] for axis in range(3))
    scale = tuple(float(v) for v in _as_xyz_triple(phantom_cfg.get("scale_xyz", [1.0, 1.0, 1.0]), "scale_xyz"))
    if any(axis <= 0 for axis in scale):
        raise ValueError("phantom.scale_xyz values must be positive.")
    spacing_xyz = tuple(spacing_xyz[axis] * scale[axis] for axis in range(3))
    shape_xyz = (array.shape[2], array.shape[1], array.shape[0])
    origin_xyz = tuple(-0.5 * (shape_xyz[axis] - 1) * spacing_xyz[axis] for axis in range(3))

    kind = str(cfg.get("phantom", {}).get("volume_kind", "hu")).lower()
    if kind == "hu":
        partial, labels = hu_to_partial_density(array)
        realism = "ct_hu_piecewise"
        description = (
            f"CT-derived phantom from {path}. Piecewise HU classification "
            "(air / lung / adipose / soft tissue / bone) with density "
            "(HU+1000)/1000, the threshold fallback described by DeepDRR when "
            "its material-segmentation network is not used. Not a stoichiometric "
            "calibration, and not the CUDA DeepDRR projector. "
            f"Body scale (x, y, z) = ({scale[0]:.3f}, {scale[1]:.3f}, {scale[2]:.3f}) "
            "relative to the source CT."
        )
    elif kind == "labels":
        mapping = cfg.get("phantom", {}).get("label_materials", {})
        partial, labels = labels_to_partial_density(array, mapping)
        realism = "labeled_volume"
        description = f"Label-volume phantom from {path}. Materials follow phantom.label_materials."
    else:
        raise ValueError("phantom.volume_kind must be 'hu' or 'labels'.")

    if bool(phantom_cfg.get("center_on_body", False)):
        origin_xyz = _center_origin(labels, spacing_xyz)

    return PhantomVolume(
        partial_density=partial,
        labels=labels,
        spacing_mm=spacing_xyz,
        origin_mm=tuple(float(v) for v in origin_xyz),
        realism=realism,
        description=description,
    )


def phantom_from_config(cfg: dict) -> PhantomVolume:
    source = str(cfg.get("phantom", {}).get("source", "analytical")).lower()
    if source == "analytical":
        from cxrsim.phantom.analytical import build_analytical_phantom

        return build_analytical_phantom(cfg)
    if source == "volume":
        return load_volume_phantom(cfg)
    raise ValueError("phantom.source must be 'analytical' or 'volume'.")


def save_labels_nifti(phantom: PhantomVolume, path: str | Path) -> bool:
    """Write the label volume if SimpleITK is installed. Returns False otherwise."""
    try:
        import SimpleITK as sitk
    except ImportError:
        return False
    image = sitk.GetImageFromArray(phantom.labels.astype(np.uint8))
    image.SetSpacing(tuple(float(v) for v in phantom.spacing_mm))
    image.SetOrigin(tuple(float(v) for v in phantom.origin_mm))
    sitk.WriteImage(image, str(path))
    return True
