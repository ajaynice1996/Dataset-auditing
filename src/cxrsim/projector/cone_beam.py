"""Ray-driven cone-beam integrator.

For each detector pixel the ray from the source through the pixel center is
intersected with the volume AABB and sampled with the midpoint rule. Partial
densities are trilinearly interpolated with ``torch.nn.functional.grid_sample``.

The line integral of a ones-volume estimates the chord length. Partial-density
integrals are scaled to that geometric chord so that a uniform step size does
not systematically shorten the path. The scale is detached from autograd; the
sampled densities themselves remain differentiable.

Returned images use display orientation: row 0 is superior, column 0 is the
patient's right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cxrsim.projector.geometry import (
    AcquisitionGeometry,
    detector_points,
    rotation_matrix,
)


@dataclass
class PathIntegrals:
    """Integrated partial density in g/cm², display orientation (materials, v, u)."""

    mass_thickness: np.ndarray
    chord_cm: np.ndarray
    ray_length_mm: np.ndarray
    step_mm: float
    n_steps: int


def _as_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def ray_aabb_t(
    source: torch.Tensor,
    directions: torch.Tensor,
    bmin: torch.Tensor,
    bmax: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Entry and exit parameters for x = source + t * direction. Direction is unitless.

    ``t`` has the same length unit as ``source`` when ``directions`` is a unit vector.
    """
    n = directions.shape[0]
    tmin = torch.full((n,), -torch.inf, device=directions.device, dtype=directions.dtype)
    tmax = torch.full((n,), torch.inf, device=directions.device, dtype=directions.dtype)
    valid = torch.ones(n, dtype=torch.bool, device=directions.device)
    for axis in range(3):
        component = directions[:, axis]
        origin = source[axis]
        parallel = component.abs() < 1e-8
        outside = parallel & ((origin < bmin[axis]) | (origin > bmax[axis]))
        valid = valid & ~outside
        safe = torch.where(parallel, torch.ones_like(component), component)
        ta = (bmin[axis] - origin) / safe
        tb = (bmax[axis] - origin) / safe
        t1 = torch.minimum(ta, tb)
        t2 = torch.maximum(ta, tb)
        t1 = torch.where(parallel, torch.full_like(t1, -torch.inf), t1)
        t2 = torch.where(parallel, torch.full_like(t2, torch.inf), t2)
        tmin = torch.maximum(tmin, t1)
        tmax = torch.minimum(tmax, t2)
    hit = valid & torch.isfinite(tmin) & torch.isfinite(tmax) & (tmax >= tmin) & (tmax > 0)
    tmin = torch.clamp(tmin, min=0.0)
    return tmin, tmax, hit


def integrate_maps(
    maps: torch.Tensor,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    source_xyz_mm: np.ndarray,
    points_xyz_mm: np.ndarray,
    step_mm: float,
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Integrate ``maps`` along cone-beam rays.

    Parameters
    ----------
    maps:
        Tensor (C, Z, Y, X). The last channel, if the caller appended it, is
        not special here — every channel is integrated the same way.
    points_xyz_mm:
        (N, 3) detector points in the same frame as ``source_xyz_mm``.

    Returns
    -------
    integrals:
        (N, C) in map-units × cm.
    chord_cm:
        (N,) geometric chord length inside the volume AABB.
    ray_length_mm:
        (N,) source-to-pixel distance.
    n_steps:
        Largest sample count used for any batch.
    """
    if maps.ndim != 4:
        raise ValueError("maps must have shape (C, Z, Y, X).")
    if step_mm <= 0:
        raise ValueError("step_mm must be positive.")

    device = maps.device
    dtype = maps.dtype
    channels, nz, ny, nx = maps.shape
    spacing = torch.tensor(spacing_mm, device=device, dtype=dtype)
    origin = torch.tensor(origin_mm, device=device, dtype=dtype)
    shape = torch.tensor([nx, ny, nz], device=device, dtype=dtype)
    bmin = origin - 0.5 * spacing
    bmax = origin + (shape - 0.5) * spacing

    source = torch.tensor(source_xyz_mm, device=device, dtype=dtype)
    points = torch.tensor(np.ascontiguousarray(points_xyz_mm), device=device, dtype=dtype)
    directions = points - source.unsqueeze(0)
    ray_length = torch.linalg.norm(directions, dim=-1)
    unit = directions / ray_length.clamp(min=1e-6).unsqueeze(-1)

    n = points.shape[0]
    # Lists rather than in-place writes so the integral stays in the autograd graph.
    integral_parts: list[torch.Tensor] = []
    chord_parts: list[torch.Tensor] = []

    # align_corners=True: voxel center 0 maps to -1 and center n-1 maps to +1.
    denom = (shape - 1).clamp(min=1)
    vol = maps.unsqueeze(0)
    max_steps_used = 1

    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        dirs = unit[start:stop]
        t_enter, t_exit, hit = ray_aabb_t(source, dirs, bmin, bmax)
        chord_mm = torch.where(hit, t_exit - t_enter, torch.zeros_like(t_enter))
        chord_parts.append(chord_mm * 0.1)
        longest = float(chord_mm.detach().max().item()) if chord_mm.numel() else 0.0
        n_steps = max(4, int(np.ceil(longest / step_mm)))
        max_steps_used = max(max_steps_used, n_steps)

        fraction = (torch.arange(n_steps, device=device, dtype=dtype) + 0.5) / n_steps
        t = t_enter[:, None] + chord_mm[:, None] * fraction[None, :]
        samples = source.view(1, 1, 3) + t[:, :, None] * dirs[:, None, :]
        index = (samples - origin.view(1, 1, 3)) / spacing.view(1, 1, 3)
        norm = 2.0 * index / denom.view(1, 1, 3) - 1.0
        grid = norm.view(1, stop - start, n_steps, 1, 3)
        sampled = F.grid_sample(
            vol,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        values = sampled[0, :, :, :, 0].permute(1, 2, 0)
        dl_cm = (chord_mm / n_steps * 0.1).view(-1, 1, 1)
        piece = torch.where(hit.view(-1, 1, 1), values * dl_cm, torch.zeros_like(values))
        integral_parts.append(piece.sum(dim=1))

    if not integral_parts:
        integrals = torch.zeros((n, channels), device=device, dtype=dtype)
        chord_cm = torch.zeros(n, device=device, dtype=dtype)
    else:
        integrals = torch.cat(integral_parts, dim=0)
        chord_cm = torch.cat(chord_parts, dim=0)
    return integrals, chord_cm, ray_length, max_steps_used


def project_mass_thickness(
    partial_density: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    geometry: AcquisitionGeometry,
    step_mm: float,
    batch_size: int = 4096,
    device: str = "cpu",
    enable_grad: bool = False,
) -> PathIntegrals:
    """Project a partial-density volume to mass thickness (g/cm²).

    A final channel of ones is integrated only to estimate chord length. Mass
    thickness is multiplied by chord / ones_integral so the material fractions
    are preserved while the geometric path length is exact.
    """
    torch_device = _as_device(device)
    density = torch.tensor(np.ascontiguousarray(partial_density), dtype=torch.float32, device=torch_device)
    ones = torch.ones((1, *density.shape[1:]), dtype=torch.float32, device=torch_device)
    maps = torch.cat([density, ones], dim=0)

    points = detector_points(geometry)
    nv, nu, _ = points.shape
    flat = points.reshape(-1, 3)
    source = geometry.source_xyz_mm.copy()
    rotation = rotation_matrix(geometry.yaw_deg, geometry.pitch_deg, geometry.roll_deg)
    if not np.allclose(rotation, np.eye(3)):
        # Sample the unrotated phantom along rays expressed in the patient frame.
        inverse = rotation.T
        flat = flat @ inverse.T
        source = inverse @ source

    context = torch.enable_grad() if enable_grad else torch.no_grad()
    with context:
        integrals, chord_cm, ray_length, n_steps = integrate_maps(
            maps,
            spacing_mm,
            origin_mm,
            source,
            flat,
            step_mm=step_mm,
            batch_size=batch_size,
        )
        mass = integrals[:, :-1]
        ones_cm = integrals[:, -1]
        scale = torch.ones_like(ones_cm)
        reliable = ones_cm > 1e-4
        scale = torch.where(reliable, chord_cm / ones_cm.clamp(min=1e-6), scale)
        # Keep the correction from dominating autograd or hiding a bad sample.
        scale = scale.clamp(0.25, 4.0).detach()
        mass = mass * scale.unsqueeze(-1)

    mass_np = mass.detach().cpu().numpy().astype(np.float32)
    chord_np = chord_cm.detach().cpu().numpy().astype(np.float32)
    length_np = ray_length.detach().cpu().numpy().astype(np.float32)

    def to_image(values: np.ndarray) -> np.ndarray:
        image = values.reshape(nv, nu, -1) if values.ndim > 1 else values.reshape(nv, nu)
        return np.flip(image, axis=0).copy()

    mass_image = np.moveaxis(to_image(mass_np), -1, 0)
    return PathIntegrals(
        mass_thickness=mass_image,
        chord_cm=to_image(chord_np),
        ray_length_mm=to_image(length_np),
        step_mm=float(step_mm),
        n_steps=int(n_steps),
    )
