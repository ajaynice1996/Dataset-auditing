"""Figures for the phantom, the radiograph, and artifact comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from cxrsim.phantom.volume import PhantomVolume

_LABEL_COLORS = np.array(
    [
        [0.05, 0.05, 0.05],
        [0.93, 0.82, 0.45],
        [0.86, 0.45, 0.42],
        [0.55, 0.78, 0.92],
        [0.75, 0.12, 0.16],
        [0.55, 0.18, 0.22],
        [0.96, 0.94, 0.88],
    ],
    dtype=np.float32,
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_phantom_slices(phantom: PhantomVolume, path: Path) -> None:
    labels = phantom.labels
    nz, ny, nx = labels.shape
    # Axial array is (y, x) with row 0 posterior. Flip so anterior is at the top.
    axial = np.flipud(labels[nz // 2])
    slices = (
        ("Axial (anterior at top)", axial, "x patient left →", "posterior at bottom"),
        ("Coronal (anterior at top of panel)", labels[:, ny // 2, :], "x patient left →", "z superior →"),
        ("Sagittal (anterior at right)", labels[:, :, nx // 2], "y anterior →", "z superior →"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (title, image, xlabel, ylabel) in zip(axes, slices, strict=True):
        color = _LABEL_COLORS[np.clip(image, 0, len(_LABEL_COLORS) - 1)]
        # Show superior at the top of coronal and sagittal panels.
        if image.shape[0] == nz and title != "Axial (viewed from above)":
            color = np.flipud(color)
        ax.imshow(color, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(phantom.description, fontsize=8)
    _save(fig, path)


def save_spectrum(energies: np.ndarray, weights: np.ndarray, description: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(energies, weights, width=max(1.0, float(np.median(np.diff(energies))) * 0.9) if energies.size > 1 else 1)
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Relative photons per bin")
    ax.set_title(description, fontsize=9)
    _save(fig, path)


def save_radiograph_panel(images: dict[str, np.ndarray], path: Path) -> None:
    """``images`` values are display-ready floats. Titles must state the convention."""
    names = list(images)
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 4.6))
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names, strict=True):
        ax.imshow(images[name], cmap="gray", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        "Bone-white images are windowed −ln(signal / open beam). "
        "The air-bright panel is transmitted signal, not the clinical display.",
        fontsize=8,
    )
    _save(fig, path)


def save_radiograph_png(image: np.ndarray, path: Path) -> None:
    """Write a display radiograph with no title, axes, or border."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(image, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)


def save_single(image: np.ndarray, path: Path, title: str, cmap: str = "gray") -> None:
    fig, ax = plt.subplots(figsize=(4.4, 5.2))
    if cmap == "gray":
        ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
    else:
        limit = float(np.percentile(np.abs(image), 99))
        limit = max(limit, 1e-6)
        ax.imshow(image, cmap=cmap, vmin=-limit, vmax=limit)
    if title:
        ax.set_title(title, fontsize=9)
    ax.axis("off")
    _save(fig, path)


def save_roi_overlay(image: np.ndarray, path: Path) -> dict[str, float]:
    """Draw the fixed fractional ROIs used for the lung-versus-mediastinum check."""
    nv, nu = image.shape
    rows = (int(0.32 * nv), int(0.62 * nv))
    regions = {
        "right_lung": (rows, (int(0.18 * nu), int(0.34 * nu))),
        "central": (rows, (int(0.42 * nu), int(0.58 * nu))),
        "left_lung": (rows, (int(0.66 * nu), int(0.82 * nu))),
    }
    means = {}
    fig, ax = plt.subplots(figsize=(4.6, 5.4))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    colors = {"right_lung": "cyan", "central": "orange", "left_lung": "lime"}
    for name, ((r0, r1), (c0, c1)) in regions.items():
        means[name] = float(image[r0:r1, c0:c1].mean())
        ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=colors[name], lw=1.2))
    ax.set_title("ROIs: cyan/lime lateral lung fields, orange central mediastinum", fontsize=8)
    ax.axis("off")
    _save(fig, path)
    means["lung_mean"] = 0.5 * (means["right_lung"] + means["left_lung"])
    means["central_mean"] = means["central"]
    return means


def save_histogram(attenuation: np.ndarray, path: Path, reference: np.ndarray | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.hist(attenuation.ravel(), bins=80, density=True, histtype="step", label="simulation", lw=1.4)
    if reference is not None:
        ax.hist(reference.ravel(), bins=80, density=True, histtype="step", label="reference", lw=1.4)
    ax.set_xlabel("Windowed display value" if attenuation.max() <= 1.5 else "Attenuation (−ln T)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.set_title("Histogram comparison is statistical, not a clinical-equivalence test", fontsize=9)
    _save(fig, path)


def save_artifact_gallery(results, path: Path) -> None:
    if not results:
        return
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(8.4, 2.5 * n))
    if n == 1:
        axes = np.array([axes])
    for row, result in enumerate(results):
        panels = (
            (result.clean, "clean baseline", "gray", (0, 1)),
            (result.image, result.name, "gray", (0, 1)),
            (result.difference, "difference", "coolwarm", None),
        )
        for col, (image, title, cmap, limits) in enumerate(panels):
            ax = axes[row, col]
            if limits is None:
                limit = max(float(np.percentile(np.abs(image), 99)), 1e-6)
                ax.imshow(image, cmap=cmap, vmin=-limit, vmax=limit)
            else:
                ax.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1])
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.suptitle(
        "Each row is one artifact applied independently. Difference = artifact display − clean display.",
        fontsize=9,
    )
    _save(fig, path)


def save_reference_panel(simulation: np.ndarray, references: list[np.ndarray], path: Path) -> None:
    columns = 1 + min(3, len(references))
    fig, axes = plt.subplots(1, columns, figsize=(3.4 * columns, 4.2))
    if columns == 1:
        axes = [axes]
    axes[0].imshow(simulation, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("simulation", fontsize=9)
    axes[0].axis("off")
    for ax, image in zip(axes[1:], references, strict=False):
        ax.imshow(image, cmap="gray")
        ax.set_title("reference", fontsize=9)
        ax.axis("off")
    fig.suptitle("Visual comparison only. Not evidence of clinical equivalence.", fontsize=8)
    _save(fig, path)
