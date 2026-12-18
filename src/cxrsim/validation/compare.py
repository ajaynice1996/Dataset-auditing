"""Statistical comparison against real radiographs the user supplies.

Nothing in this module certifies clinical realism. SSIM and PSNR are not
computed as pass/fail criteria for that reason: they are easy to misread as
equivalence claims. The reported quantities are histogram similarity and
radial power-spectrum correlation after both images have been resized and
percentile-normalized.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

DISCLAIMER = (
    "Reference comparisons describe statistical similarity of normalized "
    "intensity histograms and rotationally averaged spatial-frequency "
    "magnitudes. They do not measure diagnostic accuracy, do not establish "
    "clinical equivalence, and do not by themselves support a claim that a "
    "model trained on these simulations is unbiased."
)


def load_reference_images(folder: str | Path) -> list[tuple[str, np.ndarray]]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    images: list[tuple[str, np.ndarray]] = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        array = None
        if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            from matplotlib.image import imread

            array = np.asarray(imread(path), dtype=np.float64)
            if array.ndim == 3:
                array = array[..., :3].mean(axis=-1)
        elif suffix == ".dcm":
            import pydicom

            dataset = pydicom.dcmread(str(path))
            array = dataset.pixel_array.astype(np.float64)
            if getattr(dataset, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
                array = array.max() - array
        elif suffix == ".npy":
            array = np.load(path).astype(np.float64)
        if array is None:
            continue
        images.append((path.name, array))
    return images


def _normalize(image: np.ndarray, size: int = 256) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    zoom = (size / image.shape[0], size / image.shape[1])
    resized = ndimage.zoom(image, zoom, order=1)
    lo, hi = np.percentile(resized, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((resized - lo) / (hi - lo), 0.0, 1.0)


def histogram_intersection(a: np.ndarray, b: np.ndarray, bins: int = 64) -> float:
    ha, edges = np.histogram(a.ravel(), bins=bins, range=(0, 1), density=True)
    hb, _ = np.histogram(b.ravel(), bins=bins, range=(0, 1), density=True)
    # Density histograms integrate to 1 over bin width. Convert to probability.
    width = float(edges[1] - edges[0])
    pa = ha * width
    pb = hb * width
    return float(np.minimum(pa, pb).sum())


def radial_power(image: np.ndarray) -> np.ndarray:
    centered = image - image.mean()
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    yy, xx = np.indices(spectrum.shape)
    center = (np.array(spectrum.shape) - 1) / 2.0
    radius = np.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2)
    radius_i = radius.astype(int)
    limit = image.shape[0] // 2
    profile = np.zeros(limit, dtype=np.float64)
    for index in range(limit):
        mask = radius_i == index
        profile[index] = spectrum[mask].mean() if np.any(mask) else 0.0
    profile /= profile.sum() + 1e-12
    return profile


def compare_to_references(simulation: np.ndarray, folder: str | Path) -> dict:
    """Compare a display-ready simulation with every image in ``folder``."""
    references = load_reference_images(folder)
    if not references:
        return {
            "n_references": 0,
            "disclaimer": DISCLAIMER,
            "note": "No reference images found. Place de-identified PNG, TIFF, JPEG, NPY, or DICOM files in the folder.",
            "images": [],
        }
    sim = _normalize(simulation)
    rows = []
    normalized = []
    for name, image in references:
        ref = _normalize(image)
        normalized.append(ref)
        power_sim = radial_power(sim)
        power_ref = radial_power(ref)
        correlation = float(np.corrcoef(np.log(power_sim[1:] + 1e-12), np.log(power_ref[1:] + 1e-12))[0, 1])
        rows.append(
            {
                "file": name,
                "histogram_intersection": histogram_intersection(sim, ref),
                "log_radial_power_correlation": correlation,
            }
        )
    return {
        "n_references": len(rows),
        "disclaimer": DISCLAIMER,
        "images": rows,
        "normalized_references": normalized,
        "normalized_simulation": sim,
    }
