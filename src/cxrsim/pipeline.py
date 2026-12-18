"""End-to-end chest radiograph simulation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from cxrsim.artifacts.catalog import run_artifact_gallery
from cxrsim.detector.model import (
    attenuation_from_signal,
    compose_detector,
    window_attenuation,
)
from cxrsim.phantom.volume_loader import phantom_from_config, save_labels_nifti
from cxrsim.physics.attenuation import detector_absorption
from cxrsim.physics.formation import (
    effective_water_mu,
    fluence_per_mm2,
    primary_from_mass_thickness,
)
from cxrsim.physics.spectrum import build_spectrum
from cxrsim.projector.cone_beam import project_mass_thickness
from cxrsim.projector.geometry import geometry_from_config
from cxrsim.validation.compare import DISCLAIMER, compare_to_references
from cxrsim.visualization import figures


@dataclass
class Radiograph:
    sharp_primary_adu: np.ndarray
    sharp_primary_var: np.ndarray
    open_beam_adu: np.ndarray
    mu_eff_per_cm: float
    primary_adu: np.ndarray
    scatter_adu: np.ndarray
    expected_adu: np.ndarray
    variance_adu2: np.ndarray
    noisy_adu: np.ndarray
    spr: np.ndarray
    primary_attenuation: np.ndarray
    expected_attenuation: np.ndarray
    noisy_attenuation: np.ndarray
    processed: np.ndarray
    transmission: np.ndarray


def _pixel_spacing(cfg: dict) -> tuple[float, float]:
    spacing = cfg["detector"]["pixel_spacing_mm"]
    if isinstance(spacing, (int, float)):
        return float(spacing), float(spacing)
    return float(spacing[0]), float(spacing[1])


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def project_radiograph(
    cfg: dict,
    phantom,
    spectrum,
    mu_eff: float,
    rng: np.random.Generator,
    yaw_deg: float | None = None,
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    with_noise: bool = True,
) -> Radiograph:
    overrides = {}
    if yaw_deg is not None:
        overrides["yaw_deg"] = float(yaw_deg)
    if pitch_deg is not None:
        overrides["pitch_deg"] = float(pitch_deg)
    if roll_deg is not None:
        overrides["roll_deg"] = float(roll_deg)
    geometry = geometry_from_config(cfg, overrides or None)
    step = cfg.get("projector", {}).get("step_mm")
    step_mm = float(step) if step else float(min(phantom.spacing_mm))
    paths = project_mass_thickness(
        phantom.partial_density,
        phantom.spacing_mm,
        phantom.origin_mm,
        geometry,
        step_mm=step_mm,
        batch_size=int(cfg.get("projector", {}).get("batch_size", 4096)),
        device=str(cfg.get("projector", {}).get("device", "cpu")),
    )
    spacing_u, spacing_v = _pixel_spacing(cfg)
    detector = cfg["detector"]
    primary = primary_from_mass_thickness(
        paths.mass_thickness,
        paths.chord_cm,
        paths.ray_length_mm,
        spectrum,
        phantom.material_names,
        sid_mm=geometry.sid_mm,
        pixel_area_mm2=spacing_u * spacing_v,
        photons_per_mm2=fluence_per_mm2(cfg, geometry.sid_mm),
        target_open_beam_adu=float(detector["target_open_beam_adu"]),
        swank_factor=float(detector.get("swank_factor", 1.0)),
        detector_thickness_scale=float(detector.get("thickness_scale", 1.0)),
        heel_strength=float(cfg.get("source", {}).get("heel_strength", 0.0)),
        heel_axis=str(cfg.get("source", {}).get("heel_axis", "v")),
    )
    detected = compose_detector(
        primary.adu,
        primary.variance_adu2,
        primary.open_beam_adu,
        mu_eff,
        cfg,
        rng,
        apply_quantum_noise=with_noise and bool(cfg.get("noise", {}).get("quantum", True)),
        apply_electronic_noise=with_noise and bool(cfg.get("noise", {}).get("electronic", True)),
    )
    processing = cfg["processing"]
    primary_att = attenuation_from_signal(primary.adu, primary.open_beam_adu)
    expected_att = attenuation_from_signal(detected.expected_adu, detected.open_beam_adu)
    # A normal draw on a few detected quanta can hit zero. The log then paints
    # an isolated white spike. Floor only the display copy, and keep raw ADU.
    floor_fraction = float(cfg.get("processing", {}).get("display_signal_floor_fraction", 0.0015))
    display_noisy = np.maximum(detected.noisy_adu, floor_fraction * detected.open_beam_adu)
    noisy_att = attenuation_from_signal(display_noisy, detected.open_beam_adu)
    processed, _, _ = window_attenuation(
        noisy_att,
        p_low=float(processing.get("window_low_percentile", 1.0)),
        p_high=float(processing.get("window_high_percentile", 99.5)),
        gamma=float(processing.get("gamma", 0.9)),
    )
    transmission = np.clip(primary.adu / np.maximum(primary.open_beam_adu, 1e-6), 0.0, 1.5)
    return Radiograph(
        sharp_primary_adu=primary.adu,
        sharp_primary_var=primary.variance_adu2,
        open_beam_adu=primary.open_beam_adu,
        mu_eff_per_cm=float(mu_eff),
        primary_adu=detected.primary_adu,
        scatter_adu=detected.scatter_adu,
        expected_adu=detected.expected_adu,
        variance_adu2=detected.variance_adu2,
        noisy_adu=detected.noisy_adu,
        spr=detected.spr,
        primary_attenuation=primary_att,
        expected_attenuation=expected_att,
        noisy_attenuation=noisy_att,
        processed=processed,
        transmission=transmission.astype(np.float32),
    )


def _display_transmission(transmission: np.ndarray) -> np.ndarray:
    """Stretch raw transmission so body structure is visible while air stays bright.

    A linear map of absolute transmission hides the lungs, because air is near 1
    and tissue is near 0. Percentiles are taken on tissue pixels only.
    """
    tissue = transmission[transmission < 0.85]
    if tissue.size < 10:
        tissue = transmission.ravel()
    lo, hi = np.percentile(tissue, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1e-3
    return np.clip((transmission - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _region_means(attenuation: np.ndarray) -> dict[str, float]:
    nv, nu = attenuation.shape
    rows = slice(int(0.32 * nv), int(0.62 * nv))
    lung = 0.5 * (
        float(attenuation[rows, int(0.18 * nu) : int(0.34 * nu)].mean())
        + float(attenuation[rows, int(0.66 * nu) : int(0.82 * nu)].mean())
    )
    central = float(attenuation[rows, int(0.42 * nu) : int(0.58 * nu)].mean())
    air = float(attenuation[: max(2, nv // 20), : max(2, nu // 20)].mean())
    return {
        "lung_attenuation": lung,
        "central_attenuation": central,
        "corner_attenuation": air,
        "central_minus_lung": central - lung,
    }


def run_simulation(cfg: dict, output_dir: str | Path | None = None) -> dict:
    """Run the forward model and write images, arrays, and a report.

    The return value contains filesystem paths and the metrics dictionary.
    Clinical equivalence is not claimed.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(output_dir) if output_dir else Path("outputs") / stamp
    out.mkdir(parents=True, exist_ok=True)
    final_only = str(cfg.get("simulation", {}).get("outputs", "full")).lower() == "final"
    if not final_only:
        (out / "artifacts").mkdir(exist_ok=True)

    print("Building phantom:", cfg.get("phantom", {}).get("source", "analytical"))
    phantom = phantom_from_config(cfg)
    print(" ", phantom.description)
    spectrum = build_spectrum(cfg)
    eta = detector_absorption(spectrum.energies_keV, float(cfg["detector"].get("thickness_scale", 1.0)))
    mu_eff = effective_water_mu(spectrum, eta, thickness_cm=float(cfg["scatter"].get("reference_thickness_cm", 15.0)))
    rng = np.random.default_rng(int(cfg.get("simulation", {}).get("seed", 1)))

    print(
        f"Projecting {cfg['geometry']['projection']} radiograph "
        f"({cfg['detector']['size_uv'][0]}×{cfg['detector']['size_uv'][1]} pixels)..."
    )
    image = project_radiograph(cfg, phantom, spectrum, mu_eff, rng, with_noise=True)
    regions = _region_means(image.expected_attenuation)
    print(
        f"  lung attenuation {regions['lung_attenuation']:.3f}, "
        f"central {regions['central_attenuation']:.3f}"
    )

    artifact_results = []
    if cfg.get("artifacts", {}).get("enabled", True):

        def reproject(yaw_deg: float, pitch_deg: float, roll_deg: float):
            print(f"  Reprojecting patient rotation yaw={yaw_deg}, pitch={pitch_deg}, roll={roll_deg}")
            return project_radiograph(
                cfg,
                phantom,
                spectrum,
                mu_eff,
                np.random.default_rng(0),
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                with_noise=False,
            )

        artifact_results = run_artifact_gallery(image, cfg, rng, reproject)

    reference_dir = cfg.get("validation", {}).get("reference_dir")
    reference_report = {"n_references": 0, "disclaimer": DISCLAIMER, "images": []}
    if reference_dir:
        reference_report = compare_to_references(image.processed, reference_dir)

    if final_only:
        figures.save_radiograph_png(image.processed, out / "CXR_PA.png")
    else:
        _write_outputs(out, cfg, phantom, spectrum, image, regions, artifact_results, reference_report, mu_eff)
    print(f"Wrote {out}")
    return {
        "output_dir": str(out),
        "phantom_realism": phantom.realism,
        "regions": regions,
        "disclaimer": DISCLAIMER,
        "n_references": reference_report.get("n_references", 0),
    }


def _write_outputs(out, cfg, phantom, spectrum, image, regions, artifact_results, reference_report, mu_eff) -> None:
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    figures.save_phantom_slices(phantom, out / "phantom_slices.png")
    figures.save_spectrum(
        spectrum.energies_keV,
        spectrum.photons_per_bin,
        f"{spectrum.description}; mean {spectrum.mean_energy_keV:.1f} keV",
        out / "spectrum.png",
    )
    transmission_display = _display_transmission(image.transmission)
    primary_display, _, _ = window_attenuation(image.primary_attenuation)
    expected_display, _, _ = window_attenuation(image.expected_attenuation)
    figures.save_radiograph_panel(
        {
            "Primary transmission (air bright)": transmission_display,
            "Primary attenuation (bone white)": primary_display,
            "Detector expected (bone white)": expected_display,
            "Noisy processed (bone white)": image.processed,
        },
        out / "radiograph_panel.png",
    )
    figures.save_single(
        transmission_display,
        out / "primary_transmission_air_bright.png",
        "Raw primary transmission. Higher = more photons. Not the clinical display.",
    )
    figures.save_single(
        primary_display,
        out / "primary_attenuation_bone_white.png",
        "Clean primary radiation, windowed −ln(primary / open beam). Bone is white.",
    )
    figures.save_single(
        expected_display,
        out / "detected_expected_bone_white.png",
        "Detector-processed expected signal: grid, scatter, blur. No quantum noise.",
    )
    figures.save_single(
        image.processed,
        out / "noisy_processed_radiograph.png",
        "Processed radiograph: noisy detector signal, bone white, air black.",
    )
    figures.save_single(
        image.processed,
        out / "processed_radiograph.png",
        "Processed radiograph used as the pipeline's display image.",
    )
    roi_means = figures.save_roi_overlay(expected_display, out / "roi_overlay.png")
    figures.save_histogram(image.processed, out / "histogram.png")
    figures.save_artifact_gallery(artifact_results, out / "artifacts" / "gallery.png")
    for result in artifact_results:
        slug = result.name
        figures.save_single(result.clean, out / "artifacts" / f"{slug}_clean.png", f"{slug}: clean")
        figures.save_single(result.image, out / "artifacts" / f"{slug}_artifact.png", f"{slug}: artifact")
        figures.save_single(
            result.difference,
            out / "artifacts" / f"{slug}_difference.png",
            f"{slug}: difference",
            cmap="coolwarm",
        )

    reference_images = reference_report.get("normalized_references") or []
    if reference_images:
        figures.save_reference_panel(
            reference_report["normalized_simulation"],
            reference_images,
            out / "reference_comparison.png",
        )

    np.savez_compressed(
        out / "arrays.npz",
        primary_adu=image.sharp_primary_adu,
        open_beam_adu=image.open_beam_adu,
        scatter_adu=image.scatter_adu,
        expected_adu=image.expected_adu,
        noisy_adu=image.noisy_adu,
        primary_attenuation=image.primary_attenuation,
        expected_attenuation=image.expected_attenuation,
        noisy_attenuation=image.noisy_attenuation,
        processed=image.processed,
        transmission=image.transmission,
        spr=image.spr,
        labels=phantom.labels,
    )
    np.savez_compressed(
        out / "phantom_labels.npz",
        labels=phantom.labels,
        spacing_mm=np.array(phantom.spacing_mm),
        origin_mm=np.array(phantom.origin_mm),
        material_names=np.array(phantom.material_names),
    )
    save_labels_nifti(phantom, out / "phantom_labels.nii.gz")

    artifact_metrics = [
        {
            "name": result.name,
            "notes": result.notes,
            "parameters": result.parameters,
            "metrics": result.metrics,
        }
        for result in artifact_results
    ]
    public_reference = {
        "n_references": reference_report.get("n_references", 0),
        "disclaimer": reference_report.get("disclaimer", DISCLAIMER),
        "note": reference_report.get("note"),
        "images": reference_report.get("images", []),
    }
    metrics = {
        "intensity_convention": {
            "raw_adu": "Higher detector units mean more transmitted photons (air is bright).",
            "attenuation": "−ln(signal / open-beam signal). Higher means more attenuation.",
            "processed_png": "Windowed attenuation. Bone and mediastinum are white; air and lungs are darker. This matches a typical bones-white chest radiograph, not the raw detector polarity.",
        },
        "phantom": {
            "realism": phantom.realism,
            "description": phantom.description,
            "shape_zyx": phantom.shape_zyx,
            "spacing_mm_xyz": phantom.spacing_mm,
        },
        "spectrum": {
            "description": spectrum.description,
            "kvp": spectrum.kvp,
            "mean_energy_keV": spectrum.mean_energy_keV,
            "effective_water_mu_per_cm": mu_eff,
        },
        "regions_on_expected_attenuation": regions,
        "roi_on_windowed_expected_image": roi_means,
        "artifacts": artifact_metrics,
        "reference_comparison": public_reference,
        "disclaimer": DISCLAIMER,
    }
    (out / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
    (out / "report.md").write_text(_report(metrics), encoding="utf-8")


def _report(metrics: dict) -> str:
    regions = metrics["regions_on_expected_attenuation"]
    lines = [
        "# CXR simulation report",
        "",
        metrics["phantom"]["description"],
        "",
        "## Intensity convention",
        "",
        metrics["intensity_convention"]["raw_adu"],
        metrics["intensity_convention"]["attenuation"],
        metrics["intensity_convention"]["processed_png"],
        "",
        "## What was simulated",
        "",
        f"- Phantom class: `{metrics['phantom']['realism']}`",
        f"- Spectrum: {metrics['spectrum']['description']}",
        f"- Mean energy: {metrics['spectrum']['mean_energy_keV']:.1f} keV",
        f"- Effective water attenuation used for the scatter thickness estimate: "
        f"{metrics['spectrum']['effective_water_mu_per_cm']:.4f} cm⁻¹",
        f"- Lung-field attenuation (−ln T): {regions['lung_attenuation']:.3f}",
        f"- Central attenuation (−ln T): {regions['central_attenuation']:.3f}",
        f"- Corner attenuation (−ln T): {regions['corner_attenuation']:.3f}",
        "",
        "Lung-field attenuation should be lower than the central mediastinum on this phantom. "
        "That check is a projection-sanity test. It is not a measure of clinical image quality.",
        "",
        "## Artifacts",
        "",
    ]
    if not metrics["artifacts"]:
        lines.append("Artifact gallery was disabled.")
    for artifact in metrics["artifacts"]:
        lines.append(f"### {artifact['name']}")
        lines.append("")
        lines.append(artifact["notes"])
        lines.append("")
        lines.append(f"- Parameters: `{artifact['parameters']}`")
        lines.append(
            f"- Display RMSE: {artifact['metrics']['rmse']:.4f}; "
            f"ADU RMSE: {artifact['metrics'].get('rmse_adu', float('nan')):.2f}; "
            f"contrast {artifact['metrics']['contrast_clean']:.3f} → {artifact['metrics']['contrast_artifact']:.3f}"
        )
        lines.append("")
    lines.extend(
        [
            "## Reference images",
            "",
            metrics["disclaimer"],
            "",
        ]
    )
    comparison = metrics["reference_comparison"]
    if comparison.get("n_references", 0) == 0:
        lines.append(comparison.get("note") or "No reference images were compared.")
    else:
        for row in comparison["images"]:
            lines.append(
                f"- `{row['file']}`: histogram intersection {row['histogram_intersection']:.3f}, "
                f"log radial-power correlation {row['log_radial_power_correlation']:.3f}"
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The bundled phantom is schematic. It has no lobar fissures, no vascular tree, and no patient-specific shape.",
            "- Scatter is a thickness-dependent blurred fraction of the primary, not a Monte Carlo estimate.",
            "- The spectrum is a Kramers continuum plus tungsten K lines, not a measured tube spectrum.",
            "- Quantum noise is a normal approximation to Poisson statistics and is spatially white.",
            "- Detector absorption is an approximate CsI curve without K-fluorescence escape.",
            "- Agreement of histograms or power spectra with a real radiograph is not clinical equivalence.",
            "",
        ]
    )
    return "\n".join(lines)
