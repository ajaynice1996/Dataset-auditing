from __future__ import annotations

from pathlib import Path

from cxrsim.config import load_config
from cxrsim.pipeline import run_simulation

ROOT = Path(__file__).resolve().parents[1]


def test_fast_pipeline_writes_a_bone_white_radiograph(tmp_path: Path):
    cfg = load_config(ROOT / "configs" / "fast.yaml")
    cfg["artifacts"]["patient_rotation"]["enabled"] = False
    result = run_simulation(cfg, output_dir=tmp_path / "run")
    out = Path(result["output_dir"])
    for name in (
        "phantom_slices.png",
        "primary_transmission_air_bright.png",
        "primary_attenuation_bone_white.png",
        "detected_expected_bone_white.png",
        "noisy_processed_radiograph.png",
        "processed_radiograph.png",
        "metrics.json",
        "report.md",
        "arrays.npz",
        "artifacts/gallery.png",
    ):
        assert (out / name).is_file(), name
    regions = result["regions"]
    assert regions["central_attenuation"] > regions["lung_attenuation"] + 0.05
    assert regions["lung_attenuation"] > regions["corner_attenuation"] + 0.02
    assert "not establish clinical equivalence" in result["disclaimer"]
    assert result["phantom_realism"] == "simplified_analytical"
