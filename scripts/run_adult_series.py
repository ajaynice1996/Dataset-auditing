"""Write ten adult PA stills into cxr_outputs/cxr1 … cxr_outputs/cxr10.

Each folder receives only CXR_PA.png. When ten NIfTI or NRRD volumes are
present in data/ct/chestpath/volumes, each folder uses a different adult CT.
Otherwise the anonymous 3D Slicer chest is resized to ten adult builds.
The source files used here do not include a numeric age. Every case is an
adult examination.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cxrsim.config import deep_merge, load_config
from cxrsim.pipeline import run_simulation

# scale_xyz is (width, AP thickness, height) relative to the source CT.
CASES = [
    {"folder": "cxr1", "scale_xyz": [0.78, 0.70, 0.84], "kvp": 110, "mas": 2.2, "yaw_deg": -2.0, "roll_deg": 1.0, "seed": 201, "build": "small thin adult"},
    {"folder": "cxr2", "scale_xyz": [0.84, 0.78, 0.88], "kvp": 115, "mas": 2.8, "yaw_deg": 1.5, "roll_deg": -1.0, "seed": 202, "build": "small adult"},
    {"folder": "cxr3", "scale_xyz": [0.92, 0.90, 0.78], "kvp": 120, "mas": 3.5, "yaw_deg": -1.0, "roll_deg": 2.0, "seed": 203, "build": "short adult"},
    {"folder": "cxr4", "scale_xyz": [0.96, 0.82, 1.00], "kvp": 110, "mas": 2.5, "yaw_deg": 3.0, "roll_deg": -0.5, "seed": 204, "build": "average-height thin adult"},
    {"folder": "cxr5", "scale_xyz": [1.00, 1.00, 1.00], "kvp": 120, "mas": 4.0, "yaw_deg": 0.0, "roll_deg": 0.0, "seed": 205, "build": "average adult"},
    {"folder": "cxr6", "scale_xyz": [1.00, 1.18, 0.98], "kvp": 125, "mas": 5.5, "yaw_deg": -3.0, "roll_deg": 1.5, "seed": 206, "build": "average-height thick adult"},
    {"folder": "cxr7", "scale_xyz": [0.90, 0.76, 1.12], "kvp": 115, "mas": 2.4, "yaw_deg": 2.0, "roll_deg": -2.0, "seed": 207, "build": "tall thin adult"},
    {"folder": "cxr8", "scale_xyz": [1.02, 0.95, 1.10], "kvp": 120, "mas": 4.2, "yaw_deg": -1.5, "roll_deg": 0.8, "seed": 208, "build": "tall adult"},
    {"folder": "cxr9", "scale_xyz": [1.08, 1.08, 0.96], "kvp": 125, "mas": 5.0, "yaw_deg": 2.5, "roll_deg": -1.2, "seed": 209, "build": "broad adult"},
    {"folder": "cxr10", "scale_xyz": [1.06, 1.28, 1.02], "kvp": 130, "mas": 7.0, "yaw_deg": -2.5, "roll_deg": 2.0, "seed": 210, "build": "large thick adult"},
]


def _downsample_for(path: Path) -> list[int]:
    """Aim for about 1.4 mm voxels so a 0.7 mm CT stays detailed and fits in memory."""
    import SimpleITK as sitk

    spacing = sitk.ReadImage(str(path)).GetSpacing()
    target_mm = (1.4, 1.4, 1.4)
    return [max(1, int(round(target_mm[axis] / float(spacing[axis])))) for axis in range(3)]


def _volumes() -> list[Path]:
    folder = ROOT / "data" / "ct" / "chestpath" / "volumes"
    if not folder.is_dir():
        return []
    found = []
    for pattern in ("*.nii.gz", "*.nii", "*.nrrd"):
        found.extend(folder.glob(pattern))
    return sorted(found)


def main() -> None:
    base = load_config(ROOT / "configs" / "ct_chest_pa.yaml")
    destination = ROOT / "cxr_outputs"
    destination.mkdir(parents=True, exist_ok=True)
    volumes = _volumes()
    for index, case in enumerate(CASES):
        override = {
            "spectrum": {
                "kvp": case["kvp"],
                "csv_path": f"data/spectra/w{case['kvp']}_al2.5_cu0.1.csv",
            },
            "technique": {"mas": case["mas"]},
            "geometry": {"yaw_deg": case["yaw_deg"], "roll_deg": case["roll_deg"]},
            "simulation": {"seed": case["seed"], "outputs": "final"},
            "artifacts": {"enabled": False},
        }
        if len(volumes) >= len(CASES):
            override["phantom"] = {
                "volume_path": str(volumes[index]),
                "scale_xyz": [1.0, 1.0, 1.0],
                "flip_xyz": [False, False, False],
                "downsample": _downsample_for(volumes[index]),
            }
            label = volumes[index].name
        else:
            override["phantom"] = {"scale_xyz": case["scale_xyz"]}
            label = case["build"]
        cfg = deep_merge(base, override)
        print(f"{case['folder']}: {label}")
        run_simulation(cfg, destination / case["folder"])


if __name__ == "__main__":
    main()
