# Commands

Run these from the repository root. The model they execute is described in `logic.md`.

## Environment

Use Python 3.10, 3.11, or 3.12. On this machine the system `python3` is 3.14, so the environment is Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

Activate the environment in every new terminal:

```bash
source .venv/bin/activate
```

## One PA chest radiograph

Download the anonymous 3D Slicer chest CT once:

```bash
mkdir -p data/ct
curl -L "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/4507b664690840abb6cb9af2d919377ffc4ef75b167cb6fd0f747befdb12e38e" \
  -o data/ct/CT-chest.nrrd
```

Project it. This overwrites `Outputs_final/`.

```bash
python -m cxrsim run --config configs/ct_chest_pa.yaml --output Outputs_final
```

The same entry point:

```bash
python scripts/run_simulation.py --config configs/ct_chest_pa.yaml --output Outputs_final
```

Copy the main PNGs to the short names:

```bash
cp Outputs_final/processed_radiograph.png Outputs_final/CXR_PA.png
cp Outputs_final/detected_expected_bone_white.png Outputs_final/CXR_PA_clean.png
cp Outputs_final/primary_attenuation_bone_white.png Outputs_final/CXR_PA_primary.png
cp Outputs_final/radiograph_panel.png Outputs_final/CXR_PA_panel.png
cp Outputs_final/phantom_slices.png Outputs_final/CT_slices.png
```

Open `Outputs_final/CXR_PA.png`. Bone is white. The patient's left is on the viewer's right.

## Ten adult radiographs

When `data/ct/chestpath/volumes/` already contains at least ten NIfTI or NRRD files, this writes one still to each of `cxr_outputs/cxr1` through `cxr_outputs/cxr10`. The only image in each folder is `CXR_PA.png`.

```bash
python scripts/run_adult_series.py
```

To obtain those ten volumes, download the CC0 ChestPathCT5-S100 rib-fracture archive and extract the first ten scans:

```bash
mkdir -p data/ct/chestpath
curl -L --fail -o data/ct/chestpath/Med3DVlM_RF.zip \
  "https://zenodo.org/api/records/18256797/files/Med3DVlM_RF.zip/content"
python - <<'PY'
import zipfile
from pathlib import Path
root = Path("data/ct/chestpath")
dest = root / "volumes"
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(root / "Med3DVlM_RF.zip") as archive:
    names = sorted(n for n in archive.namelist() if n.endswith(".nii.gz") and not n.startswith("__MACOSX"))
    for name in names[:10]:
        target = dest / Path(name).name
        if not target.exists():
            target.write_bytes(archive.read(name))
        print(target)
PY
python scripts/run_adult_series.py
```

If fewer than ten volumes are present, the same command resizes `data/ct/CT-chest.nrrd` into ten adult builds instead.

## Spectrum tables

The CT configs read `data/spectra/w*_al2.5_cu0.1.csv`. Refresh those tables after installing SpekPy (`python -m pip install spekpy`):

```bash
python scripts/export_spectrum.py
```

## Checks

```bash
python -m cxrsim self-check
python -m pytest
```

Statistical comparison against de-identified radiographs placed in `data/real_cxr/`:

```bash
python -m cxrsim validate --reference-dir data/real_cxr --config configs/ct_chest_pa.yaml --output Outputs_final
```

## Schematic phantom

These ellipsoids are for tests and the artifact gallery. They are not the human CT radiographs.

```bash
python -m cxrsim run --config configs/fast.yaml --output outputs/fast
python -m cxrsim run --config configs/default.yaml --output outputs/baseline
```
