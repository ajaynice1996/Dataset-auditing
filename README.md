# Physics-informed chest X-ray simulation

This project builds a chest radiograph by projecting a 3D volume through a polychromatic X-ray model. Each run writes **still images** (PNG files). There is no viewer, no video, and no interactive window. To get another image, change the config and run the command again.

Two anatomies are available:

| Goal | Config to run | What the picture is |
| --- | --- | --- |
| Human-looking PA chest radiograph | `configs/ct_chest_pa.yaml` | One PA projection of a real anonymous chest CT |
| Fast schematic phantom and artifact gallery | `configs/fast.yaml` or `configs/default.yaml` | Ellipsoids, tubes, and a spine. Useful for tests. It does not look like a patient. |

The human-looking results already written by that CT config are in `Outputs_final/`.

## Generate the CT chest radiograph

The file you run is the config `configs/ct_chest_pa.yaml`, through the `cxrsim` command. From the repository root, with the virtual environment active:

```bash
source .venv/bin/activate
python -m cxrsim run --config configs/ct_chest_pa.yaml --output Outputs_final
```

That command overwrites `Outputs_final/`. It takes a few seconds on a laptop CPU. The same entry point is `python scripts/run_simulation.py --config configs/ct_chest_pa.yaml --output Outputs_final`.

The CT file is not stored in git. Download it once before the first run:

```bash
mkdir -p data/ct
curl -L "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/4507b664690840abb6cb9af2d919377ffc4ef75b167cb6fd0f747befdb12e38e" \
  -o data/ct/CT-chest.nrrd
```

That volume is the anonymous 3D Slicer sample `CTChest`, covered by the [3D Slicer license](https://github.com/Slicer/Slicer/blob/main/License.txt). `configs/ct_chest_pa.yaml` expects it at `data/ct/CT-chest.nrrd`.

### Files the command writes

These are the images to open. Bone and mediastinum are white. Lungs are darker. The patient's left (the heart side) is on the viewer's right.

| File | What it shows |
| --- | --- |
| `Outputs_final/processed_radiograph.png` | PA radiograph after scatter, blur, and quantum noise. This is the main result. |
| `Outputs_final/detected_expected_bone_white.png` | The same projection before quantum noise. |
| `Outputs_final/primary_attenuation_bone_white.png` | Primary beam only, before scatter. |
| `Outputs_final/primary_transmission_air_bright.png` | Raw transmission. Here air is bright. This is the opposite of the clinical display. |
| `Outputs_final/radiograph_panel.png` | Those four views side by side. |
| `Outputs_final/phantom_slices.png` | Axial, coronal, and sagittal slices of the CT after material labeling. |
| `Outputs_final/arrays.npz` | The numeric images, if you want to measure them. |
| `Outputs_final/report.md` and `metrics.json` | Geometry, spectrum, and the lung-versus-mediastinum check. |

`CXR_PA.png`, `CXR_PA_clean.png`, `CXR_PA_primary.png`, `CXR_PA_panel.png`, and `CT_slices.png` in that folder are copies of the files above, made so the names are easy to find. Re-running the command refreshes the names in the table. Refresh the copies with:

```bash
cp Outputs_final/processed_radiograph.png Outputs_final/CXR_PA.png
cp Outputs_final/detected_expected_bone_white.png Outputs_final/CXR_PA_clean.png
cp Outputs_final/primary_attenuation_bone_white.png Outputs_final/CXR_PA_primary.png
cp Outputs_final/radiograph_panel.png Outputs_final/CXR_PA_panel.png
cp Outputs_final/phantom_slices.png Outputs_final/CT_slices.png
```

### What "static" means

One run projects **one** frontal view of **one** CT at the pose in the config. The PNG does not change until you run the command again. To make a different still:

- `geometry.projection: AP` in the yaml puts the source in front of the patient. The heart is magnified more than on the PA view.
- `geometry.yaw_deg`, `pitch_deg`, and `roll_deg` rotate the patient and the command projects that new pose.
- `phantom.downsample` keeps more of the CT when it is `[2, 2, 1]` instead of `[3, 3, 1]`. `[1, 1, 1]` keeps every voxel and is slower.
- `spectrum.csv_path` points at a SpekPy table in `data/spectra/`. Leave it unset to use the built-in Kramers estimate.
- Point `phantom.volume_path` at another NIfTI or NRRD in Hounsfield units.

There is no frame sequence unless you run the command once per pose and keep each output directory.

### Ten adult sizes

```bash
python scripts/run_adult_series.py
```

This writes one still each into `cxr_outputs/cxr1` through `cxr_outputs/cxr10`. The only file in each folder is `CXR_PA.png`. The tube spectrum for each kVp is the SpekPy table in `data/spectra/`. If `data/ct/chestpath/volumes/` contains at least ten NIfTI or NRRD scans, each folder uses a different adult CT at its own size. Otherwise the command resizes the single Slicer chest. Those scans do not carry a numeric age. Every case is an adult examination. DeepDRR's CUDA projector is not used; this Mac has no NVIDIA GPU.

### Why this is not the DeepDRR program itself

[DeepDRR](https://github.com/arcadelab/deepdrr) projects CT volumes with a CUDA projector and a neural material segmentation. Both require an NVIDIA GPU. This Mac has neither, so `configs/ct_chest_pa.yaml` uses the fallback DeepDRR describes when that network is not available: split the CT by Hounsfield thresholds (air, lung, fat, soft tissue, bone), keep density from `(HU + 1000) / 1000`, and integrate the Beer–Lambert law along cone-beam rays. Scatter is a smooth estimate, not DeepDRR's scatter network.

The picture is a digitally reconstructed radiograph of that CT. It is a research simulation, not a clinical chest X-ray and not a medical device.

## Install

Use Python 3.10, 3.11, or 3.12. The system `python3` on this machine is 3.14, which is too new for the PyTorch wheel, so the environment below uses Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

Activate `.venv` in every new terminal before running `python -m cxrsim`.

## Other commands

Schematic phantom, coarse and fast, including the artifact gallery:

```bash
python -m cxrsim run --config configs/fast.yaml --output outputs/fast
```

Schematic phantom at the default resolution, also with the artifact gallery:

```bash
python -m cxrsim run --config configs/default.yaml --output outputs/baseline
```

Physics checks (20 mm muscle slab at 60 keV, spectrum filtration, projector gradient):

```bash
python -m cxrsim self-check
```

Tests:

```bash
python -m pytest
```

Compare a simulation with de-identified PNG, JPEG, TIFF, NPY, or DICOM files in a folder. The report is histogram similarity and radial power-spectrum correlation after resizing. It does not measure diagnostic equivalence.

```bash
python -m cxrsim validate --reference-dir data/real_cxr --config configs/ct_chest_pa.yaml --output Outputs_final
```

## Forward model

For each detector pixel the ray starts at the focal spot, passes through the pixel center, and accumulates partial density. Transmission at energy `E` is

```text
I(E) = I0(E) exp( -Σ_m (μ/ρ)_m(E) R_m + μ_air(E) L )
```

`R_m` is the projected partial density of material `m` in g/cm². `L` is the chord length. `I0(E)` is a Kramers tungsten spectrum plus K-characteristic lines, filtered by aluminum and copper, then scaled by mAs and the inverse-square law. The detector model adds an approximate CsI absorption curve, focal-spot and scintillator blur, a scalar Swank factor, Poisson quantum noise, and electronic noise. Scatter is a thickness-dependent blurred fraction of the primary. Full units and limits are in [docs/PHYSICS.md](docs/PHYSICS.md).

### Intensity convention

| Output | Meaning |
| --- | --- |
| `primary_adu`, `expected_adu`, `noisy_adu` in `arrays.npz` | Detector signal. Higher means more photons reached the pixel. Air is bright. |
| `*_attenuation` arrays | `−ln(signal / open beam)`. Higher means more tissue in the ray. |
| Bone-white PNGs | Windowed attenuation. Bone and mediastinum are white. Lungs and air are darker. |

## Layout

```text
configs/ct_chest_pa.yaml   PA radiograph of the chest CT
configs/default.yaml       schematic phantom and artifact gallery
configs/fast.yaml          small schematic run for tests
data/ct/CT-chest.nrrd      downloaded CT, not committed
src/cxrsim/
  phantom/         analytical thorax and CT loading
  physics/         attenuation tables, spectrum, Beer–Lambert, scatter
  projector/       cone-beam path integrals
  detector/        blur and noise
  artifacts/       switched, seeded artifacts
  validation/      slab checks and reference-image statistics
  visualization/   PNG writers
scripts/run_simulation.py
docs/PHYSICS.md
Outputs_final/     CT chest radiograph from the command above
```

## Artifacts

The CT config turns the gallery off (`artifacts.enabled: false`) so the run is only the radiograph. Turn it on, or use `configs/default.yaml`, to write `artifacts/gallery.png`. Each artifact has its own switch, parameters, and seed.

| Artifact | What it does |
| --- | --- |
| `quantum_noise` | Poisson noise on primary and scatter quanta, drawn as a normal approximation |
| `electronic_noise` | Additive Gaussian readout noise |
| `motion_blur` | In-plane linear kernel during the exposure |
| `patient_rotation` | A second cone-beam projection with the patient rotated |
| `underexposure`, `overexposure` | Fluence scale, including the change in Poisson noise |
| `scatter_contrast` | Multiplies the scatter-to-primary ratio |
| `detector_nonuniformity` | Smooth multiplicative gain map |
| `dead_pixels` | Pixels forced to a constant signal |
| `resolution_blur` | Extra Gaussian blur |
| `grid_lines` | Stationary lines after averaging over each pixel |
| `processing_contrast` | Display gamma and window only |

## Use a different CT

In a copy of `configs/ct_chest_pa.yaml`, set:

```yaml
phantom:
  source: volume
  volume_path: /path/to/your_volume.nii.gz
  volume_kind: hu          # or labels
  flip_xyz: [false, true, false]
  downsample: [3, 3, 1]    # x, y, z
  center_on_body: true
```

`volume_kind: hu` expects Hounsfield units. `volume_kind: labels` uses `phantom.label_materials` to map integer labels to materials. `flip_xyz` is there because this sample stores posterior as +y; another scanner may need a different flip. `downsample` keeps the CPU projection short. `[1, 1, 1]` uses the full voxels and takes longer.

## Limits

- The analytical phantom has no vessels, fissures, or patient-specific shape.
- The CT radiograph is a projection of one scan at one pose. Downsampling and the 2.3 mm ray step soften fine lung markings.
- Scatter is not a Monte Carlo estimate.
- A matching histogram does not make the image clinically equivalent to a department radiograph.
- The simulator is not for diagnosis.
