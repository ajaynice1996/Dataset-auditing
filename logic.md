# Image-generation logic

Each `CXR_PA.png` is one still PA radiograph. A polychromatic cone beam is traced through a chest CT, the detector adds scatter, blur, and noise, and the saved PNG is windowed attenuation with bone white. The longer assumption list is `docs/PHYSICS.md`. The code path is `src/cxrsim/pipeline.py`.

## Figure

```mermaid
flowchart TD
    CT["Chest CT in Hounsfield units"] --> MAT["Materials and density"]
    MAT --> RAY["Cone-beam rays, one per detector pixel"]
    SPEC["SpekPy spectrum, filtered W anode"] --> BEER["Beer-Lambert sum over energy"]
    RAY --> BEER
    BEER --> PRI["Primary signal at the detector"]
    PRI --> GRID["Grid: primary and scatter scaled separately"]
    PRI --> SCAT["Scatter kernel from water-equivalent thickness"]
    SCAT --> GRID
    GRID --> NOISE["Poisson or normal quantum noise on the sharp primary"]
    NOISE --> BLUR["Focal-spot and scintillator blur"]
    BLUR --> ELEC["Electronic noise, then full-well clip"]
    ELEC --> LOG["Attenuation = minus log of signal over open beam"]
    LOG --> PNG["CXR_PA.png, bone white"]
```

Patient axes, in millimeters, with the isocenter at the body center:

- `+x` is the patient's left
- `+y` is anterior
- `+z` is superior

On a PA view the source is posterior and photons travel toward `+y`. The PNG has the head at the top and the patient's left on the viewer's right. Magnification is `SID / SOD`. The heart sits closer to the detector than the spine, so it is magnified less than it would be on an AP view.

## Volume

`configs/ct_chest_pa.yaml` and `scripts/run_adult_series.py` load a NIfTI or NRRD. The direction matrix is snapped so the axes above hold. `phantom.scale_xyz` only stretches one scan; the ten folders in `cxr_outputs/` each use a different adult CT when `data/ct/chestpath/volumes/` holds at least ten volumes.

Voxels become partial densities (g/cm³) by Hounsfield thresholds:

| HU | Material |
| --- | --- |
| ≤ −950 | air |
| −950 to −200 | lung |
| −200 to −30 | adipose |
| −30 to 150 | soft tissue |
| ≥ 150 | cortical bone |

Density in each class is `(HU + 1000) / 1000`, clipped to a physical range. This is the threshold decomposition used when DeepDRR's material network is unavailable. The CUDA projector itself is not what produced these files.

## Primary beam

For each pixel a ray starts at the focal spot and passes through the pixel center. Along that ray the simulator stores a mass thickness `R_m` (g/cm²) for each material and a chord length `L`. The open-beam spectrum already includes air over the source-to-detector distance, so tissue replaces air:

```text
excess(E) = Σ_m (μ/ρ)_m(E) R_m − μ_air(E) L
T(E) = exp(−excess(E))
```

`(μ/ρ)` is log-log interpolation of the NIST / Hubbell tables. Off-axis pixels are scaled by `(SID / ray length)²`. An optional linear heel ramp darkens one side of the field.

The spectrum for the CT radiographs is `data/spectra/w*_al2.5_cu0.1.csv`: SpekPy 2.5.4, tungsten, 12° anode, 2.5 mm Al and 0.1 mm Cu, summed into 5 keV bins. With no CSV, the code uses a Kramers continuum `Z (kVp − E) / E` plus tungsten K lines above 69.525 keV. Fluence at the detector is

```text
reference_photons_per_mm²_per_mAs × mAs × (SID_ref / SID)²
```

The energy-integrating pixel sums bins with a CsI absorption fraction `η(E)` and a relative energy weight `E / E_ref`:

```text
S = Σ_E N(E) g (E / E_ref) η(E) T(E)
Var(S) = Σ_E N(E) [g (E / E_ref) η(E)]² / Swank
```

`g` is chosen so the central open beam equals `target_open_beam_adu`. A Swank factor below 1 raises the variance. Higher `S` means more photons (air is bright).

## Scatter, blur, noise

Water-equivalent thickness `T` comes from the broadband primary relative to the open beam and an effective water attenuation `μ_eff`. Scatter is a kernel, estimated from the sharp primary:

```text
SPR = SPR_ref (T / T_ref) ^ exponent
scatter = SPR × ((1 − f) G_narrow + f G_wide) ∗ primary
```

The grid multiplies primary and scatter by two constants. It does not draw grid lines.

Quantum noise is applied to the sharp, gridded primary. The effective count is `mean² / variance`. Below 200 counts the draw is Poisson. At or above 200 it is normal, with the polychromatic variance. Blur is then applied to that noisy primary, so the noise is smoothed with the signal. Blur width combines scintillator `blur_sigma_mm` with focal-spot penumbra `f (M − 1) / 2.355`, where `M = SID / SOD`. Scatter noise is drawn and blurred by the wide kernel. Electronic noise is Gaussian, added after blur, and does not scale with mAs. Values below 0 and above `full_well_adu` are clipped.

## Display

The PNG is attenuation, not raw detector counts:

```text
A = −ln(signal / open_beam)
```

Bone and mediastinum have larger `A` and are white. Lung and air have smaller `A` and are darker. A display floor of `0.0015 × open_beam` is applied only before this logarithm on the noisy image, so a zero-photon pixel does not become a white spike. The raw noisy ADU array is left unchanged. Percentile windowing and `gamma` map `A` onto 0–1 for the PNG.

`CXR_PA.png` is that windowed noisy image. `CXR_PA_clean.png` in `Outputs_final/` is the same projection before quantum noise.

## What one run is

One command projects one pose of one volume. The PNG does not change until the command runs again.

```bash
python -m cxrsim run --config configs/ct_chest_pa.yaml --output Outputs_final
python scripts/run_adult_series.py
```

The result is a digitally reconstructed radiograph from this forward model. It is a research simulation. It is not a clinical chest X-ray and not a claim that the image matches a specific reader study.
