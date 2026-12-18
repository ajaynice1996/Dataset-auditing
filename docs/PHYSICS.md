# Physical model, assumptions, and limits

This note is the source of truth for what the simulator does and does not represent. If a comment in the code and this note disagree, fix the code or fix this note; do not leave both.

## Coordinate system

Millimeters. The isocenter is the origin of the analytical phantom.

- `+x` patient left
- `+y` anterior
- `+z` superior

PA: the source is posterior and photons travel toward `+y`. AP: the source is anterior and photons travel toward `−y`. The heart is therefore magnified more on an AP projection than on a PA projection, which is the geometric reason the two views differ. It is not a post-hoc warp.

Images are returned with row 0 superior and column 0 on the patient's right (radiologic viewing orientation). Raw arrays in `arrays.npz` use that same orientation.

## Beer–Lambert primary

The open-beam spectrum `I0` is defined at the detector, in air, at the configured SID. Tissue along a ray replaces the air that was already included in that calibration, so the exponent is the excess attenuation

```text
Σ_m (μ/ρ)_m R_m − μ_air L
```

and not a second full air path. Off-axis pixels are scaled by `(SID / ray length)²`. A linear anode-heel ramp is optional (`source.heel_strength`). Differential air attenuation between the central ray and the corner of the detector is ignored.

Mass attenuation coefficients are a diagnostic-energy subset of the NIST XCOM / Hubbell & Seltzer tables. Interpolation is log-log. Densities for the analytical phantom follow ICRU Report 44, with inflated lung at 0.26 g/cm³. Blood and liver use the skeletal-muscle μ/ρ table with densities 1.06 g/cm³. That is a composition approximation.

Bone in the ribs, clavicles, sternum, and spine is a volume mixture of cortical bone and soft tissue, not a measured cortical thickness. The spine mixture is modulated along `z` so the column is not a uniform bar. Those modulations are schematic vertebral bodies, not segmented vertebrae.

## Spectrum

The continuum is Kramers' form `Z (kVp − E) / E`, with tungsten `Z = 74`, multiplied by Beer–Lambert transmission through the configured aluminum and copper filters. Tungsten K lines (57.98, 59.32, 67.24 keV) are added only above the K-edge. Their filtered photon fraction at 120 kVp is the parameter `characteristic_fraction_at_120` (default 0.08) and scales as `((kVp − 69.525) / (120 − 69.525))^1.6`.

This is not a service-measured tube spectrum. `spectrum.csv_path` replaces it. The files in `data/spectra/` were exported from SpekPy 2.5.4 (tungsten, 12° anode, 2.5 mm Al + 0.1 mm Cu) and rebinned to 5 keV. Regenerate them with `python scripts/export_spectrum.py`. They are not tied to a measured air-kerma calibration.

Absolute fluence is

```text
reference_photons_per_mm2_per_mas × mAs × (reference_sid / SID)²
```

That reference is a calibration constant so that pixel noise can be put on a plausible scale. It is not derived here from air kerma.

## Projector

Rays start at the focal spot and pass through pixel centers. The volume AABB is sampled with the midpoint rule and trilinear interpolation (`grid_sample`, `align_corners=True`). A ones-volume estimates the chord; partial-density integrals are scaled so their support matches that chord while material fractions stay put. The scale factor is detached from autograd.

The line integral is differentiable with respect to the partial-density volume. Rasterization of the analytical phantom is not differentiable. Poisson noise, dead pixels, and the display window are not differentiated.

Step length defaults to the voxel spacing. Path-length error on a uniform slab is tested to within 5% in `cxrsim self-check`.

## Detector

The signal in an energy bin is proportional to incident photons × `(E / E_ref) × η(E)`, where `η` is an approximate absorption curve for a 0.6 mm CsI:Tl screen. `detector.thickness_scale` changes that optical depth. There is no K-fluorescence escape and no depth-dependent optical spread. A Swank factor divides the quantum variance (`swank_factor` ≤ 1).

Quantum noise is drawn on the sharp primary, then focal-spot and scintillator blur are applied to that noisy image. Where the effective count `mean² / variance` is below 200, the draw is Poisson, so a pixel cannot go negative before readout. Above that count the draw is normal, using the polychromatic variance. Scatter noise is blurred by the wide scatter kernel. Electronic noise is Gaussian, added after blur, and does not scale with mAs.

`full_well_adu` clips the signal. That is the saturation model.

Focal-spot blur uses the detector-plane penumbra `f (M − 1)` with `M = SID / SOD`, converted from a FWHM-like width to a Gaussian sigma by 2.355, then added in quadrature to `blur_sigma_mm`. SOD here is source-to-isocenter, so the blur is a single mid-plane estimate rather than a depth-dependent penumbra.

## Scatter and grid

Water-equivalent thickness is inferred from the broadband primary ratio and `μ_eff`, where `μ_eff` is defined so that `exp(−μ_eff T)` matches the polychromatic transmission of `T` centimetres of water. Then

```text
SPR = SPR_ref (thickness / thickness_ref) ^ exponent
scatter = SPR × ((1 − f) Gaussian_narrow(primary) + f Gaussian_wide(primary))
```

`kernel_sigma_mm` is the narrow kernel, `wide_kernel_sigma_mm` and `wide_kernel_fraction` are the broad kernel. This is a kernel estimate. It is not a Monte Carlo scatter image.

An anti-scatter grid, when its transmissions are below 1, scales primary and scatter by different constants. It does not imprint lines. `grid_lines` is a separate artifact: a sinusoidal transmission integrated across the pixel aperture. If the requested frequency is many cycles per pixel, the aperture average removes the stripes. Do not read a coarse line pattern as a 40–80 line/cm grid unless the pixel spacing can represent that frequency.

## Analytical anatomy

Painted in order, later structures overwrite earlier ones: body soft tissue, subcutaneous adipose shell, lungs, hila, aortic knob, mediastinum, heart, diaphragm and upper abdomen (liver on the patient's right, gastric air on the left), trachea, spine, sternum, ribs, clavicles, optional scapulae, optional nodule.

There is no vascular tree, no bronchial wall, no fissure, no skin fold, and no support devices. A radiograph of this phantom can show the large silhouettes (lungs, heart, diaphragm, ribs, clavicles, spine) and will not show normal pulmonary markings. That absence is a property of the phantom, not a low-dose noise effect.

## CT volumes

`volume_kind: hu` classifies voxels as air (HU ≤ −950), lung (−950 to −200), adipose (−200 to −30), soft tissue (−30 to 150), or bone (≥ 150). Density is `(HU + 1000) / 1000`, clipped per class. This is not the Schneider stoichiometric method. CT numbers already include the CT beam's hardening, so using them as a radiography material map is an approximation. Metal and contrast are not modeled. The direction matrix is snapped to patient axes before that classification: +x patient left, +y anterior, +z superior. `phantom.flip_xyz` is an extra flip after that. `phantom.downsample` subsamples the oriented array.

## Artifacts that are intentionally not 2D fakes

- Patient rotation re-runs the projector. A rotated PNG is not labeled as positioning error.
- Underexposure and overexposure change fluence and therefore Poisson variance. They are not a gamma tweak. Gamma lives in `processing_contrast`.
- Dead pixels are a mask, not high-frequency noise.
- Detector nonuniformity is a smooth gain field, not quantum noise.

Motion blur is the exception that is still two-dimensional: it is an in-plane kernel, and the report says so.

## Validation boundaries

`self-check` tests:

- cortical bone attenuates more than muscle at 40 and 60 keV
- 180 cm of air transmits most of a 60 keV beam
- filtration raises the mean energy and no photon is at or above kVp
- a 20 mm muscle slab's mass thickness and 60 keV transmission agree with the analytical Beer–Lambert value within 5%
- the projector's line integral increases when density along the ray increases (autograd)

The pipeline also reports lung-field versus central attenuation. On this phantom the central ray should be more attenuated than the mid-lung ROIs. That is a geometric sanity check.

Reference-image mode resizes and percentile-normalizes both images, then reports histogram intersection and correlation of log radial power spectra. Absolute dose, detective quantum efficiency, and diagnostic content are not identified by those numbers. SSIM and PSNR are not used as acceptance criteria.

## What would have to be added for a stronger realism claim

A licensed or in-house CT (or XCAT-class) phantom, a measured or SpekPy/TASMIP spectrum tied to a tube air-kerma calibration, Monte Carlo or a validated scatter kernel, and a task-based reader or model study. None of those are implied by the figures this repository writes today.
