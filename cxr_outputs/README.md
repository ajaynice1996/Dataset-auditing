# Adult PA series

Each folder holds one still radiograph, `CXR_PA.png`. Bone and the mediastinum are white. Lungs are darker. The patient's left is on the viewer's right.

`cxr1` through `cxr10` are ten different adult chest CTs from ChestPathCT5-S100 (rib-fracture subset), CC0, [10.5281/zenodo.18256796](https://doi.org/10.5281/zenodo.18256796). The published cohort is adult. The NIfTI headers do not include a numeric age. These exams can show rib fractures and other findings that were in the scan. They are digitally reconstructed radiographs, not clinical chest X-rays.

The beam is a SpekPy tungsten spectrum (2.5 mm Al + 0.1 mm Cu), rebinned to 5 keV. Scatter is a narrow-plus-broad kernel. Quantum noise is Poisson where the count is low, then blurred.

Regenerate with `python scripts/run_adult_series.py` from the repository root. That command uses `data/ct/chestpath/volumes/` when at least ten volumes are there.
