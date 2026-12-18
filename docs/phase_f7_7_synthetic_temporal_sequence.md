# F7.7 Synthetic historical hyperspectral sequence

## Simulation and sequence identity

The approved run uses seed `42`, sequence `synthetic-temporal-v1-seed-42` and scene `synthetic-temporal-v1-seed-42-scene`. Generator `aligned_elliptical_progression_v1` produces one 32 × 32 × 204 HWC `float32` cube per scheduled visit. Days are elapsed simulation days at a weekly cadence. Days 0, 7, 14, 21, and 28 are historical. Days 35, 42, and 49 are held out for the temporal evaluation.

The seed fixes the ellipse center and orientation, the spectral transition, and a spatial illumination plane with sinusoidal texture. Each visit samples the same row and column grid. The ellipse starts with radii of 7.5 and 5.5 scene pixels, multiplied by `1 + day / 70`. Pixels inside its boundary form the simulator’s boolean stress mask. A smooth field around the ellipse modulates a broad spectral gain near normalized band position 0.45 and a broad loss near 0.80. Field strength increases as `0.60 + day / 140`. The base spectrum combines a smooth logistic transition and a sinusoidal term. Each visit uses a deterministic day-specific random stream with additive uniform noise bounded by ±0.012 before conversion to `float32`.

Rows and columns are zero-based scene coordinates aligned across all visits. Spectra use dimensionless simulated values and zero-based band indices 0–203. The dataset has no acquisition timestamps, wavelengths, physical calibration, georeferencing, or laboratory-confirmed disease labels. The masks represent the simulator’s spatial state. The temporal projection predicts a single scene-level fraction and produces no future mask.

## Historical indicators

All visits have 1,024 finite pixels. The stress fraction divides the count of `true` mask cells by the valid pixel count. The report also includes the complementary normal pixel count, the mean spectrum over all pixels, and means by procedural class. An absent class has count zero and a `null` mean spectrum. The spectral contrast subtracts the mean of loss-window bands 153–172 from the mean of gain-window bands 82–101 in the scene spectrum, with both windows inclusive. It is a dimensionless descriptive indicator. The projection uses the stress fraction only.

| Simulation day | Valid pixels | Normal pixels | Stress pixels | Stress fraction |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,024 | 897 | 127 | 0.124023 |
| 7 | 1,024 | 865 | 159 | 0.155273 |
| 14 | 1,024 | 837 | 187 | 0.182617 |
| 21 | 1,024 | 803 | 221 | 0.215820 |
| 28 | 1,024 | 771 | 253 | 0.247070 |

The timeline lists the five historical days and the three projection horizons. The observation endpoint serves the 204-band summaries and the 32 × 32 row-major procedural mask for a historical day. Held-out data appear in the separate evaluation endpoint. [API reference](API_REFERENCE.md#synthetic-temporal-demonstration-f77f78) · [Spectral progression figure](../data/processed/reports/synthetic_temporal/spectral_progression.png)

## Reproduction and GIS scope

From the repository root, run the offline experiment into a new directory. The approved run used `data/processed/reports/synthetic_temporal` as its output directory.

```powershell
.\.venv\Scripts\python.exe -m src.ml.run_synthetic_temporal --seed 42 --output-dir data/processed/reports/synthetic_temporal_reproduction
```

The runner saves derived arrays and figures. Raw cubes remain in memory. The API reads the fixed approved directory and verifies the separately reviewed SHA-256 pins. Reproducing a run in a new directory leaves the approved API artifacts and pins in place. [Experiment configuration](../data/processed/reports/synthetic_temporal/experiment_config.json) · [Integrity manifest](../backend/app/services/temporal_demo_integrity.json)

The existing 64 × 64 × 8 and 32 × 32 × 204 GeoTIFF demo fixtures use synthetic EPSG:32643 geometry at 10 metres per pixel. F7.9 can demonstrate footprint or boundary area with those fixtures as a separate GIS exercise. The temporal scene provides scene-relative fractions only and has no area in geographic units. [GIS fixture test](../tests/test_f4_6_geospatial.py)
