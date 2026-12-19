# TerraSpectra Testing and Verification Report

## Scope and scientific interpretation

The historical sections below describe F4.7 and F5.1. The F6.11 checkpoint is appended separately. Test results are evidence that specified software paths behave as tested; they **do not measure disease-prediction accuracy**. Synthetic forward passes, fixtures, and checkpoint round trips are software tests, not biological evidence.

## F4.7 automated test baseline

| Test group | Result | Runtime | Warnings |
|---|---:|---:|---|
| Focused geospatial, ingestion/upload, API, ML and inference regression suite (F4.7 baseline) | 70 passed | 28.27 s | 1 Starlette deprecation |
| Full Python test suite (F4.7 baseline) | 133 passed | 52.84 s | 1 Starlette deprecation |
| Full Python suite rerun during F5.1 | 133 passed | 84.93 s | 1 Starlette deprecation |

Warning recorded: Starlette's `TestClient` usage with `httpx` is deprecated and suggests `httpx2`. The test command completed successfully; the warning was not suppressed.

Coverage includes:

- NPZ/MAT/HDF5/GeoTIFF adapter metadata, ambiguity handling, finite and nodata masks, and windowed reads.
- Grouped biological splits, duplicate-content leakage prevention, feature extraction and classical pipeline execution.
- Deep-learning 3D-CNN, ViT and hybrid forward/backward/software checkpoint checks, including 204-band smoke tests and checkpoint checksum/synthetic-status rejection.
- Upload file signatures, size/resource limits, validation and API responses.
- GeoTIFF CRS/transform/axis alignment, synthetic 204-band handling, bounded tile reads/stitching, overlap reconstruction, and missing-coverage checks.
- GeoJSON geometry validation, holes/feature collections, area conversion, anomaly scoring, and metadata-safe exports.
- API behavior including unavailable model eligibility and public prediction responses.

The test fixtures are synthetic or structural checks. They do not form a labeled, independent biological evaluation set.

## Analytical results from real source data

These are exploratory real-cube analyses, separate from software-test results:

- Real-data PCA was independently fitted to image 2436 and image 3079; image 2973 was skipped because no appropriate ROI mask was available. Reported PC1/PC2/PC3 variance was 57.66%/21.65%/5.53% for 2436 and 73.22%/21.41%/3.65% for 3079. These values describe within-cube dimensionality, not disease prediction.
- Per-cube exploratory K-Means and normalization-sensitivity investigations are documented in the phase reports. Clusters and visual ROI comparisons are not disease labels.
- At the F4.7 checkpoint no real supervised classifier was trained/evaluated; later VINIoT exploratory results are described below.

## Frontend and dependency verification

- Vite 6.4.6 production build ran TypeScript (`tsc`) and Vite successfully; 3,000 modules transformed; F4.7 baseline runtime 20.21 s.
- F5.1 rerun also passed TypeScript and the production build; runtime 32.48 s.
- Advisory bundle warnings: main JS chunk 608.61 kB and GIS chunk 941.37 kB after minification.
- `npm audit`: zero vulnerabilities on the F4.7 baseline and F5.1 rerun.
- `npm ci --dry-run`: passed in the maintained checkout. The F5.1 fresh-clone attempt additionally records whether a clean `npm ci` and build completed in the phase summary.
- Clean-clone `npm ci` emitted a deprecation warning for `recharts@2.15.4` (2.x is no longer actively maintained; the warning recommends Recharts 3). The lockfile install completed and `npm audit` found zero vulnerabilities; no dependency upgrade was made as part of this documentation task.

## Browser checks and limitations

Automated browser checks loaded Overview, Dataset Explorer, Spectral Analytics, ROI Comparison, PCA, Clustering, Quality & Reports, Model Explorer, Disease Prediction, and GIS Dashboard. No browser console errors were observed during those checks. Prediction showed the unavailable state. GIS interactions included synthetic raster upload, band and opacity controls, synthetic boundary and area display, and an anomaly overlay response.

Map pan/zoom gestures were sent, but visual raster and boundary alignment were not conclusively confirmed. The browser harness did not honor a reduced viewport. The backend logged HTTP 200 for a file download route, but the browser harness did not surface a Download object or confirm a client-saved file. These remain manual browser checks; HTTP 200 is not taken as proof of browser-side saving.

## Export round-trip

The generated selected-band and anomaly score GeoTIFFs were reopened with Rasterio:

| Property | Selected-band export | Anomaly export |
|---|---|---|
| Driver / validity | GTiff; opened successfully | GTiff; opened successfully |
| CRS | EPSG:32643 | EPSG:32643 |
| Transform | `(10, 0, 500000, 0, -10, 2000000)` | `(10, 0, 500000, 0, -10, 2000000)` |
| Dimensions / bands | 64×64 / 1 | 64×64 / 1 |
| Nodata | `-9999` | NaN |
| Mask | 4 invalid source pixels retained | 4 invalid pixels retained as nodata |

These are synthetic demonstration exports, not agricultural outputs.

## F5.1 reproduction record

A shallow clone at F4.7 commit `5a2b700b5ee8c666628aaf096f8b5ebace316687` was reconstructed without copying ignored files:

- Fresh Python 3.14 virtual environment; `requirements.txt` and optional CPU PyTorch requirements both installed successfully.
- All three fixture generators completed: synthetic HDF5, 8-band GeoTIFF plus GeoJSON boundary, and 204-band GeoTIFF.
- Clean frontend `npm ci` installed 240 packages and reported zero vulnerabilities. It emitted the Recharts 2.15.4 deprecation warning recorded above.
- Clean-clone TypeScript/production build passed; 3,000 modules transformed; main/GIS bundles were 608.66/941.52 kB; build emitted the advisory large-chunk warning.
- FastAPI `TestClient` smoke checks returned HTTP 200 for `/api/health`, `/api/geospatial/status`, and `/api/geospatial/rasters`; the synthetic raster appeared as 64×64, 8-band EPSG:32643.
- A Uvicorn process was not started from the fresh clone; actual local backend/frontend startup was verified separately in the F4.7 maintained environment. No browser run was performed from this clean clone.

The structured record is in [`phase_f5_1_summary.json`](../data/processed/reports/phase_f5_1_summary.json).


## F6.11 checkpoint

See [integration verification](phase_f6_11_neural_inference_integration.md). Full suite 785 passed, one skipped (symbolic-link creation unavailable), two warnings, 73.15 s before final Model Explorer corrections. Warnings: Starlette TestClient/httpx deprecation and deliberate duplicate ZIP entry fixture. Nine successful prediction requests, ten rejected requests and five disabled-flag checks; 422 parity comparisons. Build passed before final corrections; subsequent build completion reported but log not supplied. Screenshot presence does not prove every browser interaction. No new npm audit or fresh dependency installation verified. Subsequent isolated Git snapshot results are recorded below.


### F6.11 staged snapshot verification (2026-12-16)

The maintained workspace passed 785 tests, with one environment-related skip and two warnings (69.85 s). The 120-file Git index snapshot exported 570 files, with 32/32 pinned fingerprints intact. The focused suite passed 487 tests (one skip); the full isolated suite returned **769 passed, 16 failed, one skipped** (56.72 s). Failures exposed local Botrytis data/preview prerequisites, an untracked suitability report, missing generated GIS fixtures and a missing-metadata API exception. Both neural artifact parity checks passed (422 model-vector comparisons); the model list contained nine fitted entries. The isolated backend audit reported success, although only eight individual prediction lines were retained. Clean npm ci installed 240 packages, reported zero vulnerabilities, and TypeScript/Vite build succeeded in 15.41 s. Python dependencies were reused, not freshly installed. The Recharts deprecation and large-chunk warnings remain.

F6.11.9N introduces explicit original-data prerequisites, temporary GIS fixtures and missing-data regression checks. The revised test results are recorded in the following section.; the above failed baseline is retained.

## F6.11.9N final robustness verification — 16 December 2026

| Verification | Passed | Skipped | Failed | Runtime |
|---|---:|---:|---:|---:|
| Affected regression modules | 55 | 0 | 0 | 23.10 s |
| Maintained workspace | 792 | 1 | 0 | 69.79 s |
| Corrected isolated snapshot | 779 | 14 | 0 | 57.75 s |

The initial isolated snapshot produced 16 failures caused
by unavailable local datasets, generated GIS fixtures,
an untracked report, and missing-metadata handling.

The corrective implementation resolved these failures
without removing the original scientific assertions.

The corrected isolated snapshot excludes original raw
datasets and previously generated GIS fixtures.

Thirteen real-data integration tests are explicitly
skipped when their required original files are absent.
All thirteen passed in the maintained workspace.

One symbolic-link security test remains skipped because
symbolic-link creation is unavailable in the tested
Windows environment.

Both neural evaluation registration and artifact export
dry runs passed. All 422 numerical parity comparisons
produced zero differences and zero prediction mismatches.

The existing Python environment was reused. Fresh Python
dependency installation and cross-platform compatibility
were not verified by this checkpoint.

These results establish software reproducibility within
the tested environment, not independent scientific
disease validation.

## F7.10 integrated verification

The maintained Windows workspace passed 905 tests in 144.41 s, with four symlink-privilege skips and zero failures. The two warnings came from Starlette's TestClient HTTP client deprecation and the deliberate duplicate ZIP-entry fixture. TypeScript and Vite passed in the maintained workspace. The build took 44.47 s and retained the large-chunk advisory.

The 91-path isolated snapshot passed 108 focused tests in 27.17 s and 892 full-suite tests in 107.23 s, with zero failures. The full run skipped four Windows symlink tests and 13 explicit original-data prerequisites. The existing Python environment was reused. A clean offline `npm ci` and TypeScript check passed. After a temporary-path access error with Vite's default config loader, the isolated production build passed with `--configLoader runner` in 14.00 s. [F7.10 integrated verification](phase_f7_10_integrated_verification.md)

## F8 final verification

F8.4 verified fresh Windows Python installation of the core and optional CPU neural dependencies from cached wheels. F8.5 passed 45 production-browser/API scenarios and 92 focused tests, with one Windows symlink skip. Chrome completed both GIS downloads, and Rasterio matched the exports to the disposable source raster. Public inference and scientific eligibility remained disabled. [Offline environment](phase_f8_4_security_reproducibility_audit.md) · [F8.5 browser checks](phase_f8_5_end_to_end_browser_verification.md)

F8.6 maintained full regression passed **913 tests** in 115.16 seconds, with four Windows symlink-privilege skips, the two existing warnings and zero failures. The eight F8 upload lifecycle cases are included. The isolated Git export passed **900 tests** in 116.97 seconds, with the same warnings and symlink skips, 13 explicit original-data prerequisite skips and zero failures. Clean offline npm installation and TypeScript passed. Vite's runner loader built the isolated production bundle after the default loader encountered the known Windows path-access error. [Final release verification](phase_f8_6_final_release_verification.md)
