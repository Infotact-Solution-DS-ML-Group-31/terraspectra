# F7.10 Integrated verification and proposed checkpoint

## Implementation and scientific scope

F7.1–F7.3 traced requirements, assessed the available data, and audited the spatial architectures. F7.4 evaluated a compact 3D-CNN, ViT and hybrid on 20 generated scenes partitioned by scene, with a separate visualization scene. Spatial Intelligence shows the held-out patch metrics and 4 × 4 patch predictions from the pinned evidence. The temporal demonstration has five historical procedural observations and three later holdouts from the same generated scene. It supplies scalar trend and persistence projections at 7, 14 and 21 days. GIS measures thresholded spectral anomaly area on supported georeferenced rasters.

The offline experiments write derived files, and FastAPI validates file sizes, paths, schemas, and SHA-256 pins before returning evidence. The React views lazy-load through the shared API client. VINIoT mean-spectrum evaluation and restricted training-specimen replay are separate from the spatial and temporal demonstrations. Public inference returns HTTP 503. The spatial predictions and historical stress masks establish no independently validated real spatial classification or disease segmentation. The scalar projection establishes no verified three-week disease forecasting accuracy. GIS area describes spectral differences and establishes no real disease-risk acreage estimate.

## Maintained workspace verification

Windows Python 3.14.6 used the existing project virtual environment and a fresh pytest temporary directory. The full suite passed **905 tests, with 4 skips, 0 failures and 2 warnings in 144.41 s**. The skipped cases were one neural artifact symlink test (`Symbolic link creation unavailable.`), two spatial service symlink tests (`Symbolic links are unavailable in this environment.`), and one temporal symlink test (`Windows symlink privilege unavailable.`). The warnings were the Starlette `TestClient` HTTP client deprecation and the deliberately duplicated `same.txt` entry in the USDA archive fixture.

`npx tsc --noEmit` passed. Vite 6.4.6 transformed 3,010 modules and built the production bundle in **44.47 s**. The npm scripts contain no lint command. The main and GIS chunks exceeded Vite's 500 kB advisory threshold.

| JavaScript chunk | Minified kB | Gzip kB |
| --- | ---: | ---: |
| Main | 656.05 | 184.01 |
| GIS Dashboard | 946.33 | 261.85 |
| Spatial Intelligence, lazy | 32.66 | 9.27 |
| Temporal Intelligence, lazy | 24.49 | 7.39 |
| PCA Analysis | 8.13 | 2.82 |
| Clustering | 12.17 | 3.95 |
| WebGL | 19.03 | 6.67 |
| WebGPU | 16.76 | 5.00 |
| Expression | 1.19 | 0.51 |
| Shield alert | 0.52 | 0.36 |
| Card | 0.21 | 0.18 |

The generated CSS was 29.75 kB minified and 6.20 kB gzip. `index.html` was 0.60 kB and 0.38 kB gzip.

## API audit

| Requests | Verified result |
| --- | --- |
| `GET /api/spatial-demo/status`, `/evaluation`, `/prediction-map`, `/prediction-map/image` | All 200. Three model evaluations and 16 valid probability pairs. Map counts were 10 normal and six stress patches. PNG decoded and carried synthetic provenance headers. |
| `GET /api/temporal-demo/status`, `/timeline`, `/projection`, `/evaluation` | All 200. Forecast origin 28, horizons 7, 14 and 21. Separate projections and held-out outcomes agreed on aligned prediction values. |
| `GET /api/temporal-demo/observations/{day}` | 200 for 0, 7, 14, 21 and 28. The 204-band summaries and counts matched the masks. Days 35, 42 and 49 returned 404. `7.5` returned 422. |
| Missing evidence for both demonstrations | Status returned 200 and `available=false`. All seven tested evidence routes returned sanitized 503 responses. |
| `GET /api/geospatial/rasters/synthetic-geotiff/anomaly-area?threshold=0.01` | 200. EPSG:32643, 100 m² per pixel, 2,048 of 4,092 valid pixels. The count ratio, 204,800 m², 20.48 ha and acre conversion agreed. |
| `POST /api/inference/predict` | 503 `model_unavailable`. |
| Restricted VINIoT | Status returned 503 with the flag unset. With the existing flag enabled in the test process, all nine fitted artifacts returned 200 for a verified training specimen and remained publicly ineligible. |

The JSON audit checked finite numbers and synthetic provenance flags. The full suite also exercised malformed evidence, temporary GIS fixtures, and public inference restrictions.

## Frozen evidence

- VINIoT evaluation registration verified all **9** frozen report fingerprints in a read-only dry run. The MLP and 1D-CNN retained 204 unique evaluation specimens and 612 repeated predictions each.
- The VINIoT export dry run verified **8** candidate report pins and the pinned evaluation and source inputs. Parity passed for **422 vectors** across the two artifacts, with zero maximum absolute difference in preprocessing, logits and probabilities and zero prediction mismatches. The dry run wrote zero artifacts or manifests.
- All **18** registered model manifests validated and matched their committed Git blobs. All **9** registered artifacts matched both their committed bytes and manifest SHA-256 values. The before-and-after check covered **216** existing artifacts and evidence files.
- All **7** spatial pins and **8** temporal pins matched. The 14 spatial smoke-run files matched the independently recorded F7.9 hashes. All three full and three smoke checkpoint hashes also agreed with the saved evaluation summaries and checkpoint sidecars. The verification read checkpoint bytes without loading them.

| Full spatial checkpoint | Checkpoint bytes | Sidecar bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `cnn3d.pt` | 16,499 | 913 | `dd3df1d4a24a1bc5cd53f0e4a99a6d6b68a9c9f670e13e1912310e25e9ef8436` |
| `vit.pt` | 93,887 | 994 | `c8b1155e1937b0648147b1a9cf4262b63b9e52239728c0cfd306f171813464b4` |
| `hybrid.pt` | 113,445 | 1,294 | `8a40e78bd9df1ba6f9fa2a8a62793373119c4c88758e9d10d1943e200ab6a4fc` |

## Checkpoint scope

The [exact 91-file allowlist](phase_f7_10_checkpoint_allowlist.txt) is the proposed delta from `83f66df1cd8774a39930c35c123146ff96d1f498` on `wip/f6-inference-infrastructure`. It includes 15 pinned report and figure files and 13 reviewed screenshots, totaling **2,132,572 bytes**. The two integrity manifests add 1,622 bytes. The `.gitattributes` change preserves report and manifest bytes across Git checkouts.

The three full spatial weights and their sidecars total **227,032 bytes**. They are optional archives of the exact fitted state for future offline inference or weight-recovery checks. The demo API and the reproduction commands do not require those archived weights. Exact cross-platform retraining parity was outside F7.10. The optional full-run `model_comparison.csv` is 703 bytes and duplicates the approved evaluation summary. The 14 optional smoke-run files total **376,587 bytes**. All remain local and outside the proposed checkpoint. The allowlist also excludes raw datasets, generated GeoTIFF fixtures, dependency trees, build outputs, caches, and unrelated prior-phase reports and screenshots.

## Artifact and screenshot inventory

All files below contain generated F7 evidence or captures of the synthetic demonstrations. The JSON and CSV audit found no absolute local paths, email addresses or credential fields in the proposed data artifacts. All 13 screenshots decoded as nonempty 1440 × 1040 PNGs, had no embedded text metadata and were inspected visually. Their panels and limitations match the inventory, with no visible secrets or personal information. This review supports the checkpoint proposal. Any external redistribution still requires the project's release and licensing decision.

| Pinned artifact | Bytes | Purpose |
| --- | ---: | --- |
| Spatial `dataset_summary.json` | 12,787 | Synthetic scene grouping and partition counts |
| Spatial `evaluation_summary.json` | 3,650 | Test metrics, checkpoint digests and summary |
| Spatial `experiment_config.json` | 2,202 | Simulation and training configuration |
| Spatial `spatial_prediction_summary.json` | 2,578 | Patch classes, coverage and scores |
| Spatial `synthetic_spatial_prediction.png` | 125,044 | Reviewed four-panel synthetic patch figure |
| Spatial `test_predictions.csv` | 19,297 | Held-out patch targets and probabilities |
| Spatial `training_histories.json` | 6,204 | Epoch-level training and validation evidence |
| Temporal `evaluation_summary.json` | 2,830 | Held-out targets, predictions and errors |
| Temporal `experiment_config.json` | 1,330 | Generator settings and split days |
| Temporal `historical_observations.json` | 178,921 | Five procedural masks, counts and mean spectra |
| Temporal `projection_results.json` | 1,977 | Trend, persistence and horizon predictions |
| Temporal `sequence_summary.json` | 1,654 | Scene identity, timeline and axis semantics |
| Temporal `spectral_progression.png` | 139,271 | Reviewed history and mask figure |
| Temporal `temporal_predictions.csv` | 1,116 | Held-out outcomes and per-horizon errors |
| Temporal `temporal_projection.png` | 74,966 | Reviewed projection and error figure |
| `spatial_demo_integrity.json` | 764 | Seven pinned spatial digests |
| `temporal_demo_integrity.json` | 858 | Eight pinned temporal digests |

| Reviewed screenshot | Bytes | Visible evidence |
| --- | ---: | --- |
| [verification_spatial_model_comparison.png](../outputs/verification_spatial_model_comparison.png) | 115,899 | Test metrics and majority baseline |
| [verification_spatial_cnn3d_evaluation.png](../outputs/verification_spatial_cnn3d_evaluation.png) | 119,133 | 3D-CNN metrics, confusion matrix and training curves |
| [verification_spatial_vit_evaluation.png](../outputs/verification_spatial_vit_evaluation.png) | 114,029 | ViT metrics and selected epoch |
| [verification_spatial_hybrid_evaluation.png](../outputs/verification_spatial_hybrid_evaluation.png) | 117,239 | Hybrid metrics and training evidence |
| [verification_spatial_patch_classification.png](../outputs/verification_spatial_patch_classification.png) | 184,575 | Patch labels, scene dimensions and reviewed PNG |
| [verification_spatial_stress_scores.png](../outputs/verification_spatial_stress_scores.png) | 196,408 | Patch score grid and inspector |
| [verification_temporal_overview.png](../outputs/verification_temporal_overview.png) | 103,732 | Sequence scope and initial historical observation |
| [verification_temporal_history_day0.png](../outputs/verification_temporal_history_day0.png) | 94,250 | Day 0 mask and counts |
| [verification_temporal_history_day28.png](../outputs/verification_temporal_history_day28.png) | 94,294 | Day 28 mask and counts |
| [verification_temporal_spectral_progression.png](../outputs/verification_temporal_spectral_progression.png) | 92,474 | 204-band scene and class means |
| [verification_temporal_projection.png](../outputs/verification_temporal_projection.png) | 106,615 | Forecast origin, trends, and held-out markers |
| [verification_temporal_evaluation.png](../outputs/verification_temporal_evaluation.png) | 104,816 | Fraction-unit metrics and per-horizon table |
| [verification_gis_anomaly_area.png](../outputs/verification_gis_anomaly_area.png) | 115,281 | Synthetic EPSG:32643 threshold, area and limits |

## Isolated Git snapshot

A new temporary index started at `HEAD`. It used a separate writable Git object directory and the maintained object database as a read-only alternate. The exact allowlist produced a 91-path delta and an export of 643 files outside the maintained repository. Source imports resolved inside the export with ambient `PYTHONPATH` removed. The test interpreter was the absolute path to the maintained `.venv` interpreter. The export contained the pinned demonstrations and excluded original raw data, local generated raster fixtures, archived checkpoints, and smoke-run outputs. GIS tests generated temporary fixtures independently.

| Verification in export | Passed | Skipped | Failed | Warnings | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused spatial, temporal and GIS | 108 | 3 | 0 | 1 | 27.17 s |
| Full Python suite | 892 | 17 | 0 | 2 | 107.23 s |

The full run had the same four Windows symlink skips as the maintained workspace. The other 13 skips came from existing explicit original-data prerequisites:

| Exact pytest prerequisite | Tests skipped |
| --- | ---: |
| `Original Botrytis cubes required: 2436, 2973, 3079` | 3 |
| `Original Botrytis metadata.tsv required` | 7 |
| `Local preview assets required: 2436` | 1 |
| `Original Botrytis cube/header prerequisites: 2436.npz, 2973.npz, 3079.npz, 2436.hdr` | 1 |
| `Original Botrytis 3079.npz required for live validation` | 1 |

Both VINIoT dry runs passed in the export with the same nine evaluation fingerprints, eight candidate pins, and zero differences across all 422 parity vectors. All 15 demonstration digests, the integrity manifest bytes, the 27 registered model files and all 13 screenshots matched the maintained workspace after export.

Clean `npm ci --offline --no-audit --no-fund` installed **240 packages** from the existing npm cache in **30 s**. npm printed the existing Recharts 2.15.4 deprecation notice. `npx tsc --noEmit` passed. The default Vite config loader encountered a Windows access error when traversing an ancestor of the external temporary path. Re-running `npm run build -- --configLoader runner` from that same export passed in **14.00 s** without modifying source or config. The main, GIS, spatial and temporal JavaScript chunks were **656.05**, **946.49**, **32.66** and **24.49 kB** minified, respectively. The advisory for the main and GIS chunks remained. The standard build passed in the maintained workspace with the default loader.

The final export refresh contained documentation updates only relative to the tested temporary tree. Whitespace checks passed on the working diff and the proposed index delta. The real index SHA-256 matched its initial value and had no staged paths. No application or test code needed corrective changes during F7.10.

## Remaining work

F8 can profile and reduce the main and GIS bundles, and address chart dependency maintenance separately. F9 can complete the final release verification, licensing and distribution decisions, and update the binary report and presentation. This checkpoint covers the verified Windows software paths and frozen evidence. A fresh Python install, broader deployment validation and independent real biological validation remain open. Staging the real Git index requires approval.
