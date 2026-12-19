# F8.6 Final release verification

Candidate baseline `b44b1df` on `wip/f6-inference-infrastructure`. Both full suites and both production builds passed. The verified checkpoint is ready for the F9 report, presentation, and submission package for the loopback, single-worker research demonstration.

## Application scope

The 13 views cover dataset exploration, spectral/ROI analysis, PCA and clustering, quality and reports, upload validation, Model Explorer, restricted replay, GIS, and the two synthetic Intelligence demonstrations. F8 added on-demand chart loading, busy-delete protection, keyboard-accessible Overview table scrolling, stale-response guards for cube selection, and the corrected ROI pair keys. [Application audit](phase_f8_1_final_application_audit.md) · [Browser verification](phase_f8_5_end_to_end_browser_verification.md)

## Maintained verification

Windows Python 3.14.6, Node 22.23.1 and npm 10.9.8. The maintained virtual environment ran the full `pytest tests/ -q` suite with `-rs` and a fresh temporary directory. The run passed **913**, skipped **four**, and failed **zero** in **115.16 s**. The skip reasons were:

- `tests/test_neural_artifact.py:70` (one), “Symbolic link creation unavailable.”
- `tests/test_spatial_demo_service.py:122` (two), “Symbolic links are unavailable in this environment.”
- `tests/test_temporal_demo_api.py:200` (one), “Windows symlink privilege unavailable.”

The two warnings were Starlette's TestClient HTTP client deprecation and the deliberate duplicate `same.txt` entry in the USDA archive fixture.

## Frontend

The maintained standalone TypeScript check and production build passed. Vite 6.4.6 built 3,010 modules in 21.23 s using its default config loader.

| Production measurement | Maintained |
| --- | ---: |
| Entry and initial required JavaScript, minified bytes | 192,099 |
| Entry and initial required JavaScript, gzip bytes | 59,160 |
| GIS chunk, minified bytes | 946,331 |
| Spatial chunk, minified bytes | 32,829 |
| Temporal chunk, minified bytes | 24,579 |
| Total JavaScript, minified bytes | 1,719,469 |
| JavaScript chunks | 19 |

The emitted HTML and static import graph require one JavaScript module for Overview. The reduction against F7 is **70.72% minified** from 656,049 bytes and **67.85% gzip** from 184,009 bytes. The earlier F8.2 cold-browser measurement found **67.87%** lower JavaScript transfer for that build. F8.6 measured emitted assets. GIS remains the only chunk above Vite's 500 kB advisory threshold. [F8.2 methodology](phase_f8_2_frontend_performance_optimization.md)

## Browser and visual evidence

F8.5 passed 45 browser/API scenarios across the 13 views with no unresolved failures. The Overview table scrolled by keyboard, priority views fit down to 320 px, and the three direct hash routes survived reload and browser history navigation. Chrome completed two GIS downloads and Rasterio matched their pixels, CRS, transform and nodata to the disposable raster. The three stale-data defects and the ROI pairing defect passed their focused browser retests. This release phase re-opened all ten PNGs, verified their signatures and decoded pixels, and found no embedded PNG metadata. The replay screenshot contains documented dataset provenance and a specimen code, with no visible credentials, personal names or machine-local paths.

| Screenshot | Dimensions | Bytes |
| --- | ---: | ---: |
| `verification_overview_responsive_320.png` | 320 × 820 | 48,233 |
| `verification_overview_responsive_390.png` | 390 × 820 | 47,897 |
| `verification_final_overview.png` | 1440 × 900 | 136,119 |
| `verification_final_model_explorer.png` | 1440 × 900 | 144,230 |
| `verification_final_experimental_prediction.png` | 1440 × 900 | 117,406 |
| `verification_final_gis_dashboard.png` | 1440 × 900 | 104,524 |
| `verification_final_spatial_intelligence.png` | 1440 × 900 | 106,589 |
| `verification_final_temporal_intelligence.png` | 1440 × 900 | 99,297 |
| `verification_final_mobile_overview.png` | 320 × 820 | 47,893 |
| `verification_final_mobile_temporal.png` | 390 × 820 | 35,363 |
| **Total** | | **887,551** |

[Screenshot inventory](screenshots/README.md#reviewed-f8-captures) · [Browser verification](phase_f8_5_end_to_end_browser_verification.md)

## API verification

The maintained FastAPI TestClient check verified health, the original cube catalog and metadata, the 204-band spectral profile, all three ROI pairings, quality, PCA and clustering. The isolated client verified the portable routes with the original-data prerequisites absent. Both clients checked temporary NPZ upload, validation, deletion and subsequent 404, 25 model registry entries, 612 nested MLP predictions and zero public-eligible models.

Both verified all four spatial operations and all five temporal operations, including the PNG response and synthetic provenance. The temporal observation route returned 404 for an unavailable held-out day and 422 for a malformed day. At threshold 0.010 the temporary projected GIS fixture returned 2,048 of 4,092 valid pixels, or 204,800 m². The full suites exercised sanitized missing-evidence responses, concurrent upload/delete conflicts and retry, and sanitized filesystem-delete failures using temporary inputs. Every recognized public prediction request returned 503 with experimental replay disabled and enabled. With explicit opt-in, all nine registered VINIoT models replayed a saved training specimen.

## Evidence integrity

- All 338 previously captured maintained files matched their SHA-256 inventory. The 284 Git-carried paths had no data/model/output diff against `b44b1df`.
- Seven spatial pins and eight temporal pins matched on both trees. All 18 registered manifests and nine fitted artifacts were present and verified.
- Both VINIoT registration dry runs verified nine report fingerprints. Both artifact-export dry runs verified eight candidate report pins and **422** reference-to-artifact comparisons (204 saved vectors and seven synthetic probes per neural model). Maximum preprocessing, logit and probability differences were zero, and no prediction differed. The dry runs wrote no reports, artifacts or manifests.
- The three full and three smoke spatial checkpoints matched the saved evaluation digests and checksum sidecars in the maintained workspace. The weights and sidecars, separate smoke reports and local full comparison CSV remain excluded by design. The spatial API serves the pinned full experiment reports and PNG without opening any of those checkpoints.
- In the Git export, 281 carried evidence paths matched the maintained file bytes. Three unpinned JSON files had Git line-ending conversions only. Normalized bytes and parsed values matched for `data/processed/ml/model_registry.json`, `data/processed/reports/phase_f2_acquisition_manifest.json`, and `data/processed/reports/phase_f4_2_1_verification.json`. Existing Git attributes preserved every pinned artifact exactly.

## Installation and deployment limits

The isolated run reused the separate F8.4 Windows environment that was freshly installed offline from cached wheels for core Python and optional CPU PyTorch. `pip check` passed during F8.6. The maintained environment was preserved. The clean isolated `npm ci --offline --no-audit --no-fund` installed 240 locked packages in 29 s and reported the existing Recharts 2.15.4 maintenance deprecation. The F8.4 npm advisory requests could not reach the registry and the Python advisory scanner was unavailable. Dependency vulnerability coverage remains incomplete. [F8.4 audit](phase_f8_4_security_reproducibility_audit.md)

The supported configuration is one Uvicorn worker on loopback. Upload ownership and operation reservations are process-local. A shared or public service requires per-user authorization, production storage and lifecycle controls, deployment validation, and current dependency vulnerability coverage.

## Isolated verification and checkpoint

An index initialized from `b44b1df` used a temporary object directory with the maintained object database as a read-only alternate. The [exact allowlist](phase_f8_6_checkpoint_allowlist.txt) produced 39 changed paths, comprising 21 modifications and 18 additions, and a 661-file Git checkout outside the maintained repository. The export excluded original datasets, generated GIS fixtures and exports, optional checkpoints, prior untracked work and dependency/build directories. It included the pinned spatial and temporal reports and figures, VINIoT derived features, reports, manifests and fitted artifacts. Python imports resolved inside the exported source tree.

The isolated full suite passed **900**, skipped **17**, and failed **zero** in **116.97 s**. It recorded the same two warnings and four symlink skips as the maintained run. The additional 13 skips came from existing source-data prerequisites:

| Exact prerequisite reason | Skips |
| --- | ---: |
| Original Botrytis cubes required: 2436, 2973, 3079 | 3 |
| Original Botrytis metadata.tsv required | 7 |
| Local preview assets required: 2436 | 1 |
| Original Botrytis cube/header prerequisites: 2436.npz, 2973.npz, 3079.npz, 2436.hdr | 1 |
| Original Botrytis 3079.npz required for live validation | 1 |

After clean offline npm installation and a passing standalone TypeScript check, Vite's default config loader encountered a Windows ancestor-directory access error. The runner loader passed in **19.01 s** using the same source and Vite 6.4.6. The isolated initial entry was **192,099 minified bytes** and **59,157 gzip bytes**. GIS was 946,485 minified bytes, the spatial chunk 32,829 bytes and the temporal chunk 24,579 bytes. The only size advisory was GIS.

The final export was compared against the tested candidate across all 661 files. The later differences were documentation only. Tested source, tests, configuration, dependencies' declarations, screenshots and all pinned evidence matched byte for byte. The final delta matched the allowlist exactly. Temporary-index and maintained working-diff whitespace checks passed. The real index retained its original SHA-256 and had zero staged paths.

The ten new screenshot artifacts total **887,551 bytes**. The allowlist contains backend upload/GIS changes, frontend changes, one regression test module, six phase records, updated user and engineering documentation, and the allowlist itself. It includes no dependency or configuration change. Optional checkpoint and smoke archives remain local.

## Scientific limits

- VINIoT evaluated 204 candidate specimens using grouped exploratory mean-spectrum evidence. The opt-in workflow replays saved training specimens. The final artifacts lack independent validation.
- Spatial results cover 20 generated 204-band evaluation scenes, including four held-out scenes with 64 patches. The standalone 3D-CNN and hybrid both reached 95.31% accuracy. Macro F1 was 94.10% for the standalone 3D-CNN and 93.88% for the hybrid. ViT matched the majority baseline at 42.86% macro F1. The scene-relative 4 × 4 map classifies patches. Independent real disease segmentation remains unverified.
- Temporal results use five historical and three held-out observations of one procedural sequence. The 7-, 14- and 21-day scalar projections achieved fraction MAE 0.018555 for the linear trend and 0.079102 for persistence. Real three-week disease forecast accuracy remains unverified.
- GIS reports planar thresholded spectral anomaly area on a supported projected grid. Infected acreage remains unverified.

## F9 handoff

Refresh the final report and presentation with the scoped evidence, test totals and current screenshots. Align the demo guide and submission checklist with the validated environment, raw-data prerequisites and release restrictions. The existing report and presentation binaries remain untouched by F8.6. Staging or committing the proposed checkpoint requires explicit approval.
