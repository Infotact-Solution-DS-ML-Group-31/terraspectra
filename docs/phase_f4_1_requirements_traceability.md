# TerraSpectra — Phase F4.1 Requirements Traceability Matrix

**Audit date:** 2026-11-30
**Commit:** `05b628748807a518aea85442e64fba4abf923df3`
**Status key:** COMPLETE | PARTIAL | MISSING | BLOCKED BY DATA | BLOCKED BY HARDWARE | NOT APPLICABLE

---

## Traceability Table

### REQ-01: Hyperspectral data ingestion

| Field | Value |
|---|---|
| **Status** | PARTIAL |
| **Existing implementation** | NPZ loading (`src/data/real_dataset_loader.py`), TSV metadata parsing (`backend/app/services/dataset_service.py`), HDF5 synthetic mock (`src/data/create_synthetic_dataset.py`) |
| **Evidence** | `tests/test_api.py::test_list_datasets`, `tests/test_api.py::test_dataset_metadata`, `data/raw/tomato_botrytis/*.npz` |
| **Remaining work** | File upload endpoint (POST); streaming ingestion for cubes beyond the 3 local examples; GeoTIFF/ENVI binary ingestion |
| **Dependencies** | None (NPZ loader complete); backend upload endpoint needed |
| **Priority** | High |
| **Estimated effort** | 6–10 h |

---

### REQ-02: 200+ band data support

| Field | Value |
|---|---|
| **Status** | COMPLETE |
| **Existing implementation** | All 3 cubes are 512×512×204 bands; PCA, clustering, and spectral services operate on full 204-band arrays |
| **Evidence** | `dataset_inventory.json` → `spectral_bands: 204`; `backend/app/services/spectral_service.py`; `tests/test_api.py::test_list_datasets` |
| **Remaining work** | None for 204-band support; other sensor band counts (550-band Zenodo, 300/168-band USDA) would need loader generalisation |
| **Dependencies** | None |
| **Priority** | — |
| **Estimated effort** | 0 h |

---

### REQ-03: PCA and dimensionality reduction

| Field | Value |
|---|---|
| **Status** | COMPLETE |
| **Existing implementation** | Per-cube PCA with StandardScaler on valid pixels; explained variance, loadings, spatial scores saved as NPZ+JSON; 5 API endpoints; full PCA frontend view |
| **Evidence** | `src/data/analyze_real_cube_pca.py`; `backend/app/api/pca.py`; `backend/app/services/pca_service.py`; `frontend/src/views/PcaAnalysisView.tsx`; `tests/test_real_cube_pca.py` |
| **Remaining work** | None — PCA is fully implemented, exposed, and tested |
| **Dependencies** | None |
| **Priority** | — |
| **Estimated effort** | 0 h |

---

### REQ-04: 3D-CNN

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None. `src/models/` is empty. PyTorch CPU-only build is installed. |
| **Evidence** | `Get-ChildItem src\models` → empty; `torch 2.15.0+cpu` in venv |
| **Remaining work** | Architecture design, patch extraction, training loop, plant-level GroupKFold split, evaluation |
| **Dependencies** | Sufficient labelled cubes with both disease and control classes (currently BLOCKED BY DATA); GPU recommended for ≥10 cubes (BLOCKED BY HARDWARE for local training) |
| **Priority** | High (brief requirement) |
| **Estimated effort** | 24–40 h (Colab/cloud) + data prerequisite |

---

### REQ-05: Vision Transformer

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None. |
| **Evidence** | `src/models/` empty; no ViT code anywhere in repo |
| **Remaining work** | ViT architecture for hyperspectral patches, pre-training or fine-tuning strategy, spectral tokenisation |
| **Dependencies** | BLOCKED BY DATA (no labelled multi-class cubes); BLOCKED BY HARDWARE (GT 740M 2 GB VRAM cannot train ViT) |
| **Priority** | Medium |
| **Estimated effort** | 30–50 h (cloud GPU required) |

---

### REQ-06: Hybrid 3D-CNN + ViT

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None. |
| **Evidence** | `src/models/` empty |
| **Remaining work** | Joint architecture, feature fusion design, end-to-end training |
| **Dependencies** | BLOCKED BY DATA; BLOCKED BY HARDWARE |
| **Priority** | Low (REQ-04 and REQ-05 must come first) |
| **Estimated effort** | 20–30 h additional after REQ-04 and REQ-05 |

---

### REQ-07: Healthy vs. chemically stressed classification

| Field | Value |
|---|---|
| **Status** | BLOCKED BY DATA |
| **Existing implementation** | Feasibility analysis complete (`data/processed/reports/ml_feasibility_summary.json`); synthetic mock (`data/mock/synthetic_hyperspectral.h5`) exists for pipeline testing |
| **Evidence** | `docs/dataset_suitability_assessment.md` Section 6; `ml_feasibility_summary.json`; 0 control cubes available locally |
| **Remaining work** | Requires cubes with healthy controls in same dataset as diseased; all 9 control plants are in the full 901-cube dataset not downloaded |
| **Dependencies** | BLOCKED BY DATA |
| **Priority** | High (core brief) |
| **Estimated effort** | 8–16 h (once data available) |

---

### REQ-08: FastAPI inference endpoint

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | 17 read-only GET endpoints exist for analytics; no POST, no inference |
| **Evidence** | `backend/app/main.py` router list; `backend/app/api/*.py` — no inference router |
| **Remaining work** | POST `/api/inference` accepting cube upload, returning per-pixel prediction map |
| **Dependencies** | REQ-04 or REQ-05 (need a trained model); REQ-01 upload endpoint |
| **Priority** | High |
| **Estimated effort** | 6–10 h |

---

### REQ-09: Large raster processing

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | rasterio 1.5.2 installed in venv but unused in any production path |
| **Evidence** | `pip show rasterio` → installed; `Select-String rasterio backend/app/**` → no hits |
| **Remaining work** | Rasterio-based GeoTIFF reader, memory-safe streaming, windowed reading |
| **Dependencies** | GDAL must also be installed (currently absent) |
| **Priority** | Medium |
| **Estimated effort** | 8–14 h |

---

### REQ-10: Raster tiling and stitching

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None |
| **Evidence** | No tiling utility in `src/` or `backend/` |
| **Remaining work** | Sliding window tile generator, overlap handling, prediction stitching |
| **Dependencies** | REQ-09 |
| **Priority** | Medium |
| **Estimated effort** | 8–12 h |

---

### REQ-11: React GIS dashboard

| Field | Value |
|---|---|
| **Status** | PARTIAL |
| **Existing implementation** | 7-view React dashboard with spectral analytics, PCA, clustering, ROI, quality views — all functional |
| **Evidence** | `frontend/src/views/*.tsx` (7 views); `frontend/package.json` |
| **Remaining work** | GIS map view is completely absent; no Deck.gl, Leaflet, or MapLibre installed |
| **Dependencies** | REQ-12 (Deck.gl), geospatial data |
| **Priority** | High (brief requirement) |
| **Estimated effort** | 12–20 h |

---

### REQ-12: Deck.gl integration

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None — `frontend/package.json` has no deck.gl dependency |
| **Evidence** | `frontend/package.json` — no deck.gl entry |
| **Remaining work** | Install `@deck.gl/react`, configure MapLibre/Mapbox base layer, implement HexagonLayer or GeoJsonLayer for risk heatmaps |
| **Dependencies** | Basemap tile key (Mapbox or free MapLibre) |
| **Priority** | High (brief requirement) |
| **Estimated effort** | 10–16 h |

---

### REQ-13: Geographic farm overlays

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None |
| **Evidence** | No GeoJSON files; no farm boundary data; no overlay code |
| **Remaining work** | GeoJSON loader, polygon overlay layer, field boundary upload |
| **Dependencies** | REQ-12 |
| **Priority** | Medium |
| **Estimated effort** | 6–10 h |

---

### REQ-14: Risk heatmaps

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None |
| **Evidence** | No heatmap layer in frontend; no risk score backend |
| **Remaining work** | Per-pixel or per-tile risk score from model; Deck.gl HexagonLayer or BitmapLayer |
| **Dependencies** | REQ-04 or REQ-05 (trained model), REQ-12 (Deck.gl), REQ-08 (inference endpoint) |
| **Priority** | Medium |
| **Estimated effort** | 8–12 h |

---

### REQ-15: Acreage-at-risk calculation

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None |
| **Evidence** | No geospatial calculation in any source file |
| **Remaining work** | CRS-aware pixel area × disease probability integration; geopandas area computation |
| **Dependencies** | REQ-13, REQ-14, GeoTIFF input with CRS |
| **Priority** | Low |
| **Estimated effort** | 4–8 h |

---

### REQ-16: Historical timeline

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | Longitudinal metadata exists (`longitudinal_summary.csv`, 904 records with dates 2025-12-10 to 2026-06-08); no frontend timeline view |
| **Evidence** | `data/raw/tomato_botrytis/longitudinal_summary.csv`; `src/data/analyze_longitudinal_metadata.py` |
| **Remaining work** | Timeline API endpoint aggregating disease observations by date and pathogen; frontend timeline component |
| **Dependencies** | None on the backend; needs access to more than 3 local cubes for meaningful visualization |
| **Priority** | Low |
| **Estimated effort** | 6–10 h |

---

### REQ-17: Spectral anomaly visualization

| Field | Value |
|---|---|
| **Status** | PARTIAL |
| **Existing implementation** | Spectral profiles, ROI contrast, PCA component loadings, clustering spatial maps, and quality exceedance maps are all visualised in the dashboard |
| **Evidence** | `SpectralAnalyticsView.tsx`, `PcaAnalysisView.tsx`, `ClusteringView.tsx`, `RoiComparisonView.tsx`, `QualityReportsView.tsx`; `outputs/figures/3079_measurement_quality_exceedance_map.png` |
| **Remaining work** | Formal anomaly detection algorithm (e.g. RX detector, isolation forest on spectral features); per-pixel anomaly score endpoint |
| **Dependencies** | None blocking |
| **Priority** | Medium |
| **Estimated effort** | 8–12 h |

---

### REQ-18: Model evaluation

| Field | Value |
|---|---|
| **Status** | MISSING |
| **Existing implementation** | None — no trained model exists to evaluate |
| **Evidence** | `src/training/` empty; `src/inference/` empty |
| **Remaining work** | Classification report (precision/recall/F1), confusion matrix, GroupKFold cross-validation, ROC-AUC |
| **Dependencies** | REQ-04 or REQ-05, REQ-07 |
| **Priority** | High (required for academic submission) |
| **Estimated effort** | 6–10 h |

---

### REQ-19: Reproducible pipeline

| Field | Value |
|---|---|
| **Status** | PARTIAL |
| **Existing implementation** | Deterministic seeds in PCA and clustering; fixed random_state=42; venv managed; test suite with 73 passing tests; phase-specific scripts with explicit preprocessing steps |
| **Evidence** | `src/data/analyze_real_cube_clustering.py` → `random_state=42`; `src/data/analyze_real_cube_pca.py`; `tests/` directory |
| **Remaining work** | No Makefile, no pipeline orchestrator (DVC/MLflow/plain shell script); no environment.yml or requirements.txt (only venv); notebooks empty |
| **Dependencies** | None |
| **Priority** | High (academic reproducibility) |
| **Estimated effort** | 4–8 h |

---

### REQ-20: Project documentation and final deliverables

| Field | Value |
|---|---|
| **Status** | PARTIAL |
| **Existing implementation** | 17 documentation files in `docs/`; phase F1–F3.2 audit reports; dataset readiness matrix; ML feasibility summary; frontend architecture doc; this phase F4.1 audit |
| **Evidence** | `docs/` directory listing — 17 markdown files ranging from 1.6 KB to 30.1 KB |
| **Remaining work** | Final project report; model performance report; deployment guide; demonstration video or notebook; requirements.txt / pyproject.toml; README update |
| **Dependencies** | REQ-04/05 for model performance section |
| **Priority** | High |
| **Estimated effort** | 8–14 h |

---

## Summary Table

| Req | Requirement | Status | Effort (h) |
|---|---|---|---|
| REQ-01 | Hyperspectral data ingestion | PARTIAL | 6–10 |
| REQ-02 | 200+ band data support | **COMPLETE** | 0 |
| REQ-03 | PCA and dimensionality reduction | **COMPLETE** | 0 |
| REQ-04 | 3D-CNN | MISSING | 24–40 |
| REQ-05 | Vision Transformer | MISSING | 30–50 |
| REQ-06 | Hybrid 3D-CNN + ViT | MISSING | 20–30 |
| REQ-07 | Healthy vs. stressed classification | BLOCKED BY DATA | 8–16 |
| REQ-08 | FastAPI inference endpoint | MISSING | 6–10 |
| REQ-09 | Large raster processing | MISSING | 8–14 |
| REQ-10 | Raster tiling and stitching | MISSING | 8–12 |
| REQ-11 | React GIS dashboard | PARTIAL | 12–20 |
| REQ-12 | Deck.gl integration | MISSING | 10–16 |
| REQ-13 | Geographic farm overlays | MISSING | 6–10 |
| REQ-14 | Risk heatmaps | MISSING | 8–12 |
| REQ-15 | Acreage-at-risk calculation | MISSING | 4–8 |
| REQ-16 | Historical timeline | MISSING | 6–10 |
| REQ-17 | Spectral anomaly visualization | PARTIAL | 8–12 |
| REQ-18 | Model evaluation | MISSING | 6–10 |
| REQ-19 | Reproducible pipeline | PARTIAL | 4–8 |
| REQ-20 | Documentation and deliverables | PARTIAL | 8–14 |

**COMPLETE:** 2  |  **PARTIAL:** 5  |  **MISSING:** 11  |  **BLOCKED BY DATA:** 1  |  **BLOCKED BY HARDWARE:** 0 (counted inside MISSING)

---

## Critical Blockers

1. **REQ-04/05/06/07/08/14/18 are all blocked by the absence of labelled training data with multiple classes.** No amount of implementation effort resolves this without either (a) downloading the full Botrytis dataset or (b) using synthetic data with explicit caveats.
2. **REQ-04/05/06 are additionally constrained by hardware.** GT 740M 2 GB VRAM cannot train ViT or 3D-CNN on real hyperspectral patches. Colab or cloud GPU is required.
3. **REQ-09–15 (geospatial pipeline) form a dependency chain.** None can be completed without at minimum rasterio integration (REQ-09).
