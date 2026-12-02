# TerraSpectra — Phase F4.1 Repository Audit

**Audit date:** 2026-11-30
**Auditor:** Phase F4.1 automated inspection
**Repository:** `C:\My projects\terraspectra`
**Branch:** `main`
**Audit commit:** `05b628748807a518aea85442e64fba4abf923df3`
**Project deadline:** 2026-12-10

---

## 1. Git and Repository Safety

| Check | Result |
|---|---|
| Branch | `main` |
| Local HEAD | `05b628748807a518aea85442e64fba4abf923df3` |
| `origin/main` | `05b628748807a518aea85442e64fba4abf923df3` |
| Tracked modifications | None (clean) |
| Staged changes | None |
| Untracked files | 22 unrelated prior-phase artifacts (preserved) |
| Working tree vs checkpoint | No divergence |

**No destructive Git operations were performed during this audit.**

---

## 2. Repository Top-Level Structure

```
terraspectra/
├── backend/app/           FastAPI application (routers, services, schemas)
├── data/
│   ├── raw/               Source NPZ cubes + metadata (gitignored)
│   ├── mock/              Synthetic HDF5 test fixture
│   └── processed/         Derived artifacts: features, PCA, clustering, reports
├── docs/                  Phase audit documents (17 files)
├── frontend/src/          React + TypeScript dashboard (7 views)
├── models/                Empty — no trained model files
├── notebooks/             Empty
├── outputs/figures/       ~50 generated diagnostic figures
├── src/data/              Analysis and inspection scripts (~40 scripts)
├── src/inference/         Empty
├── src/models/            Empty
├── src/training/          Empty
└── tests/                 10 test files (1,459 total lines)
```

---

## 3. Data Engineering Audit

### 3.1 Raw Dataset — Botrytis (DataverseLV MPCTZC)

| Item | Status | Evidence |
|---|---|---|
| NPZ loading (`arr_0` key) | **Implemented and tested** | `src/data/real_dataset_loader.py`, `tests/test_api.py` |
| Metadata TSV parsing | **Implemented and tested** | `backend/app/services/dataset_service.py` |
| Wavelength extraction (2436 only) | **Implemented and tested** | `src/data/extract_wavelengths.py`, `data/processed/metadata/wavelengths_2436.csv` |
| Quality mask creation | **Implemented** (not API-tested) | `src/data/create_quality_mask.py`, `data/processed/quality_masks/2436_quality_mask.npz` |
| Preprocessing (2436 only) | **Implemented** (single-image, not generalised) | `src/data/preprocess_hyperspectral.py` |
| Leaf ROI segmentation | **Implemented** (2436 only) | `src/data/segment_leaf_roi.py`, `src/data/apply_leaf_mask.py` |
| Calibration verification | **Partially implemented** | `src/data/inspect_calibration_files.py`, `docs/calibration_investigation.md` — calibration computation yielded low correlation (r≈0.02); exact author normalization unknown |
| Multi-cube generalised loader | **Partial** | `src/data/real_dataset_loader.py` loads all 3 cubes but no quality mask for 2973 and no ENVI calibration for 2973/3079 |
| Format: NPZ | **Implemented and tested** | 3 cubes loaded |
| Format: HDF5 | **Implemented** (mock only) | `data/mock/synthetic_hyperspectral.h5` |
| Format: MAT | **Implemented** (Zenodo inspection only) | `src/data/inspect_external_zenodo_dataset.py` — not production ingestion |
| Format: ENVI raw | **Partial** | ENVI headers inspected for 2436 only via `src/data/validate_wavelength_headers.py` |
| Format: GeoTIFF | **Not implemented** | No rasterio/GDAL usage in any production path |

### 3.2 Raw Dataset — Zenodo MAT (10.5281/zenodo.15800414)

16 MAT files acquired and checksummed. 12 unique arrays, 4 exact healthy duplicate pairs. Inspected via `src/data/inspect_external_zenodo_dataset.py`. **Not integrated into production ingestion.** Each array is 140×280×550 float64 with no embedded wavelength vector. Class label is filename-derived only. Status: inspection complete, production integration: **Not implemented.**

### 3.3 Raw Dataset — Alternaria NPZ (DataverseLV MODVMZ)

Three NPZ cubes (`1797`, `1827`, `1855`) inspected via `src/data/inspect_alternaria_cubes.py`. Shape 512×512×204, dtype float16. No embedded wavelength, calibration, or reference arrays. Manifested in `data/processed/reports/phase_f2_3_alternaria_cube_manifest.json`. **Not integrated into production ingestion.** Status: inspection complete, production integration: **Not implemented.**

### 3.4 USDA Bacterial Leaf Spot — Not inspected locally

The USDA ADC dataset (DOI: 10.15482/USDA.ADC/26046328) is a ~15.4 GB ZIP; the archive has **not been downloaded**. All information is from paper/DataCite metadata only. Status: **Not implemented.**

### 3.5 Data Infrastructure Summary

| Capability | Status |
|---|---|
| NPZ cube loading | Implemented and tested |
| TSV metadata parsing | Implemented and tested |
| Wavelength handling | Implemented for 2436 only; band index fallback for 2973/3079 |
| Quality masking | Implemented; mask available for 2436 only |
| ROI annotation | Implemented; 3079 manual lesion-level and stem annotations |
| PCA preprocessing | Implemented; per-cube StandardScaler on valid pixels |
| K-Means clustering | Implemented; per-cube StandardScaler + KMeans |
| Normalization variants (L2, SNV) | Implemented (F3.2 analysis script) |
| GeoTIFF / raster I/O | **Not implemented** |
| File upload endpoint | **Not implemented** |
| Streaming / large raster tiling | **Not implemented** |

---

## 4. Scientific Analytics Audit

| Feature | Source files | API endpoints | Frontend | Tests |
|---|---|---|---|---|
| EDA / spectral profiles | `src/data/exploratory_analysis.py`, `src/data/extract_spectral_features.py` | `GET /api/datasets/{id}/spectral-profile` | `SpectralAnalyticsView.tsx` | `tests/test_spectral_extraction.py`, `tests/test_api.py` |
| Quality analysis | `src/data/check_cube_quality.py`, `src/data/create_quality_mask.py` | `GET /api/datasets/{id}/quality` | `QualityReportsView.tsx` | `tests/test_api.py` |
| PCA | `src/data/analyze_real_cube_pca.py` | `GET /api/pca/*` (4 endpoints) | `PcaAnalysisView.tsx` | `tests/test_real_cube_pca.py`, `tests/test_api.py` |
| K-Means clustering | `src/data/analyze_real_cube_clustering.py` | `GET /api/clustering/*` (3 endpoints) | `ClusteringView.tsx` | `tests/test_unsupervised_clustering.py`, `tests/test_api.py` |
| Normalization sensitivity | `src/data/analyze_f3_2_normalization_sensitivity.py` | — (no API endpoint) | — | `tests/test_normalization_sensitivity.py` |
| ROI spectral contrast | `src/data/annotate_roi_polygons.py`, `src/data/diagnose_3079_spectral_regions.py` | `GET /api/datasets/3079/roi-analysis` | `RoiComparisonView.tsx` | `tests/test_annotation_logic.py`, `tests/test_api.py` |
| Report catalog | `backend/app/services/report_service.py` | `GET /api/reports`, `GET /api/reports/{id}` | `QualityReportsView.tsx` | `tests/test_api.py` |
| Figure generation | Multiple `src/data/*.py` scripts | Static mount `/static/figures` | Preview in views | — |
| Calibration investigation | `src/data/inspect_calibration_files.py` | — | — | — |
| Spatial block stability | `src/data/audit_f3_clustering_validation.py` | — | — | `tests/test_unsupervised_clustering.py` |

---

## 5. Machine Learning Audit

| Component | Status | Evidence |
|---|---|---|
| Synthetic dataset creation | Implemented (utility only) | `src/data/create_synthetic_dataset.py`, `data/mock/synthetic_hyperspectral.h5` |
| Training data preparation | **Not implemented** | `src/training/` is empty |
| Plant-level group splitting | **Not implemented** | GroupKFold strategy documented in `data/processed/reports/ml_feasibility_summary.json` but no code |
| Supervised baseline (SVM/RF) | **Not implemented** | `src/models/` is empty |
| 3D-CNN | **Not implemented** | Directories empty; no source |
| Vision Transformer | **Not implemented** | Directories empty; no source |
| Hybrid 3D-CNN + ViT | **Not implemented** | Directories empty; no source |
| Model checkpointing | **Not implemented** | `models/` empty; `.gitignore` has `models/*.pt` rule |
| Inference pipeline | **Not implemented** | `src/inference/` empty |
| Model evaluation metrics | **Not implemented** | — |
| Explainability (Grad-CAM etc.) | **Not implemented** | — |
| PyTorch installation | Available | `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `torchaudio 2.11.1+cpu` in venv |
| scikit-learn | Available | `scikit-learn 1.9.1` — used for PCA and K-Means |

**PyTorch CPU-only build is installed. No GPU build is present. GT 740M has 2 GB VRAM — insufficient for ViT or 3D-CNN training beyond toy inputs.**

---

## 6. Geospatial Processing Audit

| Component | Status | Evidence |
|---|---|---|
| rasterio | Installed (1.5.2) | venv package list |
| shapely | Installed (2.2.0) | venv package list |
| geopandas | Installed (1.2.0) | venv package list |
| GDAL | **Not installed** | `pip show gdal` → not found |
| fiona | **Not installed** | `pip show fiona` → not found |
| GeoTIFF reading | **Not implemented** | No production source file uses rasterio |
| GeoTIFF writing | **Not implemented** | — |
| CRS / geotransform | **Not implemented** | — |
| AOI / farm boundary support | **Not implemented** | — |
| Raster tiling | **Not implemented** | — |
| Tile overlap / stitching | **Not implemented** | — |
| Spatial alignment | **Not implemented** | — |
| GeoJSON support | **Not implemented** | — |
| Acreage calculations | **Not implemented** | — |

rasterio and geopandas are present in the venv but no production code invokes them.

---

## 7. FastAPI Backend Audit

### Installed routers

| Router prefix | Tags | Endpoints | Description |
|---|---|---|---|
| `/api/health` | Health | 1 `GET` | Status, version |
| `/api/datasets` | Datasets | 4 `GET` | List, metadata, preview PNG, quality metrics |
| `/api/datasets/{id}/spectral-profile` | Spectral Analytics | 1 `GET` | Mean/median profiles |
| `/api/datasets/3079/roi-analysis` | ROI Analysis | 1 `GET` | Three-region stem contrast |
| `/api/pca` | PCA Analytics | 5 `GET` | Cubes list, summary, variance, loadings, spatial scores |
| `/api/clustering` | Exploratory Clustering | 3 `GET` | Cubes list, profiles, spatial map |
| `/api/reports` | Scientific Reports | 2 `GET` | Catalog list, detail by ID |

**Total: 17 read-only GET endpoints. Zero POST/PUT/DELETE. No file upload. No inference endpoint. No geospatial endpoint. No background jobs.**

### CORS configuration

Explicit allow-list: `localhost:5173`, `127.0.0.1:5173`, `localhost:3000`, `127.0.0.1:3000`, `localhost:8000`, `127.0.0.1:8000`. No wildcard. `allow_credentials=True`.

### Error handling

HTTPException used consistently in all endpoints. 404 returned for missing datasets, unavailable analyses, and invalid IDs. No custom exception handlers or middleware beyond CORS.

### Missing backend features

- File upload endpoint (POST)
- ML inference endpoint
- Background job queue (Celery/ARQ)
- Geospatial / raster processing APIs
- Tile serving
- Authentication / API keys
- Normalization sensitivity results API (F3.2 results not exposed)

---

## 8. React Frontend Audit

### Technology stack

React 18.3.1, TypeScript 5.6.3, Vite 5.4.10, Tailwind CSS 3.4.14, Recharts 2.13.0, Lucide React 0.454.0. **No Deck.gl, Leaflet, MapLibre, Mapbox, or any GIS mapping library.**

### Views implemented

| View | File | Lines | Backend connection | Status |
|---|---|---|---|---|
| Overview | `OverviewView.tsx` | 178 | Static content | Complete |
| Dataset Explorer | `DatasetExplorerView.tsx` | 189 | `/api/datasets`, `/api/datasets/{id}/metadata`, preview | Complete |
| Spectral Analytics | `SpectralAnalyticsView.tsx` | 225 | `/api/datasets/{id}/spectral-profile` | Complete |
| ROI Comparison | `RoiComparisonView.tsx` | 271 | `/api/datasets/3079/roi-analysis` | Complete |
| PCA Analysis | `PcaAnalysisView.tsx` | 316 | `/api/pca/*` | Complete |
| Exploratory Clustering | `ClusteringView.tsx` | 462 | `/api/clustering/*` | Complete |
| Quality & Reports | `QualityReportsView.tsx` | 241 | `/api/datasets/{id}/quality`, `/api/reports` | Complete |

### Shared components

`Sidebar.tsx`, `MetricCard.tsx`, `Badge.tsx`, `ErrorBanner.tsx`, `LoadingState.tsx`, `DisclaimerBox.tsx`

### Missing frontend features

- GIS map view (Deck.gl / MapLibre)
- File upload workflow
- Raster tile viewer
- Risk heatmap overlay
- Acreage-at-risk panel
- Historical timeline view
- ML inference result display
- Normalization sensitivity results view (F3.2)
- React Router (not installed; view switching is state-based)

---

## 9. Test Suite Audit

| File | Tests | Coverage area |
|---|---|---|
| `test_api.py` | ~18 functions | All 7 API routers, 404 error paths |
| `test_unsupervised_clustering.py` | ~10 functions | Clustering pipeline, spatial stability |
| `test_real_cube_pca.py` | ~8 functions | PCA artifacts and schema |
| `test_annotation_logic.py` | ~8 functions | ROI annotation logic |
| `test_spectral_extraction.py` | ~8 functions | Spectral feature CSV validity |
| `test_normalization_sensitivity.py` | 5 functions | F3.2 normalization, JSON/CSV integrity |
| `test_spectral_robustness.py` | ~8 functions | 3079 spectral robustness |
| `test_external_dataset_inspection.py` | ~8 functions | Zenodo MAT inspection artifacts |
| `test_alternaria_cube_validation.py` | ~5 functions | Alternaria NPZ checksums |
| `test_dataset_assessment.py` | ~8 functions | ML feasibility report validity |

**Total test lines: 1,459. Full suite: 73 passed, 1 warning (confirmed F3.2 commit).**

No ML training tests, no geospatial tests, no upload tests, no inference tests.

---

## 10. Installed Python Package Summary (ML / Geo Relevant)

| Package | Version | Used in production? |
|---|---|---|
| torch | 2.15.0+cpu | No production use — CPU-only |
| torchvision | 0.29.2+cpu | No production use |
| scikit-learn | 1.9.1 | Yes — PCA, KMeans |
| rasterio | 1.5.2 | Not in any production path |
| geopandas | 1.2.0 | Not in any production path |
| shapely | 2.2.0 | Not in any production path |
| numpy | Present | Yes |
| pandas | Present | Yes |
| fastapi | Present | Yes |
| uvicorn | Present | Yes |
| scipy | Present | Used in Zenodo inspection scripts |
| h5py | Present | Mock dataset only |

---

## 11. Notebooks and Experiments

The `notebooks/` directory is **empty**. No Jupyter notebooks exist. All analysis is in `src/data/*.py` scripts. No Colab or remote experiment links are present.

---

## 12. Summary of Critical Gaps

1. **No ML models exist** — `src/models/`, `src/training/`, `src/inference/`, `models/` are all empty.
2. **No geospatial production code** — rasterio/geopandas installed but unused.
3. **No GIS frontend** — Deck.gl absent from package.json; no map views.
4. **No file upload** — backend is read-only; no POST endpoints.
5. **Dataset severely limited** — 3 local cubes, all from one pathogen class (B. pseudo), no controls locally available.
6. **GPU absent** — GT 740M is 2 GB VRAM; torch CPU-only installed; ViT and 3D-CNN not trainable locally.
7. **F3.2 results not exposed** — normalization sensitivity analysis has no API endpoint or frontend view.
8. **Notebooks empty** — no interactive reproducible analysis environment.
