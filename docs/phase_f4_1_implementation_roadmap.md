# TerraSpectra — Phase F4.1 Implementation Roadmap

**Audit date:** 2026-11-30
**Baseline commit:** `05b628748807a518aea85442e64fba4abf923df3`
**Deadline:** 2026-12-10

## 1. Technical Feasibility

The existing architecture can support a valid end-to-end scientific demonstration:

`validated cube/NPZ ingest -> preprocessing -> spectral analytics -> classical or synthetic inference -> FastAPI -> React`

It cannot yet support:

`GeoTIFF -> raster inference -> Deck.gl -> acreage/risk output`

because there is no georeferenced raster implementation or field dataset.

### Hardware constraints

- Windows 10, Python 3.14.6, 16 GB RAM
- GeForce GT 740M with 2 GB VRAM
- Local PyTorch installation is CPU-only
- Full ViT or 3D-CNN training is not practical on the local GPU
- Colab/cloud GPU may be used for experimental work, but only with suitable approved data

## 2. Priority 1 — Essential

These items provide the minimum complete, demonstrable and scientifically honest project.

| Work item | Deliverable | Effort |
|---|---|---:|
| Data acquisition decision | Obtain full Botrytis archive or replace with an explicitly approved labelled dataset | 8–16 h coordination/download validation |
| Supervised sample preparation | NPZ/HDF5 dataset adapter, leaf/pixel labels, wavelength normalization, manifest | 12–20 h |
| Leakage-safe validation | Plant-level GroupKFold and Leave-One-Replicate-Out splits | 8–12 h |
| Classical baseline | Logistic regression, random forest or SVM baseline with spectral statistics | 10–16 h |
| Evaluation | Plant-level precision/recall/F1, confusion matrix, ROC-AUC, reproducible folds | 6–10 h |
| Upload and API integration | Validated cube upload or explicit local-dataset selection; inference schema and endpoint | 10–16 h |
| Reproducibility | Dependency manifest, documented commands, pipeline entry points and seed handling | 6–10 h |
| Documentation | Final README, methodology, limitations, deployment guide and demo instructions | 8–12 h |

**Priority 1 effort:** 68–112 hours.

The exact supervised work is conditional on approved labelled data. A synthetic pipeline demo should remain clearly labelled as software validation, not disease performance.

## 3. Priority 2 — Advanced Brief

These features approach the brief but require more integration than scientific analysis.

| Work item | Deliverable | Effort |
|---|---|---:|
| Raster ingestion | Rasterio windowed GeoTIFF reader/writer and CRS handling | 8–14 h |
| Tiling and stitching | Sliding-window tiles with overlap and stitching | 8–12 h |
| Deck.gl frontend | Minimal GIS map view with one geospatial data source | 10–16 h |
| Farm overlays | GeoJSON boundary upload/display | 6–10 h |
| Risk visualization | Probability tile/raster layer and legend | 8–12 h |
| Acreage calculation | CRS-aware disease-area and total-area calculation | 4–8 h |
| Historical timeline | Metadata-backed observation timeline | 6–10 h |
| Spectral anomaly detection | Isolation Forest or RX-style anomaly score plus endpoint/view | 8–12 h |

**Priority 2 effort:** 58–94 hours.

No geospatial implementation should claim field readiness until GeoTIFF, boundary data and spatially valid validation are available.

## 4. Priority 3 — Research-Level Extensions

These features are too dependent on data and hardware to validate before the deadline.

| Work item | Effort |
|---|---:|
| 3D-CNN with cloud/GPU training | 24–40 h |
| Vision Transformer hyperspectral adaptation | 30–50 h |
| Hybrid 3D-CNN + ViT | 20–30 h |
| Temporal disease forecasting | 30–50 h |
| Segmentation with lesion ground truth | 20–40 h |
| Cross-dataset generalization | 20–40 h |

**Priority 3 effort:** 144–250 hours, not all mandatory or independently feasible.

## 5. Smallest Architectural Changes

Reuse the existing backend and frontend. Add small interfaces rather than rewriting modules:

1. Add an ingestion adapter interface supporting NPZ, HDF5 and, later, GeoTIFF.
2. Add a preprocessing service that normalizes only after fit/validation isolation.
3. Add a model registry entry and inference service that accepts a validated cube or raster window.
4. Add one FastAPI inference router and upload body only after a real model exists.
5. Add a geospatial module using rasterio for windowed reads/writes and vector boundaries.
6. Add a separate GIS view in the existing state-based React application instead of adding React Router.
7. Keep Deck.gl and geospatial dependencies isolated until georeferenced output exists.

Do not combine the 204-band NPZ sources by assuming a common wavelength axis. Do not expose PCA components or clustering labels as disease predictions.

## 6. Recommended Implementation Order

1. Freeze the scientific scope and data-access decision.
2. If full data is unavailable, finish a synthetic-only pipeline demo and emphasize its limitations.
3. Build data manifest and plant-level split utilities.
4. Implement the supervised classical baseline and model evaluation.
5. Add saved-model loading and a minimal `/api/inference` endpoint.
6. Add upload/select workflow and result visualization.
7. Add dependency and reproducibility documentation.
8. Add GIS capability only when real CRS/raster/boundary inputs are available.
9. Attempt 3D-CNN/ViT only by cloud GPU on sufficient approved data.
10. Reserve final time for validation, report and presentation deliverables.

## 7. Estimated Total Effort

Using ranges for a complete project, excluding speculative research extensions:

- Priority 1: **68–112 h**
- Priority 2: **58–94 h**
- Priority 3: **144–250 h**
- Realistic deadline scope: **Priority 1 plus a minimum viable subset of Priority 2: 126–206 h**

A viable full team and cloud-resource plan may complete the Priority 1 scope by the deadline. The available 16 GB CPU system cannot be relied on for modern deep-network training.
