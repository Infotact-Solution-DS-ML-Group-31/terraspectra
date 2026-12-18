# TerraSpectra — Hyperspectral Crop Disease Forecasting

TerraSpectra is a research prototype for hyperspectral analytics, machine-learning infrastructure, and geospatial visualization directed toward crop-disease research. It provides data inspection and exploratory workflows; **scientifically validated disease forecasting has not been achieved**. There is no eligible real trained disease model, and the public prediction route is unavailable.

## Problem and motivation

Visual crop inspection can miss subtle or early changes and is difficult to standardize across observers. Hyperspectral measurements may reveal spectral variation that merits investigation. Reproducible preprocessing, independent biological samples, sound validation, and georeferenced field data are necessary before such measurements can support disease detection or agricultural decisions. These are research motivations, not outcomes demonstrated by TerraSpectra.

## Project objectives and status

The original project brief/assignment document was not found in the repository during the earlier audit; it is available separately in the project context. The scope below is reconstructed from [Phase F4.1 traceability](docs/phase_f4_1_requirements_traceability.md) and later implementation evidence; it does not replace the original requirements.

| Objective | Current status |
|---|---|
| Hyperspectral data ingestion, validation, and spectral analysis | Implemented for the formats and datasets described in [Dataset documentation](docs/DATASET_DOCUMENTATION.md); only a small subset of source data is locally present |
| Dimensionality reduction and exploratory unsupervised analysis | Per-cube PCA and K-Means workflows implemented; results are exploratory, not disease labels |
| Classical ML and deep-learning architectures | Training/evaluation software and DummyClassifier, Logistic Regression, RBF SVM, Random Forest, compact 3D-CNN, compact ViT, and hybrid 3D-CNN+ViT implementations exist; spectral MLP and 1D-CNN also evaluated on real VINIoT features; no publicly eligible model |
| Disease detection research | Restricted VINIoT training-specimen replay implemented; independent validation and public inference remain unavailable |
| Spatial classification | Synthetic 204-band patch experiment and scene-relative prediction map. Independent real spatial validation remains unavailable. |
| Geospatial visualization and raster handling | Synthetic and uploaded GeoTIFF workflows, including thresholded spectral anomaly area for supported projected rasters. |
| Temporal projection | Weekly procedural observations and 7-, 14- and 21-day scalar projections on one synthetic sequence. Real three-week forecast accuracy remains unverified. |
| Real disease segmentation | Unavailable. The spatial demo displays patch classes and the timeline displays procedural masks. |

## Implemented capabilities

- NPZ, MAT, H5, HDF5, TIF, and TIFF ingestion with validation and explicit spectral-axis handling.
- Dataset metadata, quality checks, spectral profiles, ROI comparisons, saved per-cube PCA, exploratory clustering, and normalization-sensitivity analysis.
- Biological plant grouping and duplicate-content leakage checks for training splits.
- Classical ML pipelines and optional PyTorch model/trainer/checkpoint software.
- Secure, quota-limited temporary uploads and a registry that reports model availability.
- GeoTIFF metadata, tiling and stitching, GeoJSON boundary area, exploratory cosine-dissimilarity overlays, thresholded anomaly area, and georeferenced exports.
- Spatial Intelligence and Temporal Intelligence display pinned synthetic evidence through read-only APIs. Disease Prediction supports nine restricted VINIoT training-specimen replay models when explicitly enabled.

These are engineering capabilities; they do not establish predictive accuracy or validated agricultural outcomes.

## Technology

- **Backend:** Python 3.14.6, FastAPI, Pydantic, Uvicorn.
- **Analytics:** NumPy, Pandas, SciPy, scikit-learn, Matplotlib.
- **Deep learning:** optional PyTorch (the checked environment used CPU-only PyTorch 2.15.0).
- **Geospatial:** Rasterio (with its GDAL runtime), PyProj, Shapely.
- **Frontend:** React 18, TypeScript, Vite 6, Tailwind CSS, Recharts, Deck.gl, MapLibre GL dependency, Lucide React.

MapLibre GL is included as a dependency; the GIS demo does not require a remote basemap or map token. Version ranges are in [requirements.txt](requirements.txt), [requirements-deeplearning.txt](requirements-deeplearning.txt), and [frontend/package.json](frontend/package.json).

## Architecture

```mermaid
flowchart LR
  DS["Dataset sources<br/>real, user-supplied, synthetic fixtures"] --> IV["Ingestion and validation"]
  IV --> PP["Preprocessing and provenance"]
  PP --> SA["Operational spectral analytics<br/>profiles, ROI, PCA, clustering"]
  PP --> ML["Implemented classical ML architectures"]
  PP --> DL["Implemented 3D-CNN, ViT, hybrid architectures"]
  ML --> GATE["Model registry and eligibility gate"]
  DL --> GATE
  IV --> GEO["Geospatial raster tools<br/>anomaly visualization and thresholded area"]
  OFFLINE["Offline synthetic spatial and temporal experiments"] --> PINS["Pinned derived evidence"]
  SA --> API["FastAPI services"]
  GATE --> API
  GEO --> API
  PINS --> API
  API --> UI["React / TypeScript dashboard"]
  GATE -. "restricted VINIoT replay<br/>public inference unavailable" .-> UI
```

See [System architecture](docs/SYSTEM_ARCHITECTURE.md) for implementation-level diagrams and boundaries.

## Repository map

```text
backend/app/       FastAPI routers, schemas, services, configuration
data/              Raw, processed, mock and generated data locations (many files ignored)
docs/              Phase records and final technical guides
frontend/src/      React views, API client, components and types
src/data/          Analysis, ingestion adapters and deterministic fixture generators
src/geospatial.py  Raster, geometry, anomaly and export utilities
src/ml/            Classical ML and optional deep-learning software
tests/             Python regression and integration tests
outputs/           Generated figures and verification artifacts (not source datasets)
```

## Quick start (PowerShell)

From a fresh clone, install dependencies, create local demo fixtures, and start the services in separate terminals:

```powershell
git clone https://github.com/Infotact-Solution-DS-ML-Group-31/terraspectra.git
Set-Location terraspectra
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
```

Backend terminal, from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Frontend terminal:

```powershell
Set-Location frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. The backend health endpoint is `http://127.0.0.1:8000/api/health`; interactive API documentation is `http://127.0.0.1:8000/docs`. Press **Ctrl+C** in each terminal to stop its server. The analytics views that use ignored real-data or saved-analysis files require those files to be separately restored; a fresh clone does not contain them.

More detailed setup, optional PyTorch instructions, fixture generation, and dataset restoration notes are in the [Installation guide](docs/INSTALLATION_GUIDE.md).

## Data sources and scientific boundaries

Three local tomato *Botrytis pseudocinerea* cubes are available in the working environment, but raw data are excluded from Git. Additional *Alternaria* and Zenodo MAT data are also present locally but ignored. They are separate sources and are not pooled. A USDA bacterial leaf-spot dataset was investigated but not acquired. Source details, DOI/licensing attribution, dimensions, and limitations are in [Dataset documentation](docs/DATASET_DOCUMENTATION.md).

Synthetic hyperspectral and geospatial fixtures are generated for software testing only. Their labels, scores, and spatial coordinates are not real crop observations, disease evidence, or model evaluation.

## Dashboard and API

The navigation views are Overview, Dataset Explorer, Spectral Analytics, ROI Comparison, PCA Analysis, Exploratory Clustering, Quality & Reports, Dataset Upload, Model Explorer, Disease Prediction, and GIS Dashboard. See the [User guide](docs/USER_GUIDE.md), [API reference](docs/API_REFERENCE.md), and [OpenAPI UI](http://127.0.0.1:8000/docs).

## Testing and verification

The historical F4.7 recorded baseline was **133 Python tests passed** (including **70 focused regression tests**), TypeScript and production frontend build passed, and `npm audit` reported zero vulnerabilities. The frontend build emitted advisory large-chunk warnings. Browser verification confirmed key views and GIS interactions, but not visual map alignment, reduced-viewport behavior, or browser-side download saving. Passing software tests do **not** measure disease-prediction accuracy. See the [Testing report](docs/TESTING_REPORT.md).

## Application preview

The F7 views and their current verification results are recorded in the [integrated checkpoint](docs/phase_f7_10_integrated_verification.md). The images below document earlier analytics views.

![TerraSpectra overview](docs/screenshots/01_overview.png)

*Overview: application branding, local dataset status, and the platform limitation that no disease-prediction model is available.*

![TerraSpectra spectral analytics](docs/screenshots/03_spectral_analytics.png)

*Spectral analytics for real cube 2436. Wavelength calibration is shown only where verified; other cubes use band indices.*

![TerraSpectra PCA analysis](docs/screenshots/05_pca_analysis.png)

*Exploratory dimensionality reduction. PCA is exploratory and does not establish disease classes or predictive accuracy.*

![TerraSpectra synthetic GIS anomaly demonstration](docs/screenshots/13_gis_anomaly.png)

*Synthetic GIS raster demonstration: the anomaly score is a spatial cosine-dissimilarity visualization, not a disease probability.*

Additional captured application views and the evidence inventory are listed in [Screenshot documentation](docs/screenshots/README.md).

## Deliverables & reports

- [Final Report (DOCX)](docs/reports/TerraSpectra_Final_Report.docx) — updated (`460,010` bytes, SHA-256 `218a8d8e10e0de9c527cc5ad898174bbe4c98cb4901b055561f879bd5f487fda`), prepared locally for final checkpoint.
- [Final Report (PDF)](docs/reports/TerraSpectra_Final_Report.pdf) — updated (`621,244` bytes, SHA-256 `5fa5aa9b090b378a875dd55c8b5749baa8a73e294284c86880b17b0e2a092236`), prepared locally for final checkpoint.
- [Final Presentation (PPTX)](docs/reports/TerraSpectra_Final_Presentation.pptx) — 22 slides (`239,205` bytes, SHA-256 `443b669d2ab6f9fed8c2ae4e41ed677e5ce0989ba2f5ba7578702e54f6c4f623`), prepared locally for final checkpoint.
- [Final Demo Guide](docs/FINAL_DEMO_GUIDE.md) and [Final Submission Checklist](docs/FINAL_SUBMISSION_CHECKLIST.md) — prepared locally for final checkpoint.

## Limitations

- Insufficient validated, class-diverse biological data; **zero eligible real trained disease models**.
- Exploratory grouped VINIoT evaluation exists; final fitted artifacts lack independent validation.
- Public model-to-artifact-to-preprocessing-to-route inference integration is incomplete.
- Independent real spatial classification, validated disease segmentation, and verified three-week disease forecasting remain unavailable. The historical timeline and projection are synthetic.
- GIS area describes thresholded spectral differences on supported rasters. Real disease-risk acreage remains unavailable.
- F7.9 verified the temporal and GIS layouts down to 320 px. The earlier verification record still identifies browser-side file saving and detailed raster/boundary alignment as limited.
- Some prior-phase feasibility reports are historical and contain statements that conflict with the current inventory; they must not supersede current dataset metadata or limitations.

The [known limitations](docs/final_known_limitations.md) and [traceability matrix](docs/final_requirements_traceability.md) give the full status.

## Future scope

Scientifically justified next steps include acquiring calibrated, labelled data; verifying biological plant identifiers; obtaining longitudinal disease observations; training real supervised models with plant-level external evaluation; implementing and validating segmentation and forecasting; field validation; completing public inference integration; and production deployment/security hardening.

## Contributors and acknowledgements

Git author metadata identifies **Kuldeep Katre** as a repository contributor; it does not establish individual ownership of every project task. TerraSpectra was undertaken in the **Infotact Solutions** Data Science and Machine Learning internship context.

Dataset source attribution and citation details are listed in [Dataset documentation](docs/DATASET_DOCUMENTATION.md), including DataverseLV records, Zenodo DOI `10.5281/zenodo.15800414`, and the USDA Ag Data Commons candidate. No repository software license file is present; no software license is asserted here.


## F6.11 historical checkpoint

25 registry entries, nine model families, nine real evaluated configurations and nine verified fitted artifacts. Zero public eligible models. Latest recorded full suite: 785 passed, one skipped, two warnings (before final Model Explorer corrections). See [methodology](docs/phase_f6_11_spectral_neural_models.md), [results](docs/phase_f6_11_neural_evaluation_results.md), and [restricted inference](docs/phase_f6_11_neural_inference_integration.md). To enable local replay, set `$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS="true"` before backend startup; install optional PyTorch for neural models. The tracked derived VINIoT feature CSV is distinct from ignored raw data. Historical screenshots and final report/presentation predate this checkpoint and will be refreshed at final delivery.
