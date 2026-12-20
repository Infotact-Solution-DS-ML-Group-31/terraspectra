# TerraSpectra — Hyperspectral Crop Disease Forecasting

TerraSpectra is a reproducible local research and engineering demonstrator for hyperspectral analytics, machine learning and geospatial visualization. It combines exploratory real-data analysis, grouped VINIoT evaluation, synthetic spatial and temporal experiments, and a browser dashboard. Public disease inference remains disabled.

**Engineering release:** `ffd4793` on `wip/f6-inference-infrastructure`. **Final handoff:** the report, presentation, demo guide and recording script are complete. Manual video recording is deferred. [Final deliverables](#deliverables--reports)

## Problem and motivation

Visual crop inspection can miss subtle or early changes and is difficult to standardize across observers. Hyperspectral measurements may reveal spectral variation that merits investigation. Reproducible preprocessing, independent biological samples, sound validation, and georeferenced field data are necessary before such measurements can support disease detection or agricultural decisions. These are research motivations, not outcomes demonstrated by TerraSpectra.

## Project objectives and status

Infotact Solutions’ assignment `ITS/DSML/1571` sets an early-warning research objective. The original project period was 10 November–10 December 2026. The [final report](docs/reports/TerraSpectra_Final_Report.pdf) records the assigned milestones and the evidence each outcome supports.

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
- Quota-limited temporary uploads with validation, read/delete coordination and a registry that reports model availability.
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

Use Windows PowerShell and the verified Python 3.14.6, Node 22.23.1 and npm 10.9.8 environment. From a fresh checkout:

```powershell
git clone --branch wip/f6-inference-infrastructure https://github.com/Infotact-Solution-DS-ML-Group-31/terraspectra.git
Set-Location terraspectra
git rev-parse --short HEAD
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Generate the synthetic GIS raster and boundary if they are absent.
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
```

Check the demo ports before starting. An empty result means neither port has a listener.

```powershell
netstat -ano -p tcp | Select-String ':(8000|5173)\s+\S+\s+LISTENING'
```

**Backend terminal, from the repository root**

```powershell
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**Frontend terminal, from the repository root**

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run build
if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
npm.cmd run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [Dashboard](http://127.0.0.1:5173/), [API health](http://127.0.0.1:8000/api/health) or [Swagger UI](http://127.0.0.1:8000/docs). Use **Ctrl+C** in each terminal to stop its server. The checkout carries portable evidence and replay artifacts. Restore the original files and saved analysis assets separately for the local tomato workflows. Use the [installation guide](docs/INSTALLATION_GUIDE.md) and [demo preflight](docs/FINAL_DEMO_GUIDE.md) for offline setup, fixture preservation and troubleshooting.

### Restricted VINIoT replay

To run the optional neural replay, install `requirements-deeplearning.txt` in the project virtual environment. In the backend terminal set `$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS = 'true'` before starting Uvicorn. In **Disease Prediction**, choose a fitted model and saved training specimen, acknowledge the research scope and run the experiment. After stopping the backend, clear the flag with `Remove-Item Env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS -ErrorAction SilentlyContinue`. Public inference stays disabled even when replay is enabled. [Restricted replay reference](docs/phase_f6_11_neural_inference_integration.md)

## Data sources and scientific boundaries

Three local tomato *Botrytis pseudocinerea* cubes are available in the working environment, but raw data are excluded from Git. Additional *Alternaria* and Zenodo MAT data are also present locally but ignored. They are separate sources and are not pooled. A USDA bacterial leaf-spot dataset was investigated but not acquired. Source details, DOI/licensing attribution, dimensions, and limitations are in [Dataset documentation](docs/DATASET_DOCUMENTATION.md).

Synthetic hyperspectral and geospatial fixtures exercise the software under generated conditions. Their labels, scores, and spatial coordinates describe the simulations. Real-data evidence comes from the separate grouped exploratory VINIoT evaluations.

## Model methodology and results

VINIoT contains 204 candidate grapevine specimens, 204 ordered mean-spectrum features and five vineyard groups. The classical comparison uses vineyard holdout, and optimized configurations select parameters inside grouped inner folds. The spectral MLP and 1D-CNN use three nested evaluation seeds. Each model has 612 repeated predictions across 204 unique specimens. Separate fitted artifacts replay saved training specimens. They have no independent prospective validation. [Model documentation](docs/MODEL_DOCUMENTATION.md) · [VINIoT frozen comparisons](data/processed/reports/viniot_spectral/classical_comparison.csv)

| Evidence | Verified result | Scope |
|---|---|---|
| Real VINIoT exploratory classification | Optimized logistic regression **69.26%**, spectral MLP **66.52%**, spectral 1D-CNN **47.02%** macro F1 | Grouped evaluation on original source labels |
| Synthetic spatial classification | 3D-CNN **94.10%**, hybrid **93.88%**, ViT **42.86%** macro F1 | 204-band generated scenes, with 64 test patches from four held-out scenes |
| Synthetic temporal projection | Trend MAE **0.018555**, persistence MAE **0.079102**, **76.54%** relative reduction | Five historical and three later observations of one procedural sequence |
| Synthetic GIS anomaly area | Threshold **0.010**, **2,048** of **4,092** valid pixels, **50.05%** coverage, **20.48 ha** | Planar spectral anomaly area on the synthetic EPSG:32643 raster |

See the frozen [spatial evaluation](data/processed/reports/synthetic_spatial/evaluation_summary.json), [temporal evaluation](data/processed/reports/synthetic_temporal/evaluation_summary.json) and [GIS browser verification](docs/phase_f8_5_end_to_end_browser_verification.md).

## Dashboard and API

The 13 views are Overview, Dataset Explorer, Spectral Analytics, ROI Comparison, PCA Analysis, Exploratory Clustering, Quality & Reports, Dataset Upload, Model Explorer, Disease Prediction, GIS Dashboard, Spatial Intelligence, and Temporal Intelligence. The last three support direct hash links. The spatial and temporal views serve pinned synthetic evidence. [User guide](docs/USER_GUIDE.md) · [API reference](docs/API_REFERENCE.md) · [OpenAPI UI](http://127.0.0.1:8000/docs)

## Testing and verification

| F8.6 Python suite | Passed | Skipped | Failed | Warnings | Runtime |
|---|---:|---:|---:|---:|---:|
| Maintained workspace | 913 | 4 | 0 | 2 | 115.16 s |
| Isolated Git snapshot | 900 | 17 | 0 | 2 | 116.97 s |

Thirteen additional isolated skips require original data. The release passed standalone TypeScript and Vite production checks, and the Windows offline Python and clean npm installations were verified. Browser and API verification covered **45 scenarios across 13 views**, including both GIS downloads validated with Rasterio. The evidence audit recorded **338 preserved files** and **422 numerical parity comparisons with zero mismatches**. These checks verify the software and frozen artifacts.

### Frontend performance

The initial emitted JavaScript fell from **656,049** to **192,099 minified bytes** (**70.72%**) and from **184,009** to **59,160 gzip bytes** (**67.85%**). The earlier F8.2 cold-browser run separately measured a **67.87%** JavaScript transfer reduction. On-demand map and chart loading reduce initial assets. The GIS chunk retains its Vite size advisory. [F8.6 release verification](docs/phase_f8_6_final_release_verification.md) · [Testing history](docs/TESTING_REPORT.md)

## Application preview

The current dashboard and demonstrations are recorded in the [F8 screenshot inventory](docs/screenshots/README.md#reviewed-f8-captures). The spectral and PCA captures below document earlier analytics views.

![TerraSpectra overview](outputs/verification_final_overview.png)

*Overview shows local dataset status and the research scope.*

![TerraSpectra spectral analytics](docs/screenshots/03_spectral_analytics.png)

*Spectral analytics for real cube 2436. Wavelength calibration is shown only where verified; other cubes use band indices.*

![TerraSpectra PCA analysis](docs/screenshots/05_pca_analysis.png)

*Exploratory dimensionality reduction. PCA is exploratory and does not establish disease classes or predictive accuracy.*

![TerraSpectra synthetic GIS anomaly demonstration](outputs/verification_final_gis_dashboard.png)

*Synthetic GIS raster demonstration: the anomaly score is a spatial cosine-dissimilarity visualization, not a disease probability.*

Additional captured application views and the evidence inventory are listed in [Screenshot documentation](docs/screenshots/README.md).

## Deliverables & reports

- **F9.1 report:** [DOCX](docs/reports/TerraSpectra_Final_Report.docx) · [PDF](docs/reports/TerraSpectra_Final_Report.pdf)
- **F9.2 presentation:** [PPTX](docs/reports/TerraSpectra_Final_Presentation.pptx) · [PDF](docs/reports/TerraSpectra_Final_Presentation.pdf)
- **F9.3 demonstration:** [Runbook](docs/FINAL_DEMO_GUIDE.md) · [7:30 recording script](docs/FINAL_DEMO_SCRIPT.md)
- **F9.4–F9.5 handoff:** [Submission checklist](docs/FINAL_SUBMISSION_CHECKLIST.md) · [Deliverable manifest](docs/FINAL_DELIVERABLE_MANIFEST.json) · [Checkpoint verification](docs/phase_f9_final_submission_preparation.md)

Manual recording of `TerraSpectra_Final_Demonstration.mp4` is deferred. The final package is prepared locally. External submission and Git publication of F9 await authorization.

## Limitations

- The available biological data and validation support **zero public-eligible disease models**.
- Exploratory grouped VINIoT evaluation exists; final fitted artifacts lack independent validation.
- Public prediction returns HTTP 503 for recognized models. Restricted VINIoT replay requires explicit local opt-in.
- Independent real spatial classification, validated disease segmentation, and verified three-week disease forecasting remain unavailable. The historical timeline and projection are synthetic.
- GIS area describes thresholded spectral differences on supported rasters. Real disease-risk acreage remains unavailable.
- F8.5 verified priority views down to 320 px and confirmed raster/boundary alignment on the synthetic GIS fixture and both browser downloads.
- The supported backend runs on loopback with one worker. Per-user authorization and public deployment remain open. The current npm and Python vulnerability advisory audits are incomplete. Vite retains the on-demand GIS chunk-size advisory.
- Some prior-phase feasibility reports are historical and contain statements that conflict with the current inventory; they must not supersede current dataset metadata or limitations.

The [known limitations](docs/final_known_limitations.md) and [traceability matrix](docs/final_requirements_traceability.md) give the full status.

## Future scope

Scientifically justified next steps include acquiring calibrated, labelled data; verifying biological plant identifiers; obtaining longitudinal disease observations; training real supervised models with plant-level external evaluation; implementing and validating segmentation and forecasting; field validation; completing public inference integration; and production deployment/security hardening.

## Contributors and acknowledgements

Git author metadata identifies **Kuldeep Katre** as a repository contributor; it does not establish individual ownership of every project task. TerraSpectra was undertaken in the **Infotact Solutions** Data Science and Machine Learning internship context.

Dataset source attribution and citation details are listed in [Dataset documentation](docs/DATASET_DOCUMENTATION.md), including the DataverseLV Botrytis and Alternaria records, Zenodo DOI `10.5281/zenodo.15800414`, Maxime Ryckewaert’s VINIoT dataset DOI `10.17632/b33r2dzng8.1`, and the USDA Ag Data Commons candidate. No repository software license file is present; no software license is asserted here.
