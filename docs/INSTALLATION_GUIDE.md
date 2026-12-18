# TerraSpectra Installation Guide

## Scope and tested environment

The application is a local research prototype. The verified development environment was Windows with PowerShell, Python **3.14.6**, Node.js **v22.23.1**, npm **10.9.8**, and Git. The requirements file records Windows 10 as the tested OS target; no formal minimum hardware specification or deployment platform has been certified.

The Python analytics environment was tested with CPU-only PyTorch **2.15.0**. CUDA/GPU installation is optional and has not been validated as a reproducible installation path. Raster work is windowed and subject to documented memory caps, but actual memory needs depend on the input raster. Reserve enough disk space for any source data you separately acquire; these datasets are not included in a fresh clone.

## Fresh clone and core Python dependencies

```powershell
git clone https://github.com/Infotact-Solution-DS-ML-Group-31/terraspectra.git
Set-Location terraspectra
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Core dependencies include Rasterio (and its GDAL runtime), PyProj, Shapely, FastAPI, Pydantic, Uvicorn, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, and pytest. The project relies on Rasterio wheels for the GDAL runtime; it does not declare a separate `gdal` Python package.

## Optional deep learning

PyTorch is kept separate from `requirements.txt`. To install the optional CPU/default PyTorch distribution described by the project manifest:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-deeplearning.txt
```

The checked environment used `torch 2.15.0+cpu`. Before using CUDA, select the wheel/index command for the exact operating system, Python, driver, and CUDA runtime using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/); do not assume the CPU manifest enables a GPU. GPU behavior has not been certified.

Deep-learning model modules, training helpers, checkpoint tests, and `tests/test_deep_learning.py` require PyTorch. The entire Python suite imports those tests, so install the optional dependency to reproduce the full test run. Public scientific disease inference is unavailable even when PyTorch is installed; restricted neural training-specimen replay is supported.

## Generate local demonstration fixtures

The following commands run from the repository root. They create ignored local files; they do not download data or produce real agricultural observations.

```powershell
# 128x128x64 synthetic HDF5 cube, synthetic healthy/stressed labels
& .\.venv\Scripts\python.exe src\data\create_synthetic_dataset.py

# 64x64, 8-band synthetic GeoTIFF plus matching synthetic GeoJSON
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py

# 32x32, 204-band synthetic GeoTIFF
& .\.venv\Scripts\python.exe src\data\create_synthetic_204_band_geotiff.py
```

Default outputs are:

- `data/mock/synthetic_hyperspectral.h5`
- `data/mock/synthetic_geotiff.tif`
- `data/mock/synthetic_geotiff_boundary.geojson`
- `data/mock/synthetic_204_band_geotiff.tif`

The HDF5 generator accepts `output_path`, `height`, `width`, `bands`, and `seed` as Python function arguments. The GeoTIFF generators accept an output path as a Python function argument; the eight-band generator also accepts a boundary path. Their command-line entry points use the defaults above and do not parse custom CLI flags.

## Frontend installation

```powershell
Set-Location frontend
npm ci
```

Use the committed `package-lock.json`; `npm ci` installs the locked dependency tree. Node.js v22.23.1 and npm 10.9.8 were used for the final F4.7 checks.

## Start the application

Start the backend from the repository root in one PowerShell terminal:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend from `frontend` in another:

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

- Dashboard: <http://127.0.0.1:5173>
- Backend: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/health>

The API permits configured localhost origins on ports 5173, 3000, and 8000. `VITE_API_BASE_URL` can override the frontend API base URL at build time; it defaults to `http://127.0.0.1:8000`. Optional backend limit overrides are `TERRASPECTRA_MAX_UNCOMPRESSED_UPLOAD_BYTES` and `TERRASPECTRA_MAX_STORED_UPLOAD_BYTES`. No credentials or API keys are required for local operation. Do not expose the development servers to an untrusted network.

Use **Ctrl+C** in each terminal to stop its server.

## Restore real datasets separately

A fresh Git clone does not include ignored `data/raw/` files, saved analytical artifacts, or generated fixtures. The currently available local datasets and provenance are described in [Dataset documentation](DATASET_DOCUMENTATION.md). Obtain real data only from the cited official repositories, preserve source licenses and checksums, and keep pathogen/source/calibration namespaces separate. Do not fabricate missing cubes or controls. The Botrytis repository's full collection requires separate access; the USDA candidate was not fully acquired; a later partial download was discontinued.

## Reproducibility status

The F4.7 maintained environment verified fixture generation, actual backend/frontend local startup, `npm ci --dry-run`, frontend production build, and the 133-test Python suite. During F5.1, a separate shallow clone successfully installed core Python requirements and optional CPU PyTorch, generated all three fixtures, ran clean `npm ci` and the production build, and passed FastAPI TestClient health/GIS smoke requests. This clean-clone check used the in-process TestClient; a separate Uvicorn process was not started from that clone. See the [Testing report](TESTING_REPORT.md) for outcomes and warnings.


## F6.11 experimental replay and verification

Install optional PyTorch as above. From the repository root set `$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS="true"` before starting the backend. The tracked VINIoT feature CSV and fitted artifacts are required; raw datasets are not required for replay. Keep exact byte fingerprints intact. Run the read-only verification commands in [neural methodology](phase_f6_11_spectral_neural_models.md), then `python -m pytest tests/ -q`. Frontend: `npm ci`, `npx tsc --noEmit`, `npm run build` from frontend. See the subsequent isolated staged snapshot results in the Testing report; dependency ranges are not a fully locked Python environment.


### Portable tests and original-data integration checks

The full test command can be run without restoring raw datasets. Tests explicitly requiring original Botrytis metadata, cubes, headers or previews report a skip when those prerequisites are missing. Restore the original data and preview assets for the corresponding scientific integration checks. GIS API tests generate temporary deterministic fixtures independently of the optional dashboard demonstration files. Use `python -m pytest tests/ -q -rs` for exact skip reasons. The initial and corrected F6.11 snapshot results remain in the historical [Testing report](TESTING_REPORT.md).

## F7 demonstration evidence

The F7 checkpoint includes pinned spatial and temporal reports and their figures. Keep the exact bytes and directory names intact. The read-only demonstration routes and browser views serve these reports without using PyTorch or spatial weight files. Optional offline reproduction commands write to fresh output directories. Generate the local synthetic GeoTIFF and boundary separately to populate the GIS Dashboard after exporting a Git snapshot. [Spatial experiment](phase_f7_4_synthetic_spatial_experiment.md) · [Temporal experiment](phase_f7_8_temporal_projection_experiment.md) · [Integrated verification](phase_f7_10_integrated_verification.md)
