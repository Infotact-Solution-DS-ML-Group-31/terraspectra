# TerraSpectra Troubleshooting

## Python version or environment problems

Check the selected interpreter and installed launcher versions:

```powershell
py -0p
py -3.14 --version
& .\.venv\Scripts\python.exe --version
```

Create the project environment from the repository root if it does not exist:

```powershell
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If imports still fail, verify that commands use `.venv\Scripts\python.exe`, not a different global interpreter. Do not copy a virtual environment between machines.

## Optional PyTorch, CPU, and CUDA

PyTorch is an optional dependency, separate from the core requirements. Install the project CPU/default option with:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-deeplearning.txt
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`False` for `torch.cuda.is_available()` means the installed build/runtime does not expose CUDA; CPU tests can still run. For GPU support, use the official PyTorch selector for the exact driver/runtime rather than installing a guessed CUDA wheel. GPU support has not been validated for this project. The Python full suite includes deep-learning tests and therefore requires PyTorch.

## Rasterio / GDAL import errors

Check the installed Rasterio and bundled GDAL runtime:

```powershell
& .\.venv\Scripts\python.exe -c "import rasterio; print(rasterio.__version__, rasterio.__gdal_version__)"
```

Use the project venv and the declared Rasterio wheel. This repository does not pin/install a separate `gdal` package. Avoid mixing OSGeo system Python paths into the project environment. If the import is broken, recreate the venv and install `requirements.txt`; do not change geospatial versions without validating the whole stack.

## Missing fixtures or real datasets

Fixtures are not stored in Git. From the repository root, create the GIS demonstrations with:

```powershell
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
& .\.venv\Scripts\python.exe src\data\create_synthetic_204_band_geotiff.py
& .\.venv\Scripts\python.exe src\data\create_synthetic_dataset.py
```

These are synthetic software inputs only. Missing raw cubes and saved analyses are not recreated by these scripts. See [Dataset documentation](DATASET_DOCUMENTATION.md) for official sources, access status, licenses, and source-specific limitations. Do not remove `.gitignore` protections or commit raw data to work around a missing local file.

## Backend startup and working directory

Run Uvicorn from the repository root so Python can import `backend.app`:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

If `ModuleNotFoundError: backend` appears, check `Get-Location` and return to the repository root. Check health with:

```powershell
curl.exe -i http://127.0.0.1:8000/api/health
```

FastAPI docs are at `http://127.0.0.1:8000/docs`. Health can succeed while dataset-backed endpoints fail because ignored source data or saved artifacts are missing.

## Port conflicts

Check listeners before changing ports:

```powershell
Get-NetTCPConnection -State Listen -LocalPort 8000,5173 -ErrorAction SilentlyContinue
```

Stop only a server process that you started, using its verified process ID. Do not kill processes by broad process name. If the backend must use another port, set `VITE_API_BASE_URL` to that backend origin in the frontend build environment. The configured CORS policy allows localhost origins (including Vite on port 5173); a different frontend origin may require an explicit local CORS configuration change.

## Frontend dependency or API connection failures

From `frontend`, restore the lockfile-exact dependencies and start Vite:

```powershell
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Do not use `npm install` to silently change the lockfile during setup. If the browser says the backend is unavailable, check the backend process, `/api/health`, and `VITE_API_BASE_URL`. Development CORS is restricted to configured localhost origins. No credentials are required.

## Unsupported or ambiguous input

- Upload only `.npz`, `.mat`, `.h5`, `.hdf5`, `.tif`, or `.tiff` with a matching file signature.
- An ambiguous spectral axis is rejected. Supply trustworthy axis metadata or a matching wavelength vector in an upstream data preparation workflow; do not infer an axis from a familiar shape alone.
- NPZ inputs do not permit object/pickle arrays. Do not enable pickle loading to bypass validation.
- Upload limits and quotas are documented in the [API reference](API_REFERENCE.md). A 413 response indicates a request/file/storage/uncompressed-data limit; 415 indicates an unsupported format or signature; 422 indicates data validation failed.

## Missing CRS, rotated rasters, and GIS placement

Geographic overlays require a valid CRS and invertible transform. A missing CRS or rotated/skewed raster is rejected for the current rectangular map overlay; assigning guessed coordinates or a fake CRS is unsafe. Validate the original GeoTIFF metadata with Rasterio and reproject/warp the data using a scientifically valid source CRS before use.

GeoJSON must be a valid Polygon/MultiPolygon/Feature/FeatureCollection with finite WGS84 longitude/latitude coordinates. Use the API validation endpoint to see a reason when `valid` is false. An area response is geometric area, not crop disease or risk acreage.

Deck.gl can display the local raster and geometry without a basemap. Raster/field alignment has not been conclusively browser-verified, and a remote basemap is not required by the demo.

## Model unavailable

HTTP 503 from `POST /api/inference/predict` is expected while there is no eligible real trained model. Installing PyTorch, creating a synthetic checkpoint, or uploading a cube does not enable public inference. Do not treat synthetic checkpoint outputs as disease predictions.

## Export and download

Export requests first create a controlled local GeoTIFF and return a `download_url`; the browser must then complete a separate download. HTTP 200 from the file route alone does not confirm that a browser saved it. Verify any downloaded file with Rasterio (CRS, transform, dimensions, band count, nodata) before scientific use. Browser-side save completion remains a manual verification item.

## Where to look next

- Detailed endpoint behavior: [API Reference](API_REFERENCE.md)
- Data source and license caveats: [Dataset Documentation](DATASET_DOCUMENTATION.md)
- Scientific status: [Final known limitations](final_known_limitations.md)
- Local startup: [Installation Guide](INSTALLATION_GUIDE.md)
