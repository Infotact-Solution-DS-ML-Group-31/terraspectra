# Phase F4.7 — System Validation

## Dependencies

- Rasterio `1.5.2`
- GDAL runtime `3.12.2`
- PyProj `3.8.0`
- Shapely `2.2.0`
- NumPy `2.5.4`
- Pillow `13.0.0`
- FastAPI `0.162.7`
- Vite `6.4.6`

## 204-band fixture

The dedicated software fixture is generated at 32 × 32 spatial pixels with 204 bands and EPSG:32643. It has no explicit wavelength calibration metadata and must not be described as real hyperspectral agricultural imagery.

## Anomaly formula

For each valid spectrum `x` and the component-wise median valid reference `r`:

`score = 1 - abs(cosine_similarity(x, r))`

The result is clipped to `[0,1]`. Nodata and non-finite pixels are excluded; zero-norm cases receive cosine similarity zero and score 1. By default, all valid pixels contribute to the median reference, including background. Absolute-value behavior makes scores insensitive to sign, so antiparallel spectra score as similar; signed measurement domains need explicit scientific justification. Anomaly exports use NaN nodata. This is cosine dissimilarity, not spectral angle or disease probability.

## Inference execution status

The public API eligibility gate is enforced, and the registry has zero models with `evaluated_on_real_data` availability. The isolated deep-learning inference helper was exercised with a trusted-checksum, synthetic, explicitly `trained_not_validated` test checkpoint; it computed logits and probabilities, but this is not an eligible disease model. Classical preprocessing and prediction are exercised in the offline pipeline, but neither classical nor deep-learning inference is connected end-to-end to the public route. The route returns HTTP 503 for unavailable models; no real disease inference is claimed.

## Reproducible local setup (PowerShell)

From the repository root:

```powershell
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
Set-Location frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

In another PowerShell terminal from the repository root, start the backend:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
