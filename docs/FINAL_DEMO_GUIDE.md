# TerraSpectra final demonstration guide

Use this runbook with the [7:30 recording script](FINAL_DEMO_SCRIPT.md). The engineering baseline is `ffd4793` on `wip/f6-inference-infrastructure`. The supported demonstration uses Windows, one Uvicorn worker on loopback, and a production Vite preview.

## Prerequisites

- Use the repository root `C:\My projects\terraspectra`, the existing `.venv` with core Python requirements, and the frontend packages from `package-lock.json`. The verified environment used Python 3.14.6, Node 22.23.1, npm 10.9.8 and Chrome. The MLP replay also needs the optional CPU PyTorch installation. See the [Installation Guide](INSTALLATION_GUIDE.md) for setup.
- A fresh checkout includes the pinned spatial and temporal reports and figures, derived VINIoT specimen features, registry and fitted artifacts. The spatial and temporal views read those pinned bundles without original datasets or spatial checkpoint weights. Restricted VINIoT replay uses the tracked inputs and fitted artifacts with explicit opt-in. [F8.6 release verification](phase_f8_6_final_release_verification.md)
- Original-data views require separately restored Botrytis metadata, local cubes, applicable headers and previews, and saved analytics artifacts. Rehearse on cube `2436` to confirm the preview, profile, PCA and clustering. The checkout alone does not supply the complete original-data workflow. [User Guide](USER_GUIDE.md)
- The GIS example uses the built-in eight-band, 64 × 64 synthetic raster in `EPSG:32643`. The matching boundary is optional. The separate 204-band raster exercises ingestion and produces different area results.

```powershell
Set-Location 'C:\My projects\terraspectra'
git rev-parse --short HEAD
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip check
node --version
npm.cmd --version
netstat -ano -p tcp | Select-String ':(8000|5173)\s+\S+\s+LISTENING'
```

The last command should print no listeners before startup. If a port is occupied, identify its owner and free it only if it belongs to your rehearsal. Port 5173 matches the configured loopback CORS origin. A backend port change requires setting the documented `VITE_API_BASE_URL` before rebuilding.

### GIS fixture

Reuse `data/mock/synthetic_geotiff.tif` and, if required, `data/mock/synthetic_geotiff_boundary.geojson`. If both are absent, run the existing generator from the repository root.

```powershell
& .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
```

If just one file is missing, preserve the existing file. Generate into a temporary directory by calling `create_synthetic_geotiff(output_path, geometry_path)` from `src.data.create_synthetic_geotiff`, then copy only the missing file into `data/mock`. If the raster already exists, you can proceed without the boundary for this walkthrough.

## Start the two services

**Terminal 1 · Backend with local replay enabled for the recording**

```powershell
Set-Location 'C:\My projects\terraspectra'
$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS = 'true'
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

For a rehearsal without replay, clear the flag in that terminal with `Remove-Item Env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS -ErrorAction SilentlyContinue` before starting Uvicorn. The opt-in is inherited by the backend at launch. It does not change public inference eligibility.

**Terminal 2 · Production build and preview**

```powershell
Set-Location 'C:\My projects\terraspectra\frontend'
$env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'
npm.cmd run build
if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
npm.cmd run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

On a fresh checkout, run `npm.cmd ci` first. Use `npm.cmd ci --offline --no-audit --no-fund` if the required packages are cached. If the default Vite build loader hits the documented Windows temporary-path access error, use `npm.cmd run build -- --configLoader runner` and preview after the build passes. The GIS chunk-size advisory is expected.

| Open | URL | Expected |
|---|---|---|
| Dashboard | <http://127.0.0.1:5173/> | Overview and **Backend healthy** |
| Health | <http://127.0.0.1:8000/api/health> | JSON with `"status":"healthy"` |
| API documentation | <http://127.0.0.1:8000/docs> | Local Swagger UI |
| Spatial Intelligence | <http://127.0.0.1:5173/#spatial-intelligence> | Model comparison and patch map |
| Temporal Intelligence | <http://127.0.0.1:5173/#temporal-intelligence> | Historical mask, projection and held-out results |
| GIS Dashboard | <http://127.0.0.1:5173/#gis-dashboard> | Raster and anomaly-area controls |

### Pre-recording checks

Run from a separate terminal after startup.

```powershell
$api = 'http://127.0.0.1:8000/api'
Invoke-RestMethod "$api/health" | Select-Object status
Invoke-RestMethod "$api/models/status" | Select-Object eligible_trained_model_count
Invoke-RestMethod "$api/spatial-demo/status" | Select-Object available,report_availability
Invoke-RestMethod "$api/temporal-demo/status" | Select-Object available,report_availability
Invoke-RestMethod "$api/experimental/viniot/status" | Select-Object available,integrity_verified,specimen_count,public_inference_enabled
(Invoke-RestMethod "$api/datasets") | Select-Object image_id,spectral_bands
Invoke-RestMethod "$api/geospatial/rasters/synthetic-geotiff/anomaly-area?threshold=0.010" |
    Select-Object threshold,valid_pixel_count,anomalous_pixel_count,anomaly_coverage_fraction,anomalous_area
```

Expect a healthy service, zero public-eligible models, both evidence bundles available and verified, and 204 saved specimens with opt-in. The GIS API should return 4,092 valid pixels, 2,048 qualifying pixels and 20.48 hectares. With opt-in off, the experimental status request should return HTTP 503. Dry-run the browser selections in the recording script and allow charts to load before the take.

## Live sequence

1. Start on the approved presentation title, then switch to **Overview**. Point out data availability and the backend health badge.
2. Open **Dataset Explorer** and select `2436`. Show metadata and the false-color preview. Open **Spectral Analytics** for the same cube and show the wavelength axis.
3. Open **PCA Analysis** for `2436` and show explained variance. In **Exploratory Clustering**, select `2436` and `K = 4` to show the exploratory partition.
4. In **Model Explorer**, open **VINIoT Spectral MLP (nested CV only)** and show the seed and specimen counts. The approved presentation's slide 12 compares the three models.
5. Open **Disease Prediction**. In **Fitted experimental model**, choose **VINIoT Spectral MLP (fitted experimental)**, search for `Noga11`, and select it in the specimen dropdown. Acknowledge the research-only scope and click **Run experimental prediction**. Show the result and provenance notice.
6. In **Spatial Intelligence**, show the held-out comparison. Select **Simulated-stress score** and inspect a patch in the scene-relative map.
7. In **Temporal Intelligence**, advance to **Day 28** using the timeline slider or **Next observation**. Scroll to the projection and held-out evaluation.
8. In **GIS Dashboard**, select **Synthetic GIS demonstration**, click **Run exploratory anomaly**, then scroll to **Spectral anomaly area**. Keep **Anomaly threshold** at `0.010`. Pause on the counts and the **Hectares** value.
9. Switch to presentation slides 19 and 20 for software verification and asset sizes. Close on slide 22.

## Recording and fallback

- Manually record at **1920 × 1080**, **30 fps**. Use **MP4** and name the finished file `TerraSpectra_Final_Demonstration.mp4`.
- Test the microphone and capture a short clip. Play it back to check intelligibility and chart readability. Silence notifications, close unrelated tabs and windows, and keep credentials, personal details, logs and developer tools outside the capture.
- Start at 100% browser zoom and adjust after reviewing playback. Pre-open the approved presentation and backup images. Keep the application’s research and synthetic notices visible.
- If original data is unavailable, show **Overview** and explain the local prerequisite. Use the historical [Dataset Explorer](screenshots/02_dataset_explorer.png), [Spectral Analytics](screenshots/03_spectral_analytics.png), [PCA](screenshots/05_pca_analysis.png) and [clustering](screenshots/06_exploratory_clustering.png) captures. Identify them as earlier verified captures, then resume live at **Model Explorer**.
- If replay returns 503, check the flag and the backend process. If artifacts, saved features or CPU PyTorch are unavailable, show the [reviewed replay capture](../outputs/verification_final_experimental_prediction.png) or use the disabled view while explaining the saved-specimen scope.
- If spatial or temporal evidence is missing or invalid, restore the exact pinned bundle from the checkpoint. For the take, use the reviewed [spatial](../outputs/verification_final_spatial_intelligence.png) and [temporal](../outputs/verification_final_temporal_intelligence.png) captures with their provenance notices.
- If GIS is empty, check the default fixture path. If WebGL fails while the API still works, show the live area panel beside the [reviewed anomaly-area capture](../outputs/verification_gis_anomaly_area.png). Use the approved slide 17 if the GIS API is unavailable.
- If the site is unreachable, check both listeners, health and the embedded API URL. For a fully offline take, use the approved PDF and the [reviewed screenshot inventory](screenshots/README.md). Identify the captures as previously verified evidence.

## Safe cleanup

If you created a disposable upload, delete it through the corresponding view while the backend is running. If deletion returns HTTP 409, wait for the selected raster operation to finish and try again. The walkthrough uses the built-in fixture. Preserve all original data, fixtures, checkpoints and approved artifacts.

Stop the preview and backend with **Ctrl+C** in their respective terminals. Clear the opt-in in the backend terminal and the build override in the frontend terminal.

```powershell
# Backend terminal, after stopping Uvicorn
Remove-Item Env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS -ErrorAction SilentlyContinue

# Frontend terminal, after stopping preview
Remove-Item Env:VITE_API_BASE_URL -ErrorAction SilentlyContinue
```

If the backend is needed after the recording, restart it without the flag and verify that experimental status returns HTTP 503 and the public eligibility count remains zero. Otherwise, leave both services stopped.
