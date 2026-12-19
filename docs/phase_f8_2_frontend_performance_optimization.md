# F8.2 Frontend performance optimization

The production Overview entry fell from **656,049 to 191,397 bytes** of minified JavaScript, a **70.83%** reduction. Its single startup script fell from **184,009 to 58,882 gzip bytes**, a **68.00%** reduction. The GIS advisory remains on the on-demand 946,331-byte chunk.

## Baseline and implementation

At `b44b1df`, the Overview entry eagerly imported Spectral Analytics, ROI Comparison, Model Explorer and Disease Prediction. Those views each use Recharts. The other chart-backed views, PCA, clustering, Spatial Intelligence and Temporal Intelligence, already loaded lazily. Overview renders from local UI components and needs no chart or map library. The shell makes one API call to the backend health endpoint.

Converted the four eager Recharts consumers to `React.lazy` through the existing `Suspense` boundary. The sidebar, view switch, hash behavior and per-view loading and error handling retain their existing paths. Overview, Dataset Explorer, Quality & Reports and Dataset Upload stay eager. Rollup automatically emits shared Recharts chunks that the chart routes import on demand. The largest shared chart chunk is 395,769 bytes. [Application entry](../frontend/src/App.tsx)

The GIS view already uses a dynamic import. It imports Deck.gl React and the bitmap and GeoJSON layers. Its renderer can request additional WebGL or WebGPU code when needed. The MapLibre GL package is present in the lockfile. No app source imports it, and the emitted application and browser requests showed no MapLibre or basemap asset. The existing Deck.gl split remains in place. Keeping manual chunk rules out of this change preserves the automatic graph and avoids moving GIS code into the startup dependency closure. [GIS view](../frontend/src/views/GisDashboardView.tsx) · [Vite configuration](../frontend/vite.config.ts)

## Production build measurements

Both runs used Node.js 22.23.1, Vite 6.4.6, the maintained Windows workspace, the same lockfile, and the default Vite config loader. TypeScript and the production build passed twice. Vite transformed 3,010 modules in each run. Durations below are the Vite-reported build times from one run per version. Sizes are the emitted file lengths and the byte lengths from Node's `zlib.gzipSync` on each file, summed per row where applicable.

| Measurement | Baseline | Optimized | Change |
| --- | ---: | ---: | ---: |
| Main entry, minified bytes | 656,049 | 191,397 | −70.83% |
| Main entry, gzip bytes | 184,009 | 58,882 | −68.00% |
| Initial required JS, minified bytes | 656,049 | 191,397 | −70.83% |
| Initial required JS, gzip bytes | 184,009 | 58,882 | −68.00% |
| GIS Dashboard, minified bytes | 946,331 | 946,331 | 0.00% |
| Total emitted JS, minified bytes | 1,717,541 | 1,718,581 | +0.06% |
| Total emitted JS, gzip bytes | 482,019 | 487,597 | +1.16% |
| CSS, minified / gzip bytes | 29,746 / 6,201 | 29,746 / 6,201 | 0.00% |
| JavaScript chunks | 11 | 19 | +8 |
| Vite build duration | 21.11 s | 20.57 s | −0.54 s |
| Chunks above the Vite 500 kB advisory threshold | Main and GIS | GIS | One fewer |

### On-demand output

Rows below give minified / independently gzipped bytes. Earlier eager route code was included in the entry.

| Chunk | Baseline | Optimized |
| --- | ---: | ---: |
| Spectral Analytics | Eager | 4,949 / 2,115 |
| ROI Comparison | Eager | 6,767 / 2,484 |
| Model Explorer | Eager | 23,162 / 5,636 |
| Disease Prediction | Eager | 22,591 / 6,612 |
| PCA Analysis | 8,134 / 2,820 | 8,259 / 2,876 |
| Exploratory Clustering | 12,172 / 3,947 | 12,299 / 4,001 |
| GIS Dashboard | 946,331 / 261,857 | 946,331 / 261,858 |
| Spatial Intelligence | 32,663 / 9,266 | 32,829 / 9,336 |
| Temporal Intelligence | 24,490 / 7,394 | 24,579 / 7,432 |
| Recharts shared categorical chart code | Eager | 395,769 / 108,774 |
| LineChart | Eager | 11,152 / 4,304 |
| BarChart | Eager | 318 / 231 |
| Flask icon | Eager | 477 / 338 |
| Card | 205 / 179 | 205 / 175 |
| Shield alert icon | 521 / 363 | 521 / 362 |
| Deck.gl expression | 1,188 / 513 | 1,188 / 513 |
| Deck.gl WebGL | 19,032 / 6,672 | 19,032 / 6,671 |
| Deck.gl WebGPU | 16,756 / 4,999 | 16,756 / 4,997 |

`dist/index.html` referenced one module entry and one CSS file in both builds. Neither build emitted an HTML modulepreload link or a static JS import from the entry. The inspection parsed static import and re-export declarations across every generated chunk and found no static cycle. GIS and its renderer modules have the existing dynamic-to-static back-reference. The optimized GIS static closure includes the app entry and Card. The chart route closures include their shared Recharts chunks. A cold direct load of a chart-backed hash route therefore fetches chart code as part of opening that route. The startup reduction above applies to Overview.

The total build grew by 1,040 minified JavaScript bytes. Some reorganized code also compresses less when each chunk is compressed independently. The measured optimization reduces delivery to Overview and defers the initial chart download to the first chart route. Build duration varies between runs and is recorded for reproducibility.

## Browser network measurements

Measured the production preview in headless Chrome 159.0.8154.112 on Windows. Both runs used 1440 × 1040 at scale 1, a new profile, disabled browser cache, bypassed service workers, and no network or CPU throttling. Chrome DevTools Protocol `Network.loadingFinished.encodedDataLength` measured transferred bytes, including protocol overhead. Each run waited for Overview and a healthy backend indication, then allowed another 600 ms for requests. Both had five successful requests.

| Initial request | Baseline transferred bytes | Optimized transferred bytes |
| --- | ---: | ---: |
| Root HTML | 845 | 845 |
| Entry JavaScript | 184,524 | 59,289 |
| CSS | 6,566 | 6,566 |
| Backend health | 391 | 391 |
| Favicon | 845 | 845 |
| Total | 193,171 | 67,936 |

Chrome measured **67.87% fewer transferred JavaScript bytes** and **64.83% fewer total transferred bytes** on the local Overview visit. Neither initial visit requested a GIS, WebGL, WebGPU or MapLibre asset. The optimized Overview also made no request for the shared chart chunks. These measurements describe the local request set and transfer size.

## Production-browser smoke verification

| Area | Observed outcome |
| --- | --- |
| Overview and sidebar | Initial render and health status loaded. All 13 sidebar selections rendered their respective headings. Holding the Spectral Analytics chunk showed the existing loading fallback, and releasing it rendered the view. |
| Model Explorer | Selected a VINIoT cross-validation entry and displayed its evaluation metrics. |
| Disease Prediction | Checked the visible public restriction, the disabled replay button before specimen selection and acknowledgement, and a completed replay of a saved VINIoT training specimen. A deliberate request to the public route returned the expected HTTP 503. |
| GIS Dashboard | Checked the Deck.gl canvas, loaded the synthetic boundary and anomaly overlay, and uploaded and previewed the existing 204-band synthetic GeoTIFF. On the default fixture, moving the threshold from 0.010 to 0.999 changed the anomaly area from 204,800 to 0 m². Deletion after the pending area request completed succeeded. |
| Spatial and temporal evidence | Opened Spatial Intelligence, checked the 16-button patch grid and its inspector, and opened Temporal Intelligence, advanced to day 28 and checked the mask and projection panels. |
| Direct links and layout | Opened and refreshed all three hash routes at 390 and 320 px. The main scroll areas fit their viewports. The Overview dataset-composition table is 487 px wide and clips inside its existing 310 px and 240 px wrappers, respectively. |
| Diagnostics | The ordinary navigation pass recorded no uncaught exceptions, console errors or failed JavaScript chunk requests. The deliberate public-gate request produced the expected HTTP 503 network message in a separate pass. |

One GIS upload deletion attempted while the anomaly-area request was still reading the raster returned HTTP 500 with a Windows file-sharing violation. The existing backend removes the upload record before unlinking the file. The temporary test file was removed after the read completed. The successful smoke passes waited for the area result before deleting the test raster. F8.5 should cover deletion during an active read, the narrow Overview table, detailed GIS alignment and browser download saving. [Application audit](phase_f8_1_final_application_audit.md)

## Focused regression and evidence integrity

The requested spatial API/service, temporal API and GIS anomaly-area files ran **76 passing tests, three Windows symlink-privilege skips, zero failures and one existing Starlette TestClient deprecation warning**. The default pytest temporary directory and existing workspace cache directory had Windows access errors. The successful run used a fresh directory under the user temp path and disabled pytest's cache provider.

VINIoT evaluation registration verified all nine report fingerprints in dry-run mode. The read-only export check verified eight candidate report pins and zero preprocessing, logit or probability differences across 422 parity vectors. A before-and-after SHA-256 comparison matched 338 existing evidence files, including local reports, features and models. Git showed zero changes to 284 tracked evidence paths from `b44b1df`. The seven spatial and eight temporal pins matched, and all 18 registered manifests and nine artifact digests were verified.

## Reproduction

Use the existing locked frontend dependencies. Run both commands at the F7 baseline before applying the change, then repeat in the optimized tree.

```powershell
Set-Location frontend
npx.cmd tsc --noEmit
npm.cmd run build
```

The Windows command shims invoke the requested npx/npm commands with PowerShell script execution disabled. Use the Vite completion line for the build duration. Count and sum `dist/assets/*.js` separately from CSS. Compute each gzip size with `zlib.gzipSync`. Start at the module entry and any preload links in `dist/index.html`, follow emitted static ESM imports and re-exports, and count each visited JS file once. Exclude dynamically imported files from the default-route measurement unless navigation requested them. For browser measurements use the DevTools Network panel with Disable cache selected, No throttling and a fresh tab/profile. Record the first Overview navigation and its Script and total transferred bytes separately.

Start the backend and serve the production build on an allowed local frontend origin.

```powershell
# Repository root, backend terminal. Set the opt-in flag in this process for restricted replay.
$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS = 'true'
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Frontend terminal
npm.cmd run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

For manual follow-up, use the [installation guide](INSTALLATION_GUIDE.md#generate-local-demonstration-fixtures) to prepare the synthetic GIS fixture if needed. Open all sidebar views, check a VINIoT evaluation in Model Explorer, inspect the GIS canvas, run the exploratory anomaly and adjust the area threshold. Open and refresh `#gis-dashboard`, `#spatial-intelligence` and `#temporal-intelligence` at desktop and narrow widths. Inspect spatial patch details and temporal day changes, and check the console and JS requests for errors. Browser-side download completion and detailed raster/GeoJSON alignment remain follow-up for F8.5.

The focused backend and frozen VINIoT checks run from the repository root.

```powershell
$testTemp = Join-Path $env:TEMP ('terraspectra-f8-pytest-' + [Guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m pytest tests/test_spatial_demo_api.py tests/test_spatial_demo_service.py tests/test_temporal_demo_api.py tests/test_geospatial_anomaly_area.py -o 'addopts=' -q -rs --basetemp $testTemp -p no:cacheprovider
& .\.venv\Scripts\python.exe -m src.ml.register_viniot_spectral_evaluations
& .\.venv\Scripts\python.exe -m src.ml.export_viniot_spectral_artifacts
git diff --check
git status --short --branch
```
