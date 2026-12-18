# F7.9 Temporal Intelligence and GIS anomaly area

## Temporal Intelligence

Open **Temporal Intelligence** in the sidebar or load `/#temporal-intelligence`. The lazy-loaded view uses the configured API base URL. It checks `/api/temporal-demo/status`, then loads `/timeline`, `/projection`, and `/evaluation` under the same prefix. The timeline supplies the discrete historical days. The view requests the available `/observations/{day}` frames together and stores each response under its simulation day. The slider, arrow keys, and previous and next controls show only the selected frame. Requests are aborted when the view unmounts or retries. Each frame has its own loading or error state.

The mask panel renders the API’s 32 × 32 boolean array at source resolution, with row zero at the top and column zero on the left. It shows the scene ID, simulation day, valid, normal and stress pixel counts, and stress coverage. The mask comes from the procedural generator. The spectral panel plots all 204 zero-based band positions in dimensionless simulated values, with separate scene, simulated-normal and simulated-stress means. An absent class is shown as unavailable. A table exposes the chart values by band.

The projection chart combines generated history, the frozen linear trend, persistence, and separately marked held-out observations. The reference line and shading start on day 28. The evaluation lists MAE, RMSE, mean signed error and per-horizon results in fraction units. Chart coverage appears as a percentage. The displayed **76.54% lower MAE** comes from unrounded API values and is calculated only with a positive persistence MAE. Both models underestimated simulated stress, and absolute errors increased with horizon in this run.

The scientific notice stays visible while scrolling. The holdouts come from one generated scene. The sequence is unreferenced, and the projection estimates one scene fraction per horizon. The interface supplies no future pixel-level mask, real disease validation, or treatment advice. Temporal Intelligence links to `/#gis-dashboard`. GIS Dashboard links to the temporal and synthetic classifier views. VINIoT spectral evaluation and restricted specimen replay retain their separate workflows.

## GIS anomaly area

The GIS Dashboard uses `GET /api/geospatial/rasters/{raster_id}/anomaly-area?threshold=…` for the selected source raster. The threshold defaults to `0.010`, accepts `0` through `1`, and refreshes after a 300 ms debounce. The map, continuous anomaly overlay, boundary tools, uploads and exports remain available. The panel displays the CRS, threshold, counts, coverage, planar area per pixel, total valid area, and anomalous area in m², hectares, and acres.

The server reuses whole-raster cosine dissimilarity with the median valid spectrum as reference. A pixel counts as anomalous when its finite score is **greater than or equal to** the threshold. Nodata and non-finite inputs or scores are excluded from both counts. Coverage is anomalous count divided by valid count. With zero valid pixels, coverage is unavailable and both areas are zero.

Each source pixel contributes `abs(a * e - b * d)` square metres from the affine transform. The anomalous and valid areas multiply that value by their respective counts. Hectares divide square metres by `10,000` and acres divide by `4,046.8564224`. These are planar source-CRS grid areas with no correction for projection distortion. Supported grids have finite, invertible, axis-aligned affine transforms and two metre axes in UTM or recognized equal-area projected CRSs. Geographic degrees, feet, Web Mercator, and rotated or skewed grids are excluded. The calculation uses the full raster extent, independent of any loaded polygon boundary.

The built-in EPSG:32643 synthetic raster has 10 × 10 m pixels, so each valid grid cell represents 100 m². At threshold `0.010`, the API returned 2,048 anomalous pixels of 4,092 valid pixels, 50.05% coverage, 204,800 m² anomalous area and 409,200 m² valid area. The panel explicitly labels this fixture-derived area synthetic. Uploaded raster results describe spectral anomalies only. Public disease inference remains unavailable. [API reference](API_REFERENCE.md#geospatial-and-geometry-13-operations)

## Verification

| Check | Result |
| --- | --- |
| Frontend | `npx tsc --noEmit` and `npm run build` passed. Vite emitted a separate Temporal Intelligence chunk and the size advisory for the main and GIS chunks. |
| Backend | 108 passed, three Windows symlink skips and one Starlette `TestClient` deprecation warning across the focused temporal, spatial and GIS modules. The suite used an isolated pytest temp directory. |
| GIS area | A hand-computed 10 × 20 m fixture reported 400 m² for two qualifying pixels and 1,000 m² for five valid pixels. Both synthetic UTM fixture generators verified 100 m² per pixel. Tests covered exact threshold equality, excluded data, unit conversions, unsupported CRS and geometry, and an empty score grid. |
| Browser | Headless Chrome at 1440 × 1040 matched each mask pixel and all counts for all five historical days, all 204 spectral records on day 28, and the displayed per-horizon metrics to the live API. It exercised keyboard controls, delayed responses during rapid selection, missing or invalid evidence, HTTP 503 and retry. At 390 px and 320 px, neither the temporal view nor the GIS Dashboard had horizontal page overflow, and the evaluation table scrolled within its container. |
| Existing workflows | Chrome rendered the GIS raster and continuous anomaly overlay, recalculated area at thresholds 0 and 1, opened Spatial Intelligence and Model Explorer, and completed restricted VINIoT specimen replay using the existing local test flag. The public endpoint returned `503 model_unavailable`. |
| Preservation | All eight temporal pins, seven spatial pins and nine VINIoT fingerprints verified. The before-and-after SHA-256 comparison covered 217 existing reports, model files, pins and GIS fixtures. `git diff --check` passed. |

The full suite and isolated Git snapshot are deferred to F7.10.

## Screenshot inventory

| View | Screenshot |
| --- | --- |
| Sequence overview | [verification_temporal_overview.png](../outputs/verification_temporal_overview.png) |
| Initial history | [verification_temporal_history_day0.png](../outputs/verification_temporal_history_day0.png) |
| Final history | [verification_temporal_history_day28.png](../outputs/verification_temporal_history_day28.png) |
| Spectral progression | [verification_temporal_spectral_progression.png](../outputs/verification_temporal_spectral_progression.png) |
| Temporal projection | [verification_temporal_projection.png](../outputs/verification_temporal_projection.png) |
| Held-out evaluation | [verification_temporal_evaluation.png](../outputs/verification_temporal_evaluation.png) |
| GIS anomaly area | [verification_gis_anomaly_area.png](../outputs/verification_gis_anomaly_area.png) |
