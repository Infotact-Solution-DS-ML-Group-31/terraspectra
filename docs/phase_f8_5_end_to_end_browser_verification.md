# F8.5 End-to-end browser verification

The audit exercised the maintained F8 working tree over loopback, with a production Vite bundle and the actual FastAPI service. The release target is the local research demonstration. F8.6 owns the full maintained suite and isolated release snapshot.

## Environment and build

| Item | Configuration |
| --- | --- |
| Working tree | `wip/f6-inference-infrastructure` at committed baseline `b44b1df`, with the unstaged F8 changes |
| Backend | `http://127.0.0.1:8000`, Uvicorn, one worker, project virtual environment with Python 3.14.6 |
| Production frontend | `http://127.0.0.1:5173`, Vite preview of `frontend/dist`, default API URL, Node 22.23.1 and Vite 6.4.6 |
| Commands | `npx.cmd tsc --noEmit`, `npm.cmd run build`, `npm.cmd run preview -- --host 127.0.0.1 --port 5173 --strictPort` |
| Browser | Chrome 159.0.8154.112 headless on Windows, CDP, clean browser profiles, no network throttling, cache disabled for the cold-load checks |
| Viewports | 1440 × 900 desktop, 768 × 900 tablet, 390 × 820 mobile, 320 × 820 small mobile |
| Model configuration | Local VINIoT experiment flag disabled for the normal audit. Dedicated opt-in run only. Public disease inference stayed disabled. |

The last production build transformed 3,010 modules and measured 17.66 seconds. The fresh Overview load requested one 192,099-byte JavaScript entry (59,160 bytes gzip) and no GIS assets. F8.3 measured 191,818 and 59,043 bytes, respectively. The GIS chunk remains the sole Vite size advisory at about 946 kB.

## Application verification matrix

| View | Executed scenarios and evidence |
| --- | --- |
| Overview | Cold navigation, dataset and system summaries, mobile keyboard access to the final table column, and a degraded backend indicator during a controlled 503. |
| Dataset Explorer | Three original cubes listed, selected acquisition records and 512 × 512 preview, missing preview fallback, missing metadata and recovery. |
| Spectral Analytics | Held the lazy chunk to see the loading fallback. Checked 204 finite mean/median points in each profile, with wavelength axes for 2436 and zero-based band indices for 2973 and 3079. Simulated a missing profile and recovered by revisiting the view. |
| ROI Comparison | Verified region counts, zero overlap and all three chart pairings. Peaks from the API and UI were bands 121, 121 and 113, with absolute differences of approximately 0.2511, 0.2982 and 0.0517. A missing annotation response displayed an error without result cards. |
| PCA Analysis | Verified explained variance, PC3 spatial score selection and the documented unavailable cube 2973. |
| Exploratory Clustering | Selected K=4, inspected profiles and the API-backed spatial grid of 4,096 points, and verified the missing ROI state and exploratory notice. |
| Quality & Reports | Loaded cube quality and ten reports. Opened the catalog's inventory report and compared the displayed JSON to the API. Verified a missing report error and close behavior after the report loaded. |
| Dataset Upload | Exercised a valid disposable NPZ, an unsupported extension, and a truncated archive. Checked validation, registry states and deletion using the upload API. |
| Model Explorer | Checked 25 registry entries and zero public-eligible models. Verified a classical macro F1 of approximately 68.51%, and the nested MLP's seeds 42, 123 and 2026 with 612 repeated predictions. Compared the seed matrix to the API and switched to the separate fitted artifact. |
| Disease Prediction | Verified the disabled message and absence of the replay controls under the default configuration. In the dedicated opt-in run, the UI loaded 204 saved specimens and nine fitted models. Logistic regression, spectral MLP and spectral 1D-CNN completed in the browser, with provenance, the recorded-label comparison and displayed probabilities matching the response. All nine fitted models replayed through the API. The public prediction request returned 503 `model_unavailable` with the flag both off and on. |
| GIS Dashboard | Verified the rendered uploaded GeoTIFF, projected metadata, band selection, anomaly layers and threshold. The default 0.010 threshold counted 2,048 of 4,092 valid pixels, or 204,800 m², 20.48 ha and 50.607182 acres. The 0.999 threshold returned zero anomalous area. Checked the 409 message, successful subsequent deletion, attachment downloads and pixel values. |
| Spatial Intelligence | Verified the held-out four-way comparison and the three selected architecture panels. Macro F1 was 94.10% for 3D-CNN, 42.86% for ViT and 93.88% for the hybrid. Selected epochs were 4, 1 and 4, respectively. The API returned 16 patch predictions and 10 normal and six stress patches. |
| Temporal Intelligence | Verified days 0, 7, 14, 21 and 28 using rendered canvas counts of 127, 159, 187, 221 and 253 stress pixels, each out of 1,024. Inspected the 204-band table, rapid keyboard selection, origin day 28 and horizons 7, 14 and 21. Day-28 fraction was 0.2470703125, day-49 projection was 0.33828125, trend MAE was 0.0185546875 and persistence MAE was 0.0791015625. |

## Navigation and responsive verification

The three public hash links are `#gis-dashboard`, `#spatial-intelligence` and `#temporal-intelligence`. Each opened directly, survived reload and participated in browser back/forward history. The other ten views use sidebar state. Leaving a view during a pending request did not replace the newly selected view. Keyboard checks covered the sidebar focus indicator, contained Overview table scrolling, timeline slider and spatial patch controls.

At 768, 390 and 320 px, Overview, Model Explorer, GIS, Spatial Intelligence and Temporal Intelligence matched the viewport width within normal scrollbar differences. Their main scroll regions had no horizontal overflow. Overview's local table scroll preserved access to the final column. Spatial and temporal limitation notices stayed sticky and their controls remained usable on mobile. Tab moved focus to the intended sidebar and patch buttons, and Space activated them. The browser checks used software WebGL and did not certify hardware-specific rendering or screen-reader narration.

## Download verification

Chrome reported `Browser.downloadProgress` state `completed` for both files and wrote them to a temporary directory. The response type was `image/tiff`. The browser files matched the HTTP attachment bytes. Rasterio reopened both files as 64 × 64, single-band EPSG:32643 GeoTIFFs with the source affine. The selected band-3 export was 16,566 bytes and matched the source array with nodata −9999. The anomaly export was 14,773 bytes and matched the recalculated scores, including NaN nodata. These checks used the disposable synthetic raster.

## Screenshot inventory

The new captures are production browser screenshots. The VINIoT capture shows the saved-specimen replay warning, original source labels and uncalibrated probabilities. GIS and Intelligence captures retain their synthetic or exploratory context.

| Screenshot | Evidence |
| --- | --- |
| [Desktop Overview](../outputs/verification_final_overview.png) | Working desktop navigation, dashboard summaries and all table columns |
| [Model Explorer](../outputs/verification_final_model_explorer.png) | Nested neural evaluation record, registered provenance and public eligibility banner |
| [Restricted replay](../outputs/verification_final_experimental_prediction.png) | Saved-specimen MLP result and probability display |
| [GIS Dashboard](../outputs/verification_final_gis_dashboard.png) | Disposable GeoTIFF, band control and exploratory anomaly overlay |
| [Spatial Intelligence](../outputs/verification_final_spatial_intelligence.png) | Synthetic notice, configuration, scene partitions and model comparison |
| [Temporal Intelligence](../outputs/verification_final_temporal_intelligence.png) | Forecast origin, three horizons and held-out synthetic metrics |
| [320 px Overview](../outputs/verification_final_mobile_overview.png) | Focused scroll region at its rightmost columns |
| [390 px Temporal Intelligence](../outputs/verification_final_mobile_temporal.png) | Sticky synthetic notice, accessible timeline and rendered history |

Earlier Dataset Explorer, Spectral Analytics, ROI, quality, and report-viewer captures were reused as historical visual references and preserved. The F8.3 320 and 390 px screenshots remain the paired responsive-table evidence. The F7 spatial patch and temporal observation screenshots remain supplementary. [F8.3 screenshots](phase_f8_3_backend_robustness.md#overview-table) · [F7 verification](phase_f7_10_integrated_verification.md)

## Focused regression and frozen evidence

Two focused pytest runs completed with 59 and 33 passes, one Windows symlink-privilege skip in the first run, no failures, and the existing Starlette TestClient deprecation warning. They covered upload reservations, busy deletion, missing spatial and temporal evidence, anomaly-area math, legacy API contracts and GIS behavior. TypeScript and the production build passed after the frontend corrections.

The before/after comparison verified the same 338 frozen evidence files and 284 tracked evidence paths. All seven spatial and eight temporal evidence pins, 18 committed manifests and nine registered artifact checksums matched. The read-only VINIoT registration verified all nine report fingerprints.

## Confirmed defects and corrections

| Severity | Reproduction and expected behavior | Actual behavior before correction | Correction |
| --- | --- | --- | --- |
| High for evidence integrity | Hold the first real API response at the browser, select a different cube, wait for its response, then release the first. Reported acquisition metadata, spectral axis and quality measurements must belong to the selected cube. | Dataset Explorer showed replicate 1 for the cube whose API result specifies replicate 3. Spectral Analytics showed the older calibrated spectrum under the band-index-only title. Quality & Reports displayed the previous cube's statistics. | The three views abort superseded requests and ignore their completions, including their loading and error updates. |
| High for the ROI workflow | Open ROI Comparison and select each documented region pairing. Each selector must show the corresponding API-backed metrics and rank chart. | The first selector worked. The two other selectors referenced keys absent from the API response. The caption also hard-coded band 121 as the peak for every pair, although the adjacent-to-comparison peak is band 113. | Typed the selectors against the current wire keys and use the selected pair's reported peak in the caption. A missing ROI response leaves the result panel empty. |

All four defect retests passed. Dataset Explorer retained replicate 3 after the older acquisition request was superseded, and the Spectral and Quality panels retained their selected-cube evidence. The ROI retest matched all three peak values and rendered their graphs.

## Outcomes, diagnostics and readiness

| Set | Passed | Failed at sign-off | Blocked | Not executed |
| --- | ---: | ---: | ---: | ---: |
| Browser and API scenario groups | 45 | 0 | 0 | Report downloads, which have no application control |
| Focused pytest cases | 92 | 0 | 1 Windows symlink-privilege skip | F8.6 full suite and isolated snapshot |

Browser and API totals count the successful replacement scenario once when a retry covered more than one earlier assertion. Early CDP navigation timeouts, response-capture errors, and incorrect harness assumptions about rendered capitalisation and reprojected preview dimensions were rerun with corrected checks. No unresolved application failures remained. The browser traces recorded zero unexpected API failures, unhandled JavaScript exceptions, failed JavaScript chunks, or Console API errors. Expected 404, 409, 415, 422 and 503 responses were asserted in browser or API negative cases. Navigation and the new abort logic cancelled some superseded requests. The busy-delete backend response was exercised under deterministic locking in TestClient, and the browser received a controlled 409 to verify its message and retry flow.

The final production browser run confirmed default VINIoT opt-out after stopping the dedicated opt-in server and starting a disabled single-worker instance. Test uploads were deleted, and only audit-generated server exports were removed. The verification servers were stopped. The local demonstration can proceed to F8.6. Submission still requires the full-suite and isolated-snapshot checks. External deployment and scientific claims remain subject to the documented limits below.

## Verification boundaries

- Original Botrytis cubes available in the maintained workspace were used as provided. Missing-data states were tested with controlled browser responses and an unavailable ID. No original cube was created or altered.
- Missing evidence and retry states were exercised with browser interception and existing FastAPI tests that use temporary evidence directories. Upload storage and raster reads used newly generated fixtures.
- The Quality & Reports catalog provides a text/JSON viewer. No report download control or attachment route was present in that view. GIS supplies the downloadable exports.
- The GIS area is thresholded spectral anomaly area in the source grid. The spatial view is synthetic patch classification and the temporal view is a synthetic scalar projection. None of these establishes independent real disease segmentation or three-week forecast accuracy. VINIoT opt-in replays saved training specimens. [Application audit](phase_f8_1_final_application_audit.md)
- Network access, authentication and dependency advisory coverage for public deployment remain outside the supported local demo. The prior dependency audit could not obtain vulnerability results. [Security and reproducibility audit](phase_f8_4_security_reproducibility_audit.md)
