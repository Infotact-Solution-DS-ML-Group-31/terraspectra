# F8.3 Backend robustness and Overview layout

## GeoTIFF read and deletion

The F8.2 Windows browser run reproduced HTTP 500 when deleting an uploaded GeoTIFF while its anomaly-area request was active. The upload vanished from the registry and its temporary file remained. An ordinary delete after the read completed succeeded. In F8.3, running the baseline deletion method against a disposable synthetic GeoTIFF with a native Rasterio reader held open reproduced WinError 32 and the same split registry/file state. The automated regression suite controls the sharing failure with a mock for portability. [F8.2 production smoke](phase_f8_2_frontend_performance_optimization.md#production-browser-smoke-verification)

`DELETE /api/uploads/{upload_id}` delegated to `UploadService.delete`, which popped the process-local record before calling `Path.unlink`. The GIS API resolved the upload ID to a path separately. `spectral_anomaly_area` calls `spectral_anomaly`, whose Rasterio context owns the open reader until the read and calculation exit that context. The prior ordering allowed deletion between path resolution and open, or while the handle was open. Windows can refuse to unlink a file with an outstanding incompatible handle. Expiry cleanup had the same pop-before-unlink ordering. Files live in server-owned temporary upload storage under generated IDs. [Upload service](../backend/app/services/upload_service.py) · [Raster operations](../src/geospatial.py)

The upload service now reserves each operation under its existing registry lock. GIS reserves a source before checking the path and keeps the reservation through the handler, including preview, metadata, listing, tiling, anomaly, anomaly-area, and export work. Validation also reserves its source. Multiple readers can proceed together. Delete reserves exclusive access before unlink, and concurrent operations receive a conflict. A successful unlink removes the registry entry. A failure preserves the entry and releases the reservation. Rasterio contexts and service `finally` blocks release handles and reservations on failure. Expiry uses the same deletion path and retries busy or failed deletions on later requests.

| Delete outcome | Response | File and registry state |
| --- | --- | --- |
| File removed or already absent | 204 with empty body | Registry entry removed and source absent |
| Unknown or invalid ID | 404 `not_found` | Existing records and files are unaffected |
| Active read, validation or another delete | 409 `upload_busy` | Delete makes no unlink attempt. Retry after the active operation finishes. |
| Unsafe stored path or filesystem removal fails | 503 `upload_delete_failed` | Registry entry is retained. The response contains no filesystem details. Retry after the storage issue is resolved. |

A GeoTIFF operation that arrives after deletion is reserved receives 409. The GIS view shows a retry message for a busy upload and retains the current raster selection. The lock protects reservation transitions. It does not wait for an active reader to finish. This lifecycle applies to the supported single backend process. A process restart loses its registry, and exports have their own storage lifecycle. [API contract](API_REFERENCE.md#models-and-uploads-9-operations) · [GIS API](../backend/app/api/geospatial.py)

## Overview table

F8.2 measured a 487 px table in wrappers of 310 px and 240 px at 390 and 320 px. The wrapper hid overflow, so the later columns were clipped. The wrapper now scrolls horizontally and is a keyboard-focusable region labelled Dataset Composition, with a visible focus indicator. It retains the table, all five headers and the existing desktop styling.

Headless Chrome 159.0.8154.112 verified the production build. Document and main content widths fit each viewport. At every width with table overflow, focusing the region and pressing Right Arrow moved the table, and the final column was reachable.

| Viewport | Table wrapper | Scrollable table width | Outcome |
| ---: | ---: | ---: | --- |
| 1440 px | 894 px | 894 px | All columns fit |
| 768 px | 472 px | 487 px | Contained 15 px scroll |
| 390 px | 310 px | 487 px | Contained 177 px scroll |
| 320 px | 240 px | 487 px | Contained 247 px scroll |

The screenshots show opposite ends of the same scrollable table. [320 px, scrolled right](../outputs/verification_overview_responsive_320.png) · [390 px, scrolled left](../outputs/verification_overview_responsive_390.png)

## Verification

The eight new lifecycle tests cover idle and missing uploads, a held raster read and retry, concurrent delete and read requests, failed unlink and preserved metadata/quota, read and validation exceptions, expiry during an operation, and rejection of a linked path. They use events and bounded test waits. The existing focused regression run passed **366 tests**, with **four Windows symlink skips**, one existing Starlette TestClient deprecation warning, and zero failures. A second run passed **27 tests**, covering the eight lifecycle cases and 19 existing API and USDA archive tests. It reported the TestClient warning and the duplicate-name warning from the archive test fixture. [Lifecycle tests](../tests/test_upload_lifecycle.py)

TypeScript and the production build passed. The entry remains the only JavaScript asset required at startup on Overview. It measured **191,818 minified bytes and 59,043 gzip bytes**, up **421** and **161** bytes respectively from F8.2. The baseline before F8.2 was 656,049 minified bytes. The GIS-only advisory remains at 946,331 minified bytes. [F8.2 baseline](phase_f8_2_frontend_performance_optimization.md#production-build-measurements)

```powershell
$testTemp = Join-Path $env:TEMP ('terraspectra-f83-' + [Guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -m pytest tests/test_upload_lifecycle.py -o 'addopts=' -q -rs --basetemp $testTemp -p no:cacheprovider
Set-Location frontend
npx.cmd tsc --noEmit
npm.cmd run build
```
