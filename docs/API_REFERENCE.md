# TerraSpectra API Reference

This inventory was derived from the FastAPI OpenAPI schema at the F4.7 source checkpoint (`5a2b700b5ee8c666628aaf096f8b5ebace316687`). That historical inventory contained **47 HTTP operations: 46 under `/api` and the root `/` operation**. The F6.11 additions below are not a fresh complete OpenAPI count. Open the running service's Swagger UI at `/docs` for the live schema.

All responses are JSON except preview and download routes. The API has no authentication layer and is intended for local development. Do not expose it directly to an untrusted network.

## Common behavior and limits

- Unknown dataset, report, PCA, cluster, upload, model, raster, or export IDs generally return HTTP 404. Invalid query/body values may return HTTP 422.
- Upload creation is multipart `file`; allowed extensions are NPZ, MAT, H5, HDF5, TIF, TIFF. Maximum file and upload request size is 256 MiB; the request body limit includes multipart framing. Stored-upload quota defaults to 1 GiB, uncompressed data to 512 MiB, arrays to 268,435,456 elements and each dimension to 4,096. Temporary uploads expire after 24 hours.
- GeoTIFF access is local `.tif`/`.tiff` with the GTiff driver. URLs, UNC/network paths, and GDAL virtual paths are rejected. Geospatial POST body size is capped at 8 MiB. Full adapter loads are capped at 256 MiB, tile reads at 64 MiB, and stitch/anomaly memory estimates at 512 MiB.
- GeoJSON accepts Polygon, MultiPolygon, Feature, and FeatureCollection; coordinate validation is limited to 100,000 coordinates and feature collections to 1,000 features. Coordinates are WGS84 longitude/latitude.
- The public prediction route is gated. Current eligible real-model count is zero; no prediction result is produced.

## Health and root (2 operations)

| Method and route | Inputs | Successful response | Errors / notes |
|---|---|---|---|
| `GET /` | None | `{message, version, docs_url, health_url, datasets_url}` | Root service welcome response |
| `GET /api/health` | None | `{status, app_name, version, platform}` | `status` is `healthy` if the process responds; it is not a scientific-readiness check |

## Datasets and spectral analysis (5 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/datasets` | None | Array of `{image_id, shape, spectral_bands, data_type, file_size_mb, calibration_status, has_wavelength_calibration, pathogen, replicate, sample, part, date}` | Requires local catalog data |
| `GET /api/datasets/{image_id}/metadata` | Path `image_id` | Dataset metadata: image ID, biological/acquisition fields, plant/organ IDs, calibration and disclaimer | 404 if not locally cataloged |
| `GET /api/datasets/{image_id}/preview` | Path `image_id` | `image/png` false-color preview | 404 if preview is missing |
| `GET /api/datasets/{image_id}/quality` | Path `image_id` | `{image_id, nan_count, inf_count, min_value, max_value, values_exceeding_1_count, values_exceeding_1_percentage, has_values_exceeding_1, affected_bands_exceeding_1, warnings, scientific_notes}` | 404 if cube or metrics unavailable |
| `GET /api/datasets/{image_id}/spectral-profile` | Path `image_id` | `{image_id, spectral_axis, total_bands, has_verified_wavelengths, data, scientific_notes}`; each data point has band index, optional wavelength, mean/median and optional spread | 404 if profile unavailable; wavelengths only where verified |

## ROI and reports (3 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/datasets/3079/roi-analysis` | None | `{image_id, spectral_axis, wavelength_calibration, region_pixel_counts, pairwise_divergence, scientific_disclaimers}` | Fixed image-3079 analysis; 404 if saved analysis unavailable |
| `GET /api/reports` | None | Array of `{id, title, type, description, filename}` | Lists configured reports |
| `GET /api/reports/{report_id}` | Path `report_id` | `{id, title, type, content}` | 404 if report ID does not exist |

## PCA (6 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/pca/cubes` | None | Array of `{image_id, status, available, ...scientific_disclaimer}` | Includes explicit unavailable status |
| `GET /api/pca/{image_id}/summary` | Path `image_id` | PCA cube summary: availability, fit sample count, valid pixels, cumulative variance and disclaimer | 404 if absent or no suitable saved ROI mask |
| `GET /api/pca/{image_id}/explained-variance` | Path `image_id` | `{image_id, independent_fit, cumulative_explained_variance_ratio, data, spectral_axis}` | 404 if saved artifact unavailable |
| `GET /api/pca/{image_id}/loadings` | Path `image_id` | `{image_id, independent_fit, spectral_axis, data}` where each point has spectral position and PC1–PC3 loadings | 404 if unavailable |
| `GET /api/pca/{image_id}/spatial-scores` | Path `image_id`; `max_size` query default 64, range 16–256 | `{image_id, independent_fit, width, height, downsampled_width, downsampled_height, data, spectral_axis}` | 404 if unavailable |
| `GET /api/pca/{image_id}/region-scores` | Path `image_id` | No successful structured response currently | 404: structured distributions are not saved |

PCA is independently fit per cube; component bases are not interchangeable. This is exploratory dimensionality reduction, not a classifier.

## Exploratory clustering (4 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/clustering/cubes` | None | Array of clustering summaries: availability, axis, sample counts, k results, disclaimer | Includes unavailable cubes |
| `GET /api/clustering/{image_id}/summary` | Path `image_id` | One clustering summary | 404 if unavailable |
| `GET /api/clustering/{image_id}/profiles` | Path `image_id`; `k` default 3, range 2–5 | `{image_id, k, independent_fit, spectral_axis, clusters, scientific_disclaimer}` | 404 if no saved profiles |
| `GET /api/clustering/{image_id}/spatial-map` | Path `image_id`; `k` default 3, range 2–5; `max_size` default 64, range 16–256 | `{image_id, k, independent_fit, width, height, downsampled_width, downsampled_height, data, spectral_axis, scientific_disclaimer}` | 404 if unavailable; clusters are not disease classes |

## Ingestion catalog (4 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/ingestion/formats` | None | Array of `{format_id, extensions, status, supports_lazy_header_inspection, supports_windowed_read, supports_georeferencing, notes}` | Capability declarations |
| `GET /api/ingestion/inventory` | None | Inventory version/time, counts, supported formats, duplicate warnings, missing metadata, grouping audits and dataset records | Reflects local inventory, which is not shipped with a fresh clone |
| `GET /api/ingestion/datasets/{dataset_id}/metadata` | Path `dataset_id` | Standard metadata: source/license, format, dimensions, dtype, axis/wavelength, calibration, biological IDs, georeferencing, validation and recommended use | 404 if not cataloged; field `original_file_path` may be a server-local path and must not be published |
| `GET /api/ingestion/datasets/{dataset_id}/validate` | Path `dataset_id` | `{dataset_id, file_format, is_valid, finite_check_passed, nan_count, inf_count, values_exceeding_1_count, spectral_band_count, spectral_axis, wavelength_available, calibration_status, measurement_units, recommended_use, validation_warnings, validation_errors}` | 404 if not cataloged |

## Models and uploads (9 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/models` | None | Array of registry entries with architecture, availability/training/evaluation status, provenance, expected dimensions, checksums/parameters and limitations | Lists current state; no eligible real model |
| `GET /api/models/status` | None | `{eligible_trained_model_count, eligible_model_ids, model_count, scientific_inference_available}` | Current eligible count is 0 |
| `GET /api/models/{model_id}` | Path `model_id` | One model registry entry | 404 unknown ID |
| `GET /api/models/{model_id}/evaluation` | Path `model_id` | `{model_id, evaluation_status, metrics, reason, synthetic_metrics_are_not_reported}` | 404 unknown ID |
| `POST /api/uploads` | Multipart required field `file` | HTTP 202; record `{upload_id, original_filename, stored_filename, format, size_bytes, sha256, status, created_at, metadata, validation}` | 413 size/quota, 415 unsupported extension/signature |
| `GET /api/uploads/{upload_id}` | Path `upload_id` | Current upload record | 404 unknown/expired ID |
| `GET /api/uploads/{upload_id}/metadata` | Path `upload_id` | Validated format, dimensions, band axis, calibration, georeferencing, checks and (for non-GeoTIFF) spectral statistics | Triggers validation if needed; 404 unknown; 422 validation failure |
| `GET /api/uploads/{upload_id}/validation` | Path `upload_id` | `{upload_id, status, validation}` | Triggers validation if needed; 404 unknown |
| `DELETE /api/uploads/{upload_id}` | Path `upload_id` | HTTP 204, empty body | 404 unknown ID |

Upload records live in process memory and files are temporary. A successful upload is not equivalent to a validated dataset or an eligible model.

## Public inference (2 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `POST /api/inference/predict` | JSON `{model_id: string, upload_id?: string, catalog_dataset_id?: string}` | No current successful prediction response | 404 unknown model/upload; 422 invalid upload or catalog path not implemented; 503 model unavailable |
| `GET /api/inference/results/{result_id}` | Path `result_id` | No current result object | Always 404 while real inference/result persistence is unavailable |

The route does not execute classical or deep-learning inference end-to-end. HTTP 503 is the expected current state for unavailable models; no probability or disease label is produced.

## Geospatial and geometry (12 operations)

| Method and route | Inputs | Successful response structure | Errors / notes |
|---|---|---|---|
| `GET /api/geospatial/status` | None | `{operational, disease_risk_mapping, temporal_forecasting, synthetic_fixture_available}` | Operational status does not mean disease risk is available |
| `GET /api/geospatial/rasters` | None | `{rasters: [{raster_id, name, provenance, width, height, band_count, crs}]}` | Lists synthetic fixture and validated GeoTIFF uploads |
| `GET /api/geospatial/rasters/{raster_id}/metadata` | Path ID | Standard raster metadata excluding original local path | 404 invalid/missing ID |
| `GET /api/geospatial/rasters/{raster_id}/preview` | Path ID; `band` default 1; `max_width` default 512 | JSON with PNG base64, MIME type, geographic bounds, band, width and height | 422 invalid band, CRS/transform, rotated/skewed raster or read failure |
| `POST /api/geospatial/rasters/{raster_id}/tiles` | JSON `{tile_height: 16, tile_width: 16, overlap: 0}`; heights/widths 1–1024, overlap 0–15 | `{raster_id, tile_count, tiles}`; tile metadata includes source windows and georeferencing | 422 invalid tile/memory limits |
| `POST /api/geospatial/rasters/{raster_id}/anomaly` | JSON `{}` or `{reference_region: {row0,row1,col0,col1}}` | `{raster_id, method, disclaimer, shape, minimum, maximum, preview}` | 422 invalid region/raster/resource limit; scores are not disease probability |
| `POST /api/geospatial/geometry/validate` | GeoJSON object | `{valid, type, bounds}` or `{valid: false, error}` | Invalid geometry is reported in body; inspect `valid`, not only HTTP status |
| `GET /api/geospatial/geometry/demo` | None | Synthetic GeoJSON Feature | 404 if fixture was not generated |
| `POST /api/geospatial/geometry/area` | GeoJSON object | `{square_metres, hectares, acres}` | 422 invalid geometry/projection; geometric area is not diseased acreage |
| `POST /api/geospatial/rasters/{raster_id}/export` | Path ID; optional `band` query | `{raster_id, download_url, band_count, size_bytes}` | 422 invalid band or export failure |
| `POST /api/geospatial/rasters/{raster_id}/export/anomaly` | Path ID; optional JSON `reference_region` | `{raster_id, download_url, band_count, size_bytes}` | 422 invalid analysis or export failure |
| `GET /api/geospatial/exports/{filename}` | Path filename from export response | `image/tiff` file attachment | 404 malformed, missing, or out-of-directory filename |

GeoTIFF export paths are server-controlled. Selected-band exports preserve source georeferencing and nodata. Anomaly exports use float32 with NaN nodata and retain source CRS/transform.

## Development CORS and environment variables

Configured CORS origins are localhost/127.0.0.1 on ports 5173, 3000, and 8000, with credentials enabled. Current relevant variables:

- `VITE_API_BASE_URL`: frontend build-time API base; default `http://127.0.0.1:8000`.
- `TERRASPECTRA_MAX_UNCOMPRESSED_UPLOAD_BYTES`: backend uncompressed upload limit; default 512 MiB.
- `TERRASPECTRA_MAX_STORED_UPLOAD_BYTES`: temporary upload storage quota; default 1 GiB.

No secrets are required for local development. Avoid putting server paths, credentials, or raw data in API examples or logs intended for publication.


## Restricted experimental VINIoT API (F6.11)

See [integration reference](phase_f6_11_neural_inference_integration.md) for request example, routes and rejection behavior. Four endpoints under `/api/experimental/viniot`: GET status, models, specimens and POST predict. Nine fitted models, original labels, provenance and restricted scores. Feature flag `TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS=true` required. No arbitrary uploaded spectrum or evaluation-only model execution. Public inference remains disabled. Model evaluation responses additionally expose `aggregation_method`, `evaluation_seed_count`, `evaluation_prediction_count`, `evaluation_seeds`, `seed_metrics`, `seed_confusion_matrices`, `seed_macro_f1_std` for repeated-seed evidence; legacy configurations may omit or return null for these fields.
