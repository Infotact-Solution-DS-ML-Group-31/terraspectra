# TerraSpectra System Architecture

## Boundaries and components

```mermaid
flowchart TD
  RAW["Local/externally acquired files<br/>NPZ · MAT · H5/HDF5 · GeoTIFF"] --> ADAPT["src/data/ingestion<br/>registry, adapters, metadata, validation"]
  SYN["Deterministic synthetic fixture generators"] --> ADAPT
  ADAPT --> FEATURES["Feature extraction and preprocessing"]
  FEATURES --> EXP["Operational spectral analytics<br/>profiles · ROI · PCA · K-Means · quality"]
  FEATURES --> CLASSIC["Implemented classical ML architectures"]
  FEATURES --> DEEP["Implemented optional PyTorch architectures"]
  CLASSIC --> REG["Model registry / availability gate"]
  DEEP --> REG
  RAW --> GEO["Geospatial raster tools<br/>preview · spectral anomaly · thresholded area"]
  SYN --> OFFLINE["Offline synthetic spatial and temporal experiments"]
  OFFLINE --> EVIDENCE["Pinned derived reports and figures"]
  EXP --> API["FastAPI routers and services"]
  REG --> API
  GEO --> API
  EVIDENCE --> API
  API --> WEB["React + TypeScript dashboard"]
  REG -. "Restricted VINIoT replay<br/>public inference unavailable" .-> WEB
```

### Backend and frontend communication

```mermaid
sequenceDiagram
  participant B as Browser / React views
  participant C as frontend/src/api/client.ts
  participant F as FastAPI (/api)
  participant S as Domain services
  participant D as Local datasets / saved artifacts
  B->>C: View action or page load
  C->>F: HTTP JSON, multipart upload, or image/file request
  F->>S: Validated route inputs
  S->>D: Catalog IDs and contained local paths
  D-->>S: Metadata, profiles, artifacts, or raster data
  S-->>F: Response model / explicit error
  F-->>C: HTTP response
  C-->>B: Rendered result or visible error
```

The API is a local development service with explicit localhost CORS origins, not an authenticated public deployment. The frontend defaults to `http://127.0.0.1:8000`; `VITE_API_BASE_URL` overrides this at build time.

## Hyperspectral ingestion

```mermaid
flowchart LR
  FILE["Input file"] --> EXT["Extension + signature checks"]
  EXT --> REG["AdapterRegistry"]
  REG --> NPZ["NPZ: safe ZIP/NPY inspection<br/>allow_pickle=False"]
  REG --> MAT["MAT: scipy.io or h5py v7.3"]
  REG --> HDF["H5/HDF5: h5py"]
  REG --> TIF["TIF/TIFF: Rasterio GTiff"]
  NPZ --> META["StandardDatasetMetadata<br/>shape, dtype, axis, wavelengths, provenance"]
  MAT --> META
  HDF --> META
  TIF --> META
  META --> VALID["Limits, numeric/finite checks,<br/>ambiguity and calibration warnings"]
  VALID --> CUBE["LoadedCube / windowed read"]
```

The spectral axis is explicit, declared by metadata, or resolved from unambiguous wavelength metadata. Ambiguous inputs are rejected rather than guessed. GeoTIFF is band-first internally and can be exposed in canonical height-width-band order. Local uploaded formats are `.npz`, `.mat`, `.h5`, `.hdf5`, `.tif`, and `.tiff`.

## Classical ML pipeline

```mermaid
flowchart LR
  RECORDS["Source-separated observations<br/>plant IDs, labels, fingerprints"] --> GATE["Grouping audit<br/>class and plant sufficiency"]
  GATE --> FEAT["Validated ROI / cube features"]
  FEAT --> SPLIT["Plant-level grouped folds<br/>duplicate fingerprints checked"]
  SPLIT --> PIPE["Per-fold sklearn Pipeline"]
  PIPE --> SCALE["StandardScaler fit on training fold only"]
  SCALE --> MODEL["Dummy · Logistic Regression<br/>RBF SVM · Random Forest"]
  MODEL --> METRICS["Fold-level accuracy, balanced accuracy,<br/>macro-F1; grouped test records"]
  GATE -. "Current data fails eligibility;<br/>no real model evaluated" .-> REG["Unavailable model registry"]
```

The diagram describes the original offline pipeline. The current registry includes fitted VINIoT training-specimen replay models and exploratory mean-spectrum evaluations. Public eligibility still requires independent biological validation.

## Deep-learning architecture modules

Input convention for the three implemented families is `[batch, 1, spectral_bands, height, width]`; output is a vector of class logits. The default configuration expects 204 spectral bands and two classes. Model smoke tests prove software execution only.

### Compact 3D-CNN

```mermaid
flowchart LR
  X["[B,1,S,H,W]"] --> C1["Conv3d kernel 7x3x3"]
  C1 --> BN1["BatchNorm3d + GELU"]
  BN1 --> C2["Conv3d kernel 5x3x3<br/>stride 2x2x2"]
  C2 --> BN2["BatchNorm3d + GELU"]
  BN2 --> POOL["AdaptiveAvgPool3d (1,2,2)"]
  POOL --> EMB["Flatten → Linear → LayerNorm<br/>GELU → Dropout"]
  EMB --> LOGITS["Linear class logits"]
```

### Compact Vision Transformer

```mermaid
flowchart LR
  X["[B,1,S,H,W]"] --> PATCH["Conv3d volumetric patch projection<br/>spectral/spatial patch strides"]
  PATCH --> TOK["Flatten to tokens"]
  CLS["Learned class token"] --> CAT["Prepend token"]
  TOK --> CAT
  CAT --> POS["Add learned positional embeddings"]
  POS --> BLK["Repeated pre-LN attention blocks<br/>MHA residual + MLP residual"]
  BLK --> NORM["LayerNorm class token"]
  NORM --> OUT["Linear class logits"]
```

### Hybrid 3D-CNN + ViT

```mermaid
flowchart LR
  X["[B,1,S,H,W]"] --> CNN["Compact3DCNN embedding"]
  X --> VIT["CompactVisionTransformer embedding"]
  CNN --> CAT["Concatenate embeddings"]
  VIT --> CAT
  CAT --> FUSE["Linear → LayerNorm → GELU → Dropout"]
  FUSE --> OUT["Linear class logits"]
```

## Model loading and public eligibility

```mermaid
flowchart TD
  REG["Model registry entry"] --> ELIG{"availability_status ==<br/>evaluated_on_real_data?"}
  ELIG -- "No (current state)" --> 503["Public predict returns HTTP 503"]
  ELIG -- "Future public release" --> REVIEW["Independent validation, promotion<br/>and operational review required"]
  CKPT["Standalone DL checkpoint helper"] --> HASH["Trusted SHA-256 comparison"]
  HASH --> SAFE["torch.load(weights_only=True)<br/>config compatibility checks"]
  SAFE --> STATUS{"training_status"}
  STATUS -- synthetic_smoke_test_only --> REJECT["InferenceInterface rejects"]
  STATUS -- trained_not_validated --> PRIVATE["Not publicly eligible"]
  STATUS -- evaluated_on_real_data --> PRIVATE
```

Public requests remain gated with HTTP 503 for registered unavailable models. The dedicated VINIoT experimental routes load verified fitted JSON artifacts and verified training specimens when explicitly enabled. The synthetic classifier results are served through the spatial demonstration API. [Restricted replay](phase_f6_11_neural_inference_integration.md)

## F7 synthetic evidence services

The offline runners write separate spatial and temporal reports. The spatial service verifies seven files and serves evaluation metrics, patch classes and scores, and the approved PNG. The temporal service verifies eight files and serves the historical timeline, procedural masks and spectra, scalar projections and held-out evaluation. Both services verify fixed file allowlists, size and path constraints, and SHA-256 digests before returning evidence. The lazy-loaded React views access these routes through the configured API client. HTTP requests load reports without training models or executing spatial checkpoints. The other chart views and GIS also load on demand, leaving those libraries outside Overview's initial request graph. [API routes](API_REFERENCE.md) · [Frontend optimization](phase_f8_2_frontend_performance_optimization.md)

## Geospatial workflow

```mermaid
flowchart LR
  UP["Operational demo: uploaded GeoTIFF<br/>or synthetic fixture"] --> ID["Server-controlled raster ID"]
  ID --> LOCAL["Contained local path<br/>GTiff driver only"]
  LOCAL --> CHECK["CRS, transform, dimensions,<br/>nodata and finite bounds"]
  CHECK --> PREV["Warped preview to EPSG:4326<br/>rectilinear rasters only"]
  CHECK --> TILE["Bounded tile reads / stitch"]
  CHECK --> GEOJSON["Validate WGS84 GeoJSON<br/>Polygon/MultiPolygon/Feature(s)"]
  GEOJSON --> AREA["Area via EPSG:6933 equal-area transform"]
  CHECK --> ANOM["Median-reference cosine dissimilarity"]
  ANOM --> EXPORT["Georeferenced float32 GeoTIFF<br/>NaN nodata for anomaly"]
```

GIS access rejects URL, UNC/network, and GDAL virtual-filesystem paths. Adapter full loads are limited to 256 MiB; tile reads to 64 MiB; stitching/anomaly accumulator estimates to 512 MiB; tile count to 100,000. Upload HTTP bodies are limited to 256 MiB on `/api/uploads` and 8 MiB on `/api/geospatial/*`; storage quota defaults to 1 GiB and uncompressed upload quota to 512 MiB. GeoJSON validation caps each geometry/collection at 100,000 coordinates and a feature collection at 1,000 features. These are software safeguards, not a production hosting capacity promise.

Missing CRS and rotated/skewed rasters are not placed as rectangular overlays. Anomaly score is `1 - abs(cosine_similarity)` against the component-wise median valid reference; it is not disease probability, spectral angle, or infected area.

## Dataset upload lifecycle

```mermaid
stateDiagram-v2
  [*] --> Received: multipart upload
  Received --> Rejected: extension / signature / size failure
  Received --> Stored: generated ID; stored under upload directory
  Stored --> Validating: metadata or validation requested
  Validating --> Validated: adapter and resource checks pass
  Validating --> Rejected: malformed / ambiguous / over-limit input
  Validated --> Deleted: DELETE or 24-hour expiry
  Rejected --> Deleted: DELETE or 24-hour expiry
```

Upload records and reservations are process-local. The supported loopback deployment runs one worker. Raster readers reserve the upload before path resolution and hold it through the last file operation. Deletion reserves exclusive access and removes the record after the file is absent. Active work returns 409, and an unlink failure returns a sanitized 503 and retains the record. Expiry uses the same deletion path. [Lifecycle verification](phase_f8_3_backend_robustness.md)

## Storage layout

- `data/raw/`: locally acquired source data, ignored by Git.
- `data/mock/`: generated synthetic fixtures, ignored by Git.
- `data/uploads/`: temporary user uploads, ignored by Git.
- `data/geospatial/generated/`: generated exports, ignored by Git.
- `data/processed/`: saved analyses/reports; generated/binary artifacts are not assumed to be present in a fresh clone.
- `outputs/`: figures and verification images.
- `docs/`: requirements traceability, phase records, user and system documentation.

## Scientific processing boundaries

The synthetic spatial and temporal scenes use scene coordinates. GIS anomaly area remains a planar thresholded measure on supported georeferenced rasters. ROI descriptions are visual annotations, and PCA and clustering are exploratory. Independently validated real spatial classification, validated disease segmentation, verified three-week forecasting and real disease-risk acreage remain unavailable. [GIS integration](phase_f7_9_temporal_frontend_gis_integration.md)
