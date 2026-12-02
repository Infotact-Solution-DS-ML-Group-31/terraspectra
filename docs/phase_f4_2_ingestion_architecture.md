# TerraSpectra — Phase F4.2 Ingestion Architecture

**Date:** 2026-12-02
**Baseline commit:** `05b628748807a518aea85442e64fba4abf923df3`

## 1. Overview

Phase F4.2 introduces a unified, extensible hyperspectral ingestion and validation layer in `src/data/ingestion/`, exposed read-only via `/api/ingestion/*` in FastAPI (`backend/app/api/ingestion.py`).

All existing exploratory analytics pipelines (`real_dataset_loader.py`, PCA, clustering, spectral profiles, ROI analysis) remain intact and unaltered.

## 2. Package Structure

```text
src/data/ingestion/
├── __init__.py       # Public exports
├── exceptions.py     # Explicit domain errors (UnsafeDataError, AmbiguousSpectralAxisError, GroupingError, etc.)
├── metadata.py       # StandardDatasetMetadata Pydantic schema
├── base.py           # HyperspectralAdapter ABC, LoadedCube, FormatCapabilities, shared validation helpers
├── adapters.py       # NpzAdapter, MatAdapter (v5 + v7.3 HDF5), Hdf5Adapter, GeoTiffAdapterStub, AdapterRegistry
├── grouping.py       # Biological plant grouping audit and GroupKFold/StratifiedGroupKFold splitters
└── inspector.py      # Reproducible read-only inventory generator (phase_f4_2_dataset_inventory.json)

backend/app/
├── schemas/ingestion.py
├── services/ingestion_service.py
└── api/ingestion.py
```

## 3. Design Principles

1. **Explicit spectral axis:** `resolve_spectral_axis()` never silently guesses when axis orientation is ambiguous. It accepts an explicit `spectral_axis`, an embedded HDF5 `dimensions` attribute, or a unique wavelength-vector length match; otherwise it raises `AmbiguousSpectralAxisError`.
2. **Calibration and unit honesty:** Missing wavelengths preserve zero-based band indices (`0..B-1`) with `wavelength_available=False` and `measurement_units="unknown"`. Values exceeding `1.0` are counted and preserved unclipped.
3. **Security and safety:** `NpzAdapter` strictly enforces `allow_pickle=False` and rejects `object` dtypes before loading. FastAPI ingestion endpoints accept only cataloged `dataset_id` strings, never arbitrary filesystem paths.
4. **Memory-conscious I/O:**
   - `NpzAdapter.inspect(..., check_values=False)` reads `.npy` headers directly from the ZIP stream without decompressing the cube.
   - `MatAdapter` uses `scipy.io.whosmat` for v5 headers and `h5py` for v7.3 HDF5 containers.
   - `Hdf5Adapter` streams row-slices (`32` rows per chunk) for finite/min/max statistics and supports disk-backed `read_window()` slicing without loading the full cube.
5. **Future GeoTIFF extensibility:** `GeoTiffAdapterStub` registers the `geotiff` capability contract (`supports_georeferencing=True`, `supports_windowed_read=True`, `georeferencing` metadata dict) in `AdapterRegistry` so future `rasterio` integration requires zero changes to analytics services or API schemas.

## 4. Biological Sample Grouping & Split Safety

`src/data/ingestion/grouping.py` enforces plant-level grouping:
- `audit_biological_groups()` detects missing `plant_id`s, conflicting class labels per plant, class imbalance, and insufficient biological group counts.
- `create_plant_level_splits()` wraps `StratifiedGroupKFold` / `GroupKFold`, verifies zero plant overlap across every fold via `verify_no_plant_leakage()`, and raises `GroupingError` whenever safe grouped evaluation is impossible.
- Biological sample independence is **never** inferred from filenames.
