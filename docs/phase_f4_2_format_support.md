# TerraSpectra — Phase F4.2 Format Support & Limitations

**Date:** 2026-12-02

## 1. Format Matrix

| Format | Extensions | Adapter | Status | Lazy Header Inspection | Disk-Backed Window Read | Georeferencing |
|---|---|---|---|---|---|---|
| NumPy Archive | `.npz` | `NpzAdapter` | Supported | Yes (`zipfile` + NPY header) | Fallback slice | No |
| MATLAB (v4/v5/v6/v7) | `.mat` | `MatAdapter` (`scipy.io`) | Supported | Yes (`whosmat`) | Fallback slice | No |
| MATLAB v7.3 (HDF5) | `.mat` | `MatAdapter` (`h5py`) | Supported | Yes (`h5py`) | Yes (`ds[r, c, :]`) | No |
| HDF5 | `.h5`, `.hdf5` | `Hdf5Adapter` | Supported | Yes (`h5py`) | Yes (`ds[r, c, :]`) | No |
| GeoTIFF | `.tif`, `.tiff` | `GeoTiffAdapterStub` | Planned Extension | Planned (`rasterio`) | Planned (`rasterio.windows`) | Planned (CRS + transform) |

## 2. Format-Specific Notes and Limitations

### NPZ (`.npz`)
- Compressed `.npz` archives do not support OS memory-mapping (`mmap_mode`); `NpzAdapter.inspect(..., check_values=False)` avoids decompression by reading `.npy` headers directly from the ZIP stream.
- `allow_pickle=False` is strictly enforced; `object` dtypes raise `UnsafeDataError`.
- Multi-array `.npz` files without `arr_0` require an explicit `array_key`.

### MATLAB (`.mat`)
- `h5py.is_hdf5()` distinguishes HDF5-based MATLAB v7.3 files (`mat_v73_hdf5`) from legacy MAT files (`mat_v5`).
- Because MATLAB v7.3 stores arrays in column-major order, `h5py` reads transposed dimensions relative to MATLAB; callers must verify `spectral_axis` explicitly.

### HDF5 (`.h5`, `.hdf5`)
- Supports chunked finite-value validation (`32`-row slices) and direct disk-backed `read_window()` slicing.
- Recognizes `dimensions` attributes (e.g., `"height, width, spectral_bands"`) and `wavelengths_nm` / `wavelengths` datasets.
- Synthetic fixtures (`attrs["data_type"] == "synthetic"`) are flagged `is_synthetic=True` and `recommended_use="pipeline_testing_only"`.

### GeoTIFF (`.tif`, `.tiff`) — Planned Extension
- Registered in `AdapterRegistry` as `planned_extension` to establish the `FormatCapabilities` and `StandardDatasetMetadata.georeferencing` contract before Phase F4.3+ raster integration.
