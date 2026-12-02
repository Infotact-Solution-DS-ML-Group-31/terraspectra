# TerraSpectra — Phase F4.2.1 Verification Report

**Date:** 2026-12-02
**Baseline HEAD:** `05b628748807a518aea85442e64fba4abf923df3`
**Branch:** `main`
**Recommendation:** **GO** for controlled commit of Phase F4.1, F4.2, and F4.2.1 deliverables.

---

## 1. Confirmed Defects Found and Fixed

1. **Alternaria external TSV plant mappings omitted in F4.2 inspector:** `src/data/ingestion/inspector.py` previously left `plant_id=None` for `alternaria_1797`, `1827`, and `1855`, contradicting Phase F2.3 (`docs/phase_f2_3_alternaria_cube_validation.md`). Fixed by preserving the documented Trial 4 external TSV mappings (`alternaria:trial4_065/I`, `alternaria:trial4_028/IV`, `alternaria:trial4_028/II`) while keeping `label_verified=False`.
2. **Missing cross-dataset `plant_id` namespacing:** `grouping.py` and `inspector.py` now namespace plant identifiers by dataset (`botrytis:...`, `alternaria:...`, plus `dataset_key` support in `audit_biological_groups`, `create_plant_level_splits`, and `verify_no_plant_leakage`) so identical raw IDs across studies can never collide.
3. **Heterogeneous global pooling in inventory audit:** `inspector.py` now reports `per_dataset_grouping_audits` separately for `botrytis_local`, `alternaria_local`, and `zenodo_mat`, with an explicit non-pooling scientific note on the global summary.
4. **Absolute local filesystem paths exposed in API responses:** `inspector.py` and `ingestion_service.py` now sanitize `original_file_path` to project-relative POSIX paths (e.g. `data/raw/tomato_botrytis/2436.npz`), eliminating `C:\My projects\terraspectra\...` exposure over HTTP.
5. **Healthy control terminology ambiguity:** Added `healthy_control_readiness` explicitly distinguishing `8` provisionally labelled healthy files, `4` unique healthy array contents, `0` verified biological controls, and `0` controls eligible for supervised learning.
6. **Wavelength count / axis conflict check in `resolve_spectral_axis()`:** When `explicit_axis` or `declared_dimensions` was supplied alongside a mismatched `wavelength_len`, `base.py` previously skipped length verification. Fixed to always validate `shape[axis] == wavelength_len` and reject conflicting `explicit_axis` vs `declared_dimensions`.
7. **Window bounds & MATLAB v7.3 `#refs#` filtering:** Added `validate_window_slices()` to reject empty or out-of-bounds spatial windows, and filtered internal `#`-prefixed MATLAB v7.3 HDF5 groups (`#refs#`, `#subsystem#`) in `Hdf5Adapter._collect_datasets()`.
8. **Chunked canonical SHA-256 hashing:** Updated `canonical_array_sha256()` in `base.py` to hash slice-by-slice along axis 0 instead of duplicating the full array in RAM.
9. **API malformed inventory & ID hardening:** `ingestion_service.py` now validates `dataset_id` with `^[A-Za-z0-9_.-]+$` (rejecting `..`) and handles malformed/unreadable inventory JSON with HTTP 503.
10. **Missing dependency manifest:** Created `requirements.txt` at repository root pinning compatible versions of all ingestion, analytics, and backend packages.

---

## 2. Per-Dataset Biological Sample Counts

| Dataset | Observations | Unique Verified Plants | Classes | Control Cubes | Grouped Split Eligible? |
|---|---:|---:|---|---:|---|
| `botrytis_local` | 3 | 3 | `B. pseudo` (3) | 0 | No (single class, < 5 plants) |
| `alternaria_local` | 3 | 3 (external TSV) | `A. protenta` isolates 065 (1), 028 (2) | 0 | No (no controls, < 5 plants) |
| `zenodo_mat` | 16 (12 unique) | 0 | Provisional filename only | 0 verified (8 provisional / 4 unique) | No (missing `plant_id`) |

---

## 3. Memory Efficiency & Format Capabilities

| Format | Header-Only Inspection | Chunked Finite Check | Disk-Backed Window Read | Full Decompression Required? |
|---|---|---|---|---|
| `.npz` (compressed) | Yes (`zipfile` + NPY header) | No (full array on load) | No (fallback slice) | Yes, for value inspection/load |
| `.mat` (v5) | Yes (`scipy.io.whosmat`) | No | No (fallback slice) | Yes, for value inspection/load |
| `.mat` (v7.3 HDF5) | Yes (`h5py`) | Yes (`32`-row slices) | Yes (`h5py.Dataset` slice) | No |
| `.h5` / `.hdf5` | Yes (`h5py`) | Yes (`32`-row slices) | Yes (`h5py.Dataset` slice) | No |
| `.tif` / `.tiff` | Planned (`GeoTiffAdapterStub`) | Planned | Planned | — |

---

## 4. Dependency Verification (Python 3.14.6, Windows 10)

| Package | Installed Version | `requirements.txt` Constraint |
|---|---|---|
| `numpy` | `2.5.4` | `>=2.5.4,<3.0` |
| `scipy` | `1.18.1` | `>=1.18.1,<2.0` |
| `h5py` | `3.16.0` | `>=3.16.0,<4.0` |
| `pandas` | `3.1.1` | `>=3.1.1,<4.0` |
| `scikit-learn` | `1.9.1` | `>=1.9.1,<2.0` |
| `fastapi` | `0.162.7` | `>=0.162.7,<1.0` |
| `pydantic` | `2.14.3` | `>=2.14.3,<3.0` |
| `uvicorn` | `0.54.0` | `>=0.54.0,<1.0` |
| `pytest` | `9.2.0` | `>=9.2.0,<10.0` |
