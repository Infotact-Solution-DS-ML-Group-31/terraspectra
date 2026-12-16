"""
Comprehensive tests for Phase F4.2 multi-format hyperspectral ingestion,
biological grouping/split validation, and read-only API endpoints.
Uses small synthetic fixtures for format testing (never presented as real disease data).
"""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import h5py
import numpy as np
import pytest
from scipy.io import savemat

from backend.app.main import app
from src.data.ingestion import (
    AmbiguousSpectralAxisError,
    GroupingError,
    Hdf5Adapter,
    MalformedDatasetError,
    MatAdapter,
    NonFiniteDataError,
    NpzAdapter,
    UnsafeDataError,
    UnsupportedFormatError,
    audit_biological_groups,
    canonical_array_sha256,
    create_plant_level_splits,
    registry,
    verify_no_plant_leakage,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. NPZ format tests (valid, invalid, unsafe pickle, lazy header)
# ---------------------------------------------------------------------------

def test_valid_npz_and_lazy_inspection(tmp_path: Path):
    cube = np.random.default_rng(1).uniform(0.0, 1.35, size=(12, 16, 10)).astype(np.float32)
    npz_path = tmp_path / "valid.npz"
    np.savez_compressed(npz_path, arr_0=cube)

    adapter = NpzAdapter()
    # Lazy inspection without loading/decompressing values
    lazy_meta = adapter.inspect(npz_path, spectral_axis=2, check_values=False)
    assert lazy_meta.file_format == "npz"
    assert lazy_meta.array_dimensions == [12, 16, 10]
    assert lazy_meta.spectral_band_count == 10
    assert lazy_meta.finite_check_passed is None

    # Full load preserves values > 1.0 unclipped and zero-based band indices
    loaded = adapter.load(npz_path, spectral_axis=2)
    assert loaded.data.shape == (12, 16, 10)
    assert float(loaded.data.max()) > 1.0
    assert loaded.wavelengths is None
    assert np.array_equal(loaded.band_indices, np.arange(10))
    assert loaded.metadata.wavelength_available is False
    assert loaded.metadata.measurement_units == "unknown"


def test_npz_rejects_unsafe_pickle_and_corrupt_files(tmp_path: Path):
    obj_arr = np.empty((4, 4, 3), dtype=object)
    obj_arr[:] = "unsafe"
    pickle_npz = tmp_path / "pickled.npz"
    np.savez(pickle_npz, arr_0=obj_arr)

    adapter = NpzAdapter()
    with pytest.raises(UnsafeDataError):
        adapter.load(pickle_npz, spectral_axis=2)

    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"not a zip archive")
    with pytest.raises(MalformedDatasetError):
        adapter.inspect(corrupt_npz, spectral_axis=2)


def test_invalid_dimensions_rejected(tmp_path: Path):
    bad_2d = tmp_path / "bad2d.npz"
    np.savez(bad_2d, arr_0=np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(MalformedDatasetError):
        registry.load_file(bad_2d, spectral_axis=2)


# ---------------------------------------------------------------------------
# 2. MAT format tests (v5 and v7.3 HDF5)
# ---------------------------------------------------------------------------

def test_valid_mat_v5_and_invalid_mat(tmp_path: Path):
    cube = np.ones((8, 10, 6), dtype=np.float32) * 0.5
    wl = np.linspace(400.0, 900.0, 6, dtype=np.float32)
    mat_path = tmp_path / "sample_v5.mat"
    savemat(str(mat_path), {"cube": cube, "wavelengths_nm": wl})

    adapter = MatAdapter()
    meta = adapter.inspect(mat_path)
    assert meta.file_format == "mat_v5"
    assert meta.spectral_axis == 2
    assert meta.spectral_band_count == 6
    assert meta.wavelength_available is True
    assert meta.wavelength_units == "nm"

    loaded = adapter.load(mat_path)
    assert loaded.data.shape == (8, 10, 6)
    assert loaded.wavelengths is not None and len(loaded.wavelengths) == 6

    bad_mat = tmp_path / "corrupt.mat"
    bad_mat.write_bytes(b"corrupt mat bytes")
    with pytest.raises(MalformedDatasetError):
        adapter.inspect(bad_mat)


def test_mat_v73_hdf5_distinction_and_window_read(tmp_path: Path):
    cube = np.arange(8 * 10 * 5, dtype=np.float32).reshape((8, 10, 5))
    v73_path = tmp_path / "sample_v73.mat"
    with h5py.File(v73_path, "w") as f:
        f.create_dataset("cube_v73", data=cube)

    adapter = MatAdapter()
    meta = adapter.inspect(v73_path, spectral_axis=2)
    assert meta.file_format == "mat_v73_hdf5"
    assert meta.array_dimensions == [8, 10, 5]
    assert any("v7.3" in w for w in meta.validation_warnings)

    win = adapter.read_window(v73_path, slice(2, 5), slice(3, 7), spectral_axis=2)
    assert win.shape == (3, 4, 5)
    assert np.array_equal(win, cube[2:5, 3:7, :])


# ---------------------------------------------------------------------------
# 3. HDF5 loading, windowed read, and memory-conscious chunking
# ---------------------------------------------------------------------------

def test_hdf5_loading_and_disk_windowed_read(tmp_path: Path):
    cube = np.random.default_rng(7).uniform(0.0, 0.9, size=(20, 24, 8)).astype(np.float32)
    wl = np.linspace(450.0, 950.0, 8, dtype=np.float32)
    h5_path = tmp_path / "synthetic_cube.h5"
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("hyperspectral_cube", data=cube, chunks=(10, 12, 8))
        ds.attrs["dimensions"] = "height, width, spectral_bands"
        f.create_dataset("wavelengths_nm", data=wl)
        f.attrs["data_type"] = "synthetic"

    adapter = Hdf5Adapter()
    meta = adapter.inspect(h5_path)
    assert meta.file_format == "hdf5"
    assert meta.spectral_axis == 2
    assert meta.spectral_axis_source == "declared_dimensions_attribute"
    assert meta.is_synthetic is True
    assert meta.recommended_use == "pipeline_testing_only"

    # Disk-backed window read without loading full cube
    with patch.object(Hdf5Adapter, "load", side_effect=AssertionError("Should not call full load()")):
        win = adapter.read_window(h5_path, slice(4, 12), slice(6, 14))
    assert win.shape == (8, 8, 8)
    assert np.allclose(win, cube[4:12, 6:14, :])


# ---------------------------------------------------------------------------
# 4. Ambiguous spectral axis, non-finite values, and mismatched wavelengths
# ---------------------------------------------------------------------------

def test_ambiguous_spectral_axis_and_mismatched_wavelengths(tmp_path: Path):
    cube = np.zeros((10, 10, 10), dtype=np.float32)
    wl = np.linspace(400, 900, 10, dtype=np.float32)
    npz_path = tmp_path / "cubic.npz"
    np.savez(npz_path, arr_0=cube, wavelengths_nm=wl)

    # Ambiguous (10, 10, 10) with wavelength length 10 must raise unless explicit
    with pytest.raises(AmbiguousSpectralAxisError):
        registry.load_file(npz_path)

    loaded = registry.load_file(npz_path, spectral_axis=0, canonical_hwb=True)
    assert loaded.spectral_axis == 2
    assert loaded.data.shape == (10, 10, 10)

    # Mismatched wavelength length
    bad_wl_path = tmp_path / "bad_wl.npz"
    np.savez(bad_wl_path, arr_0=np.zeros((6, 8, 5), dtype=np.float32), wavelengths_nm=np.arange(7))
    with pytest.raises(MalformedDatasetError):
        registry.load_file(bad_wl_path)


def test_non_finite_detection_and_rejection(tmp_path: Path):
    cube = np.ones((5, 5, 4), dtype=np.float32)
    cube[0, 0, 0] = np.nan
    cube[1, 1, 1] = np.inf
    npz_path = tmp_path / "nonfinite.npz"
    np.savez(npz_path, arr_0=cube)

    meta = registry.inspect_file(npz_path, spectral_axis=2)
    assert meta.finite_check_passed is False
    assert meta.nan_count == 1
    assert meta.inf_count == 1

    with pytest.raises(NonFiniteDataError):
        registry.load_file(npz_path, spectral_axis=2, reject_non_finite=True)


def test_unsupported_extension_and_duplicate_hash(tmp_path: Path):
    tif_path = tmp_path / "field.tif"
    tif_path.write_bytes(b"placeholder")
    with pytest.raises(MalformedDatasetError):
        registry.inspect_file(tif_path)

    arr = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    assert canonical_array_sha256(arr) == canonical_array_sha256(arr.copy())


# ---------------------------------------------------------------------------
# 5. Biological sample grouping and plant-level split validation
# ---------------------------------------------------------------------------

def test_biological_grouping_and_leakage_prevention():
    records = []
    for plant_idx in range(10):
        label = "control" if plant_idx < 5 else "inoculated"
        for obs in range(3):
            records.append(
                {
                    "observation_id": f"obs_{plant_idx}_{obs}",
                    "plant_id": f"plant_{plant_idx}",
                    "label": label,
                }
            )

    audit = audit_biological_groups(records, n_splits=5)
    assert audit.can_perform_grouped_split is True
    assert audit.unique_plant_count == 10

    folds = create_plant_level_splits(records, n_splits=5, stratify=True)
    assert len(folds) == 5
    for train_idx, test_idx in folds:
        train_plants = {records[i]["plant_id"] for i in train_idx}
        test_plants = {records[i]["plant_id"] for i in test_idx}
        assert len(train_plants & test_plants) == 0

    # Direct leakage check must catch shared plant_id
    with pytest.raises(GroupingError, match="leakage"):
        verify_no_plant_leakage([records[0]], [records[1]])


def test_missing_plant_ids_and_insufficient_groups_fail_safely():
    missing_pid = [
        {"observation_id": "Healthy_1.mat", "plant_id": None, "label": "control"},
        {"observation_id": "Botrytis_1.mat", "plant_id": "", "label": "inoculated"},
    ]
    audit = audit_biological_groups(missing_pid)
    assert audit.can_perform_grouped_split is False
    assert audit.missing_plant_id_count == 2
    with pytest.raises(GroupingError):
        create_plant_level_splits(missing_pid, n_splits=2)

    single_class = [
        {"observation_id": f"obs_{i}", "plant_id": f"p_{i}", "label": "B. pseudo"}
        for i in range(6)
    ]
    with pytest.raises(GroupingError):
        create_plant_level_splits(single_class, n_splits=2)


# ---------------------------------------------------------------------------
# 6. FastAPI read-only ingestion endpoints
# ---------------------------------------------------------------------------

def test_ingestion_api_endpoints():
    res_fmt = client.get("/api/ingestion/formats")
    assert res_fmt.status_code == 200
    formats = {item["format_id"]: item for item in res_fmt.json()}
    assert {"npz", "mat", "hdf5", "geotiff"}.issubset(formats.keys())
    assert formats["geotiff"]["status"] == "supported"

    res_inv = client.get("/api/ingestion/inventory")
    assert res_inv.status_code == 200
    inv = res_inv.json()
    assert inv["total_local_files_inspected"] >= 4
    assert inv["biological_grouping_audit"]["can_perform_grouped_split"] is False

    res_meta = client.get("/api/ingestion/datasets/botrytis_2436/metadata")
    assert res_meta.status_code == 200
    meta = res_meta.json()
    assert meta["wavelength_available"] is True
    assert meta["spectral_band_count"] == 204


    # Unknown or traversal IDs must return 404
    assert client.get("/api/ingestion/datasets/nonexistent/metadata").status_code == 404
    assert client.get("/api/ingestion/datasets/..%2F..%2Fsecret/validate").status_code == 404
    assert client.get("/api/ingestion/datasets/bad$id/metadata").status_code == 404

    # No absolute local filesystem paths exposed in API responses
    for ds in inv["datasets"]:
        assert not Path(ds["original_file_path"]).is_absolute()
        assert "C:\\" not in ds["original_file_path"]
    assert not Path(meta["original_file_path"]).is_absolute()

    # Reconciled per-dataset audits and healthy control readiness present
    assert inv["healthy_control_readiness"]["provisionally_labelled_healthy_files"] == 8
    assert inv["healthy_control_readiness"]["unique_healthy_array_contents"] == 4
    assert inv["healthy_control_readiness"]["verified_biological_control_samples"] == 0
    assert inv["per_dataset_grouping_audits"]["botrytis_local"]["unique_plant_count"] == 3
    assert inv["per_dataset_grouping_audits"]["alternaria_local"]["unique_plant_count"] == 3


# ---------------------------------------------------------------------------
# 7. Phase F4.2.1 Regression tests (dtypes, axis conflicts, windows, security)
# ---------------------------------------------------------------------------

def test_complex_and_empty_arrays_rejected(tmp_path: Path):
    complex_path = tmp_path / "complex.npz"
    np.savez(complex_path, arr_0=np.zeros((4, 4, 3), dtype=np.complex64))
    with pytest.raises(MalformedDatasetError):
        registry.load_file(complex_path, spectral_axis=2)

    empty_path = tmp_path / "empty.npz"
    np.savez(empty_path, arr_0=np.zeros((0, 4, 3), dtype=np.float32))
    with pytest.raises(MalformedDatasetError):
        registry.inspect_file(empty_path, spectral_axis=2)


def test_conflicting_axis_and_wavelength_count_rejected(tmp_path: Path):
    h5_path = tmp_path / "conflict.h5"
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("hyperspectral_cube", data=np.zeros((6, 8, 5), dtype=np.float32))
        ds.attrs["dimensions"] = "height, width, spectral_bands"
        f.create_dataset("wavelengths_nm", data=np.linspace(400, 900, 7, dtype=np.float32))

    # Mismatched wavelength count even when explicit_axis=2 is passed
    with pytest.raises(MalformedDatasetError):
        registry.load_file(h5_path, spectral_axis=2)

    # Conflicting explicit_axis=0 vs declared_dimensions (axis 2)
    h5_conflict = tmp_path / "axis_conflict.h5"
    with h5py.File(h5_conflict, "w") as f:
        ds = f.create_dataset("hyperspectral_cube", data=np.zeros((6, 8, 5), dtype=np.float32))
        ds.attrs["dimensions"] = "height, width, spectral_bands"
    with pytest.raises(AmbiguousSpectralAxisError):
        registry.load_file(h5_conflict, spectral_axis=0)


def test_out_of_bounds_window_and_mat_v73_refs_ignored(tmp_path: Path):
    v73_path = tmp_path / "with_refs.mat"
    cube = np.ones((8, 10, 4), dtype=np.float32)
    with h5py.File(v73_path, "w") as f:
        f.create_dataset("#refs#/internal_table", data=np.zeros((2, 2, 2), dtype=np.uint8))
        f.create_dataset("cube", data=cube)

    adapter = MatAdapter()
    meta = adapter.inspect(v73_path, spectral_axis=2)
    assert meta.array_key == "cube"

    with pytest.raises(MalformedDatasetError):
        adapter.read_window(v73_path, slice(5, 12), slice(0, 4), spectral_axis=2)
    with pytest.raises(MalformedDatasetError):
        adapter.read_window(v73_path, slice(4, 4), slice(0, 4), spectral_axis=2)


def test_cross_dataset_namespacing_and_conflicting_labels():
    # Same raw plant_id 'plant_1' in two different datasets must not collide
    train = [{"dataset_id": "ds_a", "plant_id": "plant_1", "label": "control"}]
    test = [{"dataset_id": "ds_b", "plant_id": "plant_1", "label": "control"}]
    assert verify_no_plant_leakage(train, test) is True

    # Conflicting labels on same plant_id must fail
    conflicting = [
        {"observation_id": "o1", "dataset_id": "ds_a", "plant_id": "p1", "label": "control"},
        {"observation_id": "o2", "dataset_id": "ds_a", "plant_id": "p1", "label": "inoculated"},
    ]
    audit = audit_biological_groups(conflicting, n_splits=2)
    assert audit.can_perform_grouped_split is False
    assert any("conflicting class labels" in r for r in audit.blocking_reasons)


def test_api_handles_malformed_inventory_and_missing_file(tmp_path: Path):
    from backend.app.services import ingestion_service as svc_mod

    bad_inv = tmp_path / "bad_inv.json"
    bad_inv.write_text("{broken json", encoding="utf-8")
    with patch.object(svc_mod, "INVENTORY_JSON_PATH", bad_inv):
        res = client.get("/api/ingestion/inventory")
        assert res.status_code == 503

    # Missing underlying file on disk returns is_valid=False cleanly
    missing_inv = tmp_path / "missing_file_inv.json"
    missing_inv.write_text(
        '{"schema_version":"1.1.0","generated_at_utc":"2026-12-02T00:00:00Z",'
        '"total_local_files_inspected":1,"supported_formats":[],'
        '"duplicate_content_warnings":[],"missing_metadata_summary":{},'
        '"biological_grouping_audit":{},"external_unacquired_datasets":[],'
        '"datasets":[{"dataset_id":"ghost_cube","file_format":"npz",'
        '"original_file_path":"data/raw/does_not_exist.npz"}]}',
        encoding="utf-8",
    )
    with patch.object(svc_mod, "INVENTORY_JSON_PATH", missing_inv):
        res = client.get("/api/ingestion/datasets/ghost_cube/validate")
        assert res.status_code == 200
        body = res.json()
        assert body["is_valid"] is False
        assert len(body["validation_errors"]) == 1


def test_original_botrytis_live_validation():
    from backend.app.config import RAW_DATA_DIR
    if not (RAW_DATA_DIR / "3079.npz").is_file():
        pytest.skip("Original Botrytis 3079.npz required for live validation")
    res = client.get("/api/ingestion/datasets/botrytis_3079/validate")
    assert res.status_code == 200
    assert res.json()["is_valid"] is True
    assert res.json()["values_exceeding_1_count"] > 0


def test_cataloged_botrytis_missing_file(tmp_path, monkeypatch):
    from backend.app.services import ingestion_service as module
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    res = client.get("/api/ingestion/datasets/botrytis_3079/validate")
    assert res.status_code == 200
    assert res.json()["is_valid"] is False
    assert any("missing on disk" in error for error in res.json()["validation_errors"])
