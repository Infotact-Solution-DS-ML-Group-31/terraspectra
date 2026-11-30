"""Focused unit and integration tests for Phase F3.2 spectral normalization sensitivity."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.analyze_f3_2_normalization_sensitivity import (
    K3_SPATIAL_CSV_PATH,
    METRICS_CSV_PATH,
    REPORT_JSON_PATH,
    analyze_cube_normalization_sensitivity,
    apply_l2_normalization,
    apply_snv_normalization,
)
from src.data.analyze_real_cube_clustering import InvalidClusteringInputError, N_BANDS


def test_l2_normalization_and_edge_cases():
    spectra = np.array([
        [3.0, 4.0, 0.0],
        [0.0, 0.0, 0.0],
        [1e-12, 1e-12, 1e-12],
        [1.0, np.nan, 2.0],
        [1.0, np.inf, 2.0],
    ], dtype=np.float32)

    normed, valid = apply_l2_normalization(spectra)
    assert valid.tolist() == [True, False, False, False, False]
    assert np.allclose(normed[0], [0.6, 0.8, 0.0], atol=1e-6)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.all(normed[1:] == 0.0)


def test_snv_normalization_and_edge_cases():
    spectra = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 5.0, 5.0, 5.0],
        [1.0, 1.0 + 1e-12, 1.0, 1.0],
        [1.0, np.nan, 3.0, 4.0],
        [1.0, -np.inf, 3.0, 4.0],
    ], dtype=np.float32)

    snv, valid = apply_snv_normalization(spectra)
    assert valid.tolist() == [True, False, False, False, False]
    assert np.isclose(snv[0].mean(), 0.0, atol=1e-6)
    assert np.isclose(snv[0].std(), 1.0, atol=1e-6)
    assert np.all(snv[1:] == 0.0)


def test_deterministic_and_invalid_pixel_exclusion():
    rng = np.random.default_rng(11)
    cube = rng.uniform(0.2, 0.8, size=(20, 20, N_BANDS)).astype(np.float32)
    roi = np.zeros((20, 20), dtype=bool)
    roi[2:18, 2:18] = True
    # Inject invalid pixels inside ROI
    cube[3, 3, 5] = np.nan
    cube[4, 4, 10] = np.inf
    cube[5, 5, :] = 0.0      # zero-norm (excluded by L2 and SNV)
    cube[6, 6, :] = 0.5      # constant (excluded by SNV)
    qmask = np.zeros((20, 20), dtype=bool)
    qmask[7, 7] = True

    res1 = analyze_cube_normalization_sensitivity(
        cube=cube,
        image_id="3079",
        region_masks={"stem": roi},
        quality_mask=qmask,
        k_values=(2, 3),
        random_seed=42,
        max_fit_samples=200,
        silhouette_samples=150,
    )
    res2 = analyze_cube_normalization_sensitivity(
        cube=cube,
        image_id="3079",
        region_masks={"stem": roi},
        quality_mask=qmask,
        k_values=(2, 3),
        random_seed=42,
        max_fit_samples=200,
        silhouette_samples=150,
    )

    for m in ("baseline_standard_scaler", "l2_normalized", "snv"):
        assert np.array_equal(res1["k3_maps"][m], res2["k3_maps"][m])
        cmap = res1["k3_maps"][m]
        assert cmap[3, 3] == -1
        assert cmap[4, 4] == -1
        assert cmap[7, 7] == -1
        assert cmap[0, 0] == -1

    assert res1["methods"]["baseline_standard_scaler"]["excluded_degenerate_pixels"] == 0
    assert res1["methods"]["l2_normalized"]["excluded_degenerate_pixels"] == 1
    assert res1["methods"]["snv"]["excluded_degenerate_pixels"] == 2
    assert res1["k3_maps"]["l2_normalized"][5, 5] == -1
    assert res1["k3_maps"]["snv"][5, 5] == -1
    assert res1["k3_maps"]["snv"][6, 6] == -1


def test_per_cube_isolation_wavelength_guard():
    cube = np.ones((12, 12, N_BANDS), dtype=np.float32)
    roi = np.ones((12, 12), dtype=bool)
    wl = np.linspace(397.32, 1003.58, N_BANDS)

    with pytest.raises(InvalidClusteringInputError):
        analyze_cube_normalization_sensitivity(cube, "2436", {"leaf": roi}, wavelengths_nm=None, k_values=(2, 3))

    with pytest.raises(InvalidClusteringInputError):
        analyze_cube_normalization_sensitivity(cube, "3079", {"stem": roi}, wavelengths_nm=wl, k_values=(2, 3))


def test_saved_f3_2_json_and_csv_integrity():
    assert REPORT_JSON_PATH.is_file()
    assert METRICS_CSV_PATH.is_file()
    assert K3_SPATIAL_CSV_PATH.is_file()

    data = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    assert data["phase"] == "F3.2"
    assert data["cubes"]["2973"]["status"] == "skipped"
    assert data["cubes"]["2436"]["status"] == "analyzed"
    assert data["cubes"]["3079"]["status"] == "analyzed"

    with METRICS_CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 2 cubes * 3 methods * 4 K values = 24 rows
    assert len(rows) == 24

    with K3_SPATIAL_CSV_PATH.open("r", encoding="utf-8") as f:
        sp_rows = list(csv.DictReader(f))
    # 2 cubes * 3 methods = 6 rows
    assert len(sp_rows) == 6
