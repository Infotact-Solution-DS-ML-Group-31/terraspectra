import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import Affine, from_origin

from backend.app.api import geospatial as geospatial_api
from backend.app.main import app
from src import geospatial
from src.data.create_synthetic_204_band_geotiff import create_synthetic_204_band_geotiff
from src.data.create_synthetic_geotiff import create_synthetic_geotiff


BASE = "/api/geospatial/rasters/synthetic-geotiff/anomaly-area"
METRE_GRID = from_origin(500000, 2000000, 10, 20)


def write_known_raster(path, *, crs="EPSG:32643", transform=METRE_GRID, empty=False):
    # Median valid spectrum is (1, 0). The orthogonal and zero spectra score exactly one.
    data = np.array([
        [[1, 1, 1, 0], [0, -9999, np.nan, np.inf]],
        [[0, 0, 0, 1], [0, -9999, 1, 1]],
    ], dtype=np.float32)
    if empty:
        data.fill(-9999)
    with rasterio.open(path, "w", driver="GTiff", width=4, height=2, count=2,
                       dtype="float32", crs=crs, transform=transform, nodata=-9999) as raster:
        raster.write(data)
    return path


def test_inclusive_threshold_counts_and_planar_units(tmp_path):
    path = write_known_raster(tmp_path / "known.tif")
    at_one = geospatial.spectral_anomaly_area(path, 1)
    assert at_one["pixel_area_square_metres"] == 200
    assert at_one["valid_pixel_count"] == 5
    assert at_one["anomalous_pixel_count"] == 2
    assert at_one["anomaly_coverage_fraction"] == 2 / 5
    assert at_one["comparison"] == "greater_than_or_equal"
    assert at_one["area_method"] == "projected_affine_pixel_area"
    assert at_one["anomalous_area"] == pytest.approx({"square_metres": 400, "hectares": 0.04, "acres": 400 / 4046.8564224})
    assert at_one["valid_area"] == pytest.approx({"square_metres": 1000, "hectares": 0.1, "acres": 1000 / 4046.8564224})
    assert at_one["anomalous_area"]["square_metres"] / at_one["valid_area"]["square_metres"] == at_one["anomaly_coverage_fraction"]
    all_valid = geospatial.spectral_anomaly_area(path, 0)
    assert all_valid["anomalous_pixel_count"] == 5 and all_valid["anomalous_area"] == at_one["valid_area"]


def test_nonfinite_scores_are_excluded(monkeypatch, tmp_path):
    path = write_known_raster(tmp_path / "known.tif")
    analysis = geospatial.spectral_anomaly(path)
    analysis["scores"] = np.array([[np.inf, 0.5, np.nan], [-np.inf, 0.49, 0.51]])
    monkeypatch.setattr(geospatial, "spectral_anomaly", lambda *_args, **_kwargs: analysis)
    summary = geospatial.spectral_anomaly_area(path, 0.5)
    assert summary["valid_pixel_count"] == 3
    assert summary["anomalous_pixel_count"] == 2
    assert summary["anomaly_coverage_fraction"] == 2 / 3


def test_zero_valid_pixels_has_no_coverage(tmp_path):
    path = write_known_raster(tmp_path / "empty.tif", empty=True)
    summary = geospatial.spectral_anomaly_area(path, 0)
    assert summary["valid_pixel_count"] == summary["anomalous_pixel_count"] == 0
    assert summary["anomaly_coverage_fraction"] is None
    assert summary["valid_area"] == summary["anomalous_area"] == {"square_metres": 0, "hectares": 0, "acres": 0}
    with pytest.raises(ValueError, match="no valid spectra"):
        geospatial.spectral_anomaly(path)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_threshold(tmp_path, threshold):
    with pytest.raises(ValueError, match="threshold"):
        geospatial.spectral_anomaly_area(tmp_path / "unused.tif", threshold)


@pytest.mark.parametrize(("crs", "transform", "message"), [
    (None, METRE_GRID, "projected CRS"),
    ("EPSG:4326", from_origin(75, 18, 0.01, 0.01), "projected CRS"),
    ("EPSG:2263", METRE_GRID, "metre-based"),
    ("EPSG:3857", METRE_GRID, "UTM and equal-area"),
    ("EPSG:32643", Affine(10, 2, 500000, 0, -20, 2000000), "axis-aligned"),
])
def test_unsupported_area_crs_or_geometry(tmp_path, crs, transform, message):
    path = write_known_raster(tmp_path / "unsupported.tif", crs=crs, transform=transform)
    with pytest.raises(ValueError, match=message):
        geospatial.spectral_anomaly_area(path, 0.5)


def test_equal_area_metres_are_supported(tmp_path):
    path = write_known_raster(tmp_path / "equal-area.tif", crs="EPSG:6933")
    result = geospatial.spectral_anomaly_area(path, 1)
    assert result["crs"] == "EPSG:6933" and result["anomalous_area"]["square_metres"] == 400


def test_existing_projected_fixtures(tmp_path):
    multispectral = tmp_path / "gis.tif"
    create_synthetic_geotiff(str(multispectral), str(tmp_path / "boundary.geojson"))
    hyperspectral = create_synthetic_204_band_geotiff(str(tmp_path / "spectral.tif"))
    for path, expected_pixels in ((multispectral, 64 * 64 - 4), (hyperspectral, 32 * 32 - 1)):
        result = geospatial.spectral_anomaly_area(path, 0)
        assert result["crs"] == "EPSG:32643" and result["pixel_area_square_metres"] == 100
        assert result["valid_pixel_count"] == result["anomalous_pixel_count"] == expected_pixels
        assert result["anomalous_area"]["square_metres"] == result["valid_area"]["square_metres"] == expected_pixels * 100


def test_area_api_and_public_inference_gate(tmp_path, monkeypatch):
    path = write_known_raster(tmp_path / "known.tif")
    monkeypatch.setattr(geospatial_api, "SYNTHETIC_RASTER", path)
    with TestClient(app) as client:
        response = client.get(BASE, params={"threshold": 1})
        assert response.status_code == 200
        result = response.json()
        assert result["threshold"] == 1 and result["provenance"] == "synthetic"
        assert result["anomalous_area"]["square_metres"] == 400
        assert client.get(BASE).status_code == 422
        for invalid in ("nan", "inf", "-0.001", "1.001", "text"):
            assert client.get(BASE, params={"threshold": invalid}).status_code == 422
        monkeypatch.setattr(geospatial_api, "SYNTHETIC_RASTER", write_known_raster(tmp_path / "no-crs.tif", crs=None))
        unsupported = client.get(BASE, params={"threshold": 0})
        assert unsupported.status_code == 422
        assert unsupported.json()["detail"]["error"] == "anomaly_area_unavailable"
        assert str(tmp_path) not in unsupported.text
        public = client.post("/api/inference/predict", json={"model_id": "viniot-spectral-mlp-nested", "catalog_dataset_id": "2436"})
        assert public.status_code == 503 and public.json()["detail"]["error"] == "model_unavailable"
