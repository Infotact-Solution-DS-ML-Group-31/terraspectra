from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from affine import Affine
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from src.data.ingestion import GeoTiffAdapter, MalformedDatasetError, registry
from src.geospatial import (
    calculate_geometry_area,
    export_anomaly_raster,
    export_raster,
    generate_tiles,
    stitch_tiles,
    validate_geojson,
    validate_raster,
    preview_band,
)
from src.data.create_synthetic_204_band_geotiff import create_synthetic_204_band_geotiff


client = TestClient(app)


def create_raster(path: Path, crs="EPSG:32643", nodata=-9999.0):
    data = np.zeros((3, 20, 24), dtype=np.float32)
    for band in range(3):
        data[band] = band + np.arange(480, dtype=np.float32).reshape(20, 24) / 480.0
    data[:, 0:2, 0:2] = nodata
    kwargs = dict(
        driver="GTiff",
        height=20,
        width=24,
        count=3,
        dtype="float32",
        transform=from_origin(500000, 2000000, 10, 10),
        nodata=nodata,
    )
    if crs is not None:
        kwargs["crs"] = crs
    with rasterio.open(path, "w", **kwargs) as dst:
        dst.write(data)
    return data


def test_geotiff_adapter_and_windowed_read(tmp_path):
    path = tmp_path / "sample.tif"
    expected = create_raster(path)
    meta = registry.inspect_file(path)
    assert meta.file_format == "geotiff"
    assert meta.spectral_band_count == 3
    assert meta.georeferencing["crs"] == "EPSG:32643"

    loaded = GeoTiffAdapter().load(path, canonical_hwb=True)
    assert loaded.data.shape == (20, 24, 3)
    assert np.ma.is_masked(loaded.data[0, 0, 0])
    window = GeoTiffAdapter().read_window(path, slice(2, 7), slice(3, 9))
    assert window.shape == (5, 6, 3)
    assert np.allclose(window, expected[:, 2:7, 3:9].transpose(1, 2, 0))


def test_missing_crs_and_invalid_nodata(tmp_path):
    path = tmp_path / "unreferenced.tif"
    create_raster(path, crs=None)
    result = validate_raster(path)
    assert result["valid"] is False
    assert result["has_crs"] is False


def test_rotated_raster_is_not_previewed_as_rectangular(tmp_path):
    path = tmp_path / "rotated.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=1,
        dtype="float32",
        crs="EPSG:32643",
        transform=Affine.translation(500000, 2000000) @ Affine.rotation(10) @ Affine.scale(10, -10),
    ) as dst:
        dst.write(np.ones((1, 16, 16), dtype=np.float32))
    assert validate_raster(path)["axis_aligned"] is False
    with pytest.raises(ValueError, match="axis-aligned"):
        preview_band(path)


def test_stitch_respects_memory_limit(tmp_path, monkeypatch):
    path = tmp_path / "fixture.tif"
    create_raster(path)
    tiles = generate_tiles(path, tile_height=8, tile_width=10, overlap=2)
    import src.geospatial as geospatial
    monkeypatch.setattr(geospatial, "MAX_STITCH_MEMORY_BYTES", 1)
    with pytest.raises(ValueError, match="memory limit"):
        stitch_tiles(path, tiles, overlap=2)


def test_geotiff_rejects_vsi_and_out_of_bounds_window(tmp_path):
    adapter = GeoTiffAdapter()
    with pytest.raises(ValueError, match="virtual filesystem"):
        adapter.inspect(Path("/vsicurl/https://example.invalid/raster.tif"))
    raster = tmp_path / "small.tif"
    create_raster(raster)
    with pytest.raises(MalformedDatasetError, match="out of bounds"):
        adapter.read_window(raster, slice(-1, 2), slice(0, 2))


def test_tiles_stitch_export_round_trip(tmp_path):
    path = tmp_path / "fixture.tif"
    expected = create_raster(path)
    tiles = generate_tiles(path, tile_height=8, tile_width=10, overlap=2)
    assert len(tiles) == 12
    stitched = stitch_tiles(path, tiles, overlap=2)
    original = expected.transpose(1, 2, 0)
    assert stitched.shape == original.shape
    assert np.allclose(stitched, original, atol=1e-5)
    assert stitched[0, 0, 0] == -9999.0
    with pytest.raises(ValueError, match="missing"):
        stitch_tiles(path, tiles[1:], overlap=2)

    output = tmp_path / "export.tif"
    export_raster(path, output, band=2)
    with rasterio.open(output) as src:
        assert src.count == 1
        assert src.crs == "EPSG:32643"
        assert src.nodata == -9999.0
        assert src.read(1).shape == (20, 24)
        assert src.transform == from_origin(500000, 2000000, 10, 10)


def test_polygon_holes_feature_collection_and_invalid_ranges():
    with_hole = {
        "type": "Polygon",
        "coordinates": [
            [[77, 18], [77.01, 18], [77.01, 18.01], [77, 18.01], [77, 18]],
            [[77.002, 18.002], [77.008, 18.002], [77.008, 18.008], [77.002, 18.008], [77.002, 18.002]],
        ],
    }
    no_hole = {
        "type": "Polygon",
        "coordinates": [with_hole["coordinates"][0]],
    }
    assert validate_geojson(with_hole)["valid"] is True
    assert calculate_geometry_area(with_hole)["square_metres"] < calculate_geometry_area(no_hole)["square_metres"]
    collection = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": no_hole}]}
    assert validate_geojson(collection)["valid"] is True
    out_of_range = {
        "type": "Polygon",
        "coordinates": [[[190, 18], [191, 18], [191, 19], [190, 19], [190, 18]]],
    }
    assert validate_geojson(out_of_range)["valid"] is False


def test_geojson_validation_and_known_area():
    polygon = {
        "type": "Polygon",
        "coordinates": [[
            [77.0, 18.0],
            [77.001, 18.0],
            [77.001, 18.001],
            [77.0, 18.001],
            [77.0, 18.0],
        ]],
    }
    assert validate_geojson(polygon)["valid"] is True
    invalid = {"type": "Polygon", "coordinates": []}
    assert validate_geojson(invalid)["valid"] is False
    area = calculate_geometry_area(polygon)
    assert area["square_metres"] > 10_000
    assert abs(area["hectares"] - area["square_metres"] / 10_000) < 1e-9


@pytest.fixture
def synthetic_gis(tmp_path, monkeypatch):
    from backend.app.api import geospatial as geospatial_api
    from src.data.create_synthetic_geotiff import create_synthetic_geotiff
    raster = tmp_path / "synthetic_geotiff.tif"
    boundary = tmp_path / "synthetic_geotiff_boundary.geojson"
    create_synthetic_geotiff(str(raster), str(boundary))
    monkeypatch.setattr(geospatial_api, "SYNTHETIC_RASTER", raster)
    monkeypatch.setattr(geospatial_api, "SYNTHETIC_BOUNDARY", boundary)
    monkeypatch.setattr(geospatial_api, "PROJECT_ROOT", tmp_path)


def test_geospatial_api_success_and_failure(synthetic_gis):
    response = client.get("/api/geospatial/status")
    assert response.status_code == 200
    assert response.json()["disease_risk_mapping"] == "unavailable"

    listed = client.get("/api/geospatial/rasters")
    assert listed.status_code == 200
    assert len(listed.json()["rasters"]) >= 1

    metadata = client.get("/api/geospatial/rasters/synthetic-geotiff/metadata")
    assert metadata.status_code == 200
    assert "original_file_path" not in metadata.json()
    anomaly = client.post("/api/geospatial/rasters/synthetic-geotiff/anomaly", json={})
    assert anomaly.status_code == 200
    assert anomaly.json()["preview"]["legend"]["label"] == "Cosine dissimilarity"
    preview = client.get("/api/geospatial/rasters/synthetic-geotiff/preview")
    assert preview.status_code == 200
    assert preview.json()["bounds"][0] < preview.json()["bounds"][2]
    demo_boundary = client.get("/api/geospatial/geometry/demo")
    assert demo_boundary.status_code == 200
    assert client.post("/api/geospatial/geometry/validate", json=demo_boundary.json()).json()["valid"]


def test_export_api_download_is_contained_and_valid(tmp_path, monkeypatch, synthetic_gis):
    from backend.app.api import geospatial as geospatial_api

    monkeypatch.setattr(geospatial_api, "PROJECT_ROOT", tmp_path)
    response = client.post("/api/geospatial/rasters/synthetic-geotiff/export?band=2")
    assert response.status_code == 200
    filename = response.json()["download_url"].rsplit("/", 1)[-1]
    downloaded = client.get(f"/api/geospatial/exports/{filename}")
    assert downloaded.status_code == 200
    output = tmp_path / "downloaded.tif"
    output.write_bytes(downloaded.content)
    with rasterio.open(output) as exported:
        assert exported.count == 1
        assert exported.crs == "EPSG:32643"
        assert exported.transform == from_origin(500000, 2000000, 10, 10)
        assert exported.width == 64 and exported.height == 64
        assert exported.nodata == -9999.0
    assert client.get("/api/geospatial/exports/..%2F..%2Fsecret.tif").status_code == 404


def test_anomaly_export_retains_georeferencing(tmp_path):
    source = tmp_path / "source.tif"
    create_raster(source)
    output = tmp_path / "anomaly.tif"
    result = export_anomaly_raster(source, output)
    with rasterio.open(result["path"]) as exported:
        assert exported.crs == "EPSG:32643"
        assert exported.transform == from_origin(500000, 2000000, 10, 10)
        assert exported.count == 1
        assert np.isnan(exported.nodata)
        anomaly = exported.read(1, masked=True)
        assert np.ma.getmaskarray(anomaly).sum() == 4
        assert np.isnan(anomaly.data[0, 0])
        assert exported.tags(1)["interpretation"] == "Cosine dissimilarity complement; not disease detection"


def test_204_band_synthetic_geotiff(tmp_path):
    path = create_synthetic_204_band_geotiff(str(tmp_path / "synthetic_204_band.tif"))
    meta = registry.inspect_file(path)
    assert meta.spectral_band_count == 204
    assert meta.array_dimensions == [32, 32, 204]
    assert meta.wavelength_available is False

    adapter = GeoTiffAdapter()
    window = adapter.read_window(path, slice(4, 12), slice(5, 13))
    assert window.shape == (8, 8, 204)

    tiles = generate_tiles(path, tile_height=8, tile_width=8, overlap=2)
    assert tiles
    stitched = stitch_tiles(path, tiles, overlap=2)
    assert stitched.shape == (32, 32, 204)

    exported = tmp_path / "exported_204.tif"
    export_raster(path, exported, band=100)
    with rasterio.open(exported) as src:
        assert src.count == 1
        assert src.crs == "EPSG:32643"


def test_geotiff_upload_security_and_metadata(tmp_path):
    path = create_synthetic_204_band_geotiff(str(tmp_path / "upload_204.tif"))
    with path.open("rb") as handle:
        response = client.post(
            "/api/uploads",
            files={"file": ("upload_204.tif", handle, "image/tiff")},
        )
    assert response.status_code == 202
    upload_id = response.json()["upload_id"]
    metadata = client.get(f"/api/uploads/{upload_id}/metadata")
    assert metadata.status_code == 200
    payload = metadata.json()
    assert payload["file_format"] == "geotiff"
    assert payload["spectral_bands"] == 204
    assert payload["georeferencing"]["crs"] == "EPSG:32643"
    assert client.delete(f"/api/uploads/{upload_id}").status_code == 204


def test_missing_synthetic_gis_fixture(tmp_path, monkeypatch):
    from backend.app.api import geospatial as geospatial_api
    monkeypatch.setattr(geospatial_api, "SYNTHETIC_RASTER", tmp_path / "missing.tif")
    monkeypatch.setattr(geospatial_api, "SYNTHETIC_BOUNDARY", tmp_path / "missing.geojson")
    assert client.get("/api/geospatial/status").json()["synthetic_fixture_available"] is False
    assert client.get("/api/geospatial/rasters/synthetic-geotiff/metadata").status_code == 404
    assert client.get("/api/geospatial/geometry/demo").status_code == 404
