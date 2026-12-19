from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient
from rasterio.errors import RasterioIOError

from backend.app.api import geospatial, uploads
from backend.app.main import app
from backend.app.services import upload_service as upload_module
from src.data.create_synthetic_geotiff import create_synthetic_geotiff
from src.geospatial import open_local_geotiff


@pytest.fixture
def upload(tmp_path, monkeypatch):
    monkeypatch.setattr(upload_module, "UPLOAD_DIR", tmp_path / "uploads")
    service = upload_module.UploadService()
    monkeypatch.setattr(uploads, "upload_service", service)
    monkeypatch.setattr(geospatial, "upload_service", service)
    raster = tmp_path / "source.tif"
    create_synthetic_geotiff(str(raster), str(tmp_path / "boundary.geojson"))
    with TestClient(app) as client, raster.open("rb") as source:
        response = client.post("/api/uploads", files={"file": ("source.tif", source, "image/tiff")})
        assert response.status_code == 202
        record = response.json()
        path = upload_module.UPLOAD_DIR / record["stored_filename"]
        yield client, service, record["upload_id"], path


def test_delete_without_read_and_missing_upload(upload):
    client, _, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    response = client.delete(url)
    assert response.status_code == 204
    assert response.content == b""
    assert not path.exists()
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404


def test_delete_during_raster_read_conflicts_and_can_retry(upload, monkeypatch):
    client, _, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    saved = client.get(f"{url}/metadata").json()
    opened = Event()
    release = Event()
    calculate_area = geospatial.spectral_anomaly_area
    unlink = Path.unlink
    unlink_attempts = []

    def hold_open(source, threshold):
        with open_local_geotiff(source):
            opened.set()
            assert release.wait(10)
        return calculate_area(source, threshold)

    def simulate_windows_sharing(candidate, *args, **kwargs):
        if candidate == path:
            unlink_attempts.append(candidate)
            if not release.is_set():
                raise PermissionError(13, "file is in use", str(candidate), 32)
        return unlink(candidate, *args, **kwargs)

    monkeypatch.setattr(geospatial, "spectral_anomaly_area", hold_open)
    monkeypatch.setattr(Path, "unlink", simulate_windows_sharing)
    area_url = f"/api/geospatial/rasters/{upload_id}/anomaly-area?threshold=0.01"
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(client.get, area_url)
        try:
            assert opened.wait(10)
            response = client.delete(url)
            assert response.status_code == 409
            assert response.json()["detail"]["error"] == "upload_busy"
            assert client.get(f"{url}/metadata").json() == saved
            assert path.is_file()
            assert unlink_attempts == []
        finally:
            release.set()
        assert request.result(timeout=10).status_code == 200
    assert client.delete(url).status_code == 204
    assert not path.exists()


def test_reserved_deletion_rejects_new_raster_operations(upload, monkeypatch):
    client, _, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    assert client.get(f"{url}/metadata").status_code == 200
    deleting = Event()
    release = Event()
    unlink = Path.unlink

    def hold_deletion(candidate, *args, **kwargs):
        if candidate == path:
            deleting.set()
            assert release.wait(10)
        return unlink(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", hold_deletion)
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(client.delete, url)
        try:
            assert deleting.wait(10)
            assert client.delete(url).status_code == 409
            assert client.get(f"/api/geospatial/rasters/{upload_id}/metadata").status_code == 409
            assert all(item["raster_id"] != upload_id for item in client.get("/api/geospatial/rasters").json()["rasters"])
            assert path.is_file()
        finally:
            release.set()
        assert request.result(timeout=10).status_code == 204
    assert client.get(f"/api/geospatial/rasters/{upload_id}/metadata").status_code == 404
    assert not path.exists()


def test_failed_unlink_is_sanitized_and_preserves_metadata_and_storage(upload, monkeypatch):
    client, _, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    saved = client.get(f"{url}/metadata").json()
    unlink = Path.unlink

    def fail_unlink(candidate, *args, **kwargs):
        if candidate == path:
            raise PermissionError(13, "filesystem sharing failure", str(candidate), 32)
        return unlink(candidate, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_unlink)
        response = client.delete(url)
        assert response.status_code == 503
        assert response.json()["detail"]["error"] == "upload_delete_failed"
        assert path.name not in response.text
        assert path.is_file()
        assert client.get(f"{url}/metadata").json() == saved
        patch.setattr(upload_module, "MAX_STORED_UPLOAD_BYTES", path.stat().st_size)
        with path.open("rb") as source:
            response = client.post("/api/uploads", files={"file": ("another.tif", source, "image/tiff")})
        assert response.status_code == 413
    assert client.delete(url).status_code == 204


def test_raster_error_releases_operation(upload, monkeypatch):
    client, _, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    assert client.get(f"{url}/metadata").status_code == 200

    def fail_read(source, _threshold):
        with open_local_geotiff(source):
            raise RasterioIOError(f"could not read {source}")

    monkeypatch.setattr(geospatial, "spectral_anomaly_area", fail_read)
    response = client.get(f"/api/geospatial/rasters/{upload_id}/anomaly-area?threshold=0.01")
    assert response.status_code == 422
    assert path.name not in response.text
    assert client.delete(url).status_code == 204


def test_validation_exception_resets_state_and_releases_operation(upload, monkeypatch):
    client, service, upload_id, path = upload

    async def fail_validation(*_args):
        raise RuntimeError("validation interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_validate_reserved", fail_validation)
        with pytest.raises(RuntimeError, match="validation interrupted"):
            client.get(f"/api/uploads/{upload_id}/metadata")
    assert service.get(upload_id)["status"] == "uploaded"
    assert client.delete(f"/api/uploads/{upload_id}").status_code == 204
    assert not path.exists()


def test_expiry_preserves_source_while_in_use(upload, monkeypatch):
    _, service, upload_id, path = upload
    with service.use_upload(upload_id):
        monkeypatch.setattr(upload_module, "UPLOAD_TTL_SECONDS", -1)
        service.cleanup_expired()
        assert path.is_file()
        assert service.get(upload_id) is not None
    service.cleanup_expired()
    assert not path.exists()
    assert service.get(upload_id) is None


def test_untrusted_stored_path_is_rejected(upload, monkeypatch):
    client, service, upload_id, path = upload
    url = f"/api/uploads/{upload_id}"
    assert client.get(f"{url}/metadata").status_code == 200
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda candidate: candidate == path or real_is_symlink(candidate))
    assert client.get(f"/api/geospatial/rasters/{upload_id}/metadata").status_code == 404
    assert client.delete(url).status_code == 503
    assert path.is_file()
    assert service.get(upload_id) is not None
