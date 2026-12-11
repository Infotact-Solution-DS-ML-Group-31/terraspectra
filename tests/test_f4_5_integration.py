from io import BytesIO

import numpy as np
import h5py
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.upload_service import upload_service


client = TestClient(app)


def test_model_registry_endpoints():
    listed = client.get("/api/models")
    assert listed.status_code == 200
    models = listed.json()
    ids = {model["model_id"] for model in models}
    assert {
        "dummy-classifier",
        "logistic-regression",
        "rbf-svm",
        "random-forest",
        "compact-3d-cnn",
        "compact-vit",
        "hybrid-3d-cnn-vit",
    } <= ids

    status = client.get("/api/models/status")
    assert status.status_code == 200
    assert status.json()["eligible_trained_model_count"] == 0
    assert status.json()["scientific_inference_available"] is False

    evaluation = client.get("/api/models/compact-3d-cnn/evaluation")
    assert evaluation.status_code == 200
    assert evaluation.json()["metrics"] is None


def test_valid_npz_upload_validation_and_cleanup():
    cube = np.ones((8, 8, 12), dtype=np.float32)
    wavelengths = np.linspace(400, 1000, 12)
    from pathlib import Path
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "small.npz"
        np.savez(path, arr_0=cube, wavelengths_nm=wavelengths)
        with path.open("rb") as handle:
            response = client.post(
                "/api/uploads",
                files={"file": ("small.npz", handle, "application/octet-stream")},
            )
    assert response.status_code == 202
    record = response.json()
    upload_id = record["upload_id"]

    validation = client.get(f"/api/uploads/{upload_id}/validation")
    assert validation.status_code == 200
    body = validation.json()
    assert body["status"] == "validated"

    metadata = client.get(f"/api/uploads/{upload_id}/metadata")
    assert metadata.status_code == 200

    deleted = client.delete(f"/api/uploads/{upload_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/uploads/{upload_id}").status_code == 404


def test_upload_rejects_unsupported_and_mislabeled_formats():
    unsupported = client.post(
        "/api/uploads",
        files={"file": ("cube.tif", b"placeholder", "application/octet-stream")},
    )
    assert unsupported.status_code == 415

    mislabeled = client.post(
        "/api/uploads",
        files={"file": ("cube.npz", b"not a zip", "application/octet-stream")},
    )
    assert mislabeled.status_code == 415


def test_request_body_limit_rejects_before_multipart_parsing():
    response = client.post(
        "/api/uploads",
        headers={"content-length": str(256 * 1024 * 1024 + 1)},
        content=b"",
    )
    assert response.status_code == 413
    assert response.json()["detail"]["error"] == "request_too_large"


def test_hdf5_declared_dimensions_rejected_before_full_load(tmp_path):
    path = tmp_path / "oversized.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "hyperspectral_cube",
            shape=(4096, 4096, 204),
            dtype=np.float64,
        )

    with path.open("rb") as handle:
        response = client.post(
            "/api/uploads",
            files={"file": ("oversized.h5", handle, "application/octet-stream")},
        )
    assert response.status_code == 202
    upload_id = response.json()["upload_id"]
    validation = client.get(f"/api/uploads/{upload_id}/validation")
    assert validation.status_code == 200
    assert validation.json()["status"] == "rejected"
    assert "estimated uncompressed array size" in str(validation.json()["validation"]["errors"]).lower()
    assert client.delete(f"/api/uploads/{upload_id}").status_code == 204
    assert client.get("/api/uploads/../outside").status_code == 404
    assert client.delete("/api/uploads/../outside").status_code == 404
    assert client.get("/api/uploads/missing/metadata").status_code == 404


def test_inference_never_returns_predictions():
    response = client.post(
        "/api/inference/predict",
        json={"model_id": "compact-3d-cnn", "upload_id": "f" * 32},
    )
    assert response.status_code == 503
    assert "model_unavailable" in response.text

    unknown = client.post(
        "/api/inference/predict",
        json={"model_id": "unknown", "upload_id": "f" * 32},
    )
    assert unknown.status_code == 404


def test_unvalidated_real_checkpoint_state_is_not_publicly_eligible(monkeypatch):
    from backend.app.api import inference

    monkeypatch.setattr(
        inference.model_service,
        "get_model",
        lambda model_id, version=None: {
            "model_id": model_id,
            "availability_status": "trained_not_validated",
        },
    )
    response = client.post(
        "/api/inference/predict",
        json={"model_id": "pending-model", "upload_id": "f" * 32},
    )
    assert response.status_code == 503
    assert "model_unavailable" in response.text
