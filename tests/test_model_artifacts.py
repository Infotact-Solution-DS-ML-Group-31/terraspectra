import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

from backend.app.main import app
from backend.app.services.model_service import model_service
from src.ml.model_artifacts import (
    EvaluationEvidence,
    EvaluationMetrics,
    ModelArtifactManifest,
    discover_model_artifacts,
    evaluation_compatibility,
    validate_artifact_path,
)


client = TestClient(app)


def manifest_data(**updates):
    data = {
        "model_id": "fixture-classifier",
        "model_family": "classical",
        "display_name": "Fixture classifier",
        "model_version": "1.0.0",
        "architecture_config": {"kind": "linear"},
        "training_status": "trained_not_validated",
        "training_dataset_id": "synthetic_fixture",
        "dataset_provenance": "Generated test-only samples",
        "crop_species": None,
        "disease_classes": ["class-a", "class-b"],
        "class_mapping": {"0": "class-a", "1": "class-b"},
        "biological_group_counts": None,
        "training_sample_count": 8,
        "evaluation_sample_count": 4,
        "evaluation_protocol": "fixed synthetic holdout",
        "required_spectral_bands": 4,
        "verified_wavelengths_required": None,
        "measurement_units": None,
        "calibration_requirements": None,
        "preprocessing_config": {"steps": ["synthetic normalization"]},
        "artifact_path": "fixture.bin",
        "artifact_checksum_sha256": None,
        "framework": "test",
        "framework_version": "1",
        "evaluation": {
            "dataset_id": "synthetic_fixture",
            "dataset_domain": "generated",
            "protocol": "fixed synthetic holdout",
            "evaluation_sample_count": 4,
            "independent_biological_group_count": None,
            "metrics": {
                "accuracy": 0.75,
                "balanced_accuracy": None,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.75,
                "macro_precision": 0.75,
                "macro_recall": 0.75,
                "macro_f1": 0.75,
                "roc_auc": None,
                "per_class": {},
            },
            "confusion_matrix": [[2, 0], [1, 1]],
            "confusion_matrix_labels": ["class-a", "class-b"],
            "training_curves": None,
        },
        "synthetic_data": True,
        "validation_status": "not_validated",
        "inference_eligible": False,
        "eligibility_rejection_reasons": [],
    }
    data.update(updates)
    return data


def test_manifest_validation_and_unknown_metrics():
    parsed = ModelArtifactManifest.model_validate(manifest_data())
    assert parsed.evaluation.metrics.balanced_accuracy is None
    with pytest.raises(ValueError):
        EvaluationMetrics(accuracy=1.1)
    with pytest.raises(ValueError):
        EvaluationEvidence(
            confusion_matrix=[[1, 0], [0, 1]],
            confusion_matrix_labels=["only-one"],
        )
    with pytest.raises(ValueError):
        ModelArtifactManifest.model_validate({**manifest_data(), "unexpected": True})


def test_registry_discovery_and_verified_artifact(tmp_path, monkeypatch):
    import src.ml.model_artifacts as artifacts

    model_root = tmp_path / "models"
    manifest_root = model_root / "manifests"
    artifact_root = model_root / "artifacts"
    manifest_root.mkdir(parents=True)
    artifact_root.mkdir()
    monkeypatch.setattr(artifacts, "MODEL_ROOT", model_root)
    monkeypatch.setattr(artifacts, "ARTIFACT_ROOT", artifact_root)
    content = b"trusted synthetic test bytes"
    (artifact_root / "fixture.bin").write_bytes(content)
    data = manifest_data(artifact_checksum_sha256=hashlib.sha256(content).hexdigest())
    (manifest_root / "fixture.json").write_text(json.dumps(data), encoding="utf-8")

    entries, errors = discover_model_artifacts(manifest_root)
    assert errors == []
    assert entries[0]["artifact_availability"] == "verified"
    assert entries[0]["artifact_checksum_status"] == "verified"
    assert entries[0]["inference_eligible"] is False
    assert any("Synthetic-data" in reason for reason in entries[0]["eligibility_rejection_reasons"])


def test_discovery_duplicate_missing_checksum_and_unsafe_paths(tmp_path, monkeypatch):
    import src.ml.model_artifacts as artifacts

    model_root = tmp_path / "models"
    manifest_root = model_root / "manifests"
    artifact_root = model_root / "artifacts"
    manifest_root.mkdir(parents=True)
    artifact_root.mkdir()
    monkeypatch.setattr(artifacts, "MODEL_ROOT", model_root)
    monkeypatch.setattr(artifacts, "ARTIFACT_ROOT", artifact_root)

    (manifest_root / "a.json").write_text(json.dumps(manifest_data()), encoding="utf-8")
    (manifest_root / "b.json").write_text(json.dumps(manifest_data()), encoding="utf-8")
    (manifest_root / "missing.json").write_text(json.dumps(
        manifest_data(model_id="missing-artifact", artifact_path="missing.bin")
    ), encoding="utf-8")
    (manifest_root / "unsafe.json").write_text(json.dumps(
        manifest_data(model_id="unsafe-path", artifact_path="../outside.bin")
    ), encoding="utf-8")

    entries, errors = discover_model_artifacts(manifest_root)
    assert any(item["model_id"] == "missing-artifact" and item["artifact_availability"] == "unavailable" for item in entries)
    assert not any(item["model_id"] == "fixture-classifier" for item in entries)
    assert any("Duplicate model ID/version" in item["error"] for item in errors)
    assert any("traversal" in item["error"] for item in errors)
    with pytest.raises(ValueError):
        validate_artifact_path("C:/outside.bin")


def test_checksum_mismatch_is_invalid_and_never_eligible(tmp_path, monkeypatch):
    import src.ml.model_artifacts as artifacts

    model_root = tmp_path / "models"
    manifest_root = model_root / "manifests"
    artifact_root = model_root / "artifacts"
    manifest_root.mkdir(parents=True)
    artifact_root.mkdir()
    monkeypatch.setattr(artifacts, "MODEL_ROOT", model_root)
    monkeypatch.setattr(artifacts, "ARTIFACT_ROOT", artifact_root)
    (artifact_root / "fixture.bin").write_bytes(b"changed")
    (manifest_root / "fixture.json").write_text(json.dumps(
        manifest_data(artifact_checksum_sha256="0" * 64)
    ), encoding="utf-8")
    entries, _ = discover_model_artifacts(manifest_root)
    assert entries[0]["availability_status"] == "invalid_artifact"
    assert entries[0]["inference_eligible"] is False


def test_metrics_are_derived_from_synthetic_predictions_and_marked_synthetic():
    actual = [0, 0, 1, 1]
    predicted = [0, 1, 1, 1]
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, average="macro"),
        "recall": recall_score(actual, predicted, average="macro"),
        "f1": f1_score(actual, predicted, average="macro"),
    }
    matrix = confusion_matrix(actual, predicted).tolist()
    fixture = ModelArtifactManifest.model_validate(manifest_data(
        evaluation={
            "dataset_id": "synthetic_fixture",
            "dataset_domain": "generated",
            "protocol": "fixed synthetic holdout",
            "evaluation_sample_count": len(actual),
            "independent_biological_group_count": None,
            "metrics": {**metrics, "per_class": {}},
            "confusion_matrix": matrix,
            "confusion_matrix_labels": ["class-a", "class-b"],
            "training_curves": {"loss": [0.8, 0.4]},
        },
        synthetic_data=True,
    ))
    assert fixture.synthetic_data is True
    assert fixture.evaluation.metrics.accuracy == 0.75
    assert fixture.evaluation.confusion_matrix == [[1, 1], [0, 2]]


def test_evaluation_comparison_requires_matching_provenance():
    one = manifest_data()
    two = manifest_data()
    assert evaluation_compatibility(one, two) == (False, "task definitions are missing")
    one.update({
        "task_definition": "two-class task",
        "crop_species": "Solanum lycopersicum",
        "evaluation_protocol": "plant-grouped holdout",
    })
    two.update(one)
    assert evaluation_compatibility(one, two) == (True, None)
    two["evaluation"]["metrics"] = {"accuracy": None}
    assert evaluation_compatibility(one, two) == (False, "recorded evaluation metrics are missing")
    two.update(one)
    two["class_mapping"] = {"0": "different", "1": "class-b"}
    assert evaluation_compatibility(one, two) == (False, "class mappings differ")


def test_model_artifact_paths_reject_posix_and_windows_escape_forms():
    for path in ("../outside.bin", r"..\outside.bin", "C:\\outside.bin", r"\\server\share\outside.bin"):
        with pytest.raises(ValueError):
            validate_artifact_path(path)


def test_model_api_typed_responses_and_synthetic_metrics_are_not_promoted(monkeypatch):
    monkeypatch.setattr(model_service, "manifest_root", Path("data/processed/models/manifests"))
    listed = client.get("/api/models")
    assert listed.status_code == 200
    assert len(listed.json()) >= 7
    status = client.get("/api/models/status")
    assert status.status_code == 200
    assert status.json()["scientific_inference_available"] is False
    assert status.json()["model_family_count"] >= 7
    evaluation = client.get("/api/models/compact-3d-cnn/evaluation")
    assert evaluation.status_code == 200
    assert evaluation.json()["metrics"] is None
    assert evaluation.json()["synthetic_metrics_are_not_reported"] is True
    detail = client.get("/api/models/compact-3d-cnn")
    assert detail.status_code == 200
    assert detail.json()["inference_eligible"] is False
    blocked = client.post(
        "/api/inference/predict",
        json={"model_id": "compact-3d-cnn", "upload_id": "f" * 32},
    )
    assert blocked.status_code == 503


def test_model_api_returns_structured_synthetic_evaluation_provenance(monkeypatch):
    model = ModelArtifactManifest.model_validate(manifest_data()).model_dump(mode="json")
    model.update({
        "architecture_type": "classical",
        "availability_status": "artifact_available",
        "artifact_availability": "verified",
        "artifact_checksum_status": "verified",
        "evaluation_status": "evaluated",
        "inference_eligible": False,
        "eligibility_rejection_reasons": ["Synthetic fixture cannot be used for prediction."],
        "limitations": [],
    })
    evaluation = {
        "model_id": "fixture-classifier",
        "model_version": "1.0.0",
        "evaluation_status": "evaluated",
        "metrics": {"accuracy": 0.75, "precision": 0.75, "recall": 0.75, "f1": 0.75},
        "confusion_matrix": [[2, 0], [1, 1]],
        "confusion_matrix_labels": ["class-a", "class-b"],
        "evaluation_sample_count": 4,
        "independent_biological_group_count": None,
        "dataset_id": "synthetic_fixture",
        "dataset_domain": "generated",
        "protocol": "fixed synthetic holdout",
        "training_curves": {"loss": [0.8, 0.4]},
        "reason": "Synthetic fixture metrics describe software behavior only.",
        "synthetic_metrics_are_not_reported": True,
        "comparison_compatible": False,
    }
    monkeypatch.setattr(model_service, "list_models", lambda: [model])
    monkeypatch.setattr(model_service, "get_model", lambda model_id, version=None: model if model_id == model["model_id"] else None)
    monkeypatch.setattr(model_service, "get_evaluation", lambda model_id, version=None: evaluation if model_id == model["model_id"] else None)

    detail = client.get("/api/models/fixture-classifier?version=1.0.0")
    evidence = client.get("/api/models/fixture-classifier/evaluation?version=1.0.0")
    assert detail.status_code == 200
    assert evidence.status_code == 200
    assert evidence.json()["dataset_id"] == "synthetic_fixture"
    assert evidence.json()["protocol"] == "fixed synthetic holdout"
    assert evidence.json()["synthetic_metrics_are_not_reported"] is True
    assert evidence.json()["metrics"]["accuracy"] == 0.75
    assert detail.json()["inference_eligible"] is False
