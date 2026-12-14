import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import pytest
import sklearn
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.svm import SVC
from fastapi.testclient import TestClient

from backend.app.schemas.inference import PredictionResult
from backend.app.main import app
from backend.app.services.inference_service import InferenceExecutionService
from backend.app.services.model_service import model_service
from backend.app.services.prediction_result_store import PredictionResultStore, ResultStoreError
from backend.app.services.upload_service import UploadService
from src.data.ingestion.base import LoadedCube
from src.data.ingestion.base import canonical_array_sha256
from src.data.ingestion.metadata import StandardDatasetMetadata
from src.ml.deep_learning.checkpoints import save_checkpoint
from src.ml.deep_learning.cnn3d import Compact3DCNN
from src.ml.deep_learning.config import CNN3DConfig
from src.ml.inference_runtime import (
    InferenceRuntime,
    InferenceRuntimeError,
    RuntimePolicy,
    export_safe_classical_artifact,
)
from src.ml.model_artifacts import ModelArtifactManifest
from src.ml.train_baseline import build_model_pipelines


def _cube(values: np.ndarray, *, wavelengths: np.ndarray | None = None) -> LoadedCube:
    data = np.asarray(values, dtype=np.float32)
    metadata = StandardDatasetMetadata(
        dataset_id="synthetic-fixture",
        file_format="npz",
        original_file_path="synthetic-fixture.npz",
        array_dimensions=list(data.shape),
        spectral_band_count=data.shape[2],
        spectral_axis=2,
        spectral_axis_source="explicit",
        wavelength_available=wavelengths is not None,
        wavelength_units="nm" if wavelengths is not None else None,
        sensor_id="synthetic-sensor",
        calibration_status="synthetic-reflectance",
        measurement_units="reflectance",
        is_synthetic=True,
    )
    return LoadedCube(
        data=data,
        original_shape=data.shape,
        spectral_axis=2,
        band_indices=np.arange(data.shape[2]),
        wavelengths=wavelengths,
        metadata=metadata,
    )


def _model_dirs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "models"
    manifests = root / "manifests"
    artifacts = root / "artifacts"
    trust = root / "trust" / "registrations.json"
    manifests.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    trust.parent.mkdir(parents=True)
    return root, manifests, artifacts, trust


def _write_manifest_and_registration(
    *,
    root: Path,
    manifests: Path,
    artifact_path: Path,
    trust_path: Path,
    data: dict,
) -> ModelArtifactManifest:
    data["artifact_checksum_sha256"] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    parsed = ModelArtifactManifest.model_validate(data)
    manifest_path = manifests / f"{parsed.model_id}-{parsed.model_version}.json"
    encoded_manifest = json.dumps(parsed.model_dump(mode="json"), sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(encoded_manifest)
    evaluation_bytes = json.dumps(
        parsed.evaluation.model_dump(mode="json") if parsed.evaluation else None,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    evidence = {
        "schema_version": "1.0",
        "model_id": parsed.model_id,
        "model_version": parsed.model_version,
        "manifest_sha256": hashlib.sha256(encoded_manifest).hexdigest(),
        "artifact_sha256": parsed.artifact_checksum_sha256,
        "evaluation_sha256": hashlib.sha256(evaluation_bytes).hexdigest(),
        "decision": "approved",
        "registered_by": "test-packager",
        "independently_reviewed_by": "test-reviewer",
        "review_id": "test-review-001",
    }
    evidence_path = root / "promotion_evidence" / f"{parsed.model_id}-{parsed.model_version}.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    encoded_evidence = json.dumps(evidence, sort_keys=True).encode("utf-8")
    evidence_path.write_bytes(encoded_evidence)
    trust_path.write_text(
        json.dumps({
            "registrations": [{
                "model_id": parsed.model_id,
                "model_version": parsed.model_version,
                "manifest_sha256": hashlib.sha256(encoded_manifest).hexdigest(),
                "artifact_sha256": parsed.artifact_checksum_sha256,
                "promotion_evidence_path": evidence_path.relative_to(root / "promotion_evidence").as_posix(),
                "promotion_evidence_sha256": hashlib.sha256(encoded_evidence).hexdigest(),
                "status": "approved",
                "purpose": "internal_software_test",
                "registered_by": "test-packager",
                "independently_reviewed_by": "test-reviewer",
                "review_id": "test-review-001",
            }]
        }),
        encoding="utf-8",
    )
    return parsed


def _internal_runtime(root: Path, manifests: Path, artifacts: Path, trust: Path) -> InferenceRuntime:
    return InferenceRuntime(
        manifest_root=manifests,
        artifact_root=artifacts,
        trust_registry_path=trust,
        model_root=root,
        policy=RuntimePolicy(internal_software_test=True, allow_synthetic_artifacts=True),
    )


def _classical_manifest(
    artifact: Path,
    estimator,
    evaluation: dict,
    *,
    training_sample_count: int,
) -> dict:
    return {
        "model_id": "synthetic-logistic",
        "model_family": "logistic_regression",
        "display_name": "Synthetic logistic software fixture",
        "model_version": "1.0.0",
        "training_status": "synthetic_smoke_test_only",
        "training_dataset_id": "generated-2-class-v1",
        "dataset_provenance": "Deterministic software-only Gaussian fixture.",
        "crop_species": None,
        "task_definition": "Synthetic two-class software smoke test",
        "disease_classes": [str(label) for label in estimator.named_steps["model"].classes_],
        "class_mapping": {
            str(label): str(label) for label in estimator.named_steps["model"].classes_
        },
        "training_sample_count": training_sample_count,
        "evaluation_sample_count": evaluation.get("evaluation_sample_count"),
        "evaluation_protocol": "fixed synthetic holdout",
        "required_spectral_bands": 6,
        "verified_wavelengths_required": False,
        "measurement_units": "reflectance",
        "calibration_requirements": ["synthetic-reflectance"],
        "sensor_id": "synthetic-sensor",
        "input_representation": "mean_spectrum_v1",
        "artifact_format": "safe-classical-json-v1",
        "preprocessing_config": {
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "fitted_standard_scaler",
        },
        "artifact_path": artifact.name,
        "framework": "scikit-learn",
        "framework_version": sklearn.__version__,
        "evaluation": evaluation,
        "synthetic_data": True,
        "validation_status": "software_only",
        "inference_eligible": False,
    }


def test_synthetic_train_evaluate_infer_and_retrieve_without_deserialization(tmp_path):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    rng = np.random.default_rng(20260610)
    class_zero = rng.normal(-1.0, 0.25, size=(24, 6))
    class_one = rng.normal(1.0, 0.25, size=(24, 6))
    features = np.vstack((class_zero, class_one))
    labels = np.asarray(["class-a"] * len(class_zero) + ["class-b"] * len(class_one))
    train_x, test_x = np.vstack((features[:16], features[24:40])), np.vstack((features[16:24], features[40:]))
    train_y, test_y = np.concatenate((labels[:16], labels[24:40])), np.concatenate((labels[16:24], labels[40:]))
    pipeline = build_model_pipelines(seed=13)["logistic_regression"]
    pipeline.fit(train_x, train_y)
    predictions = pipeline.predict(test_x)
    evaluation = {
        "dataset_id": "generated-2-class-v1",
        "dataset_domain": "synthetic-software-only",
        "protocol": "fixed synthetic holdout",
        "evaluation_sample_count": int(len(test_y)),
        "independent_biological_group_count": None,
        "metrics": {
            "accuracy": float(accuracy_score(test_y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, predictions)),
            "f1": float(f1_score(test_y, predictions, average="macro")),
        },
        "confusion_matrix": confusion_matrix(test_y, predictions, labels=["class-a", "class-b"]).tolist(),
        "confusion_matrix_labels": ["class-a", "class-b"],
    }
    artifact = artifacts / "synthetic-logistic.json"
    artifact_checksum = export_safe_classical_artifact(pipeline, "logistic_regression", artifact)
    manifest_data = _classical_manifest(
        artifact, pipeline, evaluation, training_sample_count=len(train_y),
    )
    manifest = _write_manifest_and_registration(
        root=root,
        manifests=manifests,
        artifact_path=artifact,
        trust_path=trust,
        data=manifest_data,
    )
    assert artifact_checksum == manifest.artifact_checksum_sha256
    test_cube = np.broadcast_to(test_x[0], (4, 4, 6)).copy()
    cube = _cube(test_cube)
    runtime = _internal_runtime(root, manifests, artifacts, trust)
    store = PredictionResultStore(tmp_path / "results")
    service = InferenceExecutionService(runtime=runtime, result_store=store)
    result = service.execute_loaded_cube(
        model_id=manifest.model_id,
        model_version=manifest.model_version,
        cube=cube,
        input_reference="catalog:synthetic-fixture",
        input_content_sha256=canonical_array_sha256(cube.data),
    )
    assert result.predicted_class == str(pipeline.predict(test_x[:1])[0])
    assert result.synthetic_data is True
    assert result.validation_status == "software_only"
    assert result.scores is not None
    assert result.score_type == "uncalibrated_class_probabilities"
    assert any("not an agricultural disease prediction" in warning for warning in result.warnings)
    assert store.get(result.result_id) == result
    assert service.get_public_result(result.result_id) is None


@pytest.mark.parametrize(
    ("pipeline_key", "family", "score_type"),
    [
        ("dummy", "dummy_classifier", None),
        ("logistic_regression", "logistic_regression", "uncalibrated_class_probabilities"),
        ("svm_rbf", "rbf_svm", "decision_scores"),
        ("random_forest", "random_forest", "uncalibrated_class_probabilities"),
    ],
)
def test_safe_export_supports_existing_classical_families(
    tmp_path, pipeline_key, family, score_type,
):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    rng = np.random.default_rng(42)
    x = np.vstack((rng.normal(-1, 0.3, (12, 4)), rng.normal(1, 0.3, (12, 4))))
    y = np.asarray(["class-a"] * 12 + ["class-b"] * 12)
    pipeline = build_model_pipelines(seed=11)[pipeline_key].fit(x, y)
    artifact = artifacts / f"{pipeline_key}.json"
    export_safe_classical_artifact(pipeline, family, artifact)
    data = _classical_manifest(
        artifact, pipeline, {}, training_sample_count=len(y),
    )
    data.update(
        model_id=f"synthetic-{pipeline_key}",
        model_version="1.0.0",
        model_family=family,
        required_spectral_bands=4,
        disease_classes=["class-a", "class-b"],
        class_mapping={"class-a": "class-a", "class-b": "class-b"},
        artifact_path=artifact.name,
    )
    manifest = _write_manifest_and_registration(
        root=root,
        manifests=manifests,
        artifact_path=artifact,
        trust_path=trust,
        data=data,
    )
    runtime = _internal_runtime(root, manifests, artifacts, trust)
    cube = _cube(np.broadcast_to(x[0], (4, 4, 4)).copy())
    prediction = runtime.predict(
        model_id=manifest.model_id,
        model_version=manifest.model_version,
        cube=cube,
    )
    assert prediction.predicted_class == str(pipeline.predict(x[:1])[0])
    assert prediction.score_type == score_type


def test_untrusted_checksum_and_non_independent_promotion_are_rejected(tmp_path):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    rng = np.random.default_rng(17)
    x = np.vstack((rng.normal(-1, 0.2, (12, 4)), rng.normal(1, 0.2, (12, 4))))
    y = np.asarray(["a"] * 12 + ["b"] * 12)
    pipeline = build_model_pipelines(seed=9)["logistic_regression"].fit(x, y)
    artifact = artifacts / "model.json"
    export_safe_classical_artifact(pipeline, "logistic_regression", artifact)
    data = _classical_manifest(artifact, pipeline, {
        "dataset_id": "synthetic",
        "dataset_domain": "generated",
        "protocol": "synthetic holdout",
        "evaluation_sample_count": 2,
        "metrics": {"accuracy": 0.5},
        "confusion_matrix": [[1, 0], [1, 0]],
        "confusion_matrix_labels": ["a", "b"],
    }, training_sample_count=len(y))
    data.update(
        model_id="synthetic-untrusted",
        model_version="1",
        required_spectral_bands=4,
        disease_classes=["a", "b"],
        class_mapping={"a": "a", "b": "b"},
    )
    manifest = _write_manifest_and_registration(
        root=root, manifests=manifests, artifact_path=artifact, trust_path=trust, data=data,
    )
    raw = json.loads(trust.read_text(encoding="utf-8"))
    raw["registrations"][0]["independently_reviewed_by"] = "test-packager"
    trust.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(InferenceRuntimeError, match="independent reviewer"):
        _internal_runtime(root, manifests, artifacts, trust).predict(
            model_id=manifest.model_id, model_version=manifest.model_version,
            cube=_cube(np.ones((4, 4, 4))),
        )
    raw["registrations"][0]["independently_reviewed_by"] = "test-reviewer"
    trust.write_text(json.dumps(raw), encoding="utf-8")
    artifact.write_text("{}", encoding="utf-8")
    with pytest.raises(InferenceRuntimeError, match="checksum"):
        _internal_runtime(root, manifests, artifacts, trust).predict(
            model_id=manifest.model_id, model_version=manifest.model_version,
            cube=_cube(np.ones((4, 4, 4))),
        )


def test_pickled_model_payload_and_unsafe_artifact_path_are_never_loaded(tmp_path):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    rng = np.random.default_rng(16)
    x = np.vstack((rng.normal(-1, 0.2, (12, 4)), rng.normal(1, 0.2, (12, 4))))
    y = np.asarray(["a"] * 12 + ["b"] * 12)
    pipeline = build_model_pipelines(seed=4)["logistic_regression"].fit(x, y)
    pickle_artifact = artifacts / "payload.json"
    pickle_artifact.write_bytes(b"\x80\x04}\x94.")
    pickle_manifest = _classical_manifest(
        pickle_artifact, pipeline, {}, training_sample_count=len(y),
    )
    pickle_manifest.update(
        model_id="synthetic-pickle-payload",
        model_version="1",
        required_spectral_bands=4,
        disease_classes=["a", "b"],
        class_mapping={"a": "a", "b": "b"},
    )
    manifest = _write_manifest_and_registration(
        root=root,
        manifests=manifests,
        artifact_path=pickle_artifact,
        trust_path=trust,
        data=pickle_manifest,
    )
    with pytest.raises(InferenceRuntimeError, match="valid JSON") as error:
        _internal_runtime(root, manifests, artifacts, trust).predict(
            model_id=manifest.model_id,
            model_version=manifest.model_version,
            cube=_cube(np.ones((4, 4, 4))),
        )
    assert error.value.code == "invalid_artifact"

    unsafe_data = _classical_manifest(
        pickle_artifact, pipeline, {}, training_sample_count=len(y),
    )
    unsafe_data.update(
        model_id="synthetic-path-traversal",
        model_version="1",
        required_spectral_bands=4,
        disease_classes=["a", "b"],
        class_mapping={"a": "a", "b": "b"},
        artifact_path="../outside.json",
    )
    unsafe_manifest = _write_manifest_and_registration(
        root=root,
        manifests=manifests,
        artifact_path=pickle_artifact,
        trust_path=trust,
        data=unsafe_data,
    )
    with pytest.raises(InferenceRuntimeError, match="unsafe"):
        _internal_runtime(root, manifests, artifacts, trust).predict(
            model_id=unsafe_manifest.model_id,
            model_version=unsafe_manifest.model_version,
            cube=_cube(np.ones((4, 4, 4))),
        )


def test_spectral_units_calibration_and_roi_requirements_are_enforced(tmp_path):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    rng = np.random.default_rng(8)
    x = np.vstack((rng.normal(-1, 0.2, (12, 4)), rng.normal(1, 0.2, (12, 4))))
    y = np.asarray(["a"] * 12 + ["b"] * 12)
    pipeline = build_model_pipelines(seed=3)["logistic_regression"].fit(x, y)
    artifact = artifacts / "model.json"
    export_safe_classical_artifact(pipeline, "logistic_regression", artifact)
    data = _classical_manifest(artifact, pipeline, {}, training_sample_count=len(y))
    data.update(
        model_id="synthetic-compatible",
        model_version="1",
        required_spectral_bands=4,
        disease_classes=["a", "b"],
        class_mapping={"a": "a", "b": "b"},
        verified_wavelengths_required=True,
        required_wavelengths_nm=[500.0, 600.0, 700.0, 800.0],
        wavelength_tolerance_nm=0.1,
        calibration_requirements=["certified-reflectance"],
        roi_required=True,
        preprocessing_config={
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "fitted_standard_scaler",
            "roi_mask_strategy": "pixel_subset_mean_v1",
        },
    )
    manifest = _write_manifest_and_registration(
        root=root, manifests=manifests, artifact_path=artifact, trust_path=trust, data=data,
    )
    runtime = _internal_runtime(root, manifests, artifacts, trust)
    bad_cube = _cube(np.ones((4, 4, 4)))
    with pytest.raises(InferenceRuntimeError, match="wavelength"):
        runtime.predict(
            model_id=manifest.model_id, model_version=manifest.model_version,
            cube=bad_cube,
        )
    good_cube = _cube(
        np.ones((4, 4, 4)),
        wavelengths=np.asarray([500.0, 600.0, 700.0, 800.0]),
    )
    good_cube.metadata.calibration_status = "certified-reflectance"
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    runtime.predict(
        model_id=manifest.model_id, model_version=manifest.model_version,
        cube=good_cube, roi_mask=mask,
    )


def test_pytorch_checkpoint_runs_bounded_internal_inference(tmp_path):
    root, manifests, artifacts, trust = _model_dirs(tmp_path)
    config = CNN3DConfig(
        spectral_bands=4, num_classes=2, embedding_dim=4,
        base_channels=2, dropout=0.0,
    )
    model = Compact3DCNN(config)
    generator = torch.Generator().manual_seed(60610)
    train_x = torch.randn(2, 1, 4, 4, 4, generator=generator)
    train_y = torch.tensor([0, 1])
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(model(train_x), train_y).backward()
    optimizer.step()
    model.eval()
    evaluation_x = torch.randn(4, 1, 4, 4, 4, generator=generator)
    evaluation_y = np.asarray([0, 1, 0, 1])
    with torch.inference_mode():
        evaluation_predictions = model(evaluation_x).argmax(dim=1).cpu().numpy()
    evaluation = {
        "dataset_id": "generated-patches",
        "dataset_domain": "synthetic-software-only",
        "protocol": "fixed synthetic patch holdout",
        "evaluation_sample_count": 4,
        "independent_biological_group_count": None,
        "metrics": {
            "accuracy": float(accuracy_score(evaluation_y, evaluation_predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(evaluation_y, evaluation_predictions)),
            "f1": float(f1_score(evaluation_y, evaluation_predictions, average="macro")),
        },
        "confusion_matrix": confusion_matrix(evaluation_y, evaluation_predictions, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": ["class-a", "class-b"],
    }
    artifact = artifacts / "synthetic-cnn.pt"
    saved = save_checkpoint(
        artifact,
        model=model,
        metadata={
            "architecture": "compact_3d_cnn",
            "spectral_bands": 4,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
        },
    )
    data = {
        "model_id": "synthetic-cnn",
        "model_family": "3d_cnn",
        "display_name": "Synthetic CNN software fixture",
        "model_version": "1.0.0",
        "architecture_config": {
            "type": "compact_3d_cnn",
            "config": {
                "spectral_bands": 4, "num_classes": 2, "embedding_dim": 4,
                "base_channels": 2, "dropout": 0.0,
            },
        },
        "training_status": "synthetic_smoke_test_only",
        "training_dataset_id": "generated-patches",
        "dataset_provenance": "Deterministic software-only patches.",
        "task_definition": "Synthetic two-class software smoke test",
        "disease_classes": ["class-a", "class-b"],
        "class_mapping": {"0": "class-a", "1": "class-b"},
        "training_sample_count": 2,
        "evaluation_sample_count": 4,
        "evaluation_protocol": "fixed synthetic patch holdout",
        "required_spectral_bands": 4,
        "input_representation": "spectral_spatial_patch_v1",
        "artifact_format": "torch-state-dict-v1",
        "preprocessing_config": {
            "patch_shape": [4, 4],
            "batch_size": 2,
            "prediction_aggregation": "mean_patch_logits_v1",
            "normalization": {"method": "identity"},
        },
        "artifact_path": artifact.name,
        "artifact_checksum_sha256": saved["artifact_checksum_sha256"],
        "framework": "pytorch",
        "framework_version": torch.__version__,
        "evaluation": evaluation,
        "synthetic_data": True,
        "validation_status": "software_only",
        "inference_eligible": False,
    }
    manifest = _write_manifest_and_registration(
        root=root, manifests=manifests, artifact_path=artifact, trust_path=trust, data=data,
    )
    runtime = _internal_runtime(root, manifests, artifacts, trust)
    prediction = runtime.predict(
        model_id=manifest.model_id,
        model_version=manifest.model_version,
        cube=_cube(np.ones((8, 8, 4), dtype=np.float32)),
    )
    assert prediction.processed_sample_count == 4
    assert prediction.score_type == "uncalibrated_class_probabilities"
    assert prediction.scores is not None
    assert sum(prediction.scores.values()) == pytest.approx(1.0)


def test_result_store_rejects_corruption_and_capacity_overflow(tmp_path):
    store = PredictionResultStore(tmp_path / "results", max_results=1)
    result = PredictionResult(
        result_id="1" * 32,
        model_id="fixture",
        model_version="1.0.0",
        artifact_checksum_sha256="a" * 64,
        manifest_sha256="b" * 64,
        promotion_review_id="review-001",
        training_dataset_id="synthetic",
        input_reference="catalog:fixture",
        input_shape=[2, 2, 2],
        spectral_bands=2,
        verified_wavelengths=False,
        calibration_status="unknown",
        predicted_class="class-a",
        processed_sample_count=1,
        preprocessing_config={},
        inference_duration_ms=0,
        synthetic_data=True,
        validation_status="software_only",
        created_at=datetime(2026, 6, 10, tzinfo=timezone.utc),
    )
    store.save(result)
    assert store.get(result.result_id) == result
    second = result.model_copy(update={"result_id": "2" * 32})
    with pytest.raises(ResultStoreError, match="capacity"):
        store.save(second)
    (tmp_path / "results" / f"{result.result_id}.json").write_text("{", encoding="utf-8")
    with pytest.raises(ResultStoreError, match="corrupted"):
        store.get(result.result_id)


def test_public_api_remains_disabled_even_for_claimed_eligible_model(monkeypatch):
    client = TestClient(app)
    monkeypatch.setattr(
        model_service,
        "get_model",
        lambda model_id, version=None: {
            "model_id": model_id,
            "model_version": version or "1.0.0",
            "availability_status": "evaluated_on_real_data",
            "inference_eligible": True,
            "synthetic_data": False,
            "eligibility_rejection_reasons": [],
        },
    )
    response = client.post(
        "/api/inference/predict",
        json={"model_id": "claimed-eligible", "catalog_dataset_id": "2436"},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "model_unavailable"
    missing_result = client.get("/api/inference/results/" + "f" * 32)
    assert missing_result.status_code == 404


def test_predict_request_requires_exactly_one_validated_reference():
    from pydantic import ValidationError

    from backend.app.schemas.inference import PredictRequest

    with pytest.raises(ValidationError):
        PredictRequest(model_id="model")
    with pytest.raises(ValidationError):
        PredictRequest(
            model_id="model",
            upload_id="a" * 32,
            catalog_dataset_id="2436",
        )
    with pytest.raises(ValidationError):
        PredictRequest(
            model_id="model",
            catalog_dataset_id="../outside",
        )


def test_upload_resolution_requires_validated_server_id_and_unchanged_content(tmp_path, monkeypatch):
    import backend.app.services.upload_service as upload_module

    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(upload_module, "UPLOAD_DIR", upload_root)
    service = UploadService()
    upload_id = "a" * 32
    content = b"validated server-side upload"
    path = upload_root / f"{upload_id}.npz"
    path.write_bytes(content)
    service._records[upload_id] = {
        "upload_id": upload_id,
        "stored_filename": path.name,
        "status": "validated",
        "created_at": time.time(),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    record, resolved = service.resolve_validated_upload(upload_id)
    assert record["upload_id"] == upload_id
    assert resolved == path.resolve()
    service._records[upload_id]["status"] = "uploaded"
    assert service.resolve_validated_upload(upload_id) is None
    service._records[upload_id]["status"] = "validated"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        service.resolve_validated_upload(upload_id)

# ============================================================
# Safe classical JSON v2 end-to-end runtime verification
# ============================================================

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.preprocessing import FunctionTransformer

from src.ml.optimize_viniot_classical import snv_transform

from src.ml.classical_model_v2 import (
    export_safe_classical_artifact_v2,
)

def _build_v2_runtime_fixture(
    tmp_path,
    family="logistic_regression",
    allow_roi=False,
    framework_version=None,
):

    root, manifests, artifacts, trust = _model_dirs(
        tmp_path
    )

    rng = np.random.default_rng(42)

    X_train = rng.normal(
        0.5, 0.2, size=(120, 16)
    )

    y_train = np.repeat(
        ["class-a", "class-b", "class-c"],
        40,
    )

    if family == "logistic_regression":

        pipeline = Pipeline([
            ("spectral", Normalizer(norm="l2")),
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=5,
                svd_solver="full",
            )),
            ("classifier", LogisticRegression(
                max_iter=3000,
                random_state=42,
            )),
        ])
    elif family == "random_forest":

        pipeline = Pipeline([
            ("spectral", FunctionTransformer(
                snv_transform,
                validate=True,
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=25,
                random_state=42,
                n_jobs=1,
            )),
        ])

    elif family == "rbf_svm":

        pipeline = Pipeline([
            ("spectral", FunctionTransformer(
                snv_transform,
                validate=True,
            )),
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=5,
                svd_solver="full",
            )),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                decision_function_shape="ovr",
                break_ties=False,
            )),
        ])

    else:
        raise ValueError(family)

    pipeline.fit(X_train, y_train)

    artifact = artifacts / "synthetic-v2.json"

    checksum = export_safe_classical_artifact_v2(
        pipeline,
        family,
        artifact,
    )

    preprocessing = {
        "feature_extractor": "mean_spectrum_v1",
        "scaler": "artifact_preprocessing_v2",
    }

    if allow_roi:
        preprocessing["roi_mask_strategy"] = (
            "pixel_subset_mean_v1"
        )

    manifest_data = {
        "model_id": f"synthetic-v2-{family}",
        "model_family": family,
        "display_name": f"Synthetic v2 {family}",
        "model_version": "1.0.0",
        "training_status": "synthetic_smoke_test_only",
        "training_dataset_id": "synthetic-v2-runtime-fixture",
        "dataset_provenance": (
            "Deterministic synthetic software fixture."
        ),
        "task_definition": (
            "Synthetic multiclass runtime verification."
        ),
        "disease_classes": [
            "class-a", "class-b", "class-c"
        ],
        "class_mapping": {
            "class-a": "class-a",
            "class-b": "class-b",
            "class-c": "class-c",
        },
        "training_sample_count": len(X_train),
        "required_spectral_bands": 16,
        "verified_wavelengths_required": False,
        "measurement_units": "reflectance",
        "calibration_requirements": [
            "synthetic-reflectance"
        ],
        "sensor_id": "synthetic-sensor",
        "input_representation": "mean_spectrum_v1",
        "artifact_format": "safe-classical-json-v2",
        "preprocessing_config": preprocessing,
        "artifact_path": artifact.name,
        "framework": "scikit-learn",
        "framework_version": (
            framework_version or sklearn.__version__
        ),
        "synthetic_data": True,
        "validation_status": "software_only",
        "inference_eligible": False,
    }

    manifest = _write_manifest_and_registration(
        root=root,
        manifests=manifests,
        artifact_path=artifact,
        trust_path=trust,
        data=manifest_data,
    )

    assert manifest.artifact_checksum_sha256 == checksum

    runtime = _internal_runtime(
        root,
        manifests,
        artifacts,
        trust,
    )

    cube = _cube(
        rng.uniform(
            0.1, 0.9, size=(4, 4, 16)
        )
    )

    return {
        "root": root,
        "manifests": manifests,
        "artifacts": artifacts,
        "trust": trust,
        "artifact": artifact,
        "manifest": manifest,
        "runtime": runtime,
        "pipeline": pipeline,
        "cube": cube,
    }


def _run_v2_fixture(fixture, roi_mask=None):

    return fixture["runtime"].predict(
        model_id=fixture["manifest"].model_id,
        model_version=fixture["manifest"].model_version,
        cube=fixture["cube"],
        roi_mask=roi_mask,
    )


@pytest.mark.parametrize(
    "family",
    ["logistic_regression", "random_forest"],
)
def test_v2_trusted_runtime_prediction_parity(
    tmp_path,
    family,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family=family,
    )

    spectrum = fixture["cube"].data.mean(
        axis=(0, 1),
        dtype=np.float64,
    ).reshape(1, -1)

    pipeline = fixture["pipeline"]

    expected_label = str(
        pipeline.predict(spectrum)[0]
    )

    expected_scores = pipeline.predict_proba(
        spectrum
    )[0]

    result = _run_v2_fixture(fixture)

    assert result.predicted_class == expected_label

    assert result.synthetic_data is True

    assert result.validation_status == "software_only"

    assert result.processed_sample_count == 1

    assert result.score_type == (
        "uncalibrated_class_probabilities"
    )

    assert result.scores is not None

    assert result.artifact_checksum_sha256 == (
        fixture["manifest"].artifact_checksum_sha256
    )

    assert result.promotion_review_id == "test-review-001"

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    actual_scores = [
        result.scores[str(label)]
        for label in classes
    ]

    np.testing.assert_allclose(
        expected_scores,
        actual_scores,
        rtol=1e-7,
        atol=1e-9,
    )


def test_v2_trusted_runtime_roi_parity(tmp_path):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        allow_roi=True,
    )

    mask = np.zeros(
        (4, 4),
        dtype=bool,
    )

    mask[:2, :2] = True

    spectrum = fixture["cube"].data[mask].mean(
        axis=0,
        dtype=np.float64,
    ).reshape(1, -1)

    pipeline = fixture["pipeline"]

    expected_label = str(
        pipeline.predict(spectrum)[0]
    )

    expected_scores = pipeline.predict_proba(
        spectrum
    )[0]

    result = _run_v2_fixture(
        fixture,
        roi_mask=mask,
    )

    assert result.predicted_class == expected_label

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    actual_scores = [
        result.scores[str(label)]
        for label in classes
    ]

    np.testing.assert_allclose(
        expected_scores,
        actual_scores,
        rtol=1e-7,
        atol=1e-9,
    )


def test_v2_runtime_rejects_undeclared_roi(tmp_path):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        allow_roi=False,
    )

    mask = np.ones(
        (4, 4),
        dtype=bool,
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="ROI",
    ):
        _run_v2_fixture(
            fixture,
            roi_mask=mask,
        )


def test_v2_runtime_rejects_incompatible_framework(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        framework_version="999.999.0",
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="incompatible",
    ):
        _run_v2_fixture(fixture)


def test_v2_runtime_rejects_tampered_artifact(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path
    )

    artifact = fixture["artifact"]

    payload = json.loads(
        artifact.read_text(encoding="utf-8")
    )

    payload["feature_count"] = 15

    artifact.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="checksum",
    ):
        _run_v2_fixture(fixture)


def test_v2_runtime_rejects_untrusted_artifact(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path
    )

    fixture["trust"].write_text(
        json.dumps({"registrations": []}),
        encoding="utf-8",
    )

    with pytest.raises(InferenceRuntimeError):
        _run_v2_fixture(fixture)


def test_v2_runtime_rejects_public_fixture_execution(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path
    )

    public_runtime = InferenceRuntime(
        manifest_root=fixture["manifests"],
        artifact_root=fixture["artifacts"],
        trust_registry_path=fixture["trust"],
        model_root=fixture["root"],
        policy=RuntimePolicy(
            internal_software_test=False,
            allow_synthetic_artifacts=False,
        ),
    )

    with pytest.raises(InferenceRuntimeError):

        public_runtime.predict(
            model_id=fixture["manifest"].model_id,
            model_version=fixture["manifest"].model_version,
            cube=fixture["cube"],
        )


# ============================================================
# Trusted multiclass SVM v2 runtime verification
# ============================================================


@pytest.mark.parametrize(
    "use_roi",
    [False, True],
)
def test_v2_trusted_svm_runtime_parity(
    tmp_path,
    use_roi,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
        allow_roi=use_roi,
    )

    pipeline = fixture["pipeline"]

    cube = fixture["cube"]

    if use_roi:

        mask = np.zeros(
            (4, 4),
            dtype=bool,
        )

        mask[:2, :2] = True

        spectrum = cube.data[mask].mean(
            axis=0,
            dtype=np.float64,
        )

    else:

        mask = None

        spectrum = cube.data.mean(
            axis=(0, 1),
            dtype=np.float64,
        )

    spectrum = spectrum.reshape(1, -1)

    expected_label = str(
        pipeline.predict(spectrum)[0]
    )

    expected_scores = (
        pipeline.decision_function(spectrum)[0]
    )

    result = _run_v2_fixture(
        fixture,
        roi_mask=mask,
    )

    assert result.predicted_class == expected_label

    assert result.score_type == "decision_scores"

    assert result.synthetic_data is True

    assert result.validation_status == "software_only"

    assert result.processed_sample_count == 1

    assert result.promotion_review_id == "test-review-001"

    assert result.artifact_checksum_sha256 == (
        fixture["manifest"].artifact_checksum_sha256
    )

    assert result.scores is not None

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    actual_scores = [
        result.scores[str(label)]
        for label in classes
    ]

    np.testing.assert_allclose(
        expected_scores,
        actual_scores,
        rtol=1e-7,
        atol=1e-9,
    )


def test_v2_svm_runtime_rejects_undeclared_roi(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
        allow_roi=False,
    )

    mask = np.ones(
        (4, 4),
        dtype=bool,
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="ROI",
    ):

        _run_v2_fixture(
            fixture,
            roi_mask=mask,
        )


def test_v2_svm_runtime_rejects_tampering(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
    )

    path = fixture["artifact"]

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    payload["estimator"]["gamma"] *= 2.0

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="checksum",
    ):

        _run_v2_fixture(fixture)


def test_v2_svm_runtime_rejects_untrusted_artifact(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
    )

    fixture["trust"].write_text(
        json.dumps({
            "registrations": []
        }),
        encoding="utf-8",
    )

    with pytest.raises(InferenceRuntimeError):

        _run_v2_fixture(fixture)


def test_v2_svm_runtime_rejects_framework_mismatch(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
        framework_version="999.999.0",
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="incompatible",
    ):

        _run_v2_fixture(fixture)


def test_v2_svm_runtime_rejects_public_execution(
    tmp_path,
):

    fixture = _build_v2_runtime_fixture(
        tmp_path,
        family="rbf_svm",
    )

    public_runtime = InferenceRuntime(
        manifest_root=fixture["manifests"],
        artifact_root=fixture["artifacts"],
        trust_registry_path=fixture["trust"],
        model_root=fixture["root"],
        policy=RuntimePolicy(
            internal_software_test=False,
            allow_synthetic_artifacts=False,
        ),
    )

    with pytest.raises(InferenceRuntimeError):

        public_runtime.predict(
            model_id=fixture["manifest"].model_id,
            model_version=fixture["manifest"].model_version,
            cube=fixture["cube"],
        )