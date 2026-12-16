"""Restricted neural replay integration; original classical regressions stay intact."""
import shutil
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.experimental import ExperimentalPredictRequest
from backend.app.services.viniot_model_repository import MODEL_PINS, VINIoTModelRepository, ExperimentalModelError
from backend.app.services.viniot_specimen_repository import VINIoTSpecimenRepository, SPECTRAL_COLUMNS
from backend.app.services.experimental_prediction_service import ExperimentalPredictionService, ExperimentalPredictionError
from src.ml.model_artifacts import MANIFEST_ROOT, ARTIFACT_ROOT
from src.ml.deep_learning.neural_artifact import load_neural_artifact
from src.ml.deep_learning.neural_runtime import predict_neural

IDS = ("viniot-spectral-mlp-fitted", "viniot-spectral-cnn1d-fitted")
CLASSES = ("non", "oui", "sain")
BASE = "/api/experimental/viniot"


def request_for(model_id, **kw):
    return ExperimentalPredictRequest(**dict(model_id=model_id, model_version="1.0.0", specimen_id="Noga11", acknowledge_research_only=True) | kw)


@pytest.mark.parametrize("model_id", IDS)
def test_verified_neural_model(model_id):
    model = VINIoTModelRepository().load_model(model_id)
    assert model.neural_loaded is not None
    assert model.artifact["class_order"] == list(CLASSES)
    assert model.artifact["preprocessing_state"]["feature_count"] == 204
    assert model.artifact_sha256 == MODEL_PINS[model_id].artifact_sha256
    assert model.manifest.evaluation is None
    assert model.manifest.inference_eligible is False
    assert model.manifest.synthetic_data is False
    assert not model.neural_loaded[1].training


@pytest.mark.parametrize("model_id", IDS)
def test_http_replay_matches_direct_artifact(model_id, monkeypatch):
    monkeypatch.setenv("TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS", "true")
    pin = MODEL_PINS[model_id]
    specimen = VINIoTSpecimenRepository().get_specimen("Noga11")
    direct = predict_neural(load_neural_artifact(ARTIFACT_ROOT / pin.filename, pin.artifact_sha256), specimen.spectrum.reshape(1, 204), feature_columns=SPECTRAL_COLUMNS)
    with TestClient(app) as client:
        response = client.post(BASE + "/predict", json=request_for(model_id).model_dump())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model_id"] == model_id
    assert result["specimen_id"] == "Noga11"
    assert result["recorded_label"] == specimen.summary.original_label
    assert result["predicted_class"] == CLASSES[int(direct["predicted_ids"][0])]
    assert result["matches_recorded_label"] == (result["predicted_class"] == result["recorded_label"])
    assert result["artifact_checksum_sha256"] == pin.artifact_sha256
    assert result["manifest_sha256"] == pin.manifest_sha256
    assert result["feature_dataset_sha256"] == specimen.dataset_sha256
    assert result["specimen_feature_sha256"] == specimen.feature_sha256
    assert result["score_type"] == "uncalibrated_class_probabilities"
    assert set(result["scores"]) == set(CLASSES)
    assert sum(result["scores"].values()) == pytest.approx(1, abs=1e-6)
    for i, label in enumerate(CLASSES):
        assert result["scores"][label] == pytest.approx(float(direct["probabilities"][0,i]), abs=1e-6, rel=1e-5)
    for field in ("research_only", "included_in_final_training"):
        assert result[field] is True
    for field in ("independent_evaluation", "diagnostic_use_permitted", "public_inference_eligible", "synthetic_data"):
        assert result[field] is False
    assert result["validation_status"] == "not_validated"


@pytest.mark.parametrize("model_id", IDS)
@pytest.mark.parametrize("kind", ["manifest", "artifact"])
def test_tampered_neural_file_rejected(model_id, kind, tmp_path):
    m, a = tmp_path / "manifests", tmp_path / "artifacts"
    m.mkdir(); a.mkdir()
    pin = MODEL_PINS[model_id]
    shutil.copyfile(MANIFEST_ROOT / pin.filename, m / pin.filename)
    shutil.copyfile(ARTIFACT_ROOT / pin.filename, a / pin.filename)
    target = (m if kind == "manifest" else a) / pin.filename
    with target.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ExperimentalModelError) as error:
        VINIoTModelRepository(m, a).load_model(model_id)
    assert error.value.code == ("manifest_checksum_mismatch" if kind == "manifest" else "invalid_neural_artifact")


@pytest.mark.parametrize("model_id", IDS)
def test_manifest_preprocessing_crosscheck(model_id):
    repo = VINIoTModelRepository()
    model = repo.load_model(model_id)
    manifest = model.manifest.model_copy(update={"preprocessing_config": {**model.manifest.preprocessing_config, "normalization": "l2"}})
    with pytest.raises(ExperimentalModelError) as error:
        repo._load_neural(model.pin, manifest, ARTIFACT_ROOT / model.pin.filename)
    assert error.value.code == "experimental_neural_provenance_mismatch"


@pytest.mark.parametrize("model_id", IDS)
def test_neural_evaluation_only_rejected(model_id):
    with pytest.raises(ExperimentalModelError) as error:
        VINIoTModelRepository().load_model(model_id.replace("-fitted", "-nested"))
    assert error.value.status_code == 404


@pytest.mark.parametrize("model_id", IDS)
def test_disabled_and_invalid_acknowledgement(model_id, monkeypatch):
    monkeypatch.delenv("TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS", raising=False)
    with TestClient(app) as client:
        assert client.post(BASE + "/predict", json=request_for(model_id).model_dump()).status_code == 503
        monkeypatch.setenv("TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS", "true")
        payload = request_for(model_id).model_dump()
        payload["acknowledge_research_only"] = False
        assert client.post(BASE + "/predict", json=payload).status_code == 422
        assert client.post(BASE + "/predict", json=request_for(model_id, specimen_id="unknown-specimen").model_dump()).status_code == 404
        assert client.post("/api/inference/predict", json={"model_id":model_id,"model_version":"1.0.0","catalog_dataset_id":"2436"}).status_code == 503


@pytest.mark.parametrize("model_id", IDS)
def test_neural_dataset_mismatch(model_id):
    specimen = VINIoTSpecimenRepository().get_specimen("Noga11")
    mock = Mock()
    mock.get_specimen.return_value = replace(specimen, dataset_sha256="0"*64)
    with pytest.raises(ExperimentalPredictionError) as error:
        ExperimentalPredictionService(specimens=mock).predict(request_for(model_id))
    assert error.value.code == "experimental_dataset_mismatch"


@pytest.mark.parametrize("probabilities,ids", [([[float("nan"),0.2,0.8]],[2]), ([[0.1,0.2,0.7]],[0]), ([[0.1,0.2,0.4]],[2])])
def test_bad_neural_output_rejected(probabilities, ids, monkeypatch):
    monkeypatch.setattr("src.ml.deep_learning.neural_runtime.predict_neural", lambda *args, **kwargs: {"probabilities":np.asarray(probabilities), "predicted_ids":np.asarray(ids)})
    with pytest.raises(ExperimentalPredictionError) as error:
        ExperimentalPredictionService().predict(request_for(IDS[0]))
    assert error.value.code == "invalid_experimental_output"
