
"""API tests for restricted VINIoT experimental prediction."""

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app.api.experimental import (
    EXPERIMENTAL_ENV_VARIABLE,
    get_experimental_service,
)

from backend.app.services.experimental_prediction_service import (
    ExperimentalPredictionService,
)

from backend.app.services.viniot_specimen_repository import (
    FEATURE_FILE,
    VINIoTSpecimenRepository,
)

from backend.app.services.viniot_model_repository import (
    MODEL_PINS,
    VINIoTModelRepository,
)


BASE_URL = "/api/experimental/viniot"

DEFAULT_MODEL = (
    "viniot-logistic-regression-optimized-fitted"
)

DEFAULT_SPECIMEN = "Noga11"


EXPECTED_PREDICTIONS = {
    "viniot-dummy-classifier-fitted": "non",
    "viniot-logistic-regression-fitted": "sain",
    "viniot-logistic-regression-optimized-fitted": "sain",
    "viniot-random-forest-fitted": "non",
    "viniot-random-forest-optimized-fitted": "non",
    "viniot-rbf-svm-fitted": "non",
    "viniot-rbf-svm-optimized-fitted": "non",
}


def prediction_payload(**updates):

    payload = {
        "model_id": DEFAULT_MODEL,
        "model_version": "1.0.0",
        "specimen_id": DEFAULT_SPECIMEN,
        "acknowledge_research_only": True,
    }

    payload.update(updates)

    return payload


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv(
        EXPERIMENTAL_ENV_VARIABLE,
        "true",
    )

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def real_data_client(client):

    if not Path(FEATURE_FILE).is_file():

        pytest.skip(
            "Local VINIoT feature CSV is unavailable."
        )

    return client


def test_all_four_experimental_routes_registered():

    paths = app.openapi()["paths"]

    expected = {
        f"{BASE_URL}/status": "get",
        f"{BASE_URL}/models": "get",
        f"{BASE_URL}/specimens": "get",
        f"{BASE_URL}/predict": "post",
    }

    actual = {
        path
        for path in paths
        if path.startswith(BASE_URL)
    }

    assert actual == set(expected)

    for path, method in expected.items():

        assert method in paths[path]


@pytest.mark.parametrize(
    "endpoint",
    [
        "/status",
        "/models",
        "/specimens",
        "/predict",
    ],
)
def test_experimental_api_disabled_by_default(
    client,
    monkeypatch,
    endpoint,
):

    monkeypatch.delenv(
        EXPERIMENTAL_ENV_VARIABLE,
        raising=False,
    )

    if endpoint == "/predict":

        response = client.post(
            BASE_URL + endpoint,
            json=prediction_payload(),
        )

    else:

        response = client.get(
            BASE_URL + endpoint
        )

    assert response.status_code == 503

    assert response.json()["detail"]["error"] == (
        "experimental_api_disabled"
    )


@pytest.mark.parametrize(
    "value",
    ["false", "0", "yes", ""],
)
def test_invalid_enable_flag_rejected(
    client,
    monkeypatch,
    value,
):

    monkeypatch.setenv(
        EXPERIMENTAL_ENV_VARIABLE,
        value,
    )

    response = client.get(
        BASE_URL + "/status"
    )

    assert response.status_code == 503


def test_verified_dataset_status(
    real_data_client,
):

    response = real_data_client.get(
        BASE_URL + "/status"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["available"] is True

    assert result["integrity_verified"] is True

    assert result["specimen_count"] == 204

    assert result["spectral_features"] == 204

    assert result["public_inference_enabled"] is False

    assert result["class_counts"] == {
        "non": 80,
        "oui": 80,
        "sain": 44,
    }


def test_verified_model_listing(client):

    response = client.get(
        BASE_URL + "/models"
    )

    assert response.status_code == 200

    models = response.json()

    assert len(models) == 9

    assert {
        model["model_id"]
        for model in models
    } == set(MODEL_PINS)

    for model in models:

        assert model["artifact_verified"] is True

        assert model["research_only"] is True

        assert model["public_inference_eligible"] is False

        assert model["validation_status"] == (
            "not_validated"
        )


def test_specimen_listing(
    real_data_client,
):

    response = real_data_client.get(
        BASE_URL + "/specimens"
    )

    assert response.status_code == 200

    specimens = response.json()

    assert len(specimens) == 204

    assert len({
        item["specimen_id"]
        for item in specimens
    }) == 204

    for specimen in specimens:

        assert specimen["spectral_features"] == 204

        assert specimen["included_in_final_training"] is True

        assert "spectrum" not in specimen

        assert "spectral_values" not in specimen

        assert "file_path" not in specimen


@pytest.mark.parametrize(
    "model_id",
    list(EXPECTED_PREDICTIONS),
)
def test_actual_http_prediction(
    real_data_client,
    model_id,
):

    response = real_data_client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            model_id=model_id
        ),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_id"] == model_id

    assert result["specimen_id"] == "Noga11"

    assert result["recorded_label"] == "non"

    assert result["predicted_class"] == (
        EXPECTED_PREDICTIONS[model_id]
    )

    assert result["matches_recorded_label"] == (
        EXPECTED_PREDICTIONS[model_id] == "non"
    )

    assert result["execution_mode"] == (
        "viniot_training_specimen_replay"
    )

    assert result["research_only"] is True

    assert result["included_in_final_training"] is True

    assert result["independent_evaluation"] is False

    assert result["diagnostic_use_permitted"] is False

    assert result["public_inference_eligible"] is False

    assert result["input_feature_count"] == 204

    assert result["synthetic_data"] is False

    assert result["validation_status"] == (
        "not_validated"
    )

    if "dummy-classifier" in model_id:

        assert result["scores"] is None

        assert result["score_type"] is None

    elif "rbf-svm" in model_id:

        assert result["score_type"] == (
            "decision_scores"
        )

        assert set(result["scores"]) == {
            "non", "oui", "sain",
        }

    else:

        assert result["score_type"] == (
            "uncalibrated_class_probabilities"
        )

        assert sum(
            result["scores"].values()
        ) == pytest.approx(1.0)


def test_http_numerical_regression(
    real_data_client,
):

    response = real_data_client.post(
        BASE_URL + "/predict",
        json=prediction_payload(),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["scores"]["non"] == pytest.approx(
        0.11423067645137032,
        rel=1e-7,
        abs=1e-9,
    )

    assert result["scores"]["oui"] == pytest.approx(
        0.042312762162053735,
        rel=1e-7,
        abs=1e-9,
    )

    assert result["scores"]["sain"] == pytest.approx(
        0.8434565613865759,
        rel=1e-7,
        abs=1e-9,
    )


@pytest.mark.parametrize(
    "field",
    [
        "model_id",
        "model_version",
        "specimen_id",
        "acknowledge_research_only",
    ],
)
def test_required_fields_enforced(
    client,
    field,
):

    payload = prediction_payload()

    payload.pop(field)

    response = client.post(
        BASE_URL + "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_false_acknowledgement_rejected(client):

    response = client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            acknowledge_research_only=False
        ),
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "field",
    [
        "upload_id",
        "catalog_dataset_id",
        "spectral_values",
        "artifact_path",
        "roi_mask_id",
        "public_inference_eligible",
    ],
)
def test_arbitrary_input_fields_rejected(
    client,
    field,
):

    payload = prediction_payload()

    payload[field] = "unsupported"

    response = client.post(
        BASE_URL + "/predict",
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "model_id",
    [
        "unknown-model",
        "viniot-logistic-regression-nested",
        "viniot-rbf-svm-baseline",
        "synthetic-logistic",
    ],
)
def test_unapproved_models_rejected(
    client,
    model_id,
):

    response = client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            model_id=model_id
        ),
    )

    assert response.status_code == 404

    assert response.json()["detail"]["error"] == (
        "experimental_model_not_allowed"
    )


def test_unsupported_version_rejected(client):

    response = client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            model_version="2.0.0"
        ),
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "specimen_id",
    [
        "../sample",
        "..\\sample",
        "folder/sample",
        "",
        "   ",
    ],
)
def test_invalid_specimen_identifiers_rejected(
    client,
    specimen_id,
):

    response = client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            specimen_id=specimen_id
        ),
    )

    assert response.status_code == 422


def test_unknown_specimen_rejected(
    real_data_client,
):

    response = real_data_client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            specimen_id="unknown-specimen"
        ),
    )

    assert response.status_code == 404

    assert response.json()["detail"]["error"] == (
        "specimen_not_found"
    )


@pytest.fixture
def missing_dataset_client(
    client,
    tmp_path,
):

    service = ExperimentalPredictionService(
        specimens=VINIoTSpecimenRepository(
            tmp_path / "missing.csv"
        )
    )

    previous = app.dependency_overrides.copy()

    app.dependency_overrides[
        get_experimental_service
    ] = lambda: service

    try:

        yield client

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(previous)


def test_missing_dataset_status(
    missing_dataset_client,
):

    response = missing_dataset_client.get(
        BASE_URL + "/status"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["available"] is False

    assert result["integrity_verified"] is False

    assert result["specimen_count"] == 0


def test_missing_dataset_listing_rejected(
    missing_dataset_client,
):

    response = missing_dataset_client.get(
        BASE_URL + "/specimens"
    )

    assert response.status_code == 503

    assert response.json()["detail"]["error"] == (
        "feature_dataset_unavailable"
    )


def test_missing_dataset_prediction_rejected(
    missing_dataset_client,
):

    response = missing_dataset_client.post(
        BASE_URL + "/predict",
        json=prediction_payload(),
    )

    assert response.status_code == 503

    assert response.json()["detail"]["error"] == (
        "feature_dataset_unavailable"
    )


def test_missing_model_repository_rejected(
    client,
    tmp_path,
):

    service = ExperimentalPredictionService(
        models=VINIoTModelRepository(
            manifest_root=tmp_path / "manifests",
            artifact_root=tmp_path / "artifacts",
        )
    )

    previous = app.dependency_overrides.copy()

    app.dependency_overrides[
        get_experimental_service
    ] = lambda: service

    try:

        response = client.get(
            BASE_URL + "/models"
        )

        assert response.status_code == 503

        assert response.json()["detail"]["error"] == (
            "experimental_model_unavailable"
        )

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(previous)


def test_public_policy_conflict_rejected(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        "src.ml.inference_runtime.PUBLIC_REAL_INFERENCE_ENABLED",
        True,
    )

    response = client.get(
        BASE_URL + "/status"
    )

    assert response.status_code == 503

    assert response.json()["detail"]["error"] == (
        "experimental_policy_conflict"
    )


def test_public_prediction_still_disabled(
    client,
):

    response = client.post(
        "/api/inference/predict",
        json={
            "model_id": DEFAULT_MODEL,
            "model_version": "1.0.0",
            "catalog_dataset_id": "2436",
        },
    )

    assert response.status_code == 503


def test_experimental_result_not_publicly_retrievable(
    real_data_client,
):

    response = real_data_client.post(
        BASE_URL + "/predict",
        json=prediction_payload(),
    )

    assert response.status_code == 200

    result_id = response.json()["result_id"]

    public_response = real_data_client.get(
        f"/api/inference/results/{result_id}"
    )

    assert public_response.status_code == 404

@pytest.mark.parametrize(
    "invalid_value",
    [
        1,
        0,
        1.0,
        "true",
        "True",
        "1",
        None,
        [],
        {},
    ],
)
def test_non_boolean_acknowledgement_rejected(
    client,
    invalid_value,
):

    response = client.post(
        BASE_URL + "/predict",
        json=prediction_payload(
            acknowledge_research_only=invalid_value
        ),
    )

    assert response.status_code == 422