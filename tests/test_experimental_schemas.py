
from datetime import datetime, timezone

import pytest

from pydantic import ValidationError

from backend.app.schemas.experimental import (
    ExperimentalPredictRequest,
    ExperimentalDatasetStatus,
    ExperimentalPredictionResult,
)


def request_payload():

    return {
        "model_id": (
            "viniot-logistic-regression-optimized-fitted"
        ),
        "model_version": "1.0.0",
        "specimen_id": "Noga11",
        "acknowledge_research_only": True,
    }


def result_payload():

    return {
        "result_id": "a" * 32,
        "model_id": (
            "viniot-logistic-regression-optimized-fitted"
        ),
        "model_version": "1.0.0",
        "model_family": "logistic_regression",
        "artifact_format": "safe-classical-json-v2",
        "artifact_checksum_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "feature_dataset_sha256": "c" * 64,
        "specimen_feature_sha256": "d" * 64,
        "specimen_id": "Noga11",
        "plot": "Rabastens",
        "variety": "fixture",
        "predicted_class": "non",
        "recorded_label": "non",
        "matches_recorded_label": True,
        "scores": {
            "non": 0.6,
            "oui": 0.3,
            "sain": 0.1,
        },
        "score_type": (
            "uncalibrated_class_probabilities"
        ),
        "preprocessing_config": {
            "normalization": "identity",
            "scaling": "standard",
            "dimensionality": "pca",
        },
        "inference_duration_ms": 12.5,
        "created_at": datetime.now(timezone.utc),
        "warnings": [
            "Training specimen replay only."
        ],
    }


def test_valid_experimental_request():

    request = ExperimentalPredictRequest(
        **request_payload()
    )

    assert request.acknowledge_research_only is True


def test_research_acknowledgement_required():

    payload = request_payload()

    payload.pop(
        "acknowledge_research_only"
    )

    with pytest.raises(ValidationError):

        ExperimentalPredictRequest(**payload)


def test_research_acknowledgement_cannot_be_false():

    payload = request_payload()

    payload["acknowledge_research_only"] = False

    with pytest.raises(ValidationError):

        ExperimentalPredictRequest(**payload)


@pytest.mark.parametrize(
    "extra_field",
    [
        "upload_id",
        "catalog_dataset_id",
        "spectral_values",
        "artifact_path",
        "roi_mask_id",
    ],
)
def test_arbitrary_input_fields_rejected(
    extra_field,
):

    payload = request_payload()

    payload[extra_field] = "unsupported"

    with pytest.raises(ValidationError):

        ExperimentalPredictRequest(**payload)


@pytest.mark.parametrize(
    "specimen_id",
    [
        "../sample",
        "..\\sample",
        "folder/sample",
        "",
        "   ",
        " sample",
        "sample\x00",
    ],
)
def test_invalid_specimen_identifier(
    specimen_id,
):

    payload = request_payload()

    payload["specimen_id"] = specimen_id

    with pytest.raises(ValidationError):

        ExperimentalPredictRequest(**payload)


def test_unsupported_model_version_rejected():

    payload = request_payload()

    payload["model_version"] = "2.0.0"

    with pytest.raises(ValidationError):

        ExperimentalPredictRequest(**payload)


def test_valid_prediction_result():

    result = ExperimentalPredictionResult(
        **result_payload()
    )

    assert result.research_only is True

    assert result.independent_evaluation is False

    assert result.included_in_final_training is True

    assert result.public_inference_eligible is False

    assert result.diagnostic_use_permitted is False


@pytest.mark.parametrize(
    "field",
    [
        "public_inference_eligible",
        "diagnostic_use_permitted",
        "independent_evaluation",
        "verified_wavelengths",
        "verified_measurement_units",
        "verified_calibration",
        "synthetic_data",
    ],
)
def test_scientific_restrictions_cannot_be_overridden(
    field,
):

    payload = result_payload()

    payload[field] = True

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


def test_training_overlap_cannot_be_hidden():

    payload = result_payload()

    payload["included_in_final_training"] = False

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


def test_inconsistent_label_comparison_rejected():

    payload = result_payload()

    payload["matches_recorded_label"] = False

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


def test_svm_decision_scores_allowed():

    payload = result_payload()

    payload.update({
        "model_family": "rbf_svm",
        "score_type": "decision_scores",
        "scores": {
            "non": 2.2,
            "oui": 0.7,
            "sain": -0.1,
        },
    })

    result = ExperimentalPredictionResult(
        **payload
    )

    assert result.score_type == "decision_scores"


def test_svm_probabilities_rejected():

    payload = result_payload()

    payload["model_family"] = "rbf_svm"

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


def test_dummy_classifier_without_scores():

    payload = result_payload()

    payload.update({
        "model_family": "dummy_classifier",
        "artifact_format": "safe-classical-json-v1",
        "scores": None,
        "score_type": None,
    })

    result = ExperimentalPredictionResult(
        **payload
    )

    assert result.scores is None


def test_dummy_classifier_scores_rejected():

    payload = result_payload()

    payload["model_family"] = "dummy_classifier"

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


@pytest.mark.parametrize(
    "scores",
    [
        {"non": 0.5, "oui": 0.5},
        {"non": 0.5, "oui": 0.5, "sain": 0.5},
        {"non": 1.2, "oui": -0.2, "sain": 0.0},
        {"non": float("nan"), "oui": 0.5, "sain": 0.5},
        {"non": float("inf"), "oui": 0.5, "sain": 0.5},
    ],
)
def test_invalid_probability_scores(scores):

    payload = result_payload()

    payload["scores"] = scores

    with pytest.raises(ValidationError):

        ExperimentalPredictionResult(**payload)


def test_valid_unavailable_dataset_status():

    status = ExperimentalDatasetStatus(
        available=False,
        integrity_verified=False,
        message="Local feature dataset unavailable.",
    )

    assert status.specimen_count == 0


def test_valid_verified_dataset_status():

    status = ExperimentalDatasetStatus(
        available=True,
        integrity_verified=True,
        feature_sha256="a" * 64,
        specimen_count=204,
        class_counts={
            "non": 80,
            "oui": 80,
            "sain": 44,
        },
        message="Feature dataset verified.",
    )

    assert status.specimen_count == 204


def test_unverified_dataset_cannot_be_available():

    with pytest.raises(ValidationError):

        ExperimentalDatasetStatus(
            available=True,
            integrity_verified=False,
            message="Invalid state.",
        )


def test_incorrect_dataset_distribution_rejected():

    with pytest.raises(ValidationError):

        ExperimentalDatasetStatus(
            available=True,
            integrity_verified=True,
            feature_sha256="a" * 64,
            specimen_count=204,
            class_counts={
                "non": 100,
                "oui": 60,
                "sain": 44,
            },
            message="Invalid distribution.",
        )
