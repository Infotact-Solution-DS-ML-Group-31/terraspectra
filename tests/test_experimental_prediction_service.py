
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from backend.app.schemas.experimental import (
    ExperimentalPredictRequest,
)

from backend.app.services.experimental_prediction_service import (
    ExperimentalPredictionService,
    ExperimentalPredictionError,
)

from backend.app.services.viniot_model_repository import (
    MODEL_PINS,
    VINIoTModelRepository,
)

from backend.app.services.viniot_specimen_repository import (
    FEATURE_FILE,
    VINIoTSpecimenRepository,
)

from src.ml.inference_runtime import (
    PUBLIC_REAL_INFERENCE_ENABLED,
)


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


EXPECTED_SCORES = {
    "viniot-dummy-classifier-fitted": None,

    "viniot-logistic-regression-fitted": {
        "non": 0.16956355902950063,
        "oui": 0.006373467014212762,
        "sain": 0.8240629739562866,
    },

    "viniot-logistic-regression-optimized-fitted": {
        "non": 0.11423067645137032,
        "oui": 0.042312762162053735,
        "sain": 0.8434565613865759,
    },

    "viniot-random-forest-fitted": {
        "non": 0.87,
        "oui": 0.09333333333333334,
        "sain": 0.03666666666666667,
    },

    "viniot-random-forest-optimized-fitted": {
        "non": 0.6411587301587303,
        "oui": 0.02475793650793651,
        "sain": 0.3340833333333334,
    },

    "viniot-rbf-svm-fitted": {
        "non": 2.206111980220218,
        "oui": 0.8481273779265625,
        "sain": -0.14639930831777098,
    },

    "viniot-rbf-svm-optimized-fitted": {
        "non": 2.2222477959591145,
        "oui": 0.9193914424960061,
        "sain": -0.2090355895458867,
    },
}


def make_request(
    model_id=DEFAULT_MODEL,
    specimen_id=DEFAULT_SPECIMEN,
):

    return ExperimentalPredictRequest(
        model_id=model_id,
        model_version="1.0.0",
        specimen_id=specimen_id,
        acknowledge_research_only=True,
    )


@pytest.fixture
def service():

    return ExperimentalPredictionService()


@pytest.fixture
def real_data_service(service):

    if not Path(FEATURE_FILE).is_file():

        pytest.skip(
            "Local VINIoT feature CSV is not installed."
        )

    return service


def test_list_experimental_models(service):

    models = service.list_models()

    assert len(models) == 9

    assert {
        model.model_id
        for model in models
    } == set(MODEL_PINS)

    assert all(
        model.research_only
        for model in models
    )


def test_dataset_status(real_data_service):

    status = real_data_service.dataset_status()

    assert status.available is True

    assert status.integrity_verified is True

    assert status.specimen_count == 204


def test_specimen_listing(real_data_service):

    specimens = real_data_service.list_specimens()

    assert len(specimens) == 204

    assert all(
        specimen.included_in_final_training
        for specimen in specimens
    )


@pytest.mark.parametrize(
    "model_id",
    list(EXPECTED_PREDICTIONS),
)
def test_actual_prediction_regression(
    real_data_service,
    model_id,
):

    result = real_data_service.predict(
        make_request(model_id=model_id)
    )

    assert result.predicted_class == (
        EXPECTED_PREDICTIONS[model_id]
    )

    assert result.recorded_label == "non"

    assert result.specimen_id == "Noga11"

    assert result.input_feature_count == 204

    assert result.matches_recorded_label == (
        EXPECTED_PREDICTIONS[model_id] == "non"
    )

    expected_scores = EXPECTED_SCORES[
        model_id
    ]

    if expected_scores is None:

        assert result.scores is None

        assert result.score_type is None

    else:

        assert result.scores is not None

        for label, expected in (
            expected_scores.items()
        ):

            assert result.scores[label] == pytest.approx(
                expected,
                rel=1e-7,
                abs=1e-9,
            )

        if "rbf-svm" in model_id:

            assert result.score_type == (
                "decision_scores"
            )

        else:

            assert result.score_type == (
                "uncalibrated_class_probabilities"
            )

    assert result.research_only is True

    assert result.included_in_final_training is True

    assert result.independent_evaluation is False

    assert result.public_inference_eligible is False

    assert result.diagnostic_use_permitted is False

    assert result.synthetic_data is False

    assert result.validation_status == "not_validated"

    assert result.inference_duration_ms >= 0

    assert len(result.warnings) >= 6


@pytest.mark.parametrize(
    "label",
    ["non", "oui", "sain"],
)
def test_three_class_execution(
    real_data_service,
    label,
):

    specimen = next(
        item
        for item in real_data_service.list_specimens()
        if item.original_label == label
    )

    result = real_data_service.predict(
        make_request(
            specimen_id=specimen.specimen_id
        )
    )

    assert result.recorded_label == label

    assert result.predicted_class in {
        "non", "oui", "sain",
    }

    assert result.included_in_final_training is True


def test_label_mismatch_preserved(
    real_data_service,
):

    result = real_data_service.predict(
        make_request()
    )

    assert result.recorded_label == "non"

    assert result.predicted_class == "sain"

    assert result.matches_recorded_label is False


def test_prediction_result_ids_are_unique(
    real_data_service,
):

    request = make_request()

    first = real_data_service.predict(request)

    second = real_data_service.predict(request)

    assert first.result_id != second.result_id

    assert first.predicted_class == (
        second.predicted_class
    )

    assert first.scores == second.scores


def test_unknown_model_rejected(service):

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(
            make_request(
                model_id="unknown-model"
            )
        )

    assert error.value.code == (
        "experimental_model_not_allowed"
    )

    assert error.value.status_code == 404


def test_evaluation_only_model_rejected(service):

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(
            make_request(
                model_id=(
                    "viniot-logistic-regression-nested"
                )
            )
        )

    assert error.value.code == (
        "experimental_model_not_allowed"
    )


def test_unknown_specimen_rejected(
    real_data_service,
):

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        real_data_service.predict(
            make_request(
                specimen_id="unknown-specimen"
            )
        )

    assert error.value.code == (
        "specimen_not_found"
    )

    assert error.value.status_code == 404


def test_missing_dataset_status(tmp_path):

    repository = VINIoTSpecimenRepository(
        tmp_path / "missing.csv"
    )

    service = ExperimentalPredictionService(
        specimens=repository
    )

    status = service.dataset_status()

    assert status.available is False

    assert status.integrity_verified is False


def test_missing_dataset_prediction_rejected(
    tmp_path,
):

    repository = VINIoTSpecimenRepository(
        tmp_path / "missing.csv"
    )

    service = ExperimentalPredictionService(
        specimens=repository
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(make_request())

    assert error.value.code == (
        "feature_dataset_unavailable"
    )


def test_missing_model_artifact_rejected(
    tmp_path,
):

    repository = VINIoTModelRepository(
        manifest_root=tmp_path / "manifests",
        artifact_root=tmp_path / "artifacts",
    )

    service = ExperimentalPredictionService(
        models=repository
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(make_request())

    assert error.value.code == (
        "experimental_model_unavailable"
    )


def test_public_policy_conflict_rejected(
    service,
    monkeypatch,
):

    monkeypatch.setattr(
        "src.ml.inference_runtime.PUBLIC_REAL_INFERENCE_ENABLED",
        True,
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(make_request())

    assert error.value.code == (
        "experimental_policy_conflict"
    )


def test_acknowledgement_enforced_by_service(
    service,
):

    # Deliberately bypass schema validation to verify
    # that the service independently checks consent.

    request = make_request().model_copy(
        update={
            "acknowledge_research_only": False
        }
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(request)

    assert error.value.code == (
        "research_acknowledgement_required"
    )


def test_dataset_fingerprint_mismatch(
    real_data_service,
):

    specimen = (
        real_data_service.specimens.get_specimen(
            DEFAULT_SPECIMEN
        )
    )

    invalid_specimen = replace(
        specimen,
        dataset_sha256="0" * 64,
    )

    repository = Mock()

    repository.get_specimen.return_value = (
        invalid_specimen
    )

    service = ExperimentalPredictionService(
        specimens=repository
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(make_request())

    assert error.value.code == (
        "experimental_dataset_mismatch"
    )


@pytest.mark.parametrize(
    "invalid_spectrum",
    [
        np.zeros(203),
        np.full(204, np.nan),
        np.full(204, np.inf),
    ],
)
def test_invalid_spectrum_rejected(
    real_data_service,
    invalid_spectrum,
):

    specimen = (
        real_data_service.specimens.get_specimen(
            DEFAULT_SPECIMEN
        )
    )

    repository = Mock()

    repository.get_specimen.return_value = (
        replace(
            specimen,
            spectrum=invalid_spectrum,
        )
    )

    service = ExperimentalPredictionService(
        specimens=repository
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        service.predict(make_request())

    assert error.value.code == (
        "invalid_experimental_spectrum"
    )


def test_nonfinite_model_scores_rejected(
    real_data_service,
    monkeypatch,
):

    def invalid_prediction(*args, **kwargs):

        return (
            "non",
            {
                "non": float("nan"),
                "oui": 0.2,
                "sain": 0.3,
            },
            "uncalibrated_class_probabilities",
        )

    monkeypatch.setattr(
        "backend.app.services.experimental_prediction_service.predict_classical_v2",
        invalid_prediction,
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        real_data_service.predict(
            make_request()
        )

    assert error.value.code == (
        "invalid_experimental_output"
    )


def test_unsupported_model_output_rejected(
    real_data_service,
    monkeypatch,
):

    monkeypatch.setattr(
        "backend.app.services.experimental_prediction_service.predict_classical_v2",
        lambda *args, **kwargs: (
            "unsupported-class",
            None,
            None,
        ),
    )

    with pytest.raises(
        ExperimentalPredictionError
    ) as error:

        real_data_service.predict(
            make_request()
        )

    assert error.value.code == (
        "invalid_experimental_output"
    )


def test_public_inference_remains_disabled():

    assert PUBLIC_REAL_INFERENCE_ENABLED is False
