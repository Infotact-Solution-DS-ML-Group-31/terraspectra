
"""Restricted numerical prediction on verified VINIoT specimens."""

from __future__ import annotations

from datetime import datetime, timezone
import time
import uuid

import numpy as np

from backend.app.schemas.experimental import (
    ExperimentalPredictRequest,
    ExperimentalPredictionResult,
    ExperimentalDatasetStatus,
    ExperimentalModelSummary,
    ExperimentalSpecimenSummary,
)

from backend.app.services.viniot_specimen_repository import (
    VINIoTSpecimenRepository,
    SpecimenRepositoryError,
    viniot_specimen_repository,
    EXPECTED_FEATURE_SHA256,
)

from backend.app.services.viniot_model_repository import (
    VINIoTModelRepository,
    ExperimentalModelError,
    viniot_model_repository,
)

from src.ml import inference_runtime

from src.ml.inference_runtime import (
    InferenceRuntimeError,
    _classical_prediction,
)

from src.ml.classical_model_v2 import (
    predict_classical_v2,
)


class ExperimentalPredictionError(ValueError):

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 503,
    ):

        super().__init__(message)

        self.code = code

        self.status_code = status_code


class ExperimentalPredictionService:

    def __init__(
        self,
        *,
        specimens: VINIoTSpecimenRepository = (
            viniot_specimen_repository
        ),
        models: VINIoTModelRepository = (
            viniot_model_repository
        ),
    ):

        self.specimens = specimens

        self.models = models

    @staticmethod
    def _check_execution_policy():

        if inference_runtime.PUBLIC_REAL_INFERENCE_ENABLED:

            raise ExperimentalPredictionError(
                "experimental_policy_conflict",
                "The restricted experimental execution "
                "policy is not satisfied.",
            )

    def dataset_status(
        self,
    ) -> ExperimentalDatasetStatus:

        self._check_execution_policy()

        return self.specimens.status()

    def list_models(
        self,
    ) -> list[ExperimentalModelSummary]:

        self._check_execution_policy()

        try:

            return self.models.list_models()

        except ExperimentalModelError as exc:

            raise ExperimentalPredictionError(
                exc.code,
                str(exc),
                exc.status_code,
            ) from exc

    def list_specimens(
        self,
    ) -> list[ExperimentalSpecimenSummary]:

        self._check_execution_policy()

        try:

            return self.specimens.list_specimens()

        except SpecimenRepositoryError as exc:

            raise ExperimentalPredictionError(
                exc.code,
                str(exc),
                exc.status_code,
            ) from exc

    @staticmethod
    def _build_warnings(
        score_type: str | None,
    ) -> list[str]:

        warnings = [
            (
                "Research demonstration only. "
                "Not approved for agricultural diagnosis."
            ),
            (
                "The selected specimen was included in "
                "the final model training dataset."
            ),
            (
                "Agreement with the recorded label does "
                "not establish independent test accuracy."
            ),
            (
                "Original VINIoT labels non, oui and sain "
                "are preserved without assigning unverified "
                "disease meanings."
            ),
            (
                "Exact wavelengths, measurement units "
                "and calibration remain unverified."
            ),
            (
                "This is specimen-level spectral replay, "
                "not spatial disease segmentation or "
                "temporal disease forecasting."
            ),
        ]

        if score_type == "decision_scores":

            warnings.append(
                "SVM decision scores are not probabilities "
                "or diagnostic confidence percentages."
            )

        elif score_type == (
            "uncalibrated_class_probabilities"
        ):

            warnings.append(
                "Model probabilities are uncalibrated "
                "and do not represent diagnostic certainty."
            )

        else:

            warnings.append(
                "The Dummy Classifier is a reference "
                "baseline and does not provide scores."
            )

        return warnings

    def predict(
        self,
        request: ExperimentalPredictRequest,
    ) -> ExperimentalPredictionResult:

        self._check_execution_policy()

        if (
            request.acknowledge_research_only
            is not True
        ):

            raise ExperimentalPredictionError(
                "research_acknowledgement_required",
                "Research-only execution must be acknowledged.",
                422,
            )

        try:

            model = self.models.load_model(
                request.model_id,
                request.model_version,
            )

            specimen = self.specimens.get_specimen(
                request.specimen_id
            )

        except (
            ExperimentalModelError,
            SpecimenRepositoryError,
        ) as exc:

            raise ExperimentalPredictionError(
                exc.code,
                str(exc),
                exc.status_code,
            ) from exc

        manifest = model.manifest

        artifact = model.artifact

        preprocessing = (
            manifest.preprocessing_config
        )

        if (
            specimen.dataset_sha256
            != EXPECTED_FEATURE_SHA256
            or specimen.dataset_sha256
            != preprocessing.get("feature_sha256")
        ):

            raise ExperimentalPredictionError(
                "experimental_dataset_mismatch",
                "The selected specimen does not belong "
                "to the verified model training dataset.",
                422,
            )

        if (
            specimen.summary.specimen_id
            != request.specimen_id
            or specimen.summary.included_in_final_training
            is not True
        ):

            raise ExperimentalPredictionError(
                "experimental_specimen_mismatch",
                "The requested training specimen "
                "could not be verified.",
                422,
            )

        spectrum = np.asarray(
            specimen.spectrum,
            dtype=np.float64,
        )

        if (
            spectrum.shape != (204,)
            or not np.isfinite(spectrum).all()
        ):

            raise ExperimentalPredictionError(
                "invalid_experimental_spectrum",
                "The specimen feature vector is invalid.",
                422,
            )

        start = time.perf_counter()

        try:

            if model.pin.artifact_format == (
                "safe-classical-json-v1"
            ):

                # Adapt the verified float64 feature vector
                # to the existing numerical helper.
                #
                # This is not a spatial hyperspectral cube.

                numerical_input = spectrum.reshape(
                    1, 1, 204
                )

                label, scores, score_type = (
                    _classical_prediction(
                        artifact,
                        manifest,
                        numerical_input,
                        None,
                    )
                )

            elif model.pin.artifact_format == (
                "safe-classical-json-v2"
            ):

                label, scores, score_type = (
                    predict_classical_v2(
                        artifact,
                        manifest,
                        spectrum,
                    )
                )

            elif model.pin.artifact_format == "safe-spectral-neural-json-v1":
                try:
                    from src.ml.deep_learning.neural_runtime import predict_neural
                    from backend.app.services.viniot_specimen_repository import SPECTRAL_COLUMNS
                    result = predict_neural(
                        model.neural_loaded, spectrum.reshape(1, 204),
                        feature_columns=SPECTRAL_COLUMNS,
                    )
                    probabilities = np.asarray(result["probabilities"])
                    ids = np.asarray(result["predicted_ids"])
                    classes = ("non", "oui", "sain")
                    if (
                        probabilities.shape != (1, 3)
                        or ids.shape != (1,)
                        or ids.dtype.kind not in "iu"
                        or not np.isfinite(probabilities).all()
                        or not np.all((probabilities >= 0) & (probabilities <= 1))
                        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
                        or not np.array_equal(ids, probabilities.argmax(axis=1))
                    ):
                        raise ValueError("Invalid neural prediction output.")
                    label = classes[int(ids[0])]
                    scores = dict(zip(classes, map(float, probabilities[0])))
                    score_type = "uncalibrated_class_probabilities"
                except (ImportError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
                    raise ExperimentalPredictionError(
                        "invalid_experimental_output", "Neural prediction could not be verified."
                    ) from exc

            else:

                raise ExperimentalPredictionError(
                    "unsupported_experimental_format",
                    "The model artifact format is unsupported.",
                )

        except InferenceRuntimeError as exc:

            raise ExperimentalPredictionError(
                exc.code,
                str(exc),
                503,
            ) from exc

        duration_ms = (
            time.perf_counter() - start
        ) * 1000.0

        label = str(label)

        if label not in {
            "non", "oui", "sain",
        }:

            raise ExperimentalPredictionError(
                "invalid_experimental_output",
                "The model returned an unsupported class.",
            )

        if scores is not None:

            scores = {
                str(key): float(value)
                for key, value in scores.items()
            }

            if set(scores) != {
                "non", "oui", "sain",
            }:

                raise ExperimentalPredictionError(
                    "invalid_experimental_output",
                    "The model returned invalid class scores.",
                )

            if not np.isfinite(
                list(scores.values())
            ).all():

                raise ExperimentalPredictionError(
                    "invalid_experimental_output",
                    "The model returned nonfinite scores.",
                )

        return ExperimentalPredictionResult(
            result_id=uuid.uuid4().hex,

            model_id=manifest.model_id,

            model_version=manifest.model_version,

            model_family=model.pin.family,

            artifact_format=model.pin.artifact_format,

            artifact_checksum_sha256=(
                model.artifact_sha256
            ),

            manifest_sha256=(
                model.manifest_sha256
            ),

            feature_dataset_sha256=(
                specimen.dataset_sha256
            ),

            specimen_feature_sha256=(
                specimen.feature_sha256
            ),

            specimen_id=(
                specimen.summary.specimen_id
            ),

            plot=specimen.summary.plot,

            variety=specimen.summary.variety,

            predicted_class=label,

            recorded_label=(
                specimen.summary.original_label
            ),

            matches_recorded_label=(
                label
                == specimen.summary.original_label
            ),

            scores=scores,

            score_type=score_type,

            preprocessing_config=preprocessing,

            inference_duration_ms=duration_ms,

            created_at=datetime.now(
                timezone.utc
            ),

            warnings=self._build_warnings(
                score_type
            ),
        )


experimental_prediction_service = (
    ExperimentalPredictionService()
)
