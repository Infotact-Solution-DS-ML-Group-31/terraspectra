
"""Schemas for restricted VINIoT research predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
import math

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


OriginalLabel = Literal["non", "oui", "sain"]

ExperimentalScoreType = Literal[
    "uncalibrated_class_probabilities",
    "decision_scores",
]

ExperimentalModelFamily = Literal[
    "dummy_classifier",
    "logistic_regression",
    "random_forest",
    "rbf_svm",
    "spectral_mlp",
    "spectral_cnn1d",
]

SHA256_PATTERN = r"^[a-f0-9]{64}$"


class ExperimentalPredictRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )

    model_version: Literal["1.0.0"]

    specimen_id: str = Field(
        min_length=1,
        max_length=128,
    )

    acknowledge_research_only: Literal[True]

    @field_validator("specimen_id")
    @classmethod
    def validate_specimen_id(cls, value: str) -> str:

        if not value.strip():
            raise ValueError(
                "Specimen identifier cannot be empty."
            )

        if value != value.strip():
            raise ValueError(
                "Specimen identifier contains surrounding whitespace."
            )

        if any(
            character in value
            for character in [
                "/", "\\", "\x00", "..",
            ]
        ):
            raise ValueError(
                "Invalid specimen identifier."
            )

        if any(ord(character) < 32 for character in value):
            raise ValueError(
                "Invalid specimen identifier."
            )

        return value
    @field_validator(
        "acknowledge_research_only",
        mode="before",
    )

    @classmethod
    def validate_research_acknowledgement(
        cls,
        value,
    ):

        if value is not True:

            raise ValueError(
                "Research-only acknowledgement "
                "must be the boolean value true."
            )

        return value

class ExperimentalModelSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_id: str

    model_version: Literal["1.0.0"]

    display_name: str

    model_family: ExperimentalModelFamily

    configuration: Literal[
        "baseline",
        "optimized",
        "final_spectral",
    ]

    artifact_format: Literal[
        "safe-classical-json-v1",
        "safe-classical-json-v2",
        "safe-spectral-neural-json-v1",
    ]

    artifact_checksum_sha256: str = Field(
        pattern=SHA256_PATTERN,
    )

    spectral_features: Literal[204] = 204

    training_sample_count: Literal[204] = 204

    artifact_verified: Literal[True] = True

    validation_status: Literal[
        "not_validated"
    ] = "not_validated"

    public_inference_eligible: Literal[
        False
    ] = False

    research_only: Literal[True] = True


class ExperimentalSpecimenSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    specimen_id: str

    original_label: OriginalLabel

    plot: str

    variety: str

    image_count: int = Field(gt=0)

    spectral_observations: int = Field(gt=0)

    spectral_features: Literal[204] = 204

    included_in_final_training: Literal[
        True
    ] = True


class ExperimentalDatasetStatus(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_id: Literal[
        "viniot-grapevine-specimen-v1"
    ] = "viniot-grapevine-specimen-v1"

    dataset_name: str = (
        "VINIoT Grapevine Spectral Dataset"
    )

    source_doi: str = "10.17632/b33r2dzng8.1"

    available: bool

    integrity_verified: bool

    feature_sha256: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
    )

    specimen_count: int = Field(
        default=0,
        ge=0,
        le=204,
    )

    spectral_features: Literal[204] = 204

    class_counts: dict[OriginalLabel, int] = Field(
        default_factory=dict,
    )

    verified_wavelengths: Literal[False] = False

    verified_measurement_units: Literal[False] = False

    verified_calibration: Literal[False] = False

    independent_biological_validation: Literal[
        False
    ] = False

    public_inference_enabled: Literal[False] = False

    message: str

    @model_validator(mode="after")
    def validate_availability(self):

        if self.available:

            if not self.integrity_verified:
                raise ValueError(
                    "Available data must pass integrity verification."
                )

            if self.feature_sha256 is None:
                raise ValueError(
                    "Available data requires a checksum."
                )

            if self.specimen_count != 204:
                raise ValueError(
                    "Unexpected specimen count."
                )

            if self.class_counts != {
                "non": 80,
                "oui": 80,
                "sain": 44,
            }:
                raise ValueError(
                    "Unexpected class distribution."
                )

        else:

            if self.integrity_verified:
                raise ValueError(
                    "Unavailable data cannot be marked verified."
                )

            if (
                self.specimen_count != 0
                or self.class_counts
                or self.feature_sha256 is not None
            ):
                raise ValueError(
                    "Unavailable data cannot expose verified dataset details."
                )

        return self


class ExperimentalPredictionResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(
        pattern=r"^[a-f0-9]{32}$",
    )

    execution_mode: Literal[
        "viniot_training_specimen_replay"
    ] = "viniot_training_specimen_replay"

    dataset_id: Literal[
        "viniot-grapevine-specimen-v1"
    ] = "viniot-grapevine-specimen-v1"

    source_doi: str = "10.17632/b33r2dzng8.1"

    model_id: str

    model_version: Literal["1.0.0"]

    model_family: ExperimentalModelFamily

    artifact_format: Literal[
        "safe-classical-json-v1",
        "safe-classical-json-v2",
        "safe-spectral-neural-json-v1",
    ]

    artifact_checksum_sha256: str = Field(
        pattern=SHA256_PATTERN,
    )

    manifest_sha256: str = Field(
        pattern=SHA256_PATTERN,
    )

    feature_dataset_sha256: str = Field(
        pattern=SHA256_PATTERN,
    )

    specimen_feature_sha256: str = Field(
        pattern=SHA256_PATTERN,
    )

    specimen_id: str

    plot: str

    variety: str

    input_feature_count: Literal[204] = 204

    predicted_class: OriginalLabel

    recorded_label: OriginalLabel

    matches_recorded_label: bool

    scores: dict[OriginalLabel, float] | None = None

    score_type: ExperimentalScoreType | None = None

    preprocessing_config: dict

    inference_duration_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    created_at: datetime

    included_in_final_training: Literal[
        True
    ] = True

    independent_evaluation: Literal[False] = False

    verified_wavelengths: Literal[False] = False

    verified_measurement_units: Literal[False] = False

    verified_calibration: Literal[False] = False

    research_only: Literal[True] = True

    synthetic_data: Literal[False] = False

    validation_status: Literal[
        "not_validated"
    ] = "not_validated"

    public_inference_eligible: Literal[False] = False

    diagnostic_use_permitted: Literal[False] = False

    warnings: list[str] = Field(
        min_length=1,
    )

    @field_validator("scores")
    @classmethod
    def validate_scores(cls, value):

        if value is None:
            return value

        if set(value) != {
            "non", "oui", "sain",
        }:
            raise ValueError(
                "Scores must contain all three original class labels."
            )

        if any(
            not math.isfinite(score)
            for score in value.values()
        ):
            raise ValueError(
                "Scores must be finite."
            )

        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError(
                "Timestamp must include timezone information."
            )

        return value

    @model_validator(mode="after")
    def validate_result_semantics(self):

        expected_match = (
            self.predicted_class
            == self.recorded_label
        )

        if self.matches_recorded_label != expected_match:
            raise ValueError(
                "Recorded label comparison is inconsistent."
            )

        if self.model_family == "dummy_classifier":

            if (
                self.scores is not None
                or self.score_type is not None
            ):
                raise ValueError(
                    "Dummy classifier must not expose scores."
                )

        elif self.model_family == "rbf_svm":

            if (
                self.scores is None
                or self.score_type != "decision_scores"
            ):
                raise ValueError(
                    "SVM requires decision scores."
                )

        else:

            if (
                self.scores is None
                or self.score_type
                != "uncalibrated_class_probabilities"
            ):
                raise ValueError(
                    "Classifier requires uncalibrated class probabilities."
                )

        if (
            self.score_type
            == "uncalibrated_class_probabilities"
        ):

            scores = self.scores

            if scores is None:
                raise ValueError(
                    "Missing probability scores."
                )

            if any(
                not 0.0 <= score <= 1.0
                for score in scores.values()
            ):
                raise ValueError(
                    "Probability scores must be in [0, 1]."
                )

            if not math.isclose(
                sum(scores.values()),
                1.0,
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    "Probability scores must sum to 1."
                )

        return self


class ExperimentalErrorResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    error: str

    message: str
