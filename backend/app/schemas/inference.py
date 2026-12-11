from __future__ import annotations

from datetime import datetime
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=128)
    model_version: str | None = Field(default=None, min_length=1, max_length=64)
    upload_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    catalog_dataset_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    roi_mask_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

    @model_validator(mode="after")
    def validate_single_source(self) -> "PredictRequest":
        if (self.upload_id is None) == (self.catalog_dataset_id is None):
            raise ValueError("Provide exactly one upload_id or catalog_dataset_id.")
        if self.catalog_dataset_id and ".." in self.catalog_dataset_id:
            raise ValueError("catalog_dataset_id is invalid.")
        if self.roi_mask_id and ".." in self.roi_mask_id:
            raise ValueError("roi_mask_id is invalid.")
        return self


class PredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    model_id: str
    model_version: str
    artifact_checksum_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    manifest_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    promotion_review_id: str = Field(min_length=1, max_length=128)
    training_dataset_id: str | None = None
    evaluation_dataset_id: str | None = None
    evaluation_protocol: str | None = None
    input_reference: str
    input_content_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    input_shape: list[int] = Field(min_length=3, max_length=3)
    spectral_bands: int = Field(gt=0)
    verified_wavelengths: bool
    wavelength_units: str | None = None
    measurement_units: str | None = None
    calibration_status: str
    sensor_id: str | None = None
    roi_mask_used: bool = False
    predicted_class: str
    scores: dict[str, float] | None = None
    score_type: Literal["uncalibrated_class_probabilities", "decision_scores"] | None = None
    processed_sample_count: int = Field(gt=0)
    preprocessing_config: dict
    inference_duration_ms: float = Field(ge=0)
    synthetic_data: bool
    validation_status: str
    created_at: datetime
    warnings: list[str] = Field(default_factory=list)

    @field_validator("input_reference")
    @classmethod
    def validate_input_reference(cls, value: str) -> str:
        if not (
            value.startswith("upload:") and len(value) == 39
            or value.startswith("catalog:") and 1 <= len(value.removeprefix("catalog:")) <= 128
        ):
            raise ValueError("input_reference must be an opaque upload or catalog identifier.")
        if ".." in value or "\\" in value or "/" in value:
            raise ValueError("input_reference must not contain a path.")
        return value

    @field_validator("scores")
    @classmethod
    def validate_scores(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is not None and any(not math.isfinite(score) for score in value.values()):
            raise ValueError("scores must be finite.")
        return value

    @model_validator(mode="after")
    def validate_score_semantics(self) -> "PredictionResult":
        if self.scores is None and self.score_type is not None:
            raise ValueError("score_type requires recorded scores.")
        if self.scores is not None and self.score_type is None:
            raise ValueError("recorded scores require a score_type.")
        if self.score_type == "uncalibrated_class_probabilities":
            scores = self.scores
            if scores is None:
                raise ValueError("uncalibrated class probabilities require recorded scores.")
            if any(not 0.0 <= score <= 1.0 for score in scores.values()):
                raise ValueError("uncalibrated class probabilities must be in [0, 1].")
            if not math.isclose(sum(scores.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("uncalibrated class probabilities must sum to 1.")
        return self


class InferenceErrorResponse(BaseModel):
    error: str
    message: str
