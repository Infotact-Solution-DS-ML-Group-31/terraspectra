from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.ml.model_artifacts import EvaluationEvidence, EvaluationMetrics


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_id: str
    display_name: str
    architecture_type: str
    model_family: str | None = None
    model_version: str | None = None
    availability_status: str
    artifact_availability: str = "unavailable"
    artifact_checksum_status: str = "unavailable"
    artifact_checksum_sha256: str | None = None
    training_status: str
    evaluation_status: str
    dataset_provenance: str | None = None
    training_dataset_id: str | None = None
    crop_species: str | None = None
    task_definition: str | None = None
    disease_classes: list[str] | None = None
    class_mapping: dict[str, str] | None = None
    biological_group_counts: dict[str, int] | None = None
    training_sample_count: int | None = None
    evaluation_sample_count: int | None = None
    evaluation_protocol: str | None = None
    framework: str | None = None
    framework_version: str | None = None
    input_dimensions: list[Any] | None = None
    expected_spectral_dimensions: list[Any] | None = None
    required_spectral_bands: int | None = None
    required_preprocessing: list[str] = []
    preprocessing_config: dict[str, Any] = {}
    architecture_config: dict[str, Any] = {}
    evaluation: EvaluationEvidence | None = None
    parameter_count: int | None = None
    synthetic_data: bool = False
    validation_status: str = "not_validated"
    inference_eligible: bool = False
    eligibility_rejection_reasons: list[str] = []
    limitations: list[str] = []


class ModelStatusResponse(BaseModel):
    eligible_trained_model_count: int
    eligible_model_ids: list[str]
    model_count: int
    model_family_count: int
    trained_model_count: int
    evaluated_model_count: int
    synthetic_model_count: int
    unavailable_model_count: int
    invalid_manifest_count: int
    invalid_manifests: list[dict[str, str]]
    scientific_inference_available: bool


class ModelEvaluationResponse(BaseModel):
    model_id: str
    model_version: str | None = None
    evaluation_status: str
    metrics: EvaluationMetrics | None = None
    confusion_matrix: list[list[int]] | None = None
    confusion_matrix_labels: list[str] | None = None
    evaluation_sample_count: int | None = None
    independent_biological_group_count: int | None = None
    dataset_id: str | None = None
    dataset_domain: str | None = None
    protocol: str | None = None
    training_curves: dict[str, list[float]] | None = None
    aggregation_method: Literal["mean_seed_pooled_metrics"] | None = None
    evaluation_seed_count: int | None = None
    evaluation_prediction_count: int | None = None
    evaluation_seeds: list[int] | None = None
    seed_metrics: dict[str, EvaluationMetrics] | None = None
    seed_confusion_matrices: dict[str, list[list[int]]] | None = None
    seed_macro_f1_std: float | None = None
    reason: str | None = None
    synthetic_metrics_are_not_reported: bool
    comparison_compatible: bool = False


class ModelDetailResponse(ModelResponse):
    versions: list[str] = []
