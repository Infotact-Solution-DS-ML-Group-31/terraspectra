from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from src.ml.model_artifacts import discover_model_artifacts


class ModelRegistryError(ValueError):
    """Raised for invalid or unsafe model registry operations."""


def create_unavailable_registry(
    *,
    reason: str,
    dataset_source: str,
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "dataset_source": dataset_source,
        "model_artifact": None,
        "evaluation": None,
    }


def save_registry(registry: Mapping[str, Any], output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(registry, indent=2, sort_keys=True).encode("utf-8")
    output_path.write_bytes(payload)
    return output_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unified_model_registry(
    *,
    manifest_root: Path | None = None,
    include_discovery_errors: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Single registry for classical and deep-learning model families."""
    models = [
        {
            "model_id": "dummy-classifier",
            "display_name": "Dummy Classifier",
            "model_family": "dummy_classifier",
            "model_version": None,
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "training_dataset_id": None,
            "disease_classes": None,
            "class_mapping": None,
            "expected_spectral_dimensions": None,
            "required_spectral_bands": None,
            "required_preprocessing": ["documented feature matrix"],
            "preprocessing_config": {},
            "architecture_config": {},
            "evaluation": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "synthetic_data": False,
            "validation_status": "not_validated",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Not trained; no artifact or real evaluation evidence exists."
            ],
            "limitations": ["Real labels and biological plant groups are unavailable."],
        },
        {
            "model_id": "logistic-regression",
            "display_name": "Logistic Regression",
            "model_family": "logistic_regression",
            "model_version": None,
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "training_dataset_id": None,
            "disease_classes": None,
            "expected_spectral_dimensions": None,
            "required_spectral_bands": None,
            "required_preprocessing": ["training-fold StandardScaler", "spectral features"],
            "preprocessing_config": {},
            "architecture_config": {},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "synthetic_data": False,
            "validation_status": "not_validated",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Not fitted; no artifact or real evaluation evidence exists."
            ],
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "rbf-svm",
            "display_name": "RBF Support Vector Machine",
            "model_family": "rbf_svm",
            "model_version": None,
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "training_dataset_id": None,
            "disease_classes": None,
            "expected_spectral_dimensions": None,
            "required_spectral_bands": None,
            "required_preprocessing": ["training-fold StandardScaler", "spectral features"],
            "preprocessing_config": {},
            "architecture_config": {},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "synthetic_data": False,
            "validation_status": "not_validated",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Not fitted; no artifact or real evaluation evidence exists."
            ],
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "random-forest",
            "display_name": "Random Forest",
            "model_family": "random_forest",
            "model_version": None,
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "training_dataset_id": None,
            "disease_classes": None,
            "expected_spectral_dimensions": None,
            "required_spectral_bands": None,
            "required_preprocessing": ["spectral features"],
            "preprocessing_config": {},
            "architecture_config": {},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "synthetic_data": False,
            "validation_status": "not_validated",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Not fitted; no artifact or real evaluation evidence exists."
            ],
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "compact-3d-cnn",
            "display_name": "Compact 3D-CNN",
            "model_family": "3d_cnn",
            "model_version": None,
            "architecture_type": "3d_cnn",
            "availability_status": "synthetic_smoke_test_only",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "training_dataset_id": "synthetic_software_fixture",
            "disease_classes": None,
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_spectral_bands": 204,
            "required_preprocessing": ["numeric finite cube", "spectral patch extraction"],
            "preprocessing_config": {},
            "architecture_config": {"parameter_count": 32706},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 32706,
            "synthetic_data": True,
            "validation_status": "software_only",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Synthetic software smoke test only; never eligible for disease prediction."
            ],
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
        {
            "model_id": "compact-vit",
            "display_name": "Compact Vision Transformer",
            "model_family": "vision_transformer",
            "model_version": None,
            "architecture_type": "vision_transformer",
            "availability_status": "synthetic_smoke_test_only",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "training_dataset_id": "synthetic_software_fixture",
            "disease_classes": None,
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_spectral_bands": 204,
            "required_preprocessing": ["numeric finite cube", "volumetric patch projection"],
            "preprocessing_config": {},
            "architecture_config": {"parameter_count": 149314},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 149314,
            "synthetic_data": True,
            "validation_status": "software_only",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Synthetic software smoke test only; never eligible for disease prediction."
            ],
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
        {
            "model_id": "hybrid-3d-cnn-vit",
            "display_name": "Hybrid 3D-CNN + ViT",
            "model_family": "hybrid",
            "model_version": None,
            "architecture_type": "hybrid",
            "availability_status": "synthetic_smoke_test_only",
            "artifact_availability": "unavailable",
            "artifact_checksum_status": "unavailable",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "training_dataset_id": "synthetic_software_fixture",
            "disease_classes": None,
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_spectral_bands": 204,
            "required_preprocessing": ["numeric finite cube", "CNN and ViT patch extraction"],
            "preprocessing_config": {},
            "architecture_config": {"parameter_count": 190534},
            "evaluation": None,
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 190534,
            "synthetic_data": True,
            "validation_status": "software_only",
            "inference_eligible": False,
            "eligibility_rejection_reasons": [
                "Synthetic software smoke test only; never eligible for disease prediction."
            ],
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
    ]
    discovered, errors = discover_model_artifacts(manifest_root) if manifest_root else discover_model_artifacts()
    models.extend(discovered)
    if include_discovery_errors:
        return models, errors
    return models
