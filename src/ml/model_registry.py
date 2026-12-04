from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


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


def unified_model_registry() -> list[dict[str, Any]]:
    """Single registry for classical and deep-learning model families."""
    return [
        {
            "model_id": "dummy-classifier",
            "display_name": "Dummy Classifier",
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "expected_spectral_dimensions": None,
            "required_preprocessing": ["documented feature matrix"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "limitations": ["Real labels and biological plant groups are unavailable."],
        },
        {
            "model_id": "logistic-regression",
            "display_name": "Logistic Regression",
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "expected_spectral_dimensions": None,
            "required_preprocessing": ["training-fold StandardScaler", "spectral features"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "rbf-svm",
            "display_name": "RBF Support Vector Machine",
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "expected_spectral_dimensions": None,
            "required_preprocessing": ["training-fold StandardScaler", "spectral features"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "random-forest",
            "display_name": "Random Forest",
            "architecture_type": "classical",
            "availability_status": "unavailable",
            "training_status": "untrained",
            "evaluation_status": "not_evaluated",
            "dataset_provenance": None,
            "expected_spectral_dimensions": None,
            "required_preprocessing": ["spectral features"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": None,
            "limitations": ["Not fitted; no real supervised evaluation."],
        },
        {
            "model_id": "compact-3d-cnn",
            "display_name": "Compact 3D-CNN",
            "architecture_type": "3d_cnn",
            "availability_status": "synthetic_smoke_test_only",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_preprocessing": ["numeric finite cube", "spectral patch extraction"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 32706,
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
        {
            "model_id": "compact-vit",
            "display_name": "Compact Vision Transformer",
            "architecture_type": "vision_transformer",
            "availability_status": "synthetic_smoke_test_only",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_preprocessing": ["numeric finite cube", "volumetric patch projection"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 149314,
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
        {
            "model_id": "hybrid-3d-cnn-vit",
            "display_name": "Hybrid 3D-CNN + ViT",
            "architecture_type": "hybrid",
            "availability_status": "synthetic_smoke_test_only",
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "dataset_provenance": "Synthetic deterministic fixture",
            "expected_spectral_dimensions": [1, 204, "patch_height", "patch_width"],
            "required_preprocessing": ["numeric finite cube", "CNN and ViT patch extraction"],
            "class_mapping": None,
            "artifact_checksum": None,
            "parameter_count": 190534,
            "limitations": ["Synthetic software smoke test only; must not be used for disease prediction."],
        },
    ]
