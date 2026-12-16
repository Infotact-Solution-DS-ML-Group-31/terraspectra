"""Validated model artifact manifests and safe, non-executing discovery."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "data" / "processed" / "models"
MANIFEST_ROOT = MODEL_ROOT / "manifests"
ARTIFACT_ROOT = MODEL_ROOT / "artifacts"
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
METRIC_NAMES = {
    "accuracy", "balanced_accuracy", "precision", "recall", "f1",
    "macro_precision", "macro_recall", "macro_f1", "roc_auc",
}


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: float | None = None
    balanced_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    macro_precision: float | None = None
    macro_recall: float | None = None
    macro_f1: float | None = None
    roc_auc: float | None = None
    per_class: dict[str, dict[str, float | None]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def metric_values_in_range(self):
        for key in METRIC_NAMES:
            value = getattr(self, key)
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{key} must be between 0 and 1 or null")
        for class_name, values in self.per_class.items():
            for metric, value in values.items():
                if metric not in {"accuracy", "precision", "recall", "f1", "roc_auc"}:
                    raise ValueError(f"unsupported per-class metric: {metric}")
                if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                    raise ValueError(f"per_class.{class_name}.{metric} must be between 0 and 1 or null")
        return self



class EvaluationEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_id: str | None = None

    dataset_domain: str | None = None

    protocol: str | None = None

    evaluation_sample_count: int | None = Field(
        default=None,
        ge=0,
    )

    independent_biological_group_count: int | None = Field(
        default=None,
        ge=0,
    )

    metrics: EvaluationMetrics | None = None

    confusion_matrix: list[list[int]] | None = None

    confusion_matrix_labels: list[str] | None = None

    training_curves: dict[str, list[float]] | None = None

    aggregation_method: Literal[
        "mean_seed_pooled_metrics"
    ] | None = None

    evaluation_seed_count: int | None = Field(
        default=None,
        ge=2,
        le=100,
        strict=True,
    )

    evaluation_prediction_count: int | None = Field(
        default=None,
        gt=0,
        strict=True,
    )

    evaluation_seeds: list[int] | None = None

    seed_metrics: dict[
        str,
        EvaluationMetrics
    ] | None = None

    seed_confusion_matrices: dict[
        str,
        list[list[int]]
    ] | None = None

    seed_macro_f1_std: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    @model_validator(mode="after")
    def validate_confusion_matrix(self):

        matrix = self.confusion_matrix
        labels = self.confusion_matrix_labels

        if matrix is not None:

            if (
                not matrix
                or any(
                    len(row) != len(matrix)
                    for row in matrix
                )
            ):
                raise ValueError(
                    "confusion_matrix must be a non-empty square matrix"
                )

            if any(
                not isinstance(value, int)
                or value < 0
                for row in matrix
                for value in row
            ):
                raise ValueError(
                    "confusion_matrix values must be non-negative integers"
                )

            if (
                labels is None
                or len(labels) != len(matrix)
                or len(set(labels)) != len(labels)
            ):
                raise ValueError(
                    "confusion_matrix_labels must uniquely match matrix dimensions"
                )

            if (
                self.evaluation_sample_count is not None
                and sum(map(sum, matrix))
                != self.evaluation_sample_count
            ):
                raise ValueError(
                    "confusion_matrix total must equal evaluation_sample_count"
                )

        elif (
            labels is not None
            and self.aggregation_method is None
            and self.seed_confusion_matrices is None
        ):
            raise ValueError(
                "confusion_matrix_labels require a confusion_matrix"
            )

        for series, values in (
            self.training_curves or {}
        ).items():

            if (
                not series
                or any(
                    not math.isfinite(value)
                    for value in values
                )
            ):
                raise ValueError(
                    "training_curves must contain finite values"
                )

        return self


    @model_validator(mode="after")
    def validate_repeated_seed_evaluation(self):

        repeated_fields = (
            self.evaluation_seed_count,
            self.evaluation_prediction_count,
            self.evaluation_seeds,
            self.seed_metrics,
            self.seed_confusion_matrices,
            self.seed_macro_f1_std,
        )

        if self.aggregation_method is None:

            if any(
                value is not None
                for value in repeated_fields
            ):
                raise ValueError(
                    "Repeated-seed evidence requires an aggregation method."
                )

            return self

        if any(
            value is None
            for value in repeated_fields
        ):
            raise ValueError(
                "Incomplete repeated-seed evaluation evidence."
            )

        if (
            self.evaluation_sample_count is None
            or self.evaluation_sample_count <= 0
        ):
            raise ValueError(
                "Repeated-seed evaluation requires a positive sample count."
            )

        if self.metrics is None:

            raise ValueError(
                "Repeated-seed evaluation requires aggregate metrics."
            )

        if self.confusion_matrix is not None:

            raise ValueError(
                "Repeated-seed evaluation must use separate seed confusion matrices."
            )

        seeds = self.evaluation_seeds

        if (
            len(seeds) != self.evaluation_seed_count
            or len(set(seeds)) != len(seeds)
            or any(
                type(seed) is not int
                or not 0 <= seed < 2**32
                for seed in seeds
            )
        ):
            raise ValueError(
                "Invalid evaluation seeds."
            )

        expected_predictions = (
            self.evaluation_sample_count
            * self.evaluation_seed_count
        )

        if (
            self.evaluation_prediction_count
            != expected_predictions
        ):
            raise ValueError(
                "Repeated-seed prediction count mismatch."
            )

        expected_keys = {
            str(seed)
            for seed in seeds
        }

        if (
            set(self.seed_metrics) != expected_keys
            or set(self.seed_confusion_matrices)
            != expected_keys
        ):
            raise ValueError(
                "Seed evidence keys do not match evaluation seeds."
            )

        labels = self.confusion_matrix_labels

        if (
            not labels
            or len(set(labels)) != len(labels)
        ):
            raise ValueError(
                "Repeated-seed confusion matrix labels are invalid."
            )

        class_count = len(labels)
        reference_support = None

        for seed in seeds:

            matrix = self.seed_confusion_matrices[
                str(seed)
            ]

            if (
                len(matrix) != class_count
                or any(
                    len(row) != class_count
                    for row in matrix
                )
                or any(
                    type(value) is not int
                    or value < 0
                    for row in matrix
                    for value in row
                )
            ):
                raise ValueError(
                    "Invalid seed confusion matrix."
                )

            if (
                sum(map(sum, matrix))
                != self.evaluation_sample_count
            ):
                raise ValueError(
                    "Seed confusion matrix total mismatch."
                )

            support = [
                sum(row)
                for row in matrix
            ]

            if reference_support is None:

                reference_support = support

            elif support != reference_support:

                raise ValueError(
                    "Class support differs across evaluation seeds."
                )

        required_metrics = (
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        )

        for name in required_metrics:

            values = [
                getattr(
                    self.seed_metrics[str(seed)],
                    name,
                )
                for seed in seeds
            ]

            aggregate = getattr(
                self.metrics,
                name,
            )

            if (
                aggregate is None
                or any(
                    value is None
                    for value in values
                )
            ):
                raise ValueError(
                    f"Missing repeated-seed metric: {name}"
                )

            expected = sum(values) / len(values)

            if not math.isclose(
                aggregate,
                expected,
                rel_tol=0,
                abs_tol=1e-10,
            ):
                raise ValueError(
                    f"Aggregate seed metric mismatch: {name}"
                )

        f1_values = [
            self.seed_metrics[str(seed)].macro_f1
            for seed in seeds
        ]

        mean_f1 = (
            sum(f1_values)
            / len(f1_values)
        )

        expected_std = math.sqrt(
            sum(
                (value - mean_f1) ** 2
                for value in f1_values
            )
            / (len(f1_values) - 1)
        )

        if not math.isclose(
            self.seed_macro_f1_std,
            expected_std,
            rel_tol=0,
            abs_tol=1e-10,
        ):
            raise ValueError(
                "Seed macro F1 standard deviation mismatch."
            )

        return self

class ModelArtifactManifest(BaseModel):
    """Portable manifest describing model provenance and evaluation evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    model_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model_family: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
    architecture_config: dict[str, Any] = Field(default_factory=dict)
    input_dimensions: list[int | str] | None = None
    training_status: Literal[
        "untrained", "synthetic_smoke_test_only", "trained_not_validated",
        "evaluated_on_real_data", "unknown",
    ] = "unknown"
    training_dataset_id: str | None = None
    dataset_provenance: str | None = None
    crop_species: str | None = None
    task_definition: str | None = None
    disease_classes: list[str] | None = None
    class_mapping: dict[str, str] | None = None
    biological_group_counts: dict[str, int] | None = None
    training_sample_count: int | None = Field(default=None, ge=0)
    evaluation_sample_count: int | None = Field(default=None, ge=0)
    evaluation_protocol: str | None = None
    required_spectral_bands: int | None = Field(default=None, gt=0, le=4096)
    verified_wavelengths_required: bool | None = None
    required_wavelengths_nm: list[float] | None = None
    wavelength_tolerance_nm: float = Field(default=0.0, ge=0.0, le=10.0)
    measurement_units: str | None = None
    calibration_requirements: list[str] | None = None
    sensor_id: str | None = None
    roi_required: bool = False
    input_representation: Literal[
        "mean_spectrum_v1", "spectral_spatial_patch_v1",
    ] | None = None
    artifact_format: Literal[
        "safe-classical-json-v1",
        "safe-classical-json-v2",
        "torch-state-dict-v1",
        "safe-spectral-neural-json-v1",
    ] | None = None
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    artifact_path: str | None = None
    artifact_checksum_sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    framework: str | None = None
    framework_version: str | None = None
    evaluation: EvaluationEvidence | None = None
    synthetic_data: bool = False
    validation_status: Literal[
        "not_validated", "validated", "rejected", "software_only", "unknown",
    ] = "not_validated"
    inference_eligible: bool = False
    eligibility_rejection_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evaluation_provenance(self):
        if self.required_wavelengths_nm is not None:
            if (
                any(not math.isfinite(value) for value in self.required_wavelengths_nm)
                or any(
                    right <= left
                    for left, right in zip(
                        self.required_wavelengths_nm,
                        self.required_wavelengths_nm[1:],
                    )
                )
            ):
                raise ValueError("required_wavelengths_nm must be finite and strictly increasing")
            if (
                self.required_spectral_bands is not None
                and len(self.required_wavelengths_nm) != self.required_spectral_bands
            ):
                raise ValueError("required_wavelengths_nm count must match required_spectral_bands")
        if (
         self.artifact_format in {
         "safe-classical-json-v1",
         "safe-classical-json-v2",
    }
         and self.framework not in {None, "scikit-learn"}
):
         raise ValueError(
            "Safe classical JSON artifacts require "
            "the scikit-learn framework"
    )
        if self.artifact_format == "torch-state-dict-v1" and self.framework not in {None, "pytorch"}:
            raise ValueError("torch-state-dict-v1 artifacts require the pytorch framework")
        if self.artifact_format == "safe-spectral-neural-json-v1":
            if self.framework != "pytorch":
                raise ValueError(
                    "Safe spectral neural artifacts require PyTorch."
                )

            if self.model_family not in {
                "spectral_mlp",
                "spectral_cnn1d",
            }:
                raise ValueError(
                    "Unsupported spectral neural model family."
                )

            if self.input_representation != "mean_spectrum_v1":
                raise ValueError(
                    "Spectral neural artifacts require mean spectra."
                )

            if (
                self.required_spectral_bands != 204
                or self.input_dimensions != [204]
                or self.disease_classes != ["non", "oui", "sain"]
            ):
                raise ValueError(
                    "Invalid spectral neural model dimensions or classes."
                )

            if (
                self.training_status != "trained_not_validated"
                or self.validation_status != "not_validated"
                or self.synthetic_data
                or self.inference_eligible
                or self.evaluation is not None
            ):
                raise ValueError(
                    "Spectral neural artifacts are restricted to "
                    "unvalidated experimental final models."
                )

            if (
                not self.artifact_path
                or not self.artifact_checksum_sha256
                or not self.framework_version
                or self.training_sample_count != 204
            ):
                raise ValueError(
                    "Incomplete spectral neural artifact provenance."
                )
        if self.evaluation is None:
            return self
        if (
            self.evaluation_sample_count is not None
            and self.evaluation.evaluation_sample_count is not None
            and self.evaluation_sample_count != self.evaluation.evaluation_sample_count
        ):
            raise ValueError("manifest and evaluation sample counts must agree")
        if self.disease_classes and self.evaluation.confusion_matrix_labels:
            if set(self.disease_classes) != set(self.evaluation.confusion_matrix_labels):
                raise ValueError("confusion matrix labels must match disease_classes")
        if self.disease_classes and self.evaluation.metrics:
            unknown_classes = set(self.evaluation.metrics.per_class) - set(self.disease_classes)
            if unknown_classes:
                raise ValueError("per-class metrics contain labels outside disease_classes")
        return self


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact_path(relative_path: str) -> Path:
    if not relative_path:
        raise ValueError("artifact_path must identify a file")
    candidate = PurePosixPath(relative_path.replace("\\", "/"))
    if candidate.is_absolute() or PureWindowsPath(relative_path).drive or ".." in candidate.parts:
        raise ValueError("artifact_path must be a relative path without traversal")
    artifact_candidate = ARTIFACT_ROOT / Path(*candidate.parts)
    if any(
        part.is_symlink()
        for part in (
            ARTIFACT_ROOT,
            *(ARTIFACT_ROOT / Path(*candidate.parts[:index + 1]) for index in range(len(candidate.parts))),
        )
    ):
        raise ValueError("artifact_path must not traverse symbolic links")
    resolved = artifact_candidate.resolve()
    if not resolved.is_relative_to(ARTIFACT_ROOT.resolve()):
        raise ValueError("artifact_path escapes the trusted model artifact directory")
    return resolved


def _eligibility_reasons(manifest: ModelArtifactManifest, artifact_status: str) -> list[str]:
    reasons = list(manifest.eligibility_rejection_reasons)
    if manifest.synthetic_data:
        reasons.append("Synthetic-data artifacts are not eligible for public disease inference.")
    if manifest.training_status != "evaluated_on_real_data":
        reasons.append("Training status is not evaluated_on_real_data.")
    if manifest.validation_status != "validated":
        reasons.append("Model validation status is not validated.")
    if not manifest.inference_eligible:
        reasons.append("Manifest does not declare inference eligibility.")
    if artifact_status != "verified":
        reasons.append("A present artifact with a matching trusted checksum is required.")
    evidence = manifest.evaluation
    if evidence is None or evidence.metrics is None:
        reasons.append("Evaluation evidence and metrics are unavailable.")
    if evidence is None or not evidence.independent_biological_group_count:
        reasons.append("Independent biological evaluation groups are not documented.")
    reasons.append("Public real-model inference is disabled during this implementation phase.")
    return list(dict.fromkeys(reasons))


def discover_model_artifacts(manifest_root: Path = MANIFEST_ROOT) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Read JSON manifests and hash artifacts; never import or deserialize a model."""
    manifest_root = Path(manifest_root).resolve()
    if not manifest_root.is_relative_to(MODEL_ROOT.resolve()):
        raise ValueError("Manifest discovery is restricted to the trusted model directory.")
    if not manifest_root.exists():
        return [], []

    entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: dict[tuple[str, str], Path] = {}
    duplicate_identities: set[tuple[str, str]] = set()
    for path in sorted(manifest_root.glob("*.json")):
        try:
            if not path.resolve().is_relative_to(manifest_root):
                raise ValueError("manifest path resolves outside the trusted manifest directory")
            if path.is_symlink():
                raise ValueError("manifest symbolic links are not permitted")
            if path.stat().st_size > 1_048_576:
                raise ValueError("manifest exceeds the 1 MiB size limit")
            raw = json.loads(path.read_text(encoding="utf-8"))
            manifest = ModelArtifactManifest.model_validate(raw)
            identity = (manifest.model_id, manifest.model_version)
            if identity in seen:
                if identity not in duplicate_identities:
                    entries = [
                        entry for entry in entries
                        if not (
                            entry["model_id"] == manifest.model_id
                            and entry["model_version"] == manifest.model_version
                        )
                    ]
                    errors.append({
                        "manifest": seen[identity].name,
                        "model_id": manifest.model_id,
                        "error": f"Duplicate model ID/version also declared in {path.name}.",
                    })
                    duplicate_identities.add(identity)
                errors.append({
                    "manifest": path.name,
                    "model_id": manifest.model_id,
                    "error": f"Duplicate model ID/version also declared in {seen[identity].name}.",
                })
                continue
            if identity in duplicate_identities:
                continue
            seen[identity] = path

            artifact_status = "unavailable"
            artifact_checksum_status = "unavailable"
            artifact_path: Path | None = None
            if manifest.artifact_path is not None:
                artifact_path = validate_artifact_path(manifest.artifact_path)
                if artifact_path.is_file():
                    if artifact_path.stat().st_size > MAX_ARTIFACT_BYTES:
                        raise ValueError("model artifact exceeds the 256 MiB size limit")
                    artifact_status = "available"
                    if manifest.artifact_checksum_sha256:
                        actual = sha256_file(artifact_path)
                        artifact_checksum_status = (
                            "verified" if actual.lower() == manifest.artifact_checksum_sha256.lower()
                            else "mismatch"
                        )
                        if artifact_checksum_status == "verified":
                            artifact_status = "verified"
                    else:
                        artifact_checksum_status = "missing"

            record = manifest.model_dump(mode="json")
            record.update({
                "architecture_type": manifest.model_family,
                "parameter_count": (
                          manifest.architecture_config.get("parameter_count")
                          if type(
                          manifest.architecture_config.get("parameter_count")
                          ) is int
                          and manifest.architecture_config["parameter_count"] > 0
                          else None
                  ),
                "expected_spectral_dimensions": manifest.input_dimensions,
                "manifest_sha256": sha256_file(path),
                "availability_status": (
                    "invalid_artifact" if artifact_checksum_status == "mismatch"
                    else ("artifact_available" if artifact_status == "verified" else "unavailable")
                ),
                "artifact_availability": artifact_status,
                "artifact_checksum_status": artifact_checksum_status,
                "evaluation_status": (
                    "evaluated" if manifest.evaluation and manifest.evaluation.metrics else "not_evaluated"
                ),
                "inference_eligible": False,
                "eligibility_rejection_reasons": _eligibility_reasons(manifest, artifact_status),
                "manifest_source": path.name,
            })
            entries.append(record)
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            errors.append({"manifest": path.name, "error": f"{type(exc).__name__}: {exc}"})
    return entries, errors


def evaluation_compatibility(left: dict[str, Any], right: dict[str, Any]) -> tuple[bool, str | None]:
    """Return whether two evaluation results share task, classes, domain, and protocol."""
    required = {
        "task_definition": "task definitions are missing",
        "crop_species": "crop species are missing",
        "disease_classes": "class definitions are missing",
        "class_mapping": "class mappings are missing",
        "evaluation_protocol": "evaluation protocols are missing",
    }
    for key, reason in required.items():
        if not left.get(key) or not right.get(key):
            return False, reason
    checks = (
        ("task_definition", "task definitions differ"),
        ("crop_species", "crop species differ"),
        ("disease_classes", "class definitions differ"),
        ("class_mapping", "class mappings differ"),
        ("evaluation_protocol", "evaluation protocols differ"),
    )
    for key, reason in checks:
        if left.get(key) != right.get(key):
            return False, reason
    left_eval, right_eval = left.get("evaluation") or {}, right.get("evaluation") or {}
    def has_recorded_metric(evaluation: dict[str, Any]) -> bool:
        metrics = evaluation.get("metrics") or {}
        return any(
            value is not None
            for key, value in metrics.items()
            if key != "per_class" and not isinstance(value, dict)
        ) or any(
            value is not None
            for class_metrics in metrics.get("per_class", {}).values()
            for value in class_metrics.values()
        )

    if not has_recorded_metric(left_eval) or not has_recorded_metric(right_eval):
        return False, "recorded evaluation metrics are missing"
    if not left_eval.get("dataset_domain") or not right_eval.get("dataset_domain"):
        return False, "evaluation dataset domains are missing"
    if not left_eval.get("protocol") or not right_eval.get("protocol"):
        return False, "evaluation protocols are missing"
    if left_eval.get("dataset_domain") != right_eval.get("dataset_domain"):
        return False, "evaluation dataset domains differ"
    if left_eval.get("protocol") != right_eval.get("protocol"):
        return False, "evaluation protocols differ"
    if left_eval.get("aggregation_method") != right_eval.get("aggregation_method"):
        return False, "evaluation aggregation methods differ"
    if left_eval.get("aggregation_method") is not None:
        if left_eval.get("evaluation_seed_count") != right_eval.get("evaluation_seed_count"):
            return False, "evaluation seed counts differ"
        if left_eval.get("evaluation_seeds") != right_eval.get("evaluation_seeds"):
            return False, "evaluation seed sets differ"
    return True, None
