"""Checksum-gated inference adapters for explicitly registered model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.data.ingestion.base import LoadedCube
from src.ml.model_artifacts import (
    MAX_ARTIFACT_BYTES,
    MODEL_ROOT,
    ModelArtifactManifest,
    sha256_file,
)


MAX_TRUST_REGISTRY_BYTES = 1_048_576
MAX_SAFE_CLASSICAL_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_TORCH_BATCH_BYTES = 32 * 1024 * 1024
PUBLIC_REAL_INFERENCE_ENABLED = False
ScoreType = Literal["uncalibrated_class_probabilities", "decision_scores"]


class InferenceRuntimeError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class TrustedRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=128)
    model_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
    manifest_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    artifact_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    promotion_evidence_path: str = Field(min_length=1, max_length=256)
    promotion_evidence_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    status: Literal["approved", "revoked"]
    purpose: Literal["public_real_inference", "internal_software_test"]
    registered_by: str = Field(min_length=1, max_length=128)
    independently_reviewed_by: str = Field(min_length=1, max_length=128)
    review_id: str = Field(min_length=1, max_length=128)


class PromotionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    model_id: str
    model_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
    manifest_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    artifact_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    evaluation_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    decision: Literal["approved", "rejected"]
    registered_by: str = Field(min_length=1, max_length=128)
    independently_reviewed_by: str = Field(min_length=1, max_length=128)
    review_id: str = Field(min_length=1, max_length=128)


class TrustedRegistrationFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    registrations: list[TrustedRegistration] = Field(default_factory=list)


@dataclass(frozen=True)
class RuntimePolicy:
    internal_software_test: bool = False
    allow_synthetic_artifacts: bool = False


@dataclass(frozen=True)
class RuntimePrediction:
    predicted_class: str
    scores: dict[str, float] | None
    score_type: ScoreType | None
    processed_sample_count: int
    duration_ms: float
    preprocessing_config: dict[str, Any]
    artifact_checksum_sha256: str
    manifest_sha256: str
    promotion_review_id: str
    synthetic_data: bool
    validation_status: str
    training_dataset_id: str | None
    evaluation_dataset_id: str | None
    evaluation_protocol: str | None


def _safe_json_load(path: Path, limit: int, expected_checksum: str) -> Any:
    if path.stat().st_size > limit:
        raise InferenceRuntimeError("artifact_too_large", "The registered model artifact exceeds its size limit.")

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value

    try:
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest().lower() != expected_checksum.lower():
            raise InferenceRuntimeError("checksum_mismatch", "The model artifact changed during loading.")
        return json.loads(encoded.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except InferenceRuntimeError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise InferenceRuntimeError("invalid_artifact", "The registered model artifact is not valid JSON.") from exc


def _json_scalar(value: Any) -> str | int | float | bool:
    scalar = value.item() if isinstance(value, np.generic) else value
    if isinstance(scalar, (str, int, float, bool)) and (
        not isinstance(scalar, float) or math.isfinite(scalar)
    ):
        return scalar
    raise ValueError("model classes must be finite JSON scalar values")


def _finite_array(value: Any, name: str, ndim: int | None = None) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InferenceRuntimeError("invalid_artifact", f"Registered model {name} has invalid numeric data.") from exc
    if (ndim is not None and array.ndim != ndim) or not np.isfinite(array).all():
        raise InferenceRuntimeError("invalid_artifact", f"Registered model {name} has invalid dimensions or non-finite values.")
    return array


def export_safe_classical_artifact(pipeline: Any, model_family: str, output_path: Path) -> str:
    """Export a fitted supported sklearn pipeline to non-executable JSON arrays."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != ["scaler", "model"]:
        raise ValueError("Only the fitted scaler/model pipeline produced by train_baseline is supported.")
    scaler = pipeline.named_steps["scaler"]
    estimator = pipeline.named_steps["model"]
    if not isinstance(scaler, StandardScaler) or not hasattr(scaler, "scale_"):
        raise ValueError("The pipeline must contain a fitted StandardScaler.")
    classes = [_json_scalar(value) for value in estimator.classes_]
    feature_count = int(scaler.n_features_in_)
    with_mean = getattr(scaler, "with_mean")
    with_std = getattr(scaler, "with_std")
    scaler_data = {
        "mean": np.asarray(scaler.mean_ if with_mean else np.zeros(feature_count), dtype=float).tolist(),
        "scale": np.asarray(scaler.scale_ if with_std else np.ones(feature_count), dtype=float).tolist(),
    }

    if isinstance(estimator, DummyClassifier):
        if getattr(estimator, "strategy") != "most_frequent":
            raise ValueError("Only DummyClassifier(strategy='most_frequent') is supported.")
        model_data = {
            "kind": "dummy_most_frequent",
            "classes": classes,
            "class_prior": np.asarray(estimator.class_prior_, dtype=float).tolist(),
        }
    elif isinstance(estimator, LogisticRegression):
        model_data = {
            "kind": "logistic_regression",
            "classes": classes,
            "coef": np.asarray(estimator.coef_, dtype=float).tolist(),
            "intercept": np.asarray(estimator.intercept_, dtype=float).tolist(),
        }
    elif (
        isinstance(estimator, SVC)
        and getattr(estimator, "kernel") == "rbf"
        and getattr(estimator, "probability") in (False, "deprecated")
    ):
        if len(classes) != 2:
            raise ValueError("Safe RBF SVM export currently supports binary classifiers only.")
        model_data = {
            "kind": "svm_rbf_binary",
            "classes": classes,
            "support_vectors": np.asarray(estimator.support_vectors_, dtype=float).tolist(),
            "dual_coef": np.asarray(estimator.dual_coef_, dtype=float).tolist(),
            "intercept": np.asarray(estimator.intercept_, dtype=float).tolist(),
            "gamma": float(getattr(estimator, "_gamma")),
        }
    elif isinstance(estimator, RandomForestClassifier):
        trees = []
        for tree_estimator in estimator.estimators_:
            tree = tree_estimator.tree_
            children_left = getattr(tree, "children_left")
            children_right = getattr(tree, "children_right")
            feature = getattr(tree, "feature")
            threshold = getattr(tree, "threshold")
            trees.append({
                "children_left": children_left.astype(int).tolist(),
                "children_right": children_right.astype(int).tolist(),
                "feature": feature.astype(int).tolist(),
                "threshold": threshold.astype(float).tolist(),
                "value": tree.value[:, 0, :].astype(float).tolist(),
            })
        model_data = {"kind": "random_forest", "classes": classes, "trees": trees}
    else:
        raise ValueError(f"Unsupported classifier for safe export: {type(estimator).__name__}.")

    payload = {
        "format": "terraspectra.safe-classical-json-v1",
        "model_family": model_family,
        "feature_count": feature_count,
        "scaler": scaler_data,
        "estimator": model_data,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_SAFE_CLASSICAL_ARTIFACT_BYTES:
        raise ValueError("Exported safe model exceeds the 64 MiB artifact limit.")
    temporary = output_path.with_name(f".{output_path.name}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(encoded).hexdigest()


def _validate_safe_classical_model(payload: Any, manifest: ModelArtifactManifest) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {
        "format", "model_family", "feature_count", "scaler", "estimator",
    }:
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact has an invalid structure.")
    if payload["format"] != "terraspectra.safe-classical-json-v1":
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact format is unsupported.")
    if payload["model_family"] != manifest.model_family:
        raise InferenceRuntimeError("invalid_artifact", "The artifact model family does not match its manifest.")
    count = payload["feature_count"]
    if not isinstance(count, int) or count <= 0 or count > 4096:
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact feature count is invalid.")
    scaler = payload["scaler"]
    estimator = payload["estimator"]
    if not isinstance(scaler, dict) or set(scaler) != {"mean", "scale"} or not isinstance(estimator, dict):
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact preprocessing is invalid.")
    mean = _finite_array(scaler["mean"], "scaler mean", 1)
    scale = _finite_array(scaler["scale"], "scaler scale", 1)
    if mean.size != count or scale.size != count or np.any(scale <= 0):
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact scaler dimensions are invalid.")
    classes = estimator.get("classes")
    if not isinstance(classes, list) or not 2 <= len(classes) <= 256:
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact class list is invalid.")
    if len(set(map(str, classes))) != len(classes):
        raise InferenceRuntimeError("invalid_artifact", "The safe classical artifact contains duplicate classes.")
    kind = estimator.get("kind")
    expected_kinds = {
        "dummy_classifier": "dummy_most_frequent",
        "logistic_regression": "logistic_regression",
        "rbf_svm": "svm_rbf_binary",
        "random_forest": "random_forest",
    }
    if expected_kinds.get(manifest.model_family) != kind:
        raise InferenceRuntimeError("invalid_artifact", "The safe estimator does not match the manifest model family.")
    if kind == "dummy_most_frequent":
        prior = _finite_array(estimator.get("class_prior"), "class prior", 1)
        if prior.size != len(classes) or np.any(prior < 0) or not np.isclose(prior.sum(), 1.0):
            raise InferenceRuntimeError("invalid_artifact", "The dummy classifier prior is invalid.")
    elif kind == "logistic_regression":
        coef = _finite_array(estimator.get("coef"), "logistic coefficients", 2)
        intercept = _finite_array(estimator.get("intercept"), "logistic intercept", 1)
        expected_rows = 1 if len(classes) == 2 else len(classes)
        if coef.shape != (expected_rows, count) or intercept.size != expected_rows:
            raise InferenceRuntimeError("invalid_artifact", "The logistic-regression dimensions are invalid.")
    elif kind == "svm_rbf_binary":
        if len(classes) != 2:
            raise InferenceRuntimeError("invalid_artifact", "The RBF SVM artifact is not binary.")
        support = _finite_array(estimator.get("support_vectors"), "support vectors", 2)
        dual = _finite_array(estimator.get("dual_coef"), "dual coefficients", 2)
        intercept = _finite_array(estimator.get("intercept"), "SVM intercept", 1)
        gamma = estimator.get("gamma")
        if support.shape[1] != count or dual.shape != (1, support.shape[0]) or intercept.size != 1:
            raise InferenceRuntimeError("invalid_artifact", "The RBF SVM dimensions are invalid.")
        if not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma <= 0:
            raise InferenceRuntimeError("invalid_artifact", "The RBF SVM gamma is invalid.")
    elif kind == "random_forest":
        trees = estimator.get("trees")
        if not isinstance(trees, list) or not trees or len(trees) > 2000:
            raise InferenceRuntimeError("invalid_artifact", "The random forest tree list is invalid.")
        for tree in trees:
            if not isinstance(tree, dict) or set(tree) != {
                "children_left", "children_right", "feature", "threshold", "value",
            }:
                raise InferenceRuntimeError("invalid_artifact", "A random forest tree has an invalid structure.")
            left = tree["children_left"]
            right = tree["children_right"]
            features = tree["feature"]
            thresholds = _finite_array(tree["threshold"], "tree thresholds", 1)
            values = _finite_array(tree["value"], "tree values", 2)
            node_count = len(left) if isinstance(left, list) else 0
            if (
                node_count == 0 or node_count > 1_000_000
                or not isinstance(right, list) or len(right) != node_count
                or not isinstance(features, list) or len(features) != node_count
                or thresholds.size != node_count or values.shape != (node_count, len(classes))
                or np.any(values < 0)
                or any(not isinstance(node, int) or node < -1 or node >= node_count for node in left + right)
                or any(not isinstance(feature, int) or feature < -2 or feature >= count for feature in features)
            ):
                raise InferenceRuntimeError("invalid_artifact", "A random forest tree has invalid dimensions.")
            state = bytearray(node_count)
            stack = [(0, 0, False)]
            visited_count = 0
            while stack:
                node, depth, exiting = stack.pop()
                if depth > 4096:
                    raise InferenceRuntimeError("invalid_artifact", "A random forest tree exceeds the supported depth.")
                if exiting:
                    state[node] = 2
                    continue
                if state[node] != 0:
                    raise InferenceRuntimeError("invalid_artifact", "A random forest tree contains a cycle or shared node.")
                state[node] = 1
                visited_count += 1
                left_node, right_node = left[node], right[node]
                leaf = left_node == -1 and right_node == -1
                if leaf:
                    if features[node] != -2:
                        raise InferenceRuntimeError("invalid_artifact", "A random forest leaf has an invalid feature index.")
                else:
                    if left_node < 0 or right_node < 0 or features[node] < 0:
                        raise InferenceRuntimeError("invalid_artifact", "A random forest split node is malformed.")
                    stack.append((node, depth, True))
                    stack.append((right_node, depth + 1, False))
                    stack.append((left_node, depth + 1, False))
                if visited_count > node_count:
                    raise InferenceRuntimeError("invalid_artifact", "A random forest tree node count is invalid.")
            if visited_count != node_count:
                raise InferenceRuntimeError("invalid_artifact", "A random forest tree contains unreachable nodes.")
    else:
        raise InferenceRuntimeError("invalid_artifact", "The safe classical estimator type is unsupported.")
    if manifest.required_spectral_bands and count != manifest.required_spectral_bands:
        raise InferenceRuntimeError("invalid_artifact", "The classifier feature count does not match the manifest.")
    return payload


def _manifest_class_labels(manifest: ModelArtifactManifest, classes: list[Any]) -> list[str]:
    mapping = manifest.class_mapping or {}
    labels: list[str] = []
    for index, value in enumerate(classes):
        mapped = mapping.get(str(value), mapping.get(str(index)))
        if mapped is None and manifest.disease_classes and index < len(manifest.disease_classes):
            mapped = manifest.disease_classes[index]
        if mapped is None:
            raise InferenceRuntimeError("invalid_manifest", "The manifest does not map every model output to a class.")
        labels.append(mapped)
    if len(set(labels)) != len(labels):
        raise InferenceRuntimeError("invalid_manifest", "The manifest class mapping is not one-to-one.")
    if manifest.disease_classes and set(labels) != set(manifest.disease_classes):
        raise InferenceRuntimeError("invalid_manifest", "The model output mapping differs from the declared disease classes.")
    return labels


def _validate_real_promotion_requirements(manifest: ModelArtifactManifest) -> None:
    evidence = manifest.evaluation
    metrics = evidence.metrics if evidence else None
    has_metric = metrics is not None and (
        any(
            getattr(metrics, field) is not None
            for field in (
                "accuracy", "balanced_accuracy", "precision", "recall", "f1",
                "macro_precision", "macro_recall", "macro_f1", "roc_auc",
            )
        )
        or any(
            value is not None
            for class_metrics in metrics.per_class.values()
            for value in class_metrics.values()
        )
    )
    if not manifest.training_dataset_id or not manifest.dataset_provenance:
        raise InferenceRuntimeError("model_ineligible", "Real training dataset provenance is incomplete.")
    if not manifest.crop_species or not manifest.task_definition or len(manifest.disease_classes or []) < 2:
        raise InferenceRuntimeError("model_ineligible", "The model task, crop species, and disease classes must be documented.")
    if (
        not manifest.class_mapping
        or len(manifest.class_mapping) != len(manifest.disease_classes or [])
        or set(manifest.class_mapping.values()) != set(manifest.disease_classes or [])
    ):
        raise InferenceRuntimeError("model_ineligible", "The model class mapping is incomplete.")
    if (
        manifest.training_sample_count is None or manifest.training_sample_count <= 0
        or manifest.evaluation_sample_count is None or manifest.evaluation_sample_count <= 0
        or not manifest.evaluation_protocol
    ):
        raise InferenceRuntimeError("model_ineligible", "Training and evaluation sample counts and protocol are required.")
    if (
        evidence is None or not evidence.dataset_id or not evidence.dataset_domain
        or not evidence.protocol or not has_metric
        or evidence.independent_biological_group_count is None
        or evidence.independent_biological_group_count < 2
        or evidence.evaluation_sample_count != manifest.evaluation_sample_count
        or evidence.confusion_matrix is None
        or evidence.confusion_matrix_labels is None
        or set(evidence.confusion_matrix_labels) != set(manifest.disease_classes or [])
        or evidence.protocol != manifest.evaluation_protocol
    ):
        raise InferenceRuntimeError("model_ineligible", "Independent real biological-group evaluation evidence is incomplete.")
    if (
        manifest.verified_wavelengths_required is not True
        or not manifest.required_wavelengths_nm
        or not manifest.measurement_units
        or not manifest.calibration_requirements
    ):
        raise InferenceRuntimeError("model_ineligible", "Verified wavelengths, measurement units, and calibration requirements are mandatory.")


def _verify_input_compatibility(
    cube: LoadedCube,
    manifest: ModelArtifactManifest,
    roi_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    data = np.asarray(cube.data)
    if data.ndim != 3 or data.dtype.kind not in "biuf":
        raise InferenceRuntimeError("incompatible_input", "Inference input must be a numeric three-dimensional cube.")
    if cube.spectral_axis not in (0, 1, 2):
        raise InferenceRuntimeError("incompatible_input", "The input spectral axis is not validated.")
    canonical = np.moveaxis(data, cube.spectral_axis, 2)
    height, width, bands = canonical.shape
    if manifest.required_spectral_bands is None or bands != manifest.required_spectral_bands:
        raise InferenceRuntimeError("incompatible_input", "The input spectral band count does not match the model.")
    for start in range(0, height, 32):
        if not np.isfinite(canonical[start:start + 32]).all():
            raise InferenceRuntimeError("incompatible_input", "The input cube contains non-finite measurements.")
    expected = manifest.input_dimensions
    if expected and len(expected) == 3 and all(isinstance(value, int) for value in expected):
        if list(canonical.shape) != expected:
            raise InferenceRuntimeError("incompatible_input", "The input cube dimensions do not match the model.")

    metadata = cube.metadata
    if manifest.verified_wavelengths_required is True:
        if (
            cube.wavelengths is None or not metadata.wavelength_available
            or metadata.wavelength_units != "nm"
        ):
            raise InferenceRuntimeError("incompatible_input", "Verified nanometre wavelengths are required.")
    required_wavelengths = manifest.required_wavelengths_nm
    if required_wavelengths is not None:
        if cube.wavelengths is None:
            raise InferenceRuntimeError("incompatible_input", "The model requires a verified wavelength vector.")
        observed = np.asarray(cube.wavelengths, dtype=np.float64)
        if observed.shape != (bands,) or not np.allclose(
            observed, np.asarray(required_wavelengths), rtol=0.0,
            atol=manifest.wavelength_tolerance_nm,
        ):
            raise InferenceRuntimeError("incompatible_input", "The input wavelength vector is incompatible with the model.")
    if manifest.measurement_units and metadata.measurement_units != manifest.measurement_units:
        raise InferenceRuntimeError("incompatible_input", "The input measurement units do not match the model.")
    if manifest.calibration_requirements:
        if metadata.calibration_status not in manifest.calibration_requirements:
            raise InferenceRuntimeError("incompatible_input", "The input calibration status does not meet model requirements.")
    if manifest.sensor_id and metadata.sensor_id != manifest.sensor_id:
        raise InferenceRuntimeError("incompatible_input", "The input sensor does not match the model requirement.")
    if manifest.roi_required and roi_mask is None:
        raise InferenceRuntimeError("incompatible_input", "This model requires a validated ROI mask.")
    if roi_mask is not None:
        mask = np.asarray(roi_mask)
        if mask.dtype != np.bool_ or mask.shape != (height, width) or not mask.any():
            raise InferenceRuntimeError("incompatible_input", "The ROI mask must be a non-empty boolean image matching the cube.")
        roi_mask = mask
    return canonical, roi_mask


def _mean_spectrum(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    total = np.zeros(data.shape[2], dtype=np.float64)
    count = 0
    for row_start in range(0, data.shape[0], 32):
        rows = data[row_start:row_start + 32]
        if mask is None:
            total += np.sum(rows, axis=(0, 1), dtype=np.float64)
            count += rows.shape[0] * rows.shape[1]
        else:
            local_mask = mask[row_start:row_start + 32]
            if local_mask.any():
                total += np.sum(rows[local_mask], axis=0, dtype=np.float64)
                count += int(local_mask.sum())
    if count <= 0:
        raise InferenceRuntimeError("incompatible_input", "The selected ROI contains no pixels.")
    return total / count


def _classical_prediction(
    artifact: dict[str, Any],
    manifest: ModelArtifactManifest,
    data: np.ndarray,
    roi_mask: np.ndarray | None,
) -> tuple[str, dict[str, float] | None, ScoreType | None]:
    if manifest.input_representation != "mean_spectrum_v1":
        raise InferenceRuntimeError("invalid_manifest", "The safe classical runtime requires mean_spectrum_v1 input.")
    if (
        manifest.preprocessing_config.get("feature_extractor") != "mean_spectrum_v1"
        or manifest.preprocessing_config.get("scaler") != "fitted_standard_scaler"
    ):
        raise InferenceRuntimeError("invalid_manifest", "The fitted classical feature and scaling protocol is unsupported.")
    if roi_mask is not None and manifest.preprocessing_config.get("roi_mask_strategy") != "pixel_subset_mean_v1":
        raise InferenceRuntimeError("incompatible_input", "This model has no declared ROI-mask preprocessing protocol.")
    features = _mean_spectrum(data, roi_mask)
    if features.size != artifact["feature_count"]:
        raise InferenceRuntimeError("incompatible_input", "The input feature count does not match the fitted model.")
    features = (features - np.asarray(artifact["scaler"]["mean"])) / np.asarray(artifact["scaler"]["scale"])
    estimator = artifact["estimator"]
    classes = estimator["classes"]
    class_labels = _manifest_class_labels(manifest, classes)
    kind = estimator["kind"]
    if kind == "dummy_most_frequent":
        index = int(np.argmax(estimator["class_prior"]))
        return class_labels[index], None, None
    if kind == "logistic_regression":
        coef = np.asarray(estimator["coef"], dtype=np.float64)
        logits = coef @ features + np.asarray(estimator["intercept"], dtype=np.float64)
        if len(classes) == 2:
            positive = 1.0 / (1.0 + math.exp(-float(np.clip(logits[0], -709.0, 709.0))))
            probabilities = np.asarray([1.0 - positive, positive])
        else:
            logits -= logits.max()
            exp_logits = np.exp(logits)
            probabilities = exp_logits / exp_logits.sum()
        scores = {label: float(probabilities[i]) for i, label in enumerate(class_labels)}
        return class_labels[int(np.argmax(probabilities))], scores, "uncalibrated_class_probabilities"
    if kind == "svm_rbf_binary":
        support = np.asarray(estimator["support_vectors"], dtype=np.float64)
        delta = support - features
        kernel = np.exp(-float(estimator["gamma"]) * np.sum(delta * delta, axis=1))
        decision = float(np.dot(np.asarray(estimator["dual_coef"])[0], kernel) + estimator["intercept"][0])
        return class_labels[1 if decision > 0 else 0], {
            class_labels[0]: -decision, class_labels[1]: decision,
        }, "decision_scores"
    if kind == "random_forest":
        features = features.astype(np.float32)
        aggregate = np.zeros(len(classes), dtype=np.float64)

        for tree in estimator["trees"]:
            node = 0

            while tree["children_left"][node] != -1:
                feature = tree["feature"][node]

                node = (
                    tree["children_left"][node]
                    if float(features[feature]) <= tree["threshold"][node]
                    else tree["children_right"][node]
                )
            values = np.asarray(tree["value"][node], dtype=np.float64)

            if values.sum() > 0:
                aggregate += values / values.sum()
        aggregate /= len(estimator["trees"])
        scores = {
            label: float(aggregate[i])
            for i, label in enumerate(class_labels)
            }
        return(
             class_labels[int(np.argmax(aggregate))],
             scores,
             "uncalibrated_class_probabilities"
        )
    raise InferenceRuntimeError("invalid_artifact", "The safe classical estimator is unsupported.")


def _build_torch_model(manifest: ModelArtifactManifest):
    architecture = manifest.architecture_config
    if set(architecture) != {"type", "config"}:
        raise InferenceRuntimeError("invalid_manifest", "The PyTorch architecture object contains unsupported fields.")
    architecture_type = architecture.get("type")
    config_data = architecture.get("config")
    if not isinstance(architecture_type, str) or not isinstance(config_data, dict):
        raise InferenceRuntimeError("invalid_manifest", "A PyTorch architecture config is required.")

    def bounded_int(config: dict, key: str, default: int, minimum: int, maximum: int) -> int:
        value = config.get(key, default)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{key} is outside the supported architecture bounds.")
        return value

    def bounded_dropout(config: dict) -> None:
        value = config.get("dropout", 0.25)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value < 1.0:
            raise ValueError("dropout is outside the supported architecture bounds.")

    try:
        if architecture_type in {"compact_3d_cnn", "3d_cnn"}:
            if manifest.model_family != "3d_cnn":
                raise ValueError("Architecture type and model family differ.")
            from src.ml.deep_learning.cnn3d import Compact3DCNN
            from src.ml.deep_learning.config import CNN3DConfig
            bounded_int(config_data, "in_channels", 1, 1, 1)
            bounded_int(config_data, "spectral_bands", 204, 1, 4096)
            bounded_int(config_data, "num_classes", 2, 2, 256)
            bounded_int(config_data, "embedding_dim", 64, 1, 1024)
            bounded_int(config_data, "base_channels", 16, 1, 128)
            bounded_dropout(config_data)
            config = CNN3DConfig(**config_data)
            model = Compact3DCNN(config)
            expected_bands, expected_classes = config.spectral_bands, config.num_classes
        elif architecture_type in {"compact_vision_transformer", "vision_transformer"}:
            if manifest.model_family != "vision_transformer":
                raise ValueError("Architecture type and model family differ.")
            from src.ml.deep_learning.config import VisionTransformerConfig
            from src.ml.deep_learning.vision_transformer import CompactVisionTransformer
            bounded_int(config_data, "spectral_bands", 204, 1, 4096)
            bounded_int(config_data, "num_classes", 2, 2, 256)
            embedding = bounded_int(config_data, "embedding_dim", 64, 1, 1024)
            bounded_int(config_data, "depth", 2, 1, 12)
            heads = bounded_int(config_data, "num_heads", 4, 1, 32)
            bounded_int(config_data, "mlp_dim", 128, 1, 4096)
            bounded_int(config_data, "patch_spectral", 16, 1, 4096)
            bounded_int(config_data, "patch_height", 4, 1, 256)
            bounded_int(config_data, "patch_width", 4, 1, 256)
            bounded_dropout(config_data)
            if embedding % heads != 0:
                raise ValueError("Embedding dimension must be divisible by the number of attention heads.")
            config = VisionTransformerConfig(**config_data)
            model = CompactVisionTransformer(config)
            expected_bands, expected_classes = config.spectral_bands, config.num_classes
        elif architecture_type in {"hybrid_3d_cnn_vit", "hybrid"}:
            if manifest.model_family != "hybrid":
                raise ValueError("Architecture type and model family differ.")
            from src.ml.deep_learning.config import CNN3DConfig, HybridConfig, VisionTransformerConfig
            from src.ml.deep_learning.hybrid_model import Hybrid3DCNNViT
            cnn_data = config_data.get("cnn")
            transformer_data = config_data.get("transformer")
            if (
                set(config_data) - {"cnn", "transformer", "fusion_dim", "num_classes", "dropout"}
                or not isinstance(cnn_data, dict) or not isinstance(transformer_data, dict)
            ):
                raise ValueError("Nested CNN and transformer configs are required.")
            bounded_int(cnn_data, "in_channels", 1, 1, 1)
            bounded_int(cnn_data, "spectral_bands", 204, 1, 4096)
            bounded_int(cnn_data, "num_classes", 2, 2, 256)
            bounded_int(cnn_data, "embedding_dim", 64, 1, 1024)
            bounded_int(cnn_data, "base_channels", 16, 1, 128)
            bounded_dropout(cnn_data)
            bounded_int(transformer_data, "spectral_bands", 204, 1, 4096)
            bounded_int(transformer_data, "num_classes", 2, 2, 256)
            transformer_embedding = bounded_int(transformer_data, "embedding_dim", 64, 1, 1024)
            bounded_int(transformer_data, "depth", 2, 1, 12)
            transformer_heads = bounded_int(transformer_data, "num_heads", 4, 1, 32)
            bounded_int(transformer_data, "mlp_dim", 128, 1, 4096)
            bounded_int(transformer_data, "patch_spectral", 16, 1, 4096)
            bounded_int(transformer_data, "patch_height", 4, 1, 256)
            bounded_int(transformer_data, "patch_width", 4, 1, 256)
            bounded_dropout(transformer_data)
            bounded_int(config_data, "fusion_dim", 64, 1, 1024)
            bounded_int(config_data, "num_classes", 2, 2, 256)
            bounded_dropout(config_data)
            if transformer_embedding % transformer_heads != 0:
                raise ValueError("Transformer embedding dimension must be divisible by its number of heads.")
            cnn_config = CNN3DConfig(**cnn_data)
            transformer_config = VisionTransformerConfig(**transformer_data)
            config = HybridConfig(
                cnn=cnn_config,
                transformer=transformer_config,
                fusion_dim=config_data.get("fusion_dim", 64),
                num_classes=config_data.get("num_classes", 2),
                dropout=config_data.get("dropout", 0.25),
            )
            model = Hybrid3DCNNViT(config)
            expected_bands, expected_classes = cnn_config.spectral_bands, config.num_classes
        else:
            raise ValueError("Architecture is not in the runtime allowlist.")
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise InferenceRuntimeError("invalid_manifest", "The PyTorch architecture configuration is invalid.") from exc
    if expected_bands != manifest.required_spectral_bands or expected_classes != len(manifest.disease_classes or []):
        raise InferenceRuntimeError("invalid_manifest", "The PyTorch architecture dimensions differ from its manifest.")
    return model.cpu()


def _torch_prediction(
    artifact_path: Path,
    manifest: ModelArtifactManifest,
    checksum: str,
    data: np.ndarray,
    roi_mask: np.ndarray | None,
    batch_size: int,
) -> tuple[str, dict[str, float], int]:
    import torch
    from src.ml.deep_learning.checkpoints import load_checkpoint

    if manifest.input_representation != "spectral_spatial_patch_v1":
        raise InferenceRuntimeError("invalid_manifest", "PyTorch models require spectral_spatial_patch_v1 input.")
    preprocessing = manifest.preprocessing_config
    normalization = preprocessing.get("normalization", {"method": "identity"})
    patch_shape = preprocessing.get("patch_shape")
    if not isinstance(normalization, dict):
        raise InferenceRuntimeError("invalid_manifest", "The PyTorch normalization config must be an object.")
    if (
        not isinstance(patch_shape, list) or len(patch_shape) != 2
        or any(type(value) is not int or value <= 0 or value > 256 for value in patch_shape)
    ):
        raise InferenceRuntimeError("invalid_manifest", "A bounded positive patch_shape is required.")
    if roi_mask is not None and preprocessing.get("roi_mask_strategy") != "patch_intersects_v1":
        raise InferenceRuntimeError("incompatible_input", "This model has no declared ROI-mask patching protocol.")
    if preprocessing.get("prediction_aggregation") != "mean_patch_logits_v1":
        raise InferenceRuntimeError("invalid_manifest", "The patch aggregation protocol is unsupported.")
    model = _build_torch_model(manifest)
    checkpoint_metadata = load_checkpoint(
        artifact_path,
        model=model,
        expected_spectral_bands=manifest.required_spectral_bands or 0,
        expected_num_classes=len(manifest.disease_classes or []),
        expected_checksum=checksum,
    )
    architecture_type = manifest.architecture_config["type"]
    expected_architectures = {
        "compact_3d_cnn": {"compact_3d_cnn", "3d_cnn"},
        "3d_cnn": {"compact_3d_cnn", "3d_cnn"},
        "compact_vision_transformer": {"compact_vision_transformer", "vision_transformer"},
        "vision_transformer": {"compact_vision_transformer", "vision_transformer"},
        "hybrid_3d_cnn_vit": {"hybrid_3d_cnn_vit", "hybrid"},
        "hybrid": {"hybrid_3d_cnn_vit", "hybrid"},
    }
    accepted_architectures = expected_architectures.get(architecture_type, {architecture_type})
    if (
        checkpoint_metadata.get("architecture") not in accepted_architectures
        or checkpoint_metadata.get("training_status") != manifest.training_status
    ):
        raise InferenceRuntimeError("invalid_artifact", "Checkpoint metadata does not match the registered architecture and training status.")
    model.eval()
    patch_height, patch_width = patch_shape
    if data.shape[0] < patch_height or data.shape[1] < patch_width:
        raise InferenceRuntimeError("incompatible_input", "The cube is smaller than the model patch dimensions.")
    vit_config = manifest.architecture_config["config"]
    if architecture_type in {"compact_vision_transformer", "vision_transformer"}:
        vit_patch_h = vit_config.get("patch_height", 4)
        vit_patch_w = vit_config.get("patch_width", 4)
        vit_patch_spectral = vit_config.get("patch_spectral", 16)
        if (
            patch_height % vit_patch_h != 0
            or patch_width % vit_patch_w != 0
            or data.shape[2] % vit_patch_spectral != 0
            or 1 + (patch_height // vit_patch_h) * (patch_width // vit_patch_w) > 1025
        ):
            raise InferenceRuntimeError("invalid_manifest", "Vision-transformer patch dimensions must align with its trained projection.")
    elif architecture_type in {"hybrid_3d_cnn_vit", "hybrid"}:
        vit = vit_config["transformer"]
        vit_patch_h = vit.get("patch_height", 4)
        vit_patch_w = vit.get("patch_width", 4)
        vit_patch_spectral = vit.get("patch_spectral", 16)
        if (
            patch_height % vit_patch_h != 0
            or patch_width % vit_patch_w != 0
            or data.shape[2] % vit_patch_spectral != 0
            or 1 + (patch_height // vit_patch_h) * (patch_width // vit_patch_w) > 1025
        ):
            raise InferenceRuntimeError("invalid_manifest", "Hybrid transformer patch dimensions must align with its trained projection.")
    normalization_method = normalization.get("method")
    if normalization_method not in {"identity", "bandwise_affine"}:
        raise InferenceRuntimeError("invalid_manifest", "The declared PyTorch normalization is unsupported.")
    expected_normalization_keys = {"method"} if normalization_method == "identity" else {"method", "mean", "scale"}
    if set(normalization) != expected_normalization_keys:
        raise InferenceRuntimeError("invalid_manifest", "The PyTorch normalization config has unsupported fields.")
    if normalization_method == "bandwise_affine":
        means = _finite_array(normalization.get("mean"), "normalization mean", 1).astype(np.float32)
        scales = _finite_array(normalization.get("scale"), "normalization scale", 1).astype(np.float32)
        if means.size != data.shape[2] or scales.size != data.shape[2] or np.any(scales <= 0):
            raise InferenceRuntimeError("invalid_manifest", "The PyTorch bandwise normalization dimensions are invalid.")
    else:
        means = np.zeros(data.shape[2], dtype=np.float64)
        scales = np.ones(data.shape[2], dtype=np.float64)
    sample_bytes = data.shape[2] * patch_height * patch_width * np.dtype(np.float32).itemsize
    if sample_bytes > MAX_TORCH_BATCH_BYTES:
        raise InferenceRuntimeError("invalid_manifest", "One model patch exceeds the bounded inference memory limit.")
    max_batch_size = max(1, MAX_TORCH_BATCH_BYTES // sample_bytes)
    batch_size = min(batch_size, max_batch_size)

    pending: list[np.ndarray] = []
    logit_sum: np.ndarray | None = None
    patch_count = 0

    def consume(batch: list[np.ndarray]) -> None:
        nonlocal logit_sum, patch_count
        tensor = torch.from_numpy(np.stack(batch).astype(np.float32, copy=False)[:, None, :, :, :])
        with torch.inference_mode():
            logits = model(tensor)
        if logits.ndim != 2 or logits.shape[1] != len(manifest.disease_classes or []) or not torch.isfinite(logits).all():
            raise InferenceRuntimeError("invalid_model_output", "The registered model returned invalid class scores.")
        values = logits.detach().cpu().numpy().astype(np.float64)
        logit_sum = values.sum(axis=0) if logit_sum is None else logit_sum + values.sum(axis=0)
        patch_count += len(batch)

    for top in range(0, data.shape[0], patch_height):
        for left in range(0, data.shape[1], patch_width):
            bottom = min(top + patch_height, data.shape[0])
            right = min(left + patch_width, data.shape[1])
            if roi_mask is not None and not roi_mask[top:bottom, left:right].any():
                continue
            patch = data[top:bottom, left:right, :]
            if patch.shape[:2] != (patch_height, patch_width):
                pad = ((0, patch_height - patch.shape[0]), (0, patch_width - patch.shape[1]), (0, 0))
                patch = np.pad(patch, pad, mode="edge")
            patch = (np.moveaxis(patch, 2, 0).astype(np.float32, copy=False) - means[:, None, None]) / scales[:, None, None]
            pending.append(patch)
            if len(pending) >= batch_size:
                consume(pending)
                pending = []
    if pending:
        consume(pending)
    if patch_count == 0 or logit_sum is None:
        raise InferenceRuntimeError("incompatible_input", "The ROI contains no complete model patches.")
    average_logits = logit_sum / patch_count
    average_logits -= average_logits.max()
    exp_logits = np.exp(average_logits)
    probabilities = exp_logits / exp_logits.sum()
    labels = _manifest_class_labels(manifest, list(range(len(probabilities))))
    return labels[int(np.argmax(probabilities))], {
        label: float(probabilities[index]) for index, label in enumerate(labels)
    }, patch_count


class InferenceRuntime:
    def __init__(
        self,
        *,
        manifest_root: Path,
        artifact_root: Path,
        trust_registry_path: Path,
        policy: RuntimePolicy = RuntimePolicy(),
        model_root: Path = MODEL_ROOT,
        promotion_evidence_root: Path | None = None,
    ) -> None:
        raw_manifest_root = Path(manifest_root)
        raw_artifact_root = Path(artifact_root)
        raw_trust_registry_path = Path(trust_registry_path)
        raw_evidence_root = Path(promotion_evidence_root) if promotion_evidence_root else Path(model_root) / "promotion_evidence"
        if (
            raw_manifest_root.is_symlink() or raw_artifact_root.is_symlink()
            or raw_trust_registry_path.is_symlink() or raw_evidence_root.is_symlink()
        ):
            raise ValueError("Runtime registry and model directories must not be symbolic links.")
        self.manifest_root = raw_manifest_root.resolve()
        self.artifact_root = raw_artifact_root.resolve()
        self.trust_registry_path = raw_trust_registry_path
        self.policy = policy
        self.model_root = Path(model_root).resolve()
        self.promotion_evidence_root = raw_evidence_root.resolve()
        if not self.manifest_root.is_relative_to(self.model_root) or not self.artifact_root.is_relative_to(self.model_root):
            raise ValueError("Runtime model directories must remain under the controlled model root.")
        if not self.trust_registry_path.is_relative_to(self.model_root):
            raise ValueError("Trust registry must remain under the controlled model root.")
        if not self.promotion_evidence_root.is_relative_to(self.model_root):
            raise ValueError("Promotion evidence must remain under the controlled model root.")

    def _artifact_path(self, relative_path: str) -> Path:
        posix = PurePosixPath(relative_path.replace("\\", "/"))
        if posix.is_absolute() or PureWindowsPath(relative_path).drive or ".." in posix.parts:
            raise InferenceRuntimeError("unsafe_artifact_path", "The artifact path is unsafe.")
        candidate = self.artifact_root / Path(*posix.parts)
        if candidate.is_symlink():
            raise InferenceRuntimeError("unsafe_artifact_path", "Symbolic-link model artifacts are not permitted.")
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.artifact_root) or not resolved.is_file():
            raise InferenceRuntimeError("artifact_unavailable", "The registered artifact is unavailable.")
        if resolved.stat().st_size > MAX_ARTIFACT_BYTES:
            raise InferenceRuntimeError("artifact_too_large", "The registered model artifact exceeds its size limit.")
        return resolved

    def _registration(
        self,
        model_id: str,
        version: str,
        manifest_hash: str,
        artifact_hash: str,
        evaluation_hash: str,
    ) -> TrustedRegistration:
        path = self.trust_registry_path
        if path.is_symlink():
            raise InferenceRuntimeError("trust_registry_invalid", "The application-controlled artifact registry must not be a symbolic link.")
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(path.parent.resolve()) or resolved.stat().st_size > MAX_TRUST_REGISTRY_BYTES:
                raise ValueError("invalid trust registry path or size")
            def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                result: dict[str, Any] = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError(f"duplicate JSON key: {key}")
                    result[key] = value
                return result

            raw = json.loads(
                resolved.read_text(encoding="utf-8"),
                object_pairs_hook=reject_duplicate_keys,
            )
            registry = TrustedRegistrationFile.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise InferenceRuntimeError("trust_registry_unavailable", "The application-controlled artifact registry is unavailable or invalid.") from exc
        seen: set[tuple[str, str]] = set()
        match = None
        for registration in registry.registrations:
            identity = (registration.model_id, registration.model_version)
            if identity in seen:
                raise InferenceRuntimeError("trust_registry_invalid", "The application-controlled registry contains duplicate model registrations.")
            seen.add(identity)
            if identity == (model_id, version):
                match = registration
        if match is None or match.status != "approved":
            raise InferenceRuntimeError("artifact_untrusted", "The model version has no approved application-controlled registration.")
        if match.registered_by.casefold() == match.independently_reviewed_by.casefold():
            raise InferenceRuntimeError("promotion_review_invalid", "Artifact promotion requires an independent reviewer.")
        evidence_rel = PurePosixPath(match.promotion_evidence_path.replace("\\", "/"))
        if evidence_rel.is_absolute() or PureWindowsPath(match.promotion_evidence_path).drive or ".." in evidence_rel.parts:
            raise InferenceRuntimeError("promotion_evidence_invalid", "Promotion evidence path is unsafe.")
        evidence_candidate = self.promotion_evidence_root / Path(*evidence_rel.parts)
        if evidence_candidate.is_symlink():
            raise InferenceRuntimeError("promotion_evidence_invalid", "Promotion evidence symbolic links are not permitted.")
        evidence_path = evidence_candidate.resolve()
        if not evidence_path.is_relative_to(self.promotion_evidence_root) or not evidence_path.is_file():
            raise InferenceRuntimeError("promotion_evidence_invalid", "Independent promotion evidence is unavailable.")
        try:
            evidence_raw = _safe_json_load(evidence_path, 65_536, match.promotion_evidence_sha256)
            evidence = PromotionEvidence.model_validate(evidence_raw)
        except (InferenceRuntimeError, ValidationError) as exc:
            raise InferenceRuntimeError("promotion_evidence_invalid", "Independent promotion evidence is invalid.") from exc
        if (
            evidence.model_id != model_id
            or evidence.model_version != version
            or evidence.manifest_sha256.lower() != manifest_hash.lower()
            or evidence.artifact_sha256.lower() != artifact_hash.lower()
            or evidence.evaluation_sha256.lower() != evaluation_hash.lower()
            or evidence.decision != "approved"
            or evidence.registered_by.casefold() != match.registered_by.casefold()
            or evidence.independently_reviewed_by.casefold() != match.independently_reviewed_by.casefold()
            or evidence.review_id != match.review_id
            or evidence.registered_by.casefold() == evidence.independently_reviewed_by.casefold()
        ):
            raise InferenceRuntimeError("promotion_evidence_mismatch", "Promotion evidence does not independently approve this exact model version.")
        return match

    def _load_manifest(self, model_id: str, version: str) -> tuple[ModelArtifactManifest, Path, str]:
        if not model_id or Path(model_id).name != model_id or not version or Path(version).name != version:
            raise InferenceRuntimeError("model_not_found", "The requested model version is not registered.")
        manifests: list[tuple[ModelArtifactManifest, Path, str]] = []
        for path in self.manifest_root.glob("*.json"):
            try:
                if path.is_symlink() or not path.resolve().is_relative_to(self.manifest_root) or path.stat().st_size > 1_048_576:
                    continue
                manifest_bytes = path.read_bytes()
                manifest = ModelArtifactManifest.model_validate(json.loads(manifest_bytes.decode("utf-8")))
            except (OSError, json.JSONDecodeError, ValidationError):
                continue
            if (manifest.model_id, manifest.model_version) == (model_id, version):
                manifests.append((manifest, path, hashlib.sha256(manifest_bytes).hexdigest()))
        if len(manifests) != 1:
            raise InferenceRuntimeError("model_not_found", "The requested model version is missing or duplicated.")
        manifest, path, manifest_hash = manifests[0]
        return manifest, path, manifest_hash

    def predict(
        self,
        *,
        model_id: str,
        model_version: str,
        cube: LoadedCube,
        roi_mask: np.ndarray | None = None,
    ) -> RuntimePrediction:
        manifest, _, manifest_hash = self._load_manifest(model_id, model_version)
        if manifest.artifact_path is None or manifest.artifact_checksum_sha256 is None:
            raise InferenceRuntimeError("artifact_unavailable", "The manifest does not identify a checksummed model artifact.")
        artifact_path = self._artifact_path(manifest.artifact_path)
        checksum = sha256_file(artifact_path)
        if checksum.lower() != manifest.artifact_checksum_sha256.lower():
            raise InferenceRuntimeError("checksum_mismatch", "The model artifact checksum does not match its manifest.")
        evaluation_bytes = json.dumps(
            manifest.evaluation.model_dump(mode="json") if manifest.evaluation else None,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        evaluation_hash = hashlib.sha256(evaluation_bytes).hexdigest()
        registration = self._registration(
            model_id, model_version, manifest_hash, checksum, evaluation_hash,
        )
        if registration.manifest_sha256.lower() != manifest_hash.lower():
            raise InferenceRuntimeError("promotion_evidence_mismatch", "The registered manifest differs from the independently reviewed version.")
        if (
            checksum.lower() != manifest.artifact_checksum_sha256.lower()
            or checksum.lower() != registration.artifact_sha256.lower()
        ):
            raise InferenceRuntimeError("checksum_mismatch", "The model artifact checksum does not match the manifest and trusted registration.")
        if self.policy.internal_software_test:
            if not self.policy.allow_synthetic_artifacts or registration.purpose != "internal_software_test" or not manifest.synthetic_data:
                raise InferenceRuntimeError("synthetic_inference_blocked", "Internal test execution requires a synthetic-only, explicitly registered fixture.")
        else:
            if registration.purpose != "public_real_inference":
                raise InferenceRuntimeError("artifact_untrusted", "The artifact is not promoted for public real-data inference.")
            if not PUBLIC_REAL_INFERENCE_ENABLED:
                raise InferenceRuntimeError("public_inference_disabled", "Public real-model inference is disabled.")
            if manifest.synthetic_data or manifest.training_status != "evaluated_on_real_data" or manifest.validation_status != "validated" or not manifest.inference_eligible:
                raise InferenceRuntimeError("model_ineligible", "The model has not passed the public inference eligibility gates.")
            _validate_real_promotion_requirements(manifest)

        canonical, checked_mask = _verify_input_compatibility(cube, manifest, roi_mask)
        start = time.perf_counter()
        if manifest.artifact_format in {
            "safe-classical-json-v1",
            "safe-classical-json-v2",
        }:
            if (
                manifest.framework != "scikit-learn"
                or not manifest.framework_version
            ):
                raise InferenceRuntimeError(
                    "unsupported_framework",
                    "The safe classical model framework metadata is invalid.",
                )

            import sklearn

            if (
                sklearn.__version__.split(".")[:2]
                != manifest.framework_version.split(".")[:2]
            ):
                raise InferenceRuntimeError(
                    "unsupported_framework",
                    "The installed scikit-learn version is incompatible with this artifact.",
                )

            payload = _safe_json_load(
                artifact_path,
                MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
                checksum,
            )

            if manifest.artifact_format == "safe-classical-json-v1":

                artifact = _validate_safe_classical_model(
                    payload,
                    manifest,
                )

                predicted, scores, score_type = (
                    _classical_prediction(
                        artifact,
                        manifest,
                        canonical,
                        checked_mask,
                    )
                )

            else:

                # Local import prevents circular dependencies.
                from src.ml.classical_model_v2 import (
                    validate_safe_classical_model_v2,
                    predict_classical_v2,
                )

                if manifest.input_representation != "mean_spectrum_v1":
                    raise InferenceRuntimeError(
                        "invalid_manifest",
                        "The safe classical v2 runtime requires mean_spectrum_v1 input.",
                    )

                if (
                    manifest.preprocessing_config.get("feature_extractor")
                    != "mean_spectrum_v1"
                    or manifest.preprocessing_config.get("scaler")
                    != "artifact_preprocessing_v2"
                ):
                    raise InferenceRuntimeError(
                        "invalid_manifest",
                        "The fitted v2 preprocessing protocol is unsupported.",
                    )

                if (
                    checked_mask is not None
                    and manifest.preprocessing_config.get("roi_mask_strategy")
                    != "pixel_subset_mean_v1"
                ):
                    raise InferenceRuntimeError(
                        "incompatible_input",
                        "This model has no declared ROI-mask preprocessing protocol.",
                    )

                artifact = validate_safe_classical_model_v2(
                    payload,
                    manifest,
                )

                spectrum = _mean_spectrum(
                    canonical,
                    checked_mask,
                )

                predicted, scores, score_type = (
                    predict_classical_v2(
                        artifact,
                        manifest,
                        spectrum,
                    )
                )

            processed = 1

        elif manifest.artifact_format == "torch-state-dict-v1":
            if manifest.framework != "pytorch" or not manifest.framework_version:
                raise InferenceRuntimeError("unsupported_framework", "The PyTorch model framework metadata is invalid.")
            import torch
            if torch.__version__.split(".")[:2] != manifest.framework_version.split(".")[:2]:
                raise InferenceRuntimeError("unsupported_framework", "The installed PyTorch version is incompatible with this artifact.")
            batch_size = manifest.preprocessing_config.get("batch_size", 16)
            if type(batch_size) is not int or not 1 <= batch_size <= 128:
                raise InferenceRuntimeError("invalid_manifest", "The PyTorch inference batch size must be between 1 and 128.")
            predicted, scores, processed = _torch_prediction(
                artifact_path, manifest, checksum, canonical, checked_mask,
                batch_size,
            )
            score_type = "uncalibrated_class_probabilities"
        else:
            raise InferenceRuntimeError("unsupported_artifact_format", "The model artifact format is not supported.")
        duration_ms = (time.perf_counter() - start) * 1000.0
        return RuntimePrediction(
            predicted_class=predicted,
            scores=scores,
            score_type=score_type,
            processed_sample_count=processed,
            duration_ms=duration_ms,
            preprocessing_config=manifest.preprocessing_config,
            artifact_checksum_sha256=checksum,
            manifest_sha256=manifest_hash,
            promotion_review_id=registration.review_id,
            synthetic_data=manifest.synthetic_data,
            validation_status=manifest.validation_status,
            training_dataset_id=manifest.training_dataset_id,
            evaluation_dataset_id=manifest.evaluation.dataset_id if manifest.evaluation else None,
            evaluation_protocol=manifest.evaluation.protocol if manifest.evaluation else None,
        )
