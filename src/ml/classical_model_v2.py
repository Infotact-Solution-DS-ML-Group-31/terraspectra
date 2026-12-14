
"""Safe classical classifier serialization and inference for JSON v2."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import hashlib
import json
import time

import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.ml.classical_artifact_v2 import (
    FORMAT_V2,
    PreprocessingError,
    serialize_preprocessing,
    validate_preprocessing,
    apply_preprocessing,
)

from src.ml.inference_runtime import (
    export_safe_classical_artifact,
    _validate_safe_classical_model,
    _classical_prediction,
    _safe_json_load,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
    InferenceRuntimeError,
)

from src.ml.model_artifacts import ModelArtifactManifest

from sklearn.svm import SVC

from src.ml.svm_multiclass import (
    ESTIMATOR_KIND,
    SVMArtifactError,
    serialize_multiclass_svm,
    validate_multiclass_svm,
    predict_multiclass_svm,
)

from src.ml.inference_runtime import _manifest_class_labels

SUPPORTED_FAMILIES = {
    "dummy_classifier": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "rbf_svm": SVC,
}



def build_classifier_payload(
    classifier: Any,
    model_family: str,
    feature_count: int,
) -> dict:

    expected_type = SUPPORTED_FAMILIES.get(
        model_family
    )

    if expected_type is None:
        raise ValueError(
            f"Unsupported v2 model family: {model_family}"
        )

    if type(classifier) is not expected_type:
        raise ValueError(
            "Classifier does not match its model family."
        )

    check_is_fitted(classifier)

    if classifier.n_features_in_ != feature_count:
        raise ValueError(
            "Classifier feature count mismatch."
        )

    # Dedicated multiclass SVM serializer.
    if (
        model_family == "rbf_svm"
        and len(classifier.classes_) >= 3
    ):
        return serialize_multiclass_svm(
            classifier,
            feature_count,
        )

    if (
        model_family == "logistic_regression"
        and classifier.solver == "liblinear"
        and len(classifier.classes_) > 2
    ):
        raise ValueError(
            "Unsupported multiclass logistic configuration."
        )

    # Preserve the existing v1 serializer for
    # Dummy, Logistic Regression, Random Forest
    # and binary RBF SVM.

    identity = StandardScaler(
        with_mean=False,
        with_std=False,
    )

    identity.fit(
        np.zeros(
            (1, feature_count),
            dtype=np.float64,
        )
    )

    adapter = Pipeline([
        ("scaler", identity),
        ("model", classifier),
    ])

    with TemporaryDirectory() as directory:

        path = Path(directory) / "classifier.json"

        checksum = export_safe_classical_artifact(
            adapter,
            model_family,
            path,
        )

        payload = _safe_json_load(
            path,
            MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
            checksum,
        )

    return payload["estimator"]


def export_safe_classical_artifact_v2(
    pipeline: Pipeline,
    model_family: str,
    output_path: Path,
) -> str:

    preprocessing = serialize_preprocessing(
        pipeline
    )

    classifier = pipeline.steps[-1][1]

    estimator = build_classifier_payload(
        classifier,
        model_family,
        preprocessing["output_feature_count"],
    )

    payload = {
        "format": FORMAT_V2,
        "model_family": model_family,
        "feature_count": (
            preprocessing["input_feature_count"]
        ),
        "preprocessing": preprocessing,
        "estimator": estimator,
    }

    encoded = json.dumps(
        payload,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    if len(encoded) > MAX_SAFE_CLASSICAL_ARTIFACT_BYTES:
        raise ValueError(
            "V2 artifact exceeds the 64 MiB size limit."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(
            f"Artifact already exists: {output_path}"
        )

    # Create exclusively to prevent overwriting
    # an existing model version.
    with output_path.open("xb") as handle:
        handle.write(encoded)

    return hashlib.sha256(
        encoded
    ).hexdigest()


def classifier_adapter_payload(
    artifact: dict,
) -> dict:

    count = artifact["preprocessing"][
        "output_feature_count"
    ]

    return {
        "format": "terraspectra.safe-classical-json-v1",
        "model_family": artifact["model_family"],
        "feature_count": count,
        "scaler": {
            "mean": [0.0] * count,
            "scale": [1.0] * count,
        },
        "estimator": artifact["estimator"],
    }


def classifier_adapter_manifest(
    manifest: ModelArtifactManifest,
    output_count: int,
) -> ModelArtifactManifest:

    # Internal numerical adapter only.
    # Never register or promote this object.

    return manifest.model_copy(
        update={
            "artifact_format": "safe-classical-json-v1",
            "required_spectral_bands": output_count,
            "required_wavelengths_nm": None,
            "input_representation": "mean_spectrum_v1",
            "preprocessing_config": {
                "feature_extractor": "mean_spectrum_v1",
                "scaler": "fitted_standard_scaler",
            },
            "inference_eligible": False,
        }
    )




def validate_safe_classical_model_v2(
    payload: Any,
    manifest: ModelArtifactManifest,
) -> dict:

    if manifest.artifact_format != "safe-classical-json-v2":
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Manifest does not declare the v2 artifact format.",
        )

    required = {
        "format",
        "model_family",
        "feature_count",
        "preprocessing",
        "estimator",
    }

    if (
        not isinstance(payload, dict)
        or set(payload) != required
    ):
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Invalid v2 artifact structure.",
        )

    if payload["format"] != FORMAT_V2:
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Unsupported v2 artifact format.",
        )

    if payload["model_family"] != manifest.model_family:
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Artifact model family mismatch.",
        )

    if payload["model_family"] not in SUPPORTED_FAMILIES:
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Unsupported v2 classifier family.",
        )

    count = payload["feature_count"]

    if type(count) is not int or not 1 <= count <= 4096:
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Invalid v2 feature count.",
        )

    if count != manifest.required_spectral_bands:
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Manifest feature count mismatch.",
        )

    try:
        output_count = validate_preprocessing(
            payload["preprocessing"]
        )

    except PreprocessingError as exc:
        raise InferenceRuntimeError(
            "invalid_artifact",
            str(exc),
        ) from exc

    if (
        payload["preprocessing"]["input_feature_count"]
        != count
    ):
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Preprocessing feature count mismatch.",
        )

    estimator = payload["estimator"]

    if not isinstance(estimator, dict):
        raise InferenceRuntimeError(
            "invalid_artifact",
            "Invalid classifier structure.",
        )

    if estimator.get("kind") == ESTIMATOR_KIND:

        if manifest.model_family != "rbf_svm":
            raise InferenceRuntimeError(
                "invalid_artifact",
                "Multiclass SVM model family mismatch.",
            )

        try:
            validate_multiclass_svm(
                estimator,
                output_count,
            )

        except SVMArtifactError as exc:
            raise InferenceRuntimeError(
                "invalid_artifact",
                str(exc),
            ) from exc

        labels = _manifest_class_labels(
            manifest,
            estimator["classes"],
        )

        if len(set(labels)) != len(labels):
            raise InferenceRuntimeError(
                "invalid_manifest",
                "Duplicate mapped SVM class labels.",
            )

        if set(labels) != set(manifest.disease_classes):
            raise InferenceRuntimeError(
                "invalid_manifest",
                "SVM class labels differ from the manifest.",
            )

        return payload

    # Existing classifier validation path.

    adapter = classifier_adapter_payload(
        payload
    )

    adapter_manifest = classifier_adapter_manifest(
        manifest,
        output_count,
    )

    _validate_safe_classical_model(
        adapter,
        adapter_manifest,
    )

    return payload




def predict_classical_v2(
    artifact: dict,
    manifest: ModelArtifactManifest,
    spectrum: np.ndarray,
):

    # Numerical prediction helper.
    # Trust and compatibility checks remain the
    # responsibility of the outer InferenceRuntime.

    try:

        features = apply_preprocessing(
            spectrum,
            artifact["preprocessing"],
        )

    except PreprocessingError as exc:
        raise InferenceRuntimeError(
            "incompatible_input",
            str(exc),
        ) from exc

    estimator = artifact["estimator"]

    if estimator.get("kind") == ESTIMATOR_KIND:

        if manifest.model_family != "rbf_svm":
            raise InferenceRuntimeError(
                "invalid_artifact",
                "Multiclass SVM model family mismatch.",
            )

        try:

            raw_label, raw_scores, score_type = (
                predict_multiclass_svm(
                    estimator,
                    features,
                )
            )

        except SVMArtifactError as exc:
            raise InferenceRuntimeError(
                "invalid_model_output",
                str(exc),
            ) from exc

        raw_classes = estimator["classes"]

        mapped_classes = _manifest_class_labels(
            manifest,
            raw_classes,
        )

        label_mapping = {
            str(raw): mapped
            for raw, mapped in zip(
                raw_classes,
                mapped_classes,
            )
        }

        label = label_mapping[str(raw_label)]

        scores = {
            label_mapping[str(name)]: float(value)
            for name, value in raw_scores.items()
        }

    else:

        adapter = classifier_adapter_payload(
            artifact
        )

        adapter_manifest = classifier_adapter_manifest(
            manifest,
            features.size,
        )

        data = features.reshape(1, 1, -1)

        label, scores, score_type = (
            _classical_prediction(
                adapter,
                adapter_manifest,
                data,
                None,
            )
        )

    if scores is not None:

        values = np.asarray(
            list(scores.values()),
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise InferenceRuntimeError(
                "invalid_model_output",
                "Nonfinite classifier scores.",
            )

    return label, scores, score_type
