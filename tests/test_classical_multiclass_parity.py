
import json

import numpy as np
import pytest
import sklearn

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.ml.inference_runtime import (
    export_safe_classical_artifact,
    _safe_json_load,
    _validate_safe_classical_model,
    _classical_prediction,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
    PUBLIC_REAL_INFERENCE_ENABLED,
    InferenceRuntimeError,
)

from src.ml.model_artifacts import ModelArtifactManifest


def build_fixture():
    X, y = make_classification(
        n_samples=300,
        n_features=16,
        n_informative=10,
        n_redundant=4,
        n_classes=3,
        n_clusters_per_class=2,
        random_state=42,
    )

    labels = np.asarray(["non", "oui", "sain"])

    return train_test_split(
        X,
        labels[y],
        test_size=0.3,
        stratify=labels[y],
        random_state=42,
    )


def build_pipeline(family):

    if family == "dummy_classifier":
        estimator = DummyClassifier(
            strategy="most_frequent"
        )
        scaler = StandardScaler()

    elif family == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        )
        scaler = StandardScaler()

    elif family == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=30,
            random_state=42,
            n_jobs=1,
        )
        scaler = StandardScaler(
            with_mean=False,
            with_std=False,
        )

    else:
        raise ValueError(family)

    return Pipeline([
        ("scaler", scaler),
        ("model", estimator),
    ])


def build_manifest(family, path, checksum, pipeline):

    classes = [
        str(label)
        for label in pipeline.named_steps["model"].classes_
    ]

    return ModelArtifactManifest(
        model_id=f"synthetic-{family}",
        model_family=family,
        model_version="1.0.0",
        display_name=f"Synthetic multiclass {family}",
        training_status="synthetic_smoke_test_only",
        disease_classes=classes,
        class_mapping={
            label: label for label in classes
        },
        required_spectral_bands=16,
        input_representation="mean_spectrum_v1",
        artifact_format="safe-classical-json-v1",
        preprocessing_config={
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "fitted_standard_scaler",
        },
        artifact_path=path.name,
        artifact_checksum_sha256=checksum,
        framework="scikit-learn",
        framework_version=sklearn.__version__,
        synthetic_data=True,
        validation_status="software_only",
        inference_eligible=False,
    )


@pytest.mark.parametrize(
    "family",
    [
        "dummy_classifier",
        "logistic_regression",
        "random_forest",
    ],
)
def test_multiclass_export_unseen_input_parity(
    tmp_path, family
):

    X_train, X_test, y_train, _ = build_fixture()

    pipeline = build_pipeline(family)

    pipeline.fit(X_train, y_train)

    path = tmp_path / f"{family}.json"

    checksum = export_safe_classical_artifact(
        pipeline, family, path
    )

    manifest = build_manifest(
        family, path, checksum, pipeline
    )

    artifact = _safe_json_load(
        path,
        MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
        checksum,
    )

    artifact = _validate_safe_classical_model(
        artifact, manifest
    )

    expected_predictions = pipeline.predict(X_test)

    actual_predictions = []
    actual_probabilities = []

    classes = [
        str(label)
        for label in pipeline.named_steps["model"].classes_
    ]

    for row in X_test:

        label, scores, score_type = (
            _classical_prediction(
                artifact,
                manifest,
                row.reshape(1, 1, -1),
                None,
            )
        )

        actual_predictions.append(label)

        if family == "dummy_classifier":
            assert scores is None
            assert score_type is None

        else:
            assert (
                score_type
                == "uncalibrated_class_probabilities"
            )

            assert sum(scores.values()) == pytest.approx(
                1.0, abs=1e-9
            )

            actual_probabilities.append([
                scores[label] for label in classes
            ])

    np.testing.assert_array_equal(
        expected_predictions,
        actual_predictions,
    )

    if family != "dummy_classifier":

        np.testing.assert_allclose(
            pipeline.predict_proba(X_test),
            actual_probabilities,
            rtol=1e-7,
            atol=1e-9,
        )


def test_random_forest_threshold_precision(tmp_path):

    X_train, _, y_train, _ = build_fixture()

    pipeline = build_pipeline("random_forest")
    pipeline.fit(X_train, y_train)

    path = tmp_path / "forest.json"

    checksum = export_safe_classical_artifact(
        pipeline, "random_forest", path
    )

    manifest = build_manifest(
        "random_forest",
        path,
        checksum,
        pipeline,
    )

    artifact = _validate_safe_classical_model(
        json.loads(path.read_text(encoding="utf-8")),
        manifest,
    )

    forest = pipeline.named_steps["model"]

    classes = [
        str(label) for label in forest.classes_
    ]

    test_vectors = []

    for estimator in forest.estimators_:

        tree = estimator.tree_

        feature = int(tree.feature[0])

        if feature < 0:
            continue

        threshold = float(tree.threshold[0])

        rounded = np.float32(threshold)

        candidates = [
            threshold,
            float(rounded),
            float(np.nextafter(
                rounded, np.float32(-np.inf)
            )),
            float(np.nextafter(
                rounded, np.float32(np.inf)
            )),
        ]

        for value in candidates:

            row = X_train[0].copy()
            row[feature] = value

            test_vectors.append(row)

    assert test_vectors

    for row in test_vectors:

        expected = pipeline.predict_proba(
            row.reshape(1, -1)
        )[0]

        label, scores, _ = _classical_prediction(
            artifact,
            manifest,
            row.reshape(1, 1, -1),
            None,
        )

        actual = np.asarray([
            scores[name] for name in classes
        ])

        np.testing.assert_allclose(
            expected,
            actual,
            rtol=1e-7,
            atol=1e-9,
        )

        assert label == str(
            pipeline.predict(row.reshape(1, -1))[0]
        )


def test_invalid_multiclass_dimensions_rejected(
    tmp_path
):

    X_train, _, y_train, _ = build_fixture()

    pipeline = build_pipeline(
        "logistic_regression"
    )

    pipeline.fit(X_train, y_train)

    path = tmp_path / "logistic.json"

    checksum = export_safe_classical_artifact(
        pipeline, "logistic_regression", path
    )

    manifest = build_manifest(
        "logistic_regression",
        path,
        checksum,
        pipeline,
    )

    artifact = json.loads(
        path.read_text(encoding="utf-8")
    )

    artifact["estimator"]["coef"].pop()

    with pytest.raises(InferenceRuntimeError):
        _validate_safe_classical_model(
            artifact, manifest
        )


def test_public_real_inference_stays_disabled():
    assert PUBLIC_REAL_INFERENCE_ENABLED is False
