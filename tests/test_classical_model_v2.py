
import copy
import json

import numpy as np
import pytest
import sklearn

from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    Normalizer,
    FunctionTransformer,
)

from src.ml.optimize_viniot_classical import (
    snv_transform,
)

from src.ml.classical_model_v2 import (
    export_safe_classical_artifact_v2,
    validate_safe_classical_model_v2,
    predict_classical_v2,
)

from src.ml.inference_runtime import (
    _safe_json_load,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
    InferenceRuntimeError,
    PUBLIC_REAL_INFERENCE_ENABLED,
)

from src.ml.model_artifacts import ModelArtifactManifest


def make_fixture():

    rng = np.random.default_rng(42)

    X_train = rng.normal(
        0.5, 0.2, size=(150, 16)
    )

    X_test = rng.normal(
        0.5, 0.3, size=(40, 16)
    )

    y_train = np.repeat(
        ["non", "oui", "sain"], 50
    )

    return X_train, X_test, y_train


def make_pipeline(
    family,
    normalization,
    use_pca,
):

    normalizers = {
        "identity": "passthrough",
        "l2": Normalizer(norm="l2"),
        "snv": FunctionTransformer(
            snv_transform,
            validate=True,
        ),
    }

    models = {
        "dummy_classifier": DummyClassifier(
            strategy="most_frequent"
        ),
        "logistic_regression": LogisticRegression(
            max_iter=3000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=25,
            random_state=42,
            n_jobs=1,
        ),
    }

    return Pipeline([
        ("spectral", normalizers[normalization]),

        (
            "scaler",
            StandardScaler()
            if family != "random_forest"
            else "passthrough",
        ),

        (
            "pca",
            PCA(
                n_components=5,
                svd_solver="full",
            )
            if use_pca
            else "passthrough",
        ),

        ("classifier", models[family]),
    ])


def make_manifest(
    family,
    checksum,
    path,
):

    return ModelArtifactManifest(
        model_id=f"synthetic-v2-{family}",
        model_family=family,
        model_version="1.0.0",
        display_name=f"Synthetic v2 {family}",

        training_status="synthetic_smoke_test_only",

        disease_classes=[
            "non", "oui", "sain"
        ],

        class_mapping={
            "non": "non",
            "oui": "oui",
            "sain": "sain",
        },

        required_spectral_bands=16,

        input_representation="mean_spectrum_v1",

        artifact_format="safe-classical-json-v2",

         preprocessing_config={
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "artifact_preprocessing_v2",
        },

        artifact_path=path.name,

        artifact_checksum_sha256=checksum,

        framework="scikit-learn",

        framework_version=sklearn.__version__,

        synthetic_data=True,

        validation_status="software_only",

        inference_eligible=False,
    )


def export_fixture(
    tmp_path,
    family="logistic_regression",
    normalization="l2",
    use_pca=True,
):

    X_train, X_test, y_train = make_fixture()

    pipeline = make_pipeline(
        family,
        normalization,
        use_pca,
    )

    pipeline.fit(X_train, y_train)

    path = tmp_path / "model-v2.json"

    checksum = export_safe_classical_artifact_v2(
        pipeline,
        family,
        path,
    )

    manifest = make_manifest(
        family,
        checksum,
        path,
    )

    payload = _safe_json_load(
        path,
        MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
        checksum,
    )

    artifact = validate_safe_classical_model_v2(
        payload,
        manifest,
    )

    return pipeline, X_test, artifact, manifest, path


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
@pytest.mark.parametrize(
    "use_pca",
    [False, True],
)
def test_v2_logistic_parity(
    tmp_path,
    normalization,
    use_pca,
):

    pipeline, X_test, artifact, manifest, _ = (
        export_fixture(
            tmp_path,
            "logistic_regression",
            normalization,
            use_pca,
        )
    )

    expected_labels = pipeline.predict(X_test)

    expected_scores = pipeline.predict_proba(X_test)

    actual_labels = []
    actual_scores = []

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    for row in X_test:

        label, scores, score_type = (
            predict_classical_v2(
                artifact,
                manifest,
                row,
            )
        )

        actual_labels.append(label)

        actual_scores.append([
            scores[str(name)]
            for name in classes
        ])

        assert score_type == (
            "uncalibrated_class_probabilities"
        )

    np.testing.assert_array_equal(
        expected_labels,
        actual_labels,
    )

    np.testing.assert_allclose(
        expected_scores,
        actual_scores,
        rtol=1e-7,
        atol=1e-9,
    )

    assert artifact["feature_count"] == 16

    assert artifact["preprocessing"][
        "output_feature_count"
    ] == (5 if use_pca else 16)


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
def test_v2_forest_parity(
    tmp_path,
    normalization,
):

    pipeline, X_test, artifact, manifest, _ = (
        export_fixture(
            tmp_path,
            "random_forest",
            normalization,
            False,
        )
    )

    expected_labels = pipeline.predict(X_test)

    expected_scores = pipeline.predict_proba(X_test)

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    actual_labels = []
    actual_scores = []

    for row in X_test:

        label, scores, _ = predict_classical_v2(
            artifact,
            manifest,
            row,
        )

        actual_labels.append(label)

        actual_scores.append([
            scores[str(name)]
            for name in classes
        ])

    np.testing.assert_array_equal(
        expected_labels,
        actual_labels,
    )

    np.testing.assert_allclose(
        expected_scores,
        actual_scores,
        rtol=1e-7,
        atol=1e-9,
    )


def test_v2_dummy_parity(tmp_path):

    pipeline, X_test, artifact, manifest, _ = (
        export_fixture(
            tmp_path,
            "dummy_classifier",
            "identity",
            False,
        )
    )

    actual = []

    for row in X_test:

        label, scores, score_type = (
            predict_classical_v2(
                artifact,
                manifest,
                row,
            )
        )

        actual.append(label)

        assert scores is None
        assert score_type is None

    np.testing.assert_array_equal(
        pipeline.predict(X_test),
        actual,
    )


def test_v2_invalid_classifier_dimensions(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        export_fixture(tmp_path)
    )

    invalid = copy.deepcopy(artifact)

    invalid["estimator"]["coef"][0].pop()

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            invalid,
            manifest,
        )


def test_v2_invalid_preprocessing_rejected(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        export_fixture(tmp_path)
    )

    invalid = copy.deepcopy(artifact)

    invalid["preprocessing"]["scaling"][
        "scale"
    ][0] = 0.0

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            invalid,
            manifest,
        )


def test_v2_manifest_dimensions_rejected(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        export_fixture(tmp_path)
    )

    wrong_manifest = manifest.model_copy(
        update={
            "required_spectral_bands": 204
        }
    )

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            artifact,
            wrong_manifest,
        )


def test_v2_checksum_mismatch_rejected(
    tmp_path,
):

    _, _, artifact, manifest, path = (
        export_fixture(tmp_path)
    )

    artifact["feature_count"] = 15

    path.write_text(
        json.dumps(artifact),
        encoding="utf-8",
    )

    with pytest.raises(
        InferenceRuntimeError,
        match="changed",
    ):

        _safe_json_load(
            path,
            MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
            manifest.artifact_checksum_sha256,
        )


def test_v2_rejects_invalid_input(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        export_fixture(tmp_path)
    )

    for invalid in [
        np.ones(15),
        np.full(16, np.nan),
        np.full(16, np.inf),
    ]:

        with pytest.raises(InferenceRuntimeError):

            predict_classical_v2(
                artifact,
                manifest,
                invalid,
            )


def test_v2_prevents_artifact_overwrite(
    tmp_path,
):

    pipeline, _, _, _, path = (
        export_fixture(tmp_path)
    )

    original = path.read_bytes()

    with pytest.raises(FileExistsError):

        export_safe_classical_artifact_v2(
            pipeline,
            "logistic_regression",
            path,
        )

    assert path.read_bytes() == original


def test_v2_public_inference_remains_disabled():

    assert PUBLIC_REAL_INFERENCE_ENABLED is False

@pytest.mark.parametrize(
    "wrong_format",
    [
        None,
        "safe-classical-json-v1",
        "torch-state-dict-v1",
    ],
)
def test_v2_manifest_format_mismatch_rejected(
    tmp_path,
    wrong_format,
):
    _, _, artifact, manifest, _ = (
        export_fixture(tmp_path)
    )

    wrong_manifest = manifest.model_copy(
        update={
            "artifact_format": wrong_format,
        }
    )

    with pytest.raises(InferenceRuntimeError):
        validate_safe_classical_model_v2(
            artifact,
            wrong_manifest,
        )
