
import copy

import numpy as np
import pytest
import sklearn

from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    Normalizer,
    FunctionTransformer,
)
from sklearn.svm import SVC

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


def build_fixture(
    tmp_path,
    normalization="identity",
    use_pca=False,
    class_count=3,
):

    X, y = make_classification(
        n_samples=240,
        n_features=16,
        n_informative=10,
        n_redundant=4,
        n_classes=class_count,
        random_state=42,
    )

    labels = np.asarray([
        f"class-{index}"
        for index in range(class_count)
    ])

    X_train, X_test, y_train, _ = (
        train_test_split(
            X,
            labels[y],
            test_size=0.3,
            stratify=y,
            random_state=42,
        )
    )

    normalizers = {
        "identity": "passthrough",

        "l2": Normalizer(norm="l2"),

        "snv": FunctionTransformer(
            snv_transform,
            validate=True,
        ),
    }

    pipeline = Pipeline([
        (
            "spectral",
            normalizers[normalization],
        ),

        ("scaler", StandardScaler()),

        (
            "pca",
            PCA(
                n_components=5,
                svd_solver="full",
            )
            if use_pca
            else "passthrough",
        ),

        (
            "classifier",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                decision_function_shape="ovr",
                break_ties=False,
            ),
        ),
    ])

    pipeline.fit(
        X_train,
        y_train,
    )

    path = tmp_path / "svm-v2.json"

    checksum = export_safe_classical_artifact_v2(
        pipeline,
        "rbf_svm",
        path,
    )

    manifest = ModelArtifactManifest(
        model_id="synthetic-v2-svm",
        model_family="rbf_svm",
        model_version="1.0.0",
        display_name="Synthetic v2 SVM",
        training_status="synthetic_smoke_test_only",
        disease_classes=labels.tolist(),
        class_mapping={
            label: label
            for label in labels.tolist()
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

    payload = _safe_json_load(
        path,
        MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
        checksum,
    )

    artifact = validate_safe_classical_model_v2(
        payload,
        manifest,
    )

    return (
        pipeline,
        X_test,
        artifact,
        manifest,
        path,
    )


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
@pytest.mark.parametrize(
    "use_pca",
    [False, True],
)
def test_v2_multiclass_svm_parity(
    tmp_path,
    normalization,
    use_pca,
):

    pipeline, X_test, artifact, manifest, _ = (
        build_fixture(
            tmp_path,
            normalization,
            use_pca,
        )
    )

    expected_labels = pipeline.predict(X_test)

    expected_scores = pipeline.decision_function(
        X_test
    )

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

        assert score_type == "decision_scores"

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


def test_v2_binary_svm_backward_compatibility(
    tmp_path,
):

    pipeline, X_test, artifact, manifest, _ = (
        build_fixture(
            tmp_path,
            class_count=2,
        )
    )

    assert artifact["estimator"]["kind"] == (
        "svm_rbf_binary"
    )

    expected_labels = pipeline.predict(X_test)

    expected_decisions = pipeline.decision_function(
        X_test
    )

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    actual_labels = []
    actual_decisions = []

    for row in X_test:

        label, scores, score_type = (
            predict_classical_v2(
                artifact,
                manifest,
                row,
            )
        )

        actual_labels.append(label)

        actual_decisions.append(
            scores[str(classes[1])]
        )

        assert score_type == "decision_scores"

    np.testing.assert_array_equal(
        expected_labels,
        actual_labels,
    )

    np.testing.assert_allclose(
        expected_decisions,
        actual_decisions,
        rtol=1e-7,
        atol=1e-9,
    )


def test_v2_svm_invalid_support_counts(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        build_fixture(tmp_path)
    )

    invalid = copy.deepcopy(artifact)

    invalid["estimator"]["n_support"][0] += 1

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            invalid,
            manifest,
        )


def test_v2_svm_wrong_model_family(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        build_fixture(tmp_path)
    )

    invalid = copy.deepcopy(artifact)

    invalid["model_family"] = "random_forest"

    wrong_manifest = manifest.model_copy(
        update={
            "model_family": "random_forest"
        }
    )

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            invalid,
            wrong_manifest,
        )


def test_v2_svm_invalid_feature_dimensions(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        build_fixture(tmp_path)
    )

    invalid = copy.deepcopy(artifact)

    invalid["estimator"][
        "support_vectors"
    ][0].pop()

    with pytest.raises(InferenceRuntimeError):

        validate_safe_classical_model_v2(
            invalid,
            manifest,
        )


def test_v2_svm_invalid_input_rejected(
    tmp_path,
):

    _, _, artifact, manifest, _ = (
        build_fixture(tmp_path)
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


def test_v2_svm_class_mapping(tmp_path):

    pipeline, X_test, artifact, manifest, _ = (
        build_fixture(tmp_path)
    )

    mapping = {
        "class-0": "label-a",
        "class-1": "label-b",
        "class-2": "label-c",
    }

    mapped_manifest = manifest.model_copy(
        update={
            "class_mapping": mapping,
            "disease_classes": list(
                mapping.values()
            ),
        }
    )

    validate_safe_classical_model_v2(
        artifact,
        mapped_manifest,
    )

    for row in X_test:

        raw = str(
            pipeline.predict(
                row.reshape(1, -1)
            )[0]
        )

        label, scores, score_type = (
            predict_classical_v2(
                artifact,
                mapped_manifest,
                row,
            )
        )

        assert label == mapping[raw]

        assert set(scores) == set(
            mapping.values()
        )

        assert score_type == "decision_scores"


def test_v2_svm_public_inference_disabled():

    assert PUBLIC_REAL_INFERENCE_ENABLED is False