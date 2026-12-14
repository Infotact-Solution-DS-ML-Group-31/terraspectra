
import copy
import json

import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from src.ml.svm_multiclass import (
    SVMArtifactError,
    serialize_multiclass_svm,
    validate_multiclass_svm,
    pairwise_decisions,
    aggregate_pairwise_decisions,
    predict_multiclass_svm,
)


def build_fixture(
    class_count=3,
    gamma="scale",
):

    X, y = make_classification(
        n_samples=300,
        n_features=16,
        n_informative=10,
        n_redundant=4,
        n_classes=class_count,
        n_clusters_per_class=2,
        random_state=42,
    )

    labels = np.asarray([
        f"class-{i}"
        for i in range(class_count)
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

    classifier = SVC(
        kernel="rbf",
        C=1.0,
        gamma=gamma,
        class_weight="balanced",
        decision_function_shape="ovo",
        break_ties=False,
    )

    classifier.fit(
        X_train,
        y_train,
    )

    artifact = serialize_multiclass_svm(
        classifier,
        X_train.shape[1],
    )

    # Test JSON round-trip serialization.

    artifact = json.loads(
        json.dumps(
            artifact,
            allow_nan=False,
        )
    )

    return classifier, X_test, artifact


@pytest.mark.parametrize(
    "class_count",
    [3, 4, 5],
)
@pytest.mark.parametrize(
    "gamma",
    ["scale", 0.01],
)
def test_multiclass_svm_numerical_parity(
    class_count,
    gamma,
):

    classifier, X_test, artifact = (
        build_fixture(
            class_count,
            gamma,
        )
    )

    expected_ovo = (
        classifier.decision_function(X_test)
    )

    expected_labels = (
        classifier.predict(X_test)
    )

    actual_ovo = np.asarray([
        pairwise_decisions(
            artifact,
            row,
        )
        for row in X_test
    ])

    np.testing.assert_allclose(
        expected_ovo,
        actual_ovo,
        rtol=1e-7,
        atol=1e-9,
    )

    classifier.set_params(
        decision_function_shape="ovr"
    )

    expected_ovr = (
        classifier.decision_function(X_test)
    )

    actual_labels = []
    actual_ovr = []

    for row in X_test:

        label, scores, score_type = (
            predict_multiclass_svm(
                artifact,
                row,
            )
        )

        actual_labels.append(label)

        actual_ovr.append([
            scores[str(name)]
            for name in classifier.classes_
        ])

        assert score_type == "decision_scores"

    np.testing.assert_array_equal(
        expected_labels,
        actual_labels,
    )

    np.testing.assert_allclose(
        expected_ovr,
        actual_ovr,
        rtol=1e-7,
        atol=1e-9,
    )


def test_vote_tie_returns_first_class():

    decisions = np.asarray([
        0.1,
        -2.0,
        0.2,
    ])

    index, votes, scores = (
        aggregate_pairwise_decisions(
            decisions,
            3,
        )
    )

    np.testing.assert_array_equal(
        votes,
        [1, 1, 1],
    )

    assert index == 0

    # Default predict need not agree with the
    # highest OVR score when voting is tied.

    assert int(np.argmax(scores)) != index


def test_exact_zero_decision_handling():

    index, votes, scores = (
        aggregate_pairwise_decisions(
            np.zeros(3),
            3,
        )
    )

    np.testing.assert_array_equal(
        votes,
        [0, 1, 2],
    )

    np.testing.assert_array_equal(
        scores,
        [2.0, 1.0, 0.0],
    )

    assert index == 2


def test_invalid_support_counts_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["n_support"][0] += 1

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_invalid_support_dimensions_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["support_vectors"][0].pop()

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_invalid_dual_coefficients_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["dual_coef"].pop()

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_invalid_intercepts_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["intercept"].pop()

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


@pytest.mark.parametrize(
    "gamma",
    [0, -1, float("nan"), float("inf"), True],
)
def test_invalid_gamma_rejected(gamma):

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["gamma"] = gamma

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_duplicate_classes_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["classes"][1] = (
        invalid["classes"][0]
    )

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_unexpected_artifact_fields_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["unknown_parameter"] = True

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


def test_nonfinite_model_parameters_rejected():

    _, _, artifact = build_fixture()

    invalid = copy.deepcopy(artifact)

    invalid["dual_coef"][0][0] = float("nan")

    with pytest.raises(SVMArtifactError):

        validate_multiclass_svm(
            invalid,
            16,
        )


@pytest.mark.parametrize(
    "invalid_input",
    [
        np.ones(15),
        np.ones((1, 16)),
        np.full(16, np.nan),
        np.full(16, np.inf),
    ],
)
def test_invalid_input_rejected(invalid_input):

    _, _, artifact = build_fixture()

    with pytest.raises(SVMArtifactError):

        predict_multiclass_svm(
            artifact,
            invalid_input,
        )


def test_unsupported_kernel_rejected():

    X, y = make_classification(
        n_samples=90,
        n_features=16,
        n_informative=8,
        n_classes=3,
        random_state=42,
    )

    classifier = SVC(
        kernel="linear"
    ).fit(X, y)

    with pytest.raises(SVMArtifactError):

        serialize_multiclass_svm(
            classifier,
            16,
        )


def test_unsupported_break_ties_rejected():

    classifier, _, _ = build_fixture()

    classifier.set_params(
        break_ties=True
    )

    with pytest.raises(SVMArtifactError):

        serialize_multiclass_svm(
            classifier,
            16,
        )


def test_binary_classifier_rejected():

    X, y = make_classification(
        n_samples=90,
        n_features=16,
        n_informative=8,
        n_classes=2,
        random_state=42,
    )

    classifier = SVC(
        kernel="rbf"
    ).fit(X, y)

    with pytest.raises(SVMArtifactError):

        serialize_multiclass_svm(
            classifier,
            16,
        )
