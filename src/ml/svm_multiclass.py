
"""Numerical serialization and inference for multiclass RBF SVC."""

from typing import Any

import numpy as np

from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted


ESTIMATOR_KIND = "svm_rbf_multiclass"

MAX_CLASSES = 256

MAX_FEATURES = 4096

MAX_SUPPORT_VECTORS = 100_000

MAX_SUPPORT_ELEMENTS = 8_000_000


class SVMArtifactError(ValueError):
    """Invalid or unsupported SVM artifact."""


def _numeric_array(value, name, ndim):

    try:
        array = np.asarray(
            value,
            dtype=np.float64,
        )

    except (TypeError, ValueError, OverflowError) as exc:
        raise SVMArtifactError(
            f"Invalid numeric values in {name}."
        ) from exc

    if array.ndim != ndim:
        raise SVMArtifactError(
            f"Invalid dimensions for {name}."
        )

    if not np.isfinite(array).all():
        raise SVMArtifactError(
            f"Nonfinite values in {name}."
        )

    return array


def serialize_multiclass_svm(
    classifier: SVC,
    feature_count: int,
) -> dict:

    if type(classifier) is not SVC:
        raise SVMArtifactError(
            "A fitted sklearn SVC is required."
        )

    check_is_fitted(classifier)

    if classifier.kernel != "rbf":
        raise SVMArtifactError(
            "Only the RBF kernel is supported."
        )

    if getattr(
        classifier,
        "probability",
        False,
    ) not in (False, "deprecated"):

        raise SVMArtifactError(
            "Probability-enabled SVC is unsupported."
        )

    if classifier.break_ties:
        raise SVMArtifactError(
            "SVC break_ties=True is unsupported."
        )

    if classifier.fit_status_ != 0:
        raise SVMArtifactError(
            "SVC training did not complete successfully."
        )

    if classifier.n_features_in_ != feature_count:
        raise SVMArtifactError(
            "SVC input feature count mismatch."
        )

    classes = []

    for value in classifier.classes_:

        if isinstance(value, np.generic):
            value = value.item()

        if type(value) not in (str, int, float):
            raise SVMArtifactError(
                "Unsupported SVC class label."
            )

        classes.append(value)

    if len(classes) < 3:
        raise SVMArtifactError(
            "Multiclass SVC requires at least three classes."
        )

    payload = {
        "kind": ESTIMATOR_KIND,

        "classes": classes,

        "support_vectors": np.asarray(
            classifier.support_vectors_,
            dtype=np.float64,
        ).tolist(),

        "dual_coef": np.asarray(
            classifier.dual_coef_,
            dtype=np.float64,
        ).tolist(),

        "intercept": np.asarray(
            classifier.intercept_,
            dtype=np.float64,
        ).tolist(),

        "n_support": [
            int(value)
            for value in classifier.n_support_
        ],

        "gamma": float(classifier._gamma),

        "break_ties": False,
    }

    validate_multiclass_svm(
        payload,
        feature_count,
    )

    return payload


def validate_multiclass_svm(
    estimator: Any,
    feature_count: int,
) -> dict:

    required = {
        "kind",
        "classes",
        "support_vectors",
        "dual_coef",
        "intercept",
        "n_support",
        "gamma",
        "break_ties",
    }

    if (
        not isinstance(estimator, dict)
        or set(estimator) != required
    ):
        raise SVMArtifactError(
            "Invalid multiclass SVM structure."
        )

    if estimator["kind"] != ESTIMATOR_KIND:
        raise SVMArtifactError(
            "Unsupported SVM estimator kind."
        )

    if (
        type(feature_count) is not int
        or not 1 <= feature_count <= MAX_FEATURES
    ):
        raise SVMArtifactError(
            "Invalid SVM feature count."
        )

    classes = estimator["classes"]

    if (
        not isinstance(classes, list)
        or not 3 <= len(classes) <= MAX_CLASSES
    ):
        raise SVMArtifactError(
            "Invalid multiclass SVM class list."
        )

    for label in classes:

        if type(label) not in (str, int, float):
            raise SVMArtifactError(
                "Invalid SVM class label."
            )

        if type(label) is float and not np.isfinite(label):
            raise SVMArtifactError(
                "Nonfinite SVM class label."
            )

        if isinstance(label, str) and not label.strip():
            raise SVMArtifactError(
                "Empty SVM class label."
            )

    if len(set(map(str, classes))) != len(classes):
        raise SVMArtifactError(
            "Duplicate SVM classes."
        )

    class_count = len(classes)

    pair_count = (
        class_count * (class_count - 1) // 2
    )

    counts = estimator["n_support"]

    if (
        not isinstance(counts, list)
        or len(counts) != class_count
        or any(
            type(value) is not int or value <= 0
            for value in counts
        )
    ):
        raise SVMArtifactError(
            "Invalid per-class support vector counts."
        )

    support_count = sum(counts)

    if support_count > MAX_SUPPORT_VECTORS:
        raise SVMArtifactError(
            "Too many support vectors."
        )

    if (
        support_count * feature_count
        > MAX_SUPPORT_ELEMENTS
    ):
        raise SVMArtifactError(
            "Support vector matrix exceeds limits."
        )

    if (
        support_count * (class_count - 1)
        > MAX_SUPPORT_ELEMENTS
    ):
        raise SVMArtifactError(
            "Dual coefficient matrix exceeds limits."
        )

    support = _numeric_array(
        estimator["support_vectors"],
        "support vectors",
        2,
    )

    dual = _numeric_array(
        estimator["dual_coef"],
        "dual coefficients",
        2,
    )

    intercept = _numeric_array(
        estimator["intercept"],
        "intercepts",
        1,
    )

    if support.shape != (
        support_count,
        feature_count,
    ):
        raise SVMArtifactError(
            "Invalid support vector dimensions."
        )

    if dual.shape != (
        class_count - 1,
        support_count,
    ):
        raise SVMArtifactError(
            "Invalid dual coefficient dimensions."
        )

    if intercept.shape != (pair_count,):
        raise SVMArtifactError(
            "Invalid pairwise intercept dimensions."
        )

    gamma = estimator["gamma"]

    if (
        type(gamma) not in (int, float)
        or not np.isfinite(gamma)
        or gamma <= 0
    ):
        raise SVMArtifactError(
            "Invalid RBF gamma."
        )

    if estimator["break_ties"] is not False:
        raise SVMArtifactError(
            "Unsupported SVM tie-breaking configuration."
        )

    return estimator


def pairwise_decisions(
    estimator: dict,
    features: np.ndarray,
) -> np.ndarray:

    features = _numeric_array(
        features,
        "input spectrum",
        1,
    )

    validate_multiclass_svm(
        estimator,
        int(features.size),
    )

    support = np.asarray(
        estimator["support_vectors"],
        dtype=np.float64,
    )

    dual = np.asarray(
        estimator["dual_coef"],
        dtype=np.float64,
    )

    intercept = np.asarray(
        estimator["intercept"],
        dtype=np.float64,
    )

    counts = np.asarray(
        estimator["n_support"],
        dtype=np.int64,
    )

    gamma = float(estimator["gamma"])

    offsets = np.concatenate([
        np.zeros(1, dtype=np.int64),
        np.cumsum(counts),
    ])

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):

            delta = support - features

            distances = np.einsum(
                "ij,ij->i",
                delta,
                delta,
            )

            kernel = np.exp(
                -gamma * distances
            )

            decisions = []

            pair_index = 0

            class_count = len(counts)

            for i in range(class_count):

                start_i = offsets[i]
                end_i = offsets[i + 1]

                for j in range(
                    i + 1,
                    class_count,
                ):

                    start_j = offsets[j]
                    end_j = offsets[j + 1]

                    decision = (
                        np.dot(
                            dual[j - 1, start_i:end_i],
                            kernel[start_i:end_i],
                        )
                        + np.dot(
                            dual[i, start_j:end_j],
                            kernel[start_j:end_j],
                        )
                        + intercept[pair_index]
                    )

                    decisions.append(
                        float(decision)
                    )

                    pair_index += 1

    except FloatingPointError as exc:

        raise SVMArtifactError(
            "Numerically invalid SVM decision calculation."
        ) from exc

    decisions = np.asarray(
        decisions,
        dtype=np.float64,
    )

    if not np.isfinite(decisions).all():
        raise SVMArtifactError(
            "Nonfinite SVM decisions."
        )

    return decisions


def aggregate_pairwise_decisions(
    decisions: np.ndarray,
    class_count: int,
):

    if (
        type(class_count) is not int
        or not 3 <= class_count <= MAX_CLASSES
    ):
        raise SVMArtifactError(
            "Invalid class count."
        )

    decisions = _numeric_array(
        decisions,
        "pairwise decisions",
        1,
    )

    expected_count = (
        class_count * (class_count - 1) // 2
    )

    if decisions.size != expected_count:
        raise SVMArtifactError(
            "Incorrect pairwise decision count."
        )

    prediction_votes = np.zeros(
        class_count,
        dtype=np.int64,
    )

    score_votes = np.zeros(
        class_count,
        dtype=np.float64,
    )

    confidence_sums = np.zeros(
        class_count,
        dtype=np.float64,
    )

    pair_index = 0

    for i in range(class_count):

        for j in range(
            i + 1,
            class_count,
        ):

            decision = decisions[pair_index]

            # LIBSVM prediction voting.
            # An exact zero votes for class j.

            if decision > 0:
                prediction_votes[i] += 1
            else:
                prediction_votes[j] += 1

            # sklearn OVR decision-score voting.
            # An exact zero votes for class i.

            if decision >= 0:
                score_votes[i] += 1
            else:
                score_votes[j] += 1

            confidence_sums[i] += decision
            confidence_sums[j] -= decision

            pair_index += 1

    if not np.isfinite(confidence_sums).all():
        raise SVMArtifactError(
            "Nonfinite confidence aggregation."
        )

    confidence_adjustment = (
        confidence_sums
        / (
            3.0 * (
                np.abs(confidence_sums) + 1.0
            )
        )
    )

    scores = (
        score_votes
        + confidence_adjustment
    )

    # np.argmax returns the first maximum,
    # matching default LIBSVM tie handling.

    predicted_index = int(
        np.argmax(prediction_votes)
    )

    return (
        predicted_index,
        prediction_votes,
        scores,
    )


def predict_multiclass_svm(
    estimator: dict,
    features: np.ndarray,
) -> tuple:

    decisions = pairwise_decisions(
        estimator,
        features,
    )

    classes = estimator["classes"]

    predicted_index, votes, scores = (
        aggregate_pairwise_decisions(
            decisions,
            len(classes),
        )
    )

    return (
        classes[predicted_index],

        {
            str(label): float(scores[index])
            for index, label in enumerate(classes)
        },

        "decision_scores",
    )
