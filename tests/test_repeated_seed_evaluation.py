
import copy
import statistics

import pytest

from pydantic import ValidationError

from src.ml.model_artifacts import (
    EvaluationEvidence,
    EvaluationMetrics,
    ModelArtifactManifest,
)


SEEDS = (42, 123, 2026)

LABELS = ["non", "oui", "sain"]


def make_metrics(value):

    return {

        "accuracy": value,

        "balanced_accuracy": value,

        "macro_precision": value,

        "macro_recall": value,

        "macro_f1": value,
    }


@pytest.fixture
def repeated_evidence():

    values = [0.6, 0.7, 0.8]

    return {

        "dataset_id": (
            "viniot-grapevine-specimen-v1"
        ),

        "dataset_domain": (
            "VINIoT grapevine specimen mean spectra"
        ),

        "protocol": (
            "nested_leave_one_vineyard_out"
        ),

        "evaluation_sample_count": 204,

        "independent_biological_group_count": None,

        "metrics": make_metrics(
            statistics.mean(values)
        ),

        "confusion_matrix": None,

        "confusion_matrix_labels": LABELS.copy(),

        "aggregation_method": (
            "mean_seed_pooled_metrics"
        ),

        "evaluation_seed_count": 3,

        "evaluation_prediction_count": 612,

        "evaluation_seeds": list(SEEDS),

        "seed_metrics": {

            str(seed): make_metrics(value)

            for seed, value in zip(
                SEEDS,
                values,
            )
        },

        "seed_confusion_matrices": {

            str(seed): [

                [50, 20, 10],

                [15, 55, 10],

                [2, 2, 40],
            ]

            for seed in SEEDS
        },

        "seed_macro_f1_std": (
            statistics.stdev(values)
        ),
    }


def test_legacy_evaluation_compatible():

    result = EvaluationEvidence(

        evaluation_sample_count=204,

        metrics=EvaluationMetrics(
            accuracy=0.7,
        ),

        confusion_matrix=[

            [50, 20, 10],

            [15, 55, 10],

            [2, 2, 40],
        ],

        confusion_matrix_labels=LABELS,
    )

    assert result.evaluation_sample_count == 204

    assert result.aggregation_method is None

    assert result.evaluation_seed_count is None


def test_valid_repeated_seed_evidence(
    repeated_evidence,
):

    result = EvaluationEvidence.model_validate(
        repeated_evidence
    )

    assert result.evaluation_sample_count == 204

    assert result.evaluation_prediction_count == 612

    assert result.evaluation_seed_count == 3

    assert result.metrics.macro_f1 == pytest.approx(
        0.7
    )

    assert result.seed_macro_f1_std == pytest.approx(
        0.1
    )


def test_repeated_seed_round_trip(
    repeated_evidence,
):

    original = EvaluationEvidence.model_validate(
        repeated_evidence
    )

    restored = EvaluationEvidence.model_validate_json(
        original.model_dump_json()
    )

    assert original == restored


def test_missing_aggregation_method(
    repeated_evidence,
):

    repeated_evidence[
        "aggregation_method"
    ] = None

    with pytest.raises(
        ValidationError,
        match="requires an aggregation method",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


@pytest.mark.parametrize(
    "field",
    [

        "evaluation_seed_count",

        "evaluation_prediction_count",

        "evaluation_seeds",

        "seed_metrics",

        "seed_confusion_matrices",

        "seed_macro_f1_std",
    ],
)
def test_incomplete_seed_evidence(
    repeated_evidence,
    field,
):

    repeated_evidence[field] = None

    with pytest.raises(
        ValidationError,
        match="Incomplete repeated-seed",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_prediction_count_mismatch(
    repeated_evidence,
):

    repeated_evidence[
        "evaluation_prediction_count"
    ] = 204

    with pytest.raises(
        ValidationError,
        match="prediction count mismatch",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_duplicate_seeds_rejected(
    repeated_evidence,
):

    repeated_evidence[
        "evaluation_seeds"
    ] = [42, 42, 2026]

    with pytest.raises(
        ValidationError,
        match="Invalid evaluation seeds",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_missing_seed_metrics(
    repeated_evidence,
):

    repeated_evidence[
        "seed_metrics"
    ].pop("123")

    with pytest.raises(
        ValidationError,
        match="Seed evidence keys",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_wrong_seed_matrix_keys(
    repeated_evidence,
):

    repeated_evidence[
        "seed_confusion_matrices"
    ]["99"] = [

        [50, 20, 10],

        [15, 55, 10],

        [2, 2, 40],
    ]

    with pytest.raises(
        ValidationError,
        match="Seed evidence keys",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_invalid_matrix_dimensions(
    repeated_evidence,
):

    repeated_evidence[
        "seed_confusion_matrices"
    ]["42"] = [[1, 2], [3, 4]]

    with pytest.raises(
        ValidationError,
        match="Invalid seed confusion matrix",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_negative_matrix_count(
    repeated_evidence,
):

    repeated_evidence[
        "seed_confusion_matrices"
    ]["42"][0][0] = -1

    with pytest.raises(
        ValidationError,
        match="Invalid seed confusion matrix",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_matrix_total_mismatch(
    repeated_evidence,
):

    repeated_evidence[
        "seed_confusion_matrices"
    ]["42"][0][0] += 1

    with pytest.raises(
        ValidationError,
        match="matrix total mismatch",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_class_support_mismatch(
    repeated_evidence,
):

    matrix = repeated_evidence[
        "seed_confusion_matrices"
    ]["42"]

    matrix[0][0] += 1

    matrix[1][1] -= 1

    with pytest.raises(
        ValidationError,
        match="Class support differs",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_single_matrix_rejected(
    repeated_evidence,
):

    repeated_evidence[
        "confusion_matrix"
    ] = copy.deepcopy(

        repeated_evidence[
            "seed_confusion_matrices"
        ]["42"]
    )

    with pytest.raises(
        ValidationError,
        match="separate seed confusion matrices",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


@pytest.mark.parametrize(
    "metric",
    [

        "accuracy",

        "balanced_accuracy",

        "macro_precision",

        "macro_recall",

        "macro_f1",
    ],
)
def test_aggregate_metric_mismatch(
    repeated_evidence,
    metric,
):

    repeated_evidence[
        "metrics"
    ][metric] = 0.95

    with pytest.raises(
        ValidationError,
        match="Aggregate seed metric mismatch",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_seed_standard_deviation_mismatch(
    repeated_evidence,
):

    repeated_evidence[
        "seed_macro_f1_std"
    ] = 0.25

    with pytest.raises(
        ValidationError,
        match="standard deviation mismatch",
    ):

        EvaluationEvidence.model_validate(
            repeated_evidence
        )


def test_repeated_seed_model_manifest(
    repeated_evidence,
):

    manifest = ModelArtifactManifest(

        model_id=(
            "viniot-spectral-mlp-nested"
        ),

        model_family="spectral_mlp",

        model_version="1.0.0",

        display_name=(
            "VINIoT Spectral MLP (nested CV only)"
        ),

        architecture_config={

            "parameter_count": 7139,

            "evaluation_only": True,
        },

        input_dimensions=[204],

        training_status=(
            "evaluated_on_real_data"
        ),

        training_dataset_id=(
            "viniot-grapevine-specimen-v1"
        ),

        disease_classes=LABELS,

        class_mapping={

            label: label

            for label in LABELS
        },

        evaluation_sample_count=204,

        training_sample_count=None,

        required_spectral_bands=204,

        input_representation=(
            "mean_spectrum_v1"
        ),

        framework="pytorch",

        evaluation=repeated_evidence,

        synthetic_data=False,

        validation_status="not_validated",

        inference_eligible=False,
    )

    assert manifest.evaluation.evaluation_seed_count == 3

    assert manifest.training_sample_count is None

    assert manifest.artifact_path is None

    assert not manifest.inference_eligible
