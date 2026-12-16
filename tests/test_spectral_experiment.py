
from dataclasses import replace

import copy

import numpy as np
import pytest

from src.ml.deep_learning.spectral_dataset import (
    load_spectral_dataset,
    build_nested_grouped_folds,
    ID_TO_LABEL,
)

from src.ml.deep_learning.spectral_experiment import (
    SpectralExperimentConfig,
    calculate_experiment_workload,
    select_candidate,
    validate_nested_fold,
    run_outer_fold,
    aggregate_outer_results,
)


@pytest.fixture(scope="module")
def dataset():

    return load_spectral_dataset()


@pytest.fixture(scope="module")
def folds(dataset):

    return build_nested_grouped_folds(
        dataset
    )


def make_candidate(
    normalization,
    scores,
    epochs,
):

    return {

        "normalization": normalization,

        "inner_folds": [

            {
                "best_validation_macro_f1": score,

                "best_epoch": epoch,
            }

            for score, epoch in zip(
                scores,
                epochs,
            )
        ],
    }


def test_default_experiment_workload():

    result = calculate_experiment_workload(
        SpectralExperimentConfig()
    )

    assert result == {

        "inner_training_runs": 360,

        "outer_training_runs": 30,

        "total_training_runs": 390,

        "maximum_possible_epochs": 39000,

        "expected_oof_predictions": 1224,
    }


def test_candidate_selection():

    candidates = [

        make_candidate(
            "identity",
            [0.5, 0.6, 0.6, 0.7],
            [3, 5, 8, 10],
        ),

        make_candidate(
            "l2",
            [0.7, 0.8, 0.7, 0.8],
            [4, 6, 8, 10],
        ),

        make_candidate(
            "snv",
            [0.5, 0.5, 0.6, 0.6],
            [1, 2, 3, 4],
        ),
    ]

    selected = select_candidate(
        candidates,
        ("identity", "l2", "snv"),
        100,
    )

    assert selected["normalization"] == "l2"

    assert selected[
        "mean_inner_macro_f1"
    ] == pytest.approx(0.75)

    assert selected["selected_epochs"] == 7


def test_candidate_tie_resolution():

    candidates = [

        make_candidate(
            "snv",
            [0.6] * 4,
            [5] * 4,
        ),

        make_candidate(
            "identity",
            [0.6] * 4,
            [3] * 4,
        ),

        make_candidate(
            "l2",
            [0.6] * 4,
            [4] * 4,
        ),
    ]

    selected = select_candidate(
        candidates,
        ("identity", "l2", "snv"),
        100,
    )

    assert selected[
        "normalization"
    ] == "identity"

    assert selected[
        "selected_epochs"
    ] == 3


def test_median_epoch_rounding():

    candidate = make_candidate(
        "identity",
        [0.5] * 4,
        [1, 2, 3, 4],
    )

    selected = select_candidate(
        [candidate],
        ("identity",),
        10,
    )

    assert selected["selected_epochs"] == 3


@pytest.mark.parametrize(
    "score",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_candidate_score(score):

    candidate = make_candidate(
        "identity",
        [score] * 4,
        [2] * 4,
    )

    with pytest.raises(
        ValueError,
        match="macro F1",
    ):

        select_candidate(
            [candidate],
            ("identity",),
            10,
        )


def test_incomplete_candidates_rejected():

    candidate = make_candidate(
        "identity",
        [0.5] * 4,
        [2] * 4,
    )

    with pytest.raises(
        ValueError,
        match="Incomplete candidate",
    ):

        select_candidate(
            [candidate],
            ("identity", "l2"),
            10,
        )


def test_missing_inner_fold_rejected():

    candidate = make_candidate(
        "identity",
        [0.5] * 3,
        [2] * 3,
    )

    with pytest.raises(
        ValueError,
        match="four inner folds",
    ):

        select_candidate(
            [candidate],
            ("identity",),
            10,
        )


def test_invalid_epoch_rejected():

    candidate = make_candidate(
        "identity",
        [0.5] * 4,
        [11] * 4,
    )

    with pytest.raises(
        ValueError,
        match="best epoch",
    ):

        select_candidate(
            [candidate],
            ("identity",),
            10,
        )


def test_valid_nested_folds(
    dataset,
    folds,
):

    for nested in folds:

        validate_nested_fold(
            dataset,
            nested,
        )


def test_outer_data_in_inner_fold_rejected(
    dataset,
    folds,
):

    nested = folds[0]

    invalid_inner = replace(

        nested.inner[0],

        test_indices=(
            nested.outer.test_indices
        ),

        held_out_group=(
            nested.outer.held_out_group
        ),
    )

    invalid = replace(
        nested,
        inner=(
            invalid_inner,
            *nested.inner[1:],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Outer test data",
    ):

        validate_nested_fold(
            dataset,
            invalid,
        )


def test_incorrect_outer_group_rejected(
    dataset,
    folds,
):

    nested = folds[0]

    invalid = replace(

        nested,

        outer=replace(
            nested.outer,
            held_out_group="wrong",
        ),
    )

    with pytest.raises(
        ValueError,
        match="Invalid outer",
    ):

        validate_nested_fold(
            dataset,
            invalid,
        )


@pytest.mark.parametrize(
    "kwargs",
    [

        {"architectures": ()},

        {"architectures": ("unknown",)},

        {"architectures": ("mlp", "mlp")},

        {"normalizations": ()},

        {"normalizations": ("unknown",)},

        {"seeds": ()},

        {"seeds": (42, 42)},

        {"max_epochs": 0},

        {"batch_size": 0},

        {"dropout": 1.0},
    ],
)
def test_invalid_config(kwargs):

    with pytest.raises(ValueError):

        SpectralExperimentConfig(
            **kwargs
        )


@pytest.mark.parametrize(
    "architecture",
    ["mlp", "cnn1d"],
)
def test_single_outer_fold_execution(
    dataset,
    folds,
    architecture,
):

    config = SpectralExperimentConfig(

        architectures=(architecture,),

        normalizations=("identity",),

        seeds=(42,),

        max_epochs=2,

        patience=1,
    )

    result = run_outer_fold(

        dataset,

        folds[0],

        architecture,

        42,

        config,

        progress=False,
    )

    assert result["train_count"] == 154

    assert result["test_count"] == 50

    assert result[
        "normalization"
    ] == "identity"

    assert 1 <= result[
        "selected_epochs"
    ] <= 2

    assert len(
        result["candidates"]
    ) == 1

    assert len(
        result["candidates"][0]["inner_folds"]
    ) == 4

    assert len(
        result["predictions"]
    ) == 50

    assert len(
        result["outer_training_history"]
    ) == result["selected_epochs"]

    assert all(
        "validation_loss" not in row
        for row in result["outer_training_history"]
    )

    assert all(
        row["plot"] == "Couffouleux"
        for row in result["predictions"]
    )


def test_outer_refit_statistics(
    dataset,
    folds,
):

    config = SpectralExperimentConfig(

        architectures=("mlp",),

        normalizations=("identity",),

        seeds=(42,),

        max_epochs=1,

        patience=1,
    )

    result = run_outer_fold(

        dataset,

        folds[0],

        "mlp",

        42,

        config,

        progress=False,
    )

    expected = dataset.features[
        folds[0].outer.train_indices
    ].mean(axis=0)

    assert np.allclose(

        result["preprocessing_state"]["mean"],

        expected,
    )


@pytest.fixture(scope="module")
def perfect_outer_results(
    dataset,
    folds,
):

    results = []

    for nested in folds:

        outer = nested.outer

        rows = []

        for index in outer.test_indices:

            label_id = int(
                dataset.targets[index]
            )

            label = ID_TO_LABEL[
                label_id
            ]

            scores = [

                float(c == label_id)

                for c in range(3)
            ]

            rows.append({

                "architecture": "mlp",

                "seed": 42,

                "fold": outer.fold,

                "specimen_id": (
                    dataset.specimen_ids[index]
                ),

                "plot": dataset.groups[index],

                "actual_id": label_id,

                "predicted_id": label_id,

                "actual_label": label,

                "predicted_label": label,

                "correct": True,

                "score_non": scores[0],

                "score_oui": scores[1],

                "score_sain": scores[2],
            })

        results.append({

            "architecture": "mlp",

            "seed": 42,

            "outer_fold": outer.fold,

            "held_out_group": (
                outer.held_out_group
            ),

            "outer_metrics": {
                "f1_macro": 1.0,
            },

            "predictions": rows,

            "runtime_seconds": 0.0,
        })

    return results


def test_pooled_outer_aggregation(
    dataset,
    perfect_outer_results,
):

    result = aggregate_outer_results(

        dataset,

        perfect_outer_results,

        "mlp",

        42,
    )

    assert result[
        "prediction_count"
    ] == 204

    assert result[
        "out_of_fold_metrics"
    ]["f1_macro"] == 1.0

    assert result[
        "std_fold_macro_f1"
    ] == 0.0

    assert result[
        "out_of_fold_metrics"
    ]["confusion_matrix"] == [

        [80, 0, 0],

        [0, 80, 0],

        [0, 0, 44],
    ]

    assert not result[
        "public_inference_eligible"
    ]


def test_duplicate_prediction_rejected(
    dataset,
    perfect_outer_results,
):

    results = copy.deepcopy(
        perfect_outer_results
    )

    rows = results[0]["predictions"]

    rows[1] = copy.deepcopy(
        rows[0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate out-of-fold",
    ):

        aggregate_outer_results(
            dataset,
            results,
            "mlp",
            42,
        )


def test_missing_prediction_rejected(
    dataset,
    perfect_outer_results,
):

    results = copy.deepcopy(
        perfect_outer_results
    )

    results[0]["predictions"].pop()

    with pytest.raises(
        ValueError,
        match="Incomplete outer vineyard",
    ):

        aggregate_outer_results(
            dataset,
            results,
            "mlp",
            42,
        )


def test_invalid_scores_rejected(
    dataset,
    perfect_outer_results,
):

    results = copy.deepcopy(
        perfect_outer_results
    )

    results[0]["predictions"][0][
        "score_non"
    ] = float("nan")

    with pytest.raises(
        ValueError,
        match="Invalid prediction scores",
    ):

        aggregate_outer_results(
            dataset,
            results,
            "mlp",
            42,
        )


def test_incorrect_fold_metric_rejected(
    dataset,
    perfect_outer_results,
):

    results = copy.deepcopy(
        perfect_outer_results
    )

    results[0]["outer_metrics"][
        "f1_macro"
    ] = 0.5

    with pytest.raises(
        ValueError,
        match="metric mismatch",
    ):

        aggregate_outer_results(
            dataset,
            results,
            "mlp",
            42,
        )


def test_mixed_seed_rejected(
    dataset,
    perfect_outer_results,
):

    results = copy.deepcopy(
        perfect_outer_results
    )

    results[0]["seed"] = 123

    with pytest.raises(
        ValueError,
        match="Mixed experiment",
    ):

        aggregate_outer_results(
            dataset,
            results,
            "mlp",
            42,
        )
