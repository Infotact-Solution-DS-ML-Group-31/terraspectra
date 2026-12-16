
import copy

import json

from types import SimpleNamespace

import pytest

from src.ml.train_viniot_spectral import (
    get_experiment_config,
    calculate_experiment_workload,
    initialize_output,
    save_fold_result,
    load_fold_result,
    fold_result_path,
    write_json,
    read_json,
    load_classical_comparison,
    summarize_architecture,
    run_experiment,
)

from src.ml.deep_learning.spectral_dataset import (
    load_spectral_dataset,
)


def test_smoke_workload():

    config = get_experiment_config(
        "smoke"
    )

    workload = calculate_experiment_workload(
        config
    )

    assert workload == {

        "inner_training_runs": 40,

        "outer_training_runs": 10,

        "total_training_runs": 50,

        "maximum_possible_epochs": 100,

        "expected_oof_predictions": 408,
    }


def test_full_workload():

    config = get_experiment_config(
        "full"
    )

    workload = calculate_experiment_workload(
        config
    )

    assert workload[
        "total_training_runs"
    ] == 390


def test_invalid_mode():

    with pytest.raises(ValueError):

        get_experiment_config(
            "invalid"
        )


def test_atomic_json_round_trip(
    tmp_path,
):

    path = tmp_path / "report.json"

    content = {

        "completed": True,

        "scores": [0.1, 0.2, 0.7],
    }

    write_json(
        path,
        content,
    )

    assert read_json(path) == content

    assert not (
        tmp_path / "report.json.tmp"
    ).exists()


def test_nonfinite_json_rejected(
    tmp_path,
):

    path = tmp_path / "report.json"

    with pytest.raises(ValueError):

        write_json(

            path,

            {
                "score": float("nan"),
            },
        )

    assert not path.exists()


def test_output_initialization(
    tmp_path,
):

    output = tmp_path / "experiment"

    manifest = {

        "mode": "smoke",

        "seed": 42,
    }

    fingerprint = initialize_output(

        output,

        manifest,

        resume=False,
    )

    assert len(fingerprint) == 64

    assert read_json(

        output
        / "experiment_config.json"

    ) == manifest


def test_existing_output_requires_resume(
    tmp_path,
):

    output = tmp_path / "experiment"

    manifest = {
        "mode": "smoke",
    }

    initialize_output(

        output,

        manifest,

        resume=False,
    )

    with pytest.raises(
        FileExistsError,
        match="--resume",
    ):

        initialize_output(

            output,

            manifest,

            resume=False,
        )


def test_resume_same_configuration(
    tmp_path,
):

    output = tmp_path / "experiment"

    manifest = {
        "mode": "smoke",
        "seed": 42,
    }

    first = initialize_output(

        output,

        manifest,

        resume=False,
    )

    second = initialize_output(

        output,

        manifest,

        resume=True,
    )

    assert first == second


def test_resume_changed_configuration(
    tmp_path,
):

    output = tmp_path / "experiment"

    manifest = {
        "seed": 42,
    }

    initialize_output(

        output,

        manifest,

        resume=False,
    )

    with pytest.raises(

        ValueError,

        match="configuration mismatch",
    ):

        initialize_output(

            output,

            {"seed": 123},

            resume=True,
        )


def test_missing_resume_directory(
    tmp_path,
):

    with pytest.raises(
        FileNotFoundError,
    ):

        initialize_output(

            tmp_path / "missing",

            {"mode": "smoke"},

            resume=True,
        )


def test_nonempty_unmanaged_output_rejected(
    tmp_path,
):

    output = tmp_path / "experiment"

    output.mkdir()

    (output / "existing.txt").write_text(
        "Preserve this file."
    )

    with pytest.raises(
        FileExistsError,
        match="not empty",
    ):

        initialize_output(

            output,

            {"mode": "smoke"},

            resume=False,
        )


@pytest.fixture
def fold_fixture():

    outer = SimpleNamespace(

        fold=1,

        held_out_group="Couffouleux",

        train_indices=list(
            range(154)
        ),

        test_indices=list(
            range(50)
        ),
    )

    result = {

        "architecture": "mlp",

        "seed": 42,

        "outer_fold": 1,

        "held_out_group": (
            "Couffouleux"
        ),

        "train_count": 154,

        "test_count": 50,
    }

    return outer, result


def test_fold_result_round_trip(

    tmp_path,

    fold_fixture,
):

    outer, result = fold_fixture

    path = fold_result_path(

        tmp_path,

        "mlp",

        42,

        1,
    )

    fingerprint = "a" * 64

    save_fold_result(

        path,

        result,

        fingerprint,
    )

    restored = load_fold_result(

        path,

        fingerprint,

        "mlp",

        42,

        outer,
    )

    assert restored == result


def test_fold_overwrite_rejected(

    tmp_path,

    fold_fixture,
):

    _, result = fold_fixture

    path = tmp_path / "fold.json"

    save_fold_result(

        path,

        result,

        "a" * 64,
    )

    with pytest.raises(
        FileExistsError,
    ):

        save_fold_result(

            path,

            result,

            "a" * 64,
        )


def test_corrupted_fold_rejected(

    tmp_path,

    fold_fixture,
):

    outer, result = fold_fixture

    path = tmp_path / "fold.json"

    save_fold_result(

        path,

        result,

        "a" * 64,
    )

    payload = read_json(path)

    payload["result"][
        "train_count"
    ] = 200

    write_json(
        path,
        payload,
    )

    with pytest.raises(

        ValueError,

        match="checksum mismatch",
    ):

        load_fold_result(

            path,

            "a" * 64,

            "mlp",

            42,

            outer,
        )


def test_wrong_experiment_fold_rejected(

    tmp_path,

    fold_fixture,
):

    outer, result = fold_fixture

    path = tmp_path / "fold.json"

    save_fold_result(

        path,

        result,

        "a" * 64,
    )

    with pytest.raises(

        ValueError,

        match="different experiment",
    ):

        load_fold_result(

            path,

            "b" * 64,

            "mlp",

            42,

            outer,
        )


def test_wrong_fold_provenance_rejected(

    tmp_path,

    fold_fixture,
):

    outer, result = fold_fixture

    altered = copy.deepcopy(
        result
    )

    altered["seed"] = 123

    path = tmp_path / "fold.json"

    save_fold_result(

        path,

        altered,

        "a" * 64,
    )

    with pytest.raises(

        ValueError,

        match="provenance mismatch",
    ):

        load_fold_result(

            path,

            "a" * 64,

            "mlp",

            42,

            outer,
        )


def test_classical_report_compatibility():

    dataset = load_spectral_dataset()

    rows = load_classical_comparison(

        dataset.dataset_sha256
    )

    assert len(rows) == 7

    assert all(

        0 <= row["f1_macro"] <= 1

        for row in rows
    )


def test_classical_fingerprint_mismatch():

    with pytest.raises(

        ValueError,

        match="fingerprint mismatch",
    ):

        load_classical_comparison(

            "0" * 64
        )


def test_seed_summary():

    def seed_result(value):

        return {

            "out_of_fold_metrics": {

                "accuracy": value,

                "balanced_accuracy": value,

                "precision_macro": value,

                "recall_macro": value,

                "f1_macro": value,

                "f1_weighted": value,
            },

            "mean_fold_macro_f1": value,
        }

    rows = [

        seed_result(0.5),

        seed_result(0.6),

        seed_result(0.7),
    ]

    summary = summarize_architecture(

        "mlp",

        rows,

        dropout=0.25,
    )

    assert summary[
        "seed_count"
    ] == 3

    assert summary[
        "parameter_count"
    ] == 7139

    assert summary[
        "f1_macro"
    ] == pytest.approx(0.6)

    assert summary[
        "seed_std_macro_f1"
    ] == pytest.approx(0.1)


def test_single_seed_std_is_unavailable():

    result = {

        "out_of_fold_metrics": {

            "accuracy": 0.5,

            "balanced_accuracy": 0.5,

            "precision_macro": 0.5,

            "recall_macro": 0.5,

            "f1_macro": 0.5,

            "f1_weighted": 0.5,
        },

        "mean_fold_macro_f1": 0.5,
    }

    summary = summarize_architecture(

        "cnn1d",

        [result],

        dropout=0.25,
    )

    assert summary[
        "seed_std_macro_f1"
    ] is None


def test_smoke_execution_and_resume(
    tmp_path,
    monkeypatch,
):

    output = tmp_path / "smoke"

    import pandas as pd

    summary = run_experiment(

        mode="smoke",

        output=output,

        cpu_threads=4,
    )

    assert summary["completed"]

    assert summary[
        "evaluation_status"
    ] == "software_smoke_test"

    assert summary[
        "prediction_count"
    ] == 408

    assert summary[
        "completed_inner_training_runs"
    ] == 40

    assert summary[
        "completed_outer_training_runs"
    ] == 10

    assert len(

        list(

            (output / "fold_results").glob(
                "*.json"
            )
        )
    ) == 10

    predictions = pd.read_csv(

        output
        / "out_of_fold_predictions.csv"
    )

    assert len(predictions) == 408

    assert not predictions.duplicated(

        [
            "architecture",
            "seed",
            "specimen_id",
        ]

    ).any()

    assert not (

        output
        / "classical_comparison.csv"

    ).exists()

    assert not summary[
        "public_inference_eligible"
    ]

    # Fail the test if resuming attempts
    # to train any completed outer fold.

    def unexpected_training(*args, **kwargs):

        pytest.fail(
            "Completed fold was retrained."
        )

    monkeypatch.setattr(

        "src.ml.train_viniot_spectral."
        "run_outer_fold",

        unexpected_training,
    )

    restored = run_experiment(

        mode="smoke",

        output=output,

        resume=True,

        cpu_threads=4,
    )

    assert restored["models"] == (
        summary["models"]
    )

    assert restored[
        "prediction_count"
    ] == 408
