
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
    SOURCE_DOI,
    load_spectral_dataset,
    build_nested_grouped_folds,
)

from src.ml.deep_learning.spectral_experiment import (
    SpectralExperimentConfig,
    calculate_experiment_workload,
    run_outer_fold,
    aggregate_outer_results,
)

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)

from src.ml.deep_learning.spectral_models import (
    build_spectral_model,
    count_trainable_parameters,
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_ROOT = (
    ROOT / "data" / "processed" / "reports"
)

FULL_OUTPUT = REPORT_ROOT / "viniot_spectral"

SMOKE_OUTPUT = (
    REPORT_ROOT / "viniot_spectral_smoke"
)

BASELINE_SUMMARY = (
    REPORT_ROOT
    / "viniot_classical"
    / "evaluation_summary.json"
)

OPTIMIZED_SUMMARY = (
    REPORT_ROOT
    / "viniot_optimized"
    / "optimization_summary.json"
)

SCALAR_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)

EXPERIMENT_VERSION = "1.0.0"


def sha256_file(path: Path) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def json_bytes(value) -> bytes:

    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def atomic_write_bytes(
    path: Path,
    content: bytes,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open("wb") as handle:

        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary, path)


def write_json(
    path: Path,
    value,
) -> None:

    atomic_write_bytes(
        path,
        json_bytes(value),
    )


def read_json(path: Path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:

    frame = pd.DataFrame(rows)

    content = frame.to_csv(
        index=False,
        lineterminator="\n",
    ).encode("utf-8")

    atomic_write_bytes(
        path,
        content,
    )


def get_experiment_config(
    mode: str,
) -> SpectralExperimentConfig:

    if mode == "smoke":

        return SpectralExperimentConfig(

            architectures=(
                "mlp",
                "cnn1d",
            ),

            normalizations=(
                "identity",
            ),

            seeds=(42,),

            max_epochs=2,

            patience=1,
        )

    if mode == "full":

        return SpectralExperimentConfig()

    raise ValueError(
        "Unsupported experiment mode."
    )


def get_source_fingerprints() -> dict:

    files = [

        ROOT / "src/ml/train_viniot_spectral.py",

        *sorted(
            (
                ROOT
                / "src/ml/deep_learning"
            ).glob("spectral_*.py")
        ),
    ]

    return {

        path.relative_to(
            ROOT
        ).as_posix(): sha256_file(path)

        for path in files
    }


def make_run_manifest(
    mode: str,
    config: SpectralExperimentConfig,
    dataset,
    cpu_threads: int,
) -> dict:

    manifest = {

        "experiment_version": (
            EXPERIMENT_VERSION
        ),

        "mode": mode,

        "dataset": "VINIoT grapevine",

        "source_doi": SOURCE_DOI,

        "feature_sha256": (
            dataset.dataset_sha256
        ),

        "sample_count": (
            dataset.sample_count
        ),

        "feature_count": (
            dataset.feature_count
        ),

        "class_order": list(
            CLASS_NAMES
        ),

        "config": asdict(config),

        "workload": (
            calculate_experiment_workload(
                config
            )
        ),

        "evaluation_protocol": (
            "nested_leave_one_vineyard_out"
        ),

        "selection_metric": (
            "mean_inner_best_macro_f1"
        ),

        "epoch_selection": (
            "median_best_epoch_round_half_up"
        ),

        "selection_tie_policy": (
            "configured_normalization_order"
        ),

        "feature_standardization": True,

        "gradient_clip_norm": 1.0,

        "device": "cpu",

        "cpu_threads": cpu_threads,

        "software": {

            "python": (
                platform.python_version()
            ),

            "platform": platform.platform(),

            "torch": str(
                torch.__version__
            ),

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "sklearn": sklearn.__version__,
        },

        "source_fingerprints": (
            get_source_fingerprints()
        ),

        "classical_report_fingerprints": {

            "baseline": sha256_file(
                BASELINE_SUMMARY
            ),

            "optimized": sha256_file(
                OPTIMIZED_SUMMARY
            ),
        },

        "synthetic_data": False,

        "independent_validation": False,

        "public_inference_eligible": False,
    }

    # Convert tuples into their JSON
    # representation before comparison.

    return json.loads(
        json_bytes(manifest)
    )


def initialize_output(
    output: Path,
    manifest: dict,
    resume: bool,
) -> str:

    manifest_path = (
        output / "experiment_config.json"
    )

    fingerprint = hashlib.sha256(
        json_bytes(manifest)
    ).hexdigest()

    if manifest_path.exists():

        if not resume:

            raise FileExistsError(
                "Experiment directory already exists. "
                "Use --resume to continue the same run."
            )

        existing = read_json(
            manifest_path
        )

        if existing != manifest:

            raise ValueError(
                "Resume configuration mismatch. "
                "Dataset, software, source code "
                "or experiment settings changed."
            )

    else:

        if resume:

            raise FileNotFoundError(
                "No existing experiment to resume."
            )

        if output.exists() and any(
            output.iterdir()
        ):

            raise FileExistsError(
                "Output directory is not empty."
            )

        write_json(
            manifest_path,
            manifest,
        )

    return fingerprint


def fold_result_path(
    output: Path,
    architecture: str,
    seed: int,
    fold: int,
) -> Path:

    return (

        output

        / "fold_results"

        / (
            f"{architecture}"
            f"_seed_{seed}"
            f"_fold_{fold:02d}.json"
        )
    )


def save_fold_result(
    path: Path,
    result: dict,
    run_fingerprint: str,
) -> None:

    if path.exists():

        raise FileExistsError(
            f"Fold already exists: {path}"
        )

    payload = {

        "run_fingerprint": (
            run_fingerprint
        ),

        "result_sha256": (
            hashlib.sha256(
                json_bytes(result)
            ).hexdigest()
        ),

        "result": result,
    }

    write_json(
        path,
        payload,
    )


def load_fold_result(
    path: Path,
    run_fingerprint: str,
    architecture: str,
    seed: int,
    outer_fold,
) -> dict:

    payload = read_json(path)

    if payload[
        "run_fingerprint"
    ] != run_fingerprint:

        raise ValueError(
            "Saved fold belongs to "
            "a different experiment."
        )

    result = payload["result"]

    checksum = hashlib.sha256(
        json_bytes(result)
    ).hexdigest()

    if checksum != payload[
        "result_sha256"
    ]:

        raise ValueError(
            "Saved fold checksum mismatch."
        )

    if (

        result["architecture"]
        != architecture

        or result["seed"] != seed

        or result["outer_fold"]
        != outer_fold.fold

        or result["held_out_group"]
        != outer_fold.held_out_group

        or result["train_count"]
        != len(outer_fold.train_indices)

        or result["test_count"]
        != len(outer_fold.test_indices)
    ):

        raise ValueError(
            "Saved fold provenance mismatch."
        )

    return result


def load_classical_comparison(
    dataset_sha256: str,
) -> list[dict]:

    rows = []

    for configuration, path in (

        ("baseline", BASELINE_SUMMARY),

        ("optimized", OPTIMIZED_SUMMARY),
    ):

        summary = read_json(path)

        if summary[
            "feature_sha256"
        ] != dataset_sha256:

            raise ValueError(
                "Classical dataset "
                "fingerprint mismatch."
            )

        if (
            summary["sample_count"] != 204
            or summary["feature_count"] != 204
            or tuple(summary["class_order"])
            != CLASS_NAMES
        ):

            raise ValueError(
                "Incompatible classical report."
            )

        for name, result in (
            summary["models"].items()
        ):

            metrics = result[
                "out_of_fold_metrics"
            ]

            rows.append({

                "model": name,

                "configuration": (
                    configuration
                ),

                "model_category": "classical",

                "seed_count": 1,

                **{

                    metric: float(
                        metrics[metric]
                    )

                    for metric in SCALAR_METRICS
                },

                "seed_std_macro_f1": None,

                "evaluation_status": (
                    "exploratory"
                ),
            })

    return rows


def summarize_architecture(
    architecture: str,
    seed_results: list[dict],
    dropout: float,
) -> dict:

    if not seed_results:

        raise ValueError(
            "No seed results available."
        )

    model = build_spectral_model(
        SpectralModelConfig(
            architecture=architecture,
            dropout=dropout,
        )
    )

    f1_values = [

        item[
            "out_of_fold_metrics"
        ]["f1_macro"]

        for item in seed_results
    ]

    return {

        "model": architecture,

        "configuration": (
            "nested_spectral"
        ),

        "model_category": (
            "deep_learning"
        ),

        "parameter_count": (
            count_trainable_parameters(
                model
            )
        ),

        "seed_count": len(
            seed_results
        ),

        **{

            metric: float(

                np.mean([

                    item[
                        "out_of_fold_metrics"
                    ][metric]

                    for item in seed_results
                ])
            )

            for metric in SCALAR_METRICS
        },

        "seed_std_macro_f1": (

            float(
                np.std(
                    f1_values,
                    ddof=1,
                )
            )

            if len(f1_values) > 1

            else None
        ),

        "minimum_seed_macro_f1": float(
            np.min(f1_values)
        ),

        "maximum_seed_macro_f1": float(
            np.max(f1_values)
        ),

        "mean_fold_macro_f1": float(

            np.mean([

                row[
                    "mean_fold_macro_f1"
                ]

                for row in seed_results
            ])
        ),

        "evaluation_status": (
            "exploratory"
        ),
    }


def generate_reports(
    output: Path,
    manifest: dict,
    config: SpectralExperimentConfig,
    dataset,
    aggregated: list[dict],
    elapsed: float,
) -> dict:

    prediction_rows = []

    seed_rows = []

    fold_rows = []

    inner_results = []

    histories = []

    model_rows = []

    model_details = {}

    for result in aggregated:

        architecture = result[
            "architecture"
        ]

        seed = result["seed"]

        metrics = result[
            "out_of_fold_metrics"
        ]

        prediction_rows.extend(
            result["predictions"]
        )

        seed_rows.append({

            "architecture": architecture,

            "seed": seed,

            **{

                key: metrics[key]

                for key in SCALAR_METRICS
            },

            "mean_fold_macro_f1": (
                result[
                    "mean_fold_macro_f1"
                ]
            ),

            "std_fold_macro_f1": (
                result[
                    "std_fold_macro_f1"
                ]
            ),

            "runtime_seconds": (
                result[
                    "runtime_seconds"
                ]
            ),
        })

        for fold in result[
            "fold_results"
        ]:

            identity = {

                "architecture": (
                    architecture
                ),

                "seed": seed,

                "outer_fold": (
                    fold["outer_fold"]
                ),

                "held_out_group": (
                    fold["held_out_group"]
                ),
            }

            fold_rows.append({

                **identity,

                "train_count": (
                    fold["train_count"]
                ),

                "test_count": (
                    fold["test_count"]
                ),

                "normalization": (
                    fold["normalization"]
                ),

                "selected_epochs": (
                    fold["selected_epochs"]
                ),

                "mean_inner_macro_f1": (
                    fold[
                        "mean_inner_macro_f1"
                    ]
                ),

                **{

                    key: fold[
                        "outer_metrics"
                    ][key]

                    for key in SCALAR_METRICS
                },

                "runtime_seconds": (
                    fold["runtime_seconds"]
                ),
            })

            inner_results.append({

                **identity,

                "selected_normalization": (
                    fold["normalization"]
                ),

                "selected_epochs": (
                    fold["selected_epochs"]
                ),

                "candidates": (

                    [

                        {

                            "normalization": (
                                candidate[
                                    "normalization"
                                ]
                            ),

                            "inner_folds": [

                                {

                                    k: v

                                    for k, v in row.items()

                                    if k != "history"
                                }

                                for row in candidate[
                                    "inner_folds"
                                ]
                            ],
                        }

                        for candidate in fold[
                            "candidates"
                        ]
                    ]
                ),
            })

            histories.append({

                **identity,

                "inner_training": (
                    fold["candidates"]
                ),

                "outer_training": (
                    fold[
                        "outer_training_history"
                    ]
                ),
            })

    for architecture in config.architectures:

        matching = [

            result

            for result in aggregated

            if result["architecture"]
            == architecture
        ]

        if set(
            row["seed"]
            for row in matching
        ) != set(config.seeds):

            raise ValueError(
                "Incomplete seed results."
            )

        model_summary = (
            summarize_architecture(
                architecture,
                matching,
                config.dropout,
            )
        )

        model_rows.append(
            model_summary
        )

        model_details[architecture] = {

            "summary": model_summary,

            "seeds": [

                {

                    key: value

                    for key, value in row.items()

                    if key not in {

                        "fold_results",

                        "predictions",
                    }
                }

                for row in matching
            ],
        }

    workload = manifest["workload"]

    expected = workload[
        "expected_oof_predictions"
    ]

    if len(prediction_rows) != expected:

        raise ValueError(
            "Unexpected total "
            "out-of-fold prediction count."
        )

    keys = [

        (
            row["architecture"],
            row["seed"],
            row["specimen_id"],
        )

        for row in prediction_rows
    ]

    if len(set(keys)) != expected:

        raise ValueError(
            "Duplicate experiment predictions."
        )

    if len(fold_rows) != workload[
        "outer_training_runs"
    ]:

        raise ValueError(
            "Unexpected outer fold count."
        )

    model_rows.sort(

        key=lambda row: (
            -row["f1_macro"],
            row["model"],
        )
    )

    write_csv(
        output / "model_comparison.csv",
        model_rows,
    )

    write_csv(
        output / "seed_metrics.csv",
        seed_rows,
    )

    write_csv(
        output / "fold_metrics.csv",
        fold_rows,
    )

    write_csv(
        output
        / "out_of_fold_predictions.csv",
        prediction_rows,
    )

    write_json(

        output
        / "inner_validation_results.json",

        inner_results,
    )

    write_json(

        output
        / "training_histories.json",

        histories,
    )

    # Smoke results must not appear in
    # the final classical comparison.

    if manifest["mode"] == "full":

        classical = load_classical_comparison(
            dataset.dataset_sha256
        )

        comparison = (
            classical + model_rows
        )

        comparison.sort(

            key=lambda row: (
                -row["f1_macro"],
                row["model"],
            )
        )

        write_csv(

            output
            / "classical_comparison.csv",

            comparison,
        )

    total_inner_runs = sum(

        len(candidate["inner_folds"])

        for item in aggregated

        for fold in item["fold_results"]

        for candidate in fold["candidates"]
    )

    if total_inner_runs != workload[
        "inner_training_runs"
    ]:

        raise ValueError(
            "Unexpected inner training count."
        )

    total_inner_epochs = sum(

        row["epochs_completed"]

        for item in aggregated

        for fold in item["fold_results"]

        for candidate in fold["candidates"]

        for row in candidate["inner_folds"]
    )

    total_outer_epochs = sum(

        row["selected_epochs"]

        for row in fold_rows
    )

    summary = {

        **manifest,

        "completed": True,

        "evaluation_status": (

            "software_smoke_test"

            if manifest["mode"] == "smoke"

            else "exploratory"
        ),

        "model_count": len(
            model_rows
        ),

        "prediction_count": len(
            prediction_rows
        ),

        "completed_inner_training_runs": (
            total_inner_runs
        ),

        "completed_outer_training_runs": (
            len(fold_rows)
        ),

        "completed_inner_epochs": (
            total_inner_epochs
        ),

        "completed_outer_epochs": (
            total_outer_epochs
        ),

        "completed_total_epochs": (

            total_inner_epochs
            + total_outer_epochs
        ),

        "models": model_details,

        "score_type": (
            "uncalibrated_class_probabilities"
        ),

        "model_ranking_metric": (
            "mean_seed_pooled_macro_f1"
        ),

        "final_model_fitted": False,

        "model_artifacts_exported": False,

        "public_inference_eligible": False,

        "verified_wavelengths": False,

        "verified_calibration": False,

        "verified_biological_identity": False,

        "independent_validation": False,

        "session_runtime_seconds": round(
            elapsed,
            3,
        ),

        "total_fold_runtime_seconds": round(

            sum(

                row["runtime_seconds"]

                for row in aggregated
            ),

            3,
        ),

        "limitations": [

            "Only 204 candidate specimens.",

            "Only five vineyard groups.",

            "Biological independence is unverified.",

            "Wavelength mapping is unverified.",

            "Measurement units and calibration "
            "are unverified.",

            "No external validation dataset.",

            "Repeated seeds evaluate initialization "
            "variability, not independent populations.",

            "No spatial or temporal disease prediction.",

            "Softmax outputs are uncalibrated.",

            "Smoke mode is for software verification "
            "and not final performance comparison.",
        ],
    }

    # Write the completion summary last.
    # Its presence marks a completed run.

    write_json(

        output / "evaluation_summary.json",

        summary,
    )

    return summary


def run_experiment(
    mode: str,
    output: Path,
    resume: bool = False,
    cpu_threads: int = 4,
) -> dict:

    if type(cpu_threads) is not int or not (
        1 <= cpu_threads <= 16
    ):

        raise ValueError(
            "CPU threads must be between 1 and 16."
        )

    start = time.perf_counter()

    torch.set_num_threads(
        cpu_threads
    )

    config = get_experiment_config(
        mode
    )

    dataset = load_spectral_dataset()

    folds = build_nested_grouped_folds(
        dataset
    )

    manifest = make_run_manifest(

        mode,

        config,

        dataset,

        cpu_threads,
    )

    # Verify comparison compatibility
    # before starting expensive training.

    load_classical_comparison(
        dataset.dataset_sha256
    )

    fingerprint = initialize_output(

        output,

        manifest,

        resume,
    )

    workload = manifest["workload"]

    print(
        "=" * 70,
        flush=True,
    )

    print(
        "VINIoT SPECTRAL NEURAL EXPERIMENT",
        flush=True,
    )

    print(
        "Mode:", mode,
        flush=True,
    )

    print(
        "Output:", output,
        flush=True,
    )

    print(
        "CPU threads:", cpu_threads,
        flush=True,
    )

    print(
        json.dumps(
            workload,
            indent=2,
        ),
        flush=True,
    )

    aggregated = []

    completed = 0

    resumed = 0

    total = workload[
        "outer_training_runs"
    ]

    for architecture in config.architectures:

        for seed in config.seeds:

            results = []

            for nested in folds:

                outer = nested.outer

                path = fold_result_path(

                    output,

                    architecture,

                    seed,

                    outer.fold,
                )

                if path.exists():

                    result = load_fold_result(

                        path,

                        fingerprint,

                        architecture,

                        seed,

                        outer,
                    )

                    resumed += 1

                    print(

                        f"Restored: {path.name}",

                        flush=True,
                    )

                else:

                    result = run_outer_fold(

                        dataset,

                        nested,

                        architecture,

                        seed,

                        config,

                        progress=True,
                    )

                    save_fold_result(

                        path,

                        result,

                        fingerprint,
                    )

                results.append(
                    result
                )

                completed += 1

                print(

                    f"Completed outer folds: "
                    f"{completed}/{total}",

                    flush=True,
                )

            combined = aggregate_outer_results(

                dataset,

                results,

                architecture,

                seed,
            )

            aggregated.append(
                combined
            )

            print(

                f"\n{architecture} | seed={seed} | "
                f"pooled macro F1="
                f"{combined['out_of_fold_metrics']['f1_macro']:.4f}",

                flush=True,
            )

    summary = generate_reports(

        output,

        manifest,

        config,

        dataset,

        aggregated,

        time.perf_counter() - start,
    )

    print(
        "\n" + "=" * 70,
        flush=True,
    )

    print(
        "EXPERIMENT COMPLETED",
        flush=True,
    )

    print(
        "Restored folds:", resumed,
        flush=True,
    )

    print(

        "Newly trained outer folds:",

        completed - resumed,

        flush=True,
    )

    print(

        "Prediction count:",

        summary["prediction_count"],

        flush=True,
    )

    print(

        "Total completed epochs:",

        summary["completed_total_epochs"],

        flush=True,
    )

    print(

        "Total fold runtime:",

        summary["total_fold_runtime_seconds"],

        "seconds",

        flush=True,
    )

    comparison = pd.read_csv(

        output / "model_comparison.csv"
    )

    print(

        comparison[

            [

                "model",

                "accuracy",

                "balanced_accuracy",

                "f1_macro",

                "seed_std_macro_f1",
            ]

        ].to_string(

            index=False,

            float_format=lambda x: (
                f"{x:.4f}"
            ),
        ),

        flush=True,
    )

    print(

        "Evaluation status:",

        summary["evaluation_status"],

        flush=True,
    )

    print(

        "Public inference eligibility: FALSE",

        flush=True,
    )

    return summary


def main() -> int:

    parser = argparse.ArgumentParser(

        description=(

            "VINIoT exploratory spectral "
            "neural network evaluation."
        )
    )

    parser.add_argument(

        "--mode",

        choices=("smoke", "full"),

        required=True,
    )

    parser.add_argument(

        "--resume",

        action="store_true",
    )

    parser.add_argument(

        "--cpu-threads",

        type=int,

        default=4,
    )

    args = parser.parse_args()

    output = (

        SMOKE_OUTPUT

        if args.mode == "smoke"

        else FULL_OUTPUT
    )

    try:

        run_experiment(

            mode=args.mode,

            output=output,

            resume=args.resume,

            cpu_threads=args.cpu_threads,
        )

    except KeyboardInterrupt:

        print(

            "\nExperiment interrupted. "
            "Completed outer folds are preserved. "
            "Use --resume to continue.",

            flush=True,
        )

        return 130

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
