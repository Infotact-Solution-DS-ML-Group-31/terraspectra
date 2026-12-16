
from __future__ import annotations

import hashlib
import io
import json
import math
import statistics

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.model_artifacts import (
    ModelArtifactManifest,
    MANIFEST_ROOT,
)

from src.ml.register_viniot_evaluations import (
    calculate_metrics,
    validate_predictions,
    LIMITATIONS,
    DATASET_ID,
)

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
    ID_TO_LABEL,
    SPECTRAL_COLUMNS,
    load_spectral_dataset,
    build_nested_grouped_folds,
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_ROOT = (
    ROOT / "data/processed/reports/viniot_spectral"
)

SEEDS = (42, 123, 2026)

PROTOCOL = "nested_leave_one_vineyard_out"

AGGREGATION = "mean_seed_pooled_metrics"

VERSION = "1.0.0"


MODEL_DEFINITIONS = {

    "mlp": {
        "model_id": "viniot-spectral-mlp-nested",
        "family": "spectral_mlp",
        "name": "Spectral MLP",
        "parameter_count": 7139,
        "layers": [204, 32, 16, 3],
    },

    "cnn1d": {
        "model_id": "viniot-spectral-cnn1d-nested",
        "family": "spectral_cnn1d",
        "name": "Spectral 1D-CNN",
        "parameter_count": 755,
        "channels": [1, 8, 16],
        "kernel_size": 5,
        "pooling": "global_average_pooling",
    },
}


REPORT_PINS = {

    "classical_comparison.csv":
        "4546dc2f443d8ba6911e1a8d877c3bf0c3478cd35233188dc7e686af81c57a02",

    "evaluation_summary.json":
        "9390badba372b8ca5c6db3ed62b5ed058da0ef1bd78e620281306bd63460fc4e",

    "experiment_config.json":
        "f89c4ced6263c1b2db9464cadc3d12e8a0ce919089dcebd44f4908c84fdfb9bc",

    "fold_metrics.csv":
        "f92f64796216cba7473a984d9455271bd9a2c21de48c401205456166e6b140b3",

    "inner_validation_results.json":
        "38d840c94f95f1498fb42c03cebeDE9CA0E9B2A30A8CE935EB7BB3EF89DA4621".lower(),

    "model_comparison.csv":
        "0aa0f2145d3461803d24c43df2b5e7a6411b4c24d0dbf8b7d97ee95102c104dd",

    "out_of_fold_predictions.csv":
        "11963ff865f2aa3b8cead9dc7f51449e2047b8c8cfee638a986782565aed8463",

    "seed_metrics.csv":
        "e66ea31140d67e05e79ac9d64bdee1f8bb205a6b83cfcb1a97ae810fd8e696d0",

    "training_histories.json":
        "83619129a4818145890b80dc3b00eeb81d1c1ae2a43e778cd990700c73bf1a07",
}


METRIC_MAPPING = {

    "accuracy": "accuracy",

    "balanced_accuracy": "balanced_accuracy",

    "macro_precision": "precision_macro",

    "macro_recall": "recall_macro",

    "macro_f1": "f1_macro",
}


NEURAL_LIMITATIONS = [

    *LIMITATIONS,

    "Evaluation uses three predefined random seeds.",

    "Repeated predictions do not represent "
    "additional independent specimens.",

    "Only five vineyard groups are available.",

    "Mean pooled seed metrics are descriptive "
    "internal cross-validation results.",

    "Softmax outputs are uncalibrated.",

    "Specimen mean spectra do not support "
    "spatial disease localization or temporal forecasting.",
]


def require(condition, message):

    if not condition:

        raise ValueError(message)


def verify_number(actual, expected, name):

    require(

        math.isfinite(float(actual))

        and math.isfinite(float(expected))

        and math.isclose(
            float(actual),
            float(expected),
            abs_tol=1e-10,
            rel_tol=0,
        ),

        f"Metric mismatch: {name}",
    )


def read_verified_report(
    name: str,
    report_root: Path = REPORT_ROOT,
) -> bytes:

    require(
        name in REPORT_PINS,
        "Unknown report filename.",
    )

    path = report_root / name

    require(
        not path.is_symlink(),
        "Report symbolic links are not permitted.",
    )

    with path.open("rb") as handle:

        raw = handle.read(
            16 * 1024 * 1024 + 1
        )

    require(
        len(raw) <= 16 * 1024 * 1024,
        "Report exceeds size limit.",
    )

    actual = hashlib.sha256(
        raw
    ).hexdigest()

    require(

        actual == REPORT_PINS[name],

        f"Report fingerprint mismatch: {name}",
    )

    return raw


def load_verified_reports(
    report_root: Path = REPORT_ROOT,
):

    return {

        name: read_verified_report(
            name,
            report_root,
        )

        for name in REPORT_PINS
    }


def validate_summary(
    summary,
    configuration,
    dataset,
):

    expected = {

        "mode": "full",

        "completed": True,

        "experiment_version": "1.0.0",

        "evaluation_status": "exploratory",

        "evaluation_protocol": PROTOCOL,

        "sample_count": 204,

        "feature_count": 204,

        "prediction_count": 1224,

        "completed_inner_training_runs": 360,

        "completed_outer_training_runs": 30,

        "completed_inner_epochs": 12253,

        "completed_outer_epochs": 700,

        "completed_total_epochs": 12953,

        "model_count": 2,

        "synthetic_data": False,

        "independent_validation": False,

        "final_model_fitted": False,

        "model_artifacts_exported": False,

        "public_inference_eligible": False,

        "verified_biological_identity": False,

        "verified_wavelengths": False,

        "verified_calibration": False,

        "feature_sha256": dataset.dataset_sha256,

        "source_doi": "10.17632/b33r2dzng8.1",

        "class_order": list(CLASS_NAMES),

        "model_ranking_metric":
            "mean_seed_pooled_macro_f1",

        "score_type":
            "uncalibrated_class_probabilities",
    }

    for key, value in expected.items():

        require(

            type(summary.get(key)) is type(value)

            and summary.get(key) == value,

            f"Unexpected summary field: {key}",
        )

    for key, value in configuration.items():

        require(

            summary.get(key) == value,

            f"Experiment configuration mismatch: {key}",
        )

    config = summary["config"]

    require(
        config["seeds"] == list(SEEDS),
        "Unexpected evaluation seeds.",
    )

    require(

        config["architectures"] == [
            "mlp", "cnn1d"
        ],

        "Unexpected architecture configuration.",
    )

    require(

        config["normalizations"] == [
            "identity", "l2", "snv"
        ],

        "Unexpected normalization candidates.",
    )

    require(

        set(summary["models"])
        == set(MODEL_DEFINITIONS),

        "Unexpected evaluated model set.",
    )


def build_feature_metadata(dataset):

    return pd.DataFrame({

        "specimen_id": dataset.specimen_ids,

        "original_label": dataset.labels,

        "plot": dataset.groups,
    })


def validate_prediction_table(
    predictions,
    dataset,
):

    require(
        len(predictions) == 1224,
        "Invalid total prediction count.",
    )

    require(
        not predictions.isna().any().any(),
        "Missing prediction values.",
    )

    require(

        set(predictions["architecture"])
        == set(MODEL_DEFINITIONS),

        "Unexpected prediction architectures.",
    )

    require(

        set(predictions["seed"])
        == set(SEEDS),

        "Unexpected prediction seeds.",
    )

    require(

        not predictions.duplicated(
            [
                "architecture",
                "seed",
                "specimen_id",
            ]
        ).any(),

        "Duplicate predictions.",
    )

    expected_fold = {}

    for nested in build_nested_grouped_folds(
        dataset
    ):

        for index in nested.outer.test_indices:

            expected_fold[
                dataset.specimen_ids[index]
            ] = nested.outer.fold

    for row in predictions.itertuples(
        index=False
    ):

        require(

            row.specimen_id in expected_fold,

            "Unknown predicted specimen.",
        )

        require(

            row.fold
            == expected_fold[row.specimen_id],

            "Prediction fold mismatch.",
        )

        require(

            row.actual_id in ID_TO_LABEL

            and row.predicted_id in ID_TO_LABEL,

            "Invalid class identifier.",
        )

        require(

            ID_TO_LABEL[row.actual_id]
            == row.actual_label

            and ID_TO_LABEL[row.predicted_id]
            == row.predicted_label,

            "Prediction class mapping mismatch.",
        )

        require(

            row.correct
            == (row.actual_id == row.predicted_id),

            "Prediction correctness mismatch.",
        )

        scores = np.asarray(

            [
                row.score_non,
                row.score_oui,
                row.score_sain,
            ],

            dtype=np.float64,
        )

        require(

            np.isfinite(scores).all()

            and np.all(scores >= 0)

            and np.all(scores <= 1)

            and np.isclose(
                scores.sum(),
                1.0,
                atol=1e-6,
                rtol=0,
            )

            and int(scores.argmax())
            == row.predicted_id,

            "Invalid prediction scores.",
        )


def mean_metrics(seed_metrics):

    result = {

        metric: float(

            statistics.mean([

                values[metric]

                for values in seed_metrics.values()
            ])
        )

        for metric in METRIC_MAPPING
    }

    result["per_class"] = {

        label: {

            metric: float(

                statistics.mean([

                    values["per_class"][label][metric]

                    for values in seed_metrics.values()
                ])
            )

            for metric in (
                "precision",
                "recall",
                "f1",
            )
        }

        for label in CLASS_NAMES
    }

    return result


def calculate_seed_evidence(
    architecture,
    predictions,
    features,
    summary,
    seed_table,
):

    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
    )

    recorded = summary["models"][
        architecture
    ]

    recorded_seeds = {

        row["seed"]: row

        for row in recorded["seeds"]
    }

    require(

        set(recorded_seeds) == set(SEEDS)

        and len(recorded["seeds"]) == 3,

        "Invalid recorded seed set.",
    )

    seed_metrics = {}

    seed_matrices = {}

    for seed in SEEDS:

        rows = predictions.loc[

            (predictions["architecture"]
             == architecture)

            & (predictions["seed"] == seed)
        ].copy()

        validated = validate_predictions(
            rows,
            features,
        )

        truth = validated[
            "actual_label"
        ].to_numpy(dtype=str)

        predicted = validated[
            "predicted_label"
        ].to_numpy(dtype=str)

        metrics = calculate_metrics(
            truth,
            predicted,
        )

        matrix = confusion_matrix(

            truth,

            predicted,

            labels=list(CLASS_NAMES),

        ).tolist()

        require(

            [sum(row) for row in matrix]
            == [80, 80, 44],

            "Unexpected class support.",
        )

        seed_record = recorded_seeds[seed]

        require(

            seed_record["architecture"]
            == architecture

            and seed_record["prediction_count"] == 204

            and seed_record["public_inference_eligible"]
            is False,

            "Invalid seed report provenance.",
        )

        recorded_metrics = seed_record[
            "out_of_fold_metrics"
        ]

        csv_rows = seed_table.loc[

            (seed_table["architecture"]
             == architecture)

            & (seed_table["seed"] == seed)
        ]

        require(

            len(csv_rows) == 1,

            "Missing or repeated seed metric record.",
        )

        csv_metrics = csv_rows.iloc[0]

        for name, original in (
            METRIC_MAPPING.items()
        ):

            verify_number(

                metrics[name],

                recorded_metrics[original],

                f"{architecture}/{seed}/{name}",
            )

            verify_number(

                metrics[name],

                csv_metrics[original],

                f"CSV/{architecture}/{seed}/{name}",
            )

        weighted_f1 = f1_score(

            truth,

            predicted,

            labels=list(CLASS_NAMES),

            average="weighted",

            zero_division=0,
        )

        verify_number(

            weighted_f1,

            recorded_metrics["f1_weighted"],

            f"{architecture}/{seed}/weighted_f1",
        )

        verify_number(

            weighted_f1,

            csv_metrics["f1_weighted"],

            f"CSV/{architecture}/{seed}/weighted_f1",
        )

        require(

            matrix
            == recorded_metrics["confusion_matrix"],

            "Seed confusion matrix mismatch.",
        )

        seed_metrics[str(seed)] = metrics

        seed_matrices[str(seed)] = matrix

    aggregate = mean_metrics(
        seed_metrics
    )

    recorded_summary = recorded["summary"]

    for name, original in (
        METRIC_MAPPING.items()
    ):

        verify_number(

            aggregate[name],

            recorded_summary[original],

            f"{architecture}/mean/{name}",
        )

    std = statistics.stdev([

        item["macro_f1"]

        for item in seed_metrics.values()
    ])

    verify_number(

        std,

        recorded_summary["seed_std_macro_f1"],

        f"{architecture}/seed_std",
    )

    return aggregate, seed_metrics, seed_matrices, std


def create_manifests(
    report_root: Path = REPORT_ROOT,
):

    dataset = load_spectral_dataset()

    reports = load_verified_reports(
        report_root
    )

    summary = json.loads(
        reports["evaluation_summary.json"]
    )

    configuration = json.loads(
        reports["experiment_config.json"]
    )

    validate_summary(
        summary,
        configuration,
        dataset,
    )

    predictions = pd.read_csv(

        io.BytesIO(
            reports["out_of_fold_predictions.csv"]
        ),

        dtype={
            "specimen_id": "string",
            "plot": "string",
            "actual_label": "string",
            "predicted_label": "string",
        },
    )

    seed_table = pd.read_csv(

        io.BytesIO(
            reports["seed_metrics.csv"]
        )
    )

    require(
        len(seed_table) == 6,
        "Unexpected seed report count.",
    )

    validate_prediction_table(
        predictions,
        dataset,
    )

    features = build_feature_metadata(
        dataset
    )

    manifests = []

    for architecture, definition in (
        MODEL_DEFINITIONS.items()
    ):

        (
            metrics,
            seed_metrics,
            matrices,
            std,

        ) = calculate_seed_evidence(

            architecture,

            predictions,

            features,

            summary,

            seed_table,
        )

        require(

            summary["models"][architecture][
                "summary"
            ]["parameter_count"]

            == definition["parameter_count"],

            "Model parameter count mismatch.",
        )

        architecture_config = {

            key: value

            for key, value in definition.items()

            if key not in {
                "model_id",
                "family",
                "name",
            }
        }

        architecture_config.update({

            "architecture": architecture,

            "evaluation_only": True,

            "outer_folds": 5,

            "inner_folds": 4,

            "dropout": 0.25,

            "evaluation_seeds": list(SEEDS),

            "training_configuration": summary["config"],
        })

        manifest = ModelArtifactManifest(

            model_id=definition["model_id"],

            model_family=definition["family"],

            model_version=VERSION,

            display_name=(

                f"VINIoT {definition['name']} "
                "(nested CV only)"
            ),

            architecture_config=(
                architecture_config
            ),

            input_dimensions=[204],

            training_status="evaluated_on_real_data",

            training_dataset_id=DATASET_ID,

            dataset_provenance=(

                "VINIoT DOI: 10.17632/b33r2dzng8.1; "
                "425847 spectra aggregated into 204 "
                "candidate specimen mean spectra."
            ),

            crop_species="grapevine",

            task_definition=(

                "Exploratory classification of the "
                "original VINIoT labels non, oui and sain."
            ),

            disease_classes=list(CLASS_NAMES),

            class_mapping={

                label: label

                for label in CLASS_NAMES
            },

            training_sample_count=None,

            evaluation_sample_count=204,

            evaluation_protocol=PROTOCOL,

            required_spectral_bands=204,

            verified_wavelengths_required=True,

            required_wavelengths_nm=None,

            input_representation="mean_spectrum_v1",

            preprocessing_config={

                "feature_extractor":
                    "mean_spectrum_v1",

                "feature_columns":
                    list(SPECTRAL_COLUMNS),

                "feature_sha256":
                    dataset.dataset_sha256,

                "normalization_candidates":
                    ["identity", "l2", "snv"],

                "normalization_selection":
                    "inner_validation_only",

                "standardization":
                    "training_partition_only",

                "class_weighting":
                    "balanced_training_partition_only",

                "final_pipeline_fitted": False,

                "evaluation_report_directory":
                    "viniot_spectral",

                "evaluation_report_sha256":
                    dict(REPORT_PINS),
            },

            framework="pytorch",

            framework_version=(
                summary["software"]["torch"]
            ),

            artifact_path=None,

            artifact_checksum_sha256=None,

            artifact_format=None,

            evaluation={

                "dataset_id": DATASET_ID,

                "dataset_domain":
                    "VINIoT grapevine specimen mean spectra",

                "protocol": PROTOCOL,

                "evaluation_sample_count": 204,

                "independent_biological_group_count":
                    None,

                "metrics": metrics,

                "confusion_matrix": None,

                "confusion_matrix_labels":
                    list(CLASS_NAMES),

                "aggregation_method": AGGREGATION,

                "evaluation_seed_count": 3,

                "evaluation_prediction_count": 612,

                "evaluation_seeds": list(SEEDS),

                "seed_metrics": seed_metrics,

                "seed_confusion_matrices": matrices,

                "seed_macro_f1_std": std,
            },

            synthetic_data=False,

            validation_status="not_validated",

            inference_eligible=False,

            eligibility_rejection_reasons=(
                NEURAL_LIMITATIONS
            ),
        )

        manifests.append(manifest)

    return manifests


def register_manifests(
    manifests,
    output_root: Path = MANIFEST_ROOT,
):

    require(
        len(manifests) == 2,
        "Expected two neural manifests.",
    )

    pending = []

    for manifest in manifests:

        path = output_root / (

            f"{manifest.model_id}-"
            f"{manifest.model_version}.json"
        )

        require(
            not path.is_symlink(),
            "Unsafe manifest destination.",
        )

        if path.exists():

            existing = (
                ModelArtifactManifest.model_validate_json(
                    path.read_bytes()
                )
            )

            require(

                existing == manifest,

                f"Existing manifest differs: {path.name}",
            )

        pending.append(
            (path, manifest)
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path, manifest in pending:

        if not path.exists():

            with path.open("xb") as handle:

                handle.write(

                    manifest.model_dump_json(
                        indent=2
                    ).encode("utf-8")
                )

    return [
        path for path, _ in pending
    ]


def main():

    import argparse

    parser = argparse.ArgumentParser(

        description=(
            "Register verified VINIoT neural "
            "evaluation-only manifests."
        )
    )

    parser.add_argument(

        "--write",

        action="store_true",

        help="Write verified evaluation manifests.",
    )

    args = parser.parse_args()

    print(
        "VINIoT NEURAL EVALUATION REGISTRATION"
    )

    manifests = create_manifests()

    print("Report fingerprints verified:", 9)

    for manifest in manifests:

        evidence = manifest.evaluation

        print("\nModel:", manifest.model_id)

        print(
            "Accuracy:",
            evidence.metrics.accuracy,
        )

        print(
            "Macro F1:",
            evidence.metrics.macro_f1,
        )

        print(
            "Seed macro F1 std:",
            evidence.seed_macro_f1_std,
        )

        print(
            "Unique evaluation specimens:",
            evidence.evaluation_sample_count,
        )

        print(
            "Repeated predictions:",
            evidence.evaluation_prediction_count,
        )

        print(
            "Public inference eligible:",
            manifest.inference_eligible,
        )

    if args.write:

        paths = register_manifests(
            manifests
        )

        for path in paths:

            print("Registered:", path.name)

    else:

        print(
            "\nDry run completed. "
            "No manifests written."
        )


if __name__ == "__main__":

    main()
