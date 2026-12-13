
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.ml.model_artifacts import (
    ModelArtifactManifest,
    MANIFEST_ROOT,
    sha256_file
)


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "data/processed/reports"

FEATURE_FILE = (
    ROOT / "data/processed/features"
    / "viniot_specimen_features.csv"
)

DATASET_ID = "viniot-grapevine-specimen-v1"

CLASSES = ["non", "oui", "sain"]

MODEL_NAMES = {
    "dummy_classifier": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "rbf_svm": "RBF SVM",
    "random_forest": "Random Forest"
}

BANDS = [f"Var{i}" for i in range(9, 213)]

LIMITATIONS = [
    "Exploratory cross-validation on real VINIoT data.",
    "No final fitted model artifact has been exported.",
    "Biological plant identity remains unverified.",
    "Original disease label definitions require verification.",
    "Exact wavelength mapping remains unverified.",
    "Calibration and measurement units remain unverified.",
    "Near-duplicate spectral analysis is incomplete.",
    "No independent external validation dataset.",
    "Public scientific inference remains disabled."
]


EXPERIMENTS = [
    {
        "name": "baseline",
        "directory": "viniot_classical",
        "summary": "evaluation_summary.json",
        "predictions": "out_of_fold_predictions.csv",
        "protocol": "leave_one_vineyard_out",
        "models": [
            "dummy_classifier",
            "logistic_regression",
            "rbf_svm",
            "random_forest"
        ]
    },
    {
        "name": "nested",
        "directory": "viniot_optimized",
        "summary": "optimization_summary.json",
        "predictions": "optimized_oof_predictions.csv",
        "protocol": "nested_leave_one_vineyard_out",
        "models": [
            "logistic_regression",
            "rbf_svm",
            "random_forest"
        ]
    }
]


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_features():
    df = pd.read_csv(
        FEATURE_FILE,
        dtype={
            "specimen_id": "string",
            "original_label": "string",
            "plot": "string"
        }
    )

    if df.shape != (204, 213):
        raise ValueError("Unexpected feature dataset shape.")

    if df["specimen_id"].duplicated().any():
        raise ValueError("Duplicate specimen identifiers.")

    if not np.isfinite(df[BANDS].to_numpy()).all():
        raise ValueError("Nonfinite spectral features.")

    expected = {"non": 80, "oui": 80, "sain": 44}

    if df["original_label"].value_counts().to_dict() != expected:
        raise ValueError("Unexpected class distribution.")

    return df


def calculate_metrics(y_true, y_pred):
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    per_class = {}

    for label in CLASSES:
        per_class[label] = {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"])
        }

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "per_class": per_class
    }


def validate_predictions(predictions, features):
    if len(predictions) != len(features):
        raise ValueError("Invalid prediction count.")

    if predictions["specimen_id"].duplicated().any():
        raise ValueError("Repeated specimen predictions.")

    if not set(predictions["predicted_label"]).issubset(CLASSES):
        raise ValueError("Unexpected predicted label.")

    joined = predictions.merge(
        features[
            ["specimen_id", "original_label", "plot"]
        ],
        on="specimen_id",
        how="outer",
        suffixes=("_prediction", "_source"),
        indicator=True,
        validate="one_to_one"
    )

    if not joined["_merge"].eq("both").all():
        raise ValueError("Prediction specimen IDs differ.")

    if not joined["actual_label"].eq(
        joined["original_label"]
    ).all():
        raise ValueError("Ground-truth label mismatch.")

    if not joined["plot_prediction"].eq(
        joined["plot_source"]
    ).all():
        raise ValueError("Vineyard assignment mismatch.")

    return joined


def create_manifests():
    print("=" * 65)
    print("VINIoT EXPERIMENTAL EVALUATION REGISTRATION")
    print("=" * 65)

    features = load_features()
    feature_hash = sha256_file(FEATURE_FILE)

    pending = []

    for experiment in EXPERIMENTS:
        directory = REPORT_DIR / experiment["directory"]

        summary_path = directory / experiment["summary"]
        prediction_path = directory / experiment["predictions"]

        summary = read_json(summary_path)

        if summary["feature_sha256"] != feature_hash:
            raise ValueError("Feature fingerprint mismatch.")

        if summary["evaluation_protocol"] != experiment["protocol"]:
            raise ValueError("Evaluation protocol mismatch.")

        predictions = pd.read_csv(
            prediction_path,
            dtype={
                "specimen_id": "string",
                "actual_label": "string",
                "predicted_label": "string",
                "plot": "string"
            }
        )

        if set(predictions["model"]) != set(experiment["models"]):
            raise ValueError("Unexpected experiment model set.")

        if len(predictions) != 204 * len(experiment["models"]):
            raise ValueError("Unexpected total prediction count.")

        for family in experiment["models"]:
            model_predictions = predictions.loc[
                predictions["model"] == family
            ].copy()

            validated = validate_predictions(
                model_predictions,
                features
            )

            y_true = validated["actual_label"].to_numpy(dtype=str)
            y_pred = validated["predicted_label"].to_numpy(dtype=str)

            metrics = calculate_metrics(y_true, y_pred)

            matrix = confusion_matrix(
                y_true,
                y_pred,
                labels=CLASSES
            ).tolist()

            # Verify recomputed metrics against the
            # existing experimental evaluation report.
            recorded = summary["models"][family]

            recorded_metrics = recorded["out_of_fold_metrics"]

            metric_mapping = {
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "macro_precision": "precision_macro",
                "macro_recall": "recall_macro",
                "macro_f1": "f1_macro"
            }

            for current, original in metric_mapping.items():
                if not np.isclose(
                    metrics[current],
                    recorded_metrics[original],
                    rtol=0.0,
                    atol=1e-10
                ):
                    raise ValueError(
                        f"Metric mismatch: {family}/{current}"
                    )

            if matrix != recorded["confusion_matrix"]:
                raise ValueError("Confusion matrix mismatch.")

            model_id = (
                "viniot-"
                + family.replace("_", "-")
                + "-"
                + experiment["name"]
            )

            version = "1.0.0"

            manifest = ModelArtifactManifest(
                model_id=model_id,
                model_family=family,
                model_version=version,

                display_name=(
                    f"VINIoT {MODEL_NAMES[family]} "
                    f"({experiment['name']} CV only)"
                ),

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

                disease_classes=CLASSES,

                class_mapping={
                    label: label for label in CLASSES
                },

                training_sample_count=None,
                evaluation_sample_count=204,

                evaluation_protocol=experiment["protocol"],

                required_spectral_bands=204,

                verified_wavelengths_required=True,

                required_wavelengths_nm=None,

                input_representation="mean_spectrum_v1",

                preprocessing_config={
                    "feature_extractor": "mean_spectrum_v1",
                    "feature_columns": BANDS,
                    "evaluation_configuration": experiment["name"],
                    "feature_sha256": feature_hash,
                    "final_pipeline_fitted": False
                },

                architecture_config={
                    "experiment": experiment["name"],
                    "evaluation_only": True,
                    "outer_folds": 5,
                    "inner_folds": (
                        4 if experiment["name"] == "nested"
                        else None
                    )
                },

                framework="scikit-learn",

                framework_version=summary["sklearn_version"],

                artifact_path=None,

                artifact_checksum_sha256=None,

                artifact_format=None,

                evaluation={
                    "dataset_id": DATASET_ID,
                    "dataset_domain": (
                        "VINIoT grapevine specimen mean spectra"
                    ),
                    "protocol": experiment["protocol"],
                    "evaluation_sample_count": 204,
                    "independent_biological_group_count": None,
                    "metrics": metrics,
                    "confusion_matrix": matrix,
                    "confusion_matrix_labels": CLASSES
                },

                synthetic_data=False,

                validation_status="not_validated",

                inference_eligible=False,

                eligibility_rejection_reasons=LIMITATIONS
            )

            output = (
                MANIFEST_ROOT
                / f"{model_id}-{version}.json"
            )

            pending.append((output, manifest))

            print(
                f"{model_id:40s} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['macro_f1']:.4f}"
            )

    if len(pending) != 7:
        raise ValueError("Expected seven evaluation manifests.")

    # Check all destinations before writing anything.
    for output, manifest in pending:
        if output.is_symlink():
            raise ValueError("Unsafe manifest destination.")

        if output.exists():
            existing = ModelArtifactManifest.model_validate_json(
                output.read_text(encoding="utf-8")
            )

            if existing.model_dump() != manifest.model_dump():
                raise ValueError(
                    f"Existing manifest differs: {output.name}"
                )

    MANIFEST_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    for output, manifest in pending:
        if not output.exists():
            with output.open("x", encoding="utf-8") as file:
                file.write(
                    manifest.model_dump_json(indent=2)
                )

    print("\nRegistration completed.")
    print("Evaluation manifests:", len(pending))
    print("Final fitted artifacts: 0")
    print("Public inference eligible: 0")
    print("Output:", MANIFEST_ROOT.relative_to(ROOT))


if __name__ == "__main__":
    create_manifests()
