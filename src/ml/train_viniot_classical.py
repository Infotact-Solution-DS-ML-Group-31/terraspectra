
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Project configuration

ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    ROOT / "data/processed/features"
    / "viniot_specimen_features.csv"
)

PREPARATION_REPORT = (
    ROOT / "data/processed/reports"
    / "viniot_feature_preparation.json"
)

OUTPUT_DIR = (
    ROOT / "data/processed/reports"
    / "viniot_classical"
)

RANDOM_STATE = 42

BANDS = [f"Var{i}" for i in range(9, 213)]

CLASSES = ["non", "oui", "sain"]

EXPECTED_COUNTS = {
    "non": 80,
    "oui": 80,
    "sain": 44
}

EXPECTED_PLOTS = {
    "Couffouleux": 50,
    "DEVT": 50,
    "LISLE SUR TARN": 35,
    "Rabastens": 46,
    "Terral": 23
}


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def load_dataset():
    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(FEATURE_FILE)

    if not PREPARATION_REPORT.is_file():
        raise FileNotFoundError(PREPARATION_REPORT)

    preparation = json.loads(
        PREPARATION_REPORT.read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        FEATURE_FILE,
        encoding="utf-8",
        dtype={
            "specimen_id": "string",
            "original_label": "string",
            "plot": "string",
            "variety": "string",
            "feature_sha256": "string"
        }
    )

    required_columns = BANDS + [
        "specimen_id",
        "original_label",
        "plot",
        "variety",
        "feature_sha256"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.shape != (204, 213):
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["specimen_id"].duplicated().any():
        raise ValueError("Duplicate specimen identifiers.")

    if df["feature_sha256"].duplicated().any():
        raise ValueError("Duplicate spectral fingerprints.")

    if preparation["spectral_columns"] != BANDS:
        raise ValueError("Spectral column order mismatch.")

    actual_counts = df[
        "original_label"
    ].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected class distribution: {actual_counts}"
        )

    actual_plots = df["plot"].value_counts().to_dict()

    if actual_plots != EXPECTED_PLOTS:
        raise ValueError(
            f"Unexpected plot distribution: {actual_plots}"
        )

    df = df.sort_values(
        "specimen_id"
    ).reset_index(drop=True)

    X = df[BANDS].to_numpy(dtype=np.float64)

    y = df["original_label"].to_numpy(dtype=str)

    groups = df["plot"].to_numpy(dtype=str)

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite spectral features.")

    if pd.DataFrame(X).duplicated().any():
        raise ValueError("Exact duplicate feature vectors.")

    print("\nDATASET VALIDATION PASSED")

    print("Feature matrix:", X.shape)
    print("Classes:", actual_counts)
    print("Vineyards:", actual_plots)

    return df, X, y, groups, preparation


def build_models():
    return {
        "dummy_classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
            ))
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=4
        )
    }


def evaluate_predictions(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="weighted",
                zero_division=0
            )
        )
    }


def create_splits(df, X, y, groups):
    splitter = LeaveOneGroupOut()

    splits = list(splitter.split(X, y, groups))

    if len(splits) != 5:
        raise ValueError("Expected exactly five folds.")

    manifest = []

    test_coverage = np.zeros(
        len(df), dtype=np.int64
    )

    for fold, (train_idx, test_idx) in enumerate(
        splits, 1
    ):
        train_plots = set(groups[train_idx])
        test_plots = set(groups[test_idx])

        if train_plots & test_plots:
            raise ValueError("Vineyard leakage detected.")

        if len(test_plots) != 1:
            raise ValueError("Invalid held-out vineyard.")

        if set(y[train_idx]) != set(CLASSES):
            raise ValueError("Training class missing.")

        if set(y[test_idx]) != set(CLASSES):
            raise ValueError("Testing class missing.")

        train_ids = set(
            df.iloc[train_idx]["specimen_id"]
        )

        test_ids = set(
            df.iloc[test_idx]["specimen_id"]
        )

        if train_ids & test_ids:
            raise ValueError("Specimen leakage detected.")

        train_images = {
            image
            for value in df.iloc[train_idx]["image_ids"]
            for image in str(value).split("|")
        }

        test_images = {
            image
            for value in df.iloc[test_idx]["image_ids"]
            for image in str(value).split("|")
        }

        if train_images & test_images:
            raise ValueError("Image leakage detected.")

        test_coverage[test_idx] += 1

        held_out_plot = next(iter(test_plots))

        manifest.append({
            "fold": fold,
            "held_out_plot": held_out_plot,
            "train_count": len(train_idx),
            "test_count": len(test_idx),
            "training_specimen_ids": sorted(train_ids),
            "testing_specimen_ids": sorted(test_ids)
        })

        print(
            f"Fold {fold}: {held_out_plot} | "
            f"Train: {len(train_idx)} | "
            f"Test: {len(test_idx)}"
        )

    if not np.all(test_coverage == 1):
        raise ValueError("Invalid test coverage.")

    return splits, manifest


def train_and_evaluate():
    start = time.perf_counter()

    print("=" * 70)
    print("VINIoT CLASSICAL MODEL EVALUATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df, X, y, groups, preparation = load_dataset()

    print("\nCREATING EVALUATION SPLITS")

    splits, split_manifest = create_splits(
        df, X, y, groups
    )

    models = build_models()

    results = {}
    prediction_rows = []
    fold_rows = []
    comparison_rows = []

    for model_name, estimator in models.items():
        model_start = time.perf_counter()

        print("\n" + "=" * 70)
        print("MODEL:", model_name)
        print("=" * 70)

        oof_predictions = np.full(
            len(y), "", dtype=object
        )

        fold_metrics = []

        for fold, (train_idx, test_idx) in enumerate(
            splits, 1
        ):
            # New model and preprocessing for each fold.
            model = clone(estimator)

            model.fit(
                X[train_idx],
                y[train_idx]
            )

            predictions = model.predict(
                X[test_idx]
            )

            oof_predictions[test_idx] = predictions

            metrics = evaluate_predictions(
                y[test_idx],
                predictions
            )

            held_out_plot = str(
                groups[test_idx][0]
            )

            fold_result = {
                "model": model_name,
                "fold": fold,
                "held_out_plot": held_out_plot,
                "train_count": len(train_idx),
                "test_count": len(test_idx),
                **metrics
            }

            fold_metrics.append(fold_result)
            fold_rows.append(fold_result)

            print(
                f"Fold {fold} | "
                f"{held_out_plot:15s} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['f1_macro']:.4f}"
            )

            for index, prediction in zip(
                test_idx, predictions
            ):
                prediction_rows.append({
                    "model": model_name,
                    "fold": fold,
                    "specimen_id": str(
                        df.iloc[index]["specimen_id"]
                    ),
                    "plot": str(groups[index]),
                    "variety": str(
                        df.iloc[index]["variety"]
                    ),
                    "actual_label": str(y[index]),
                    "predicted_label": str(prediction),
                    "correct": bool(
                        y[index] == prediction
                    )
                })

        if np.any(oof_predictions == ""):
            raise ValueError("Missing out-of-fold predictions.")

        oof_predictions = np.asarray(
            oof_predictions, dtype=str
        )

        overall = evaluate_predictions(
            y, oof_predictions
        )

        fold_summary = {}

        for metric in overall:
            values = [
                item[metric]
                for item in fold_metrics
            ]

            fold_summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values))
            }

        matrix = confusion_matrix(
            y,
            oof_predictions,
            labels=CLASSES
        )

        per_class = classification_report(
            y,
            oof_predictions,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )

        runtime = round(
            time.perf_counter() - model_start, 2
        )

        results[model_name] = {
            "model_parameters": {
                key: str(value)
                for key, value
                in estimator.get_params().items()
            },
            "out_of_fold_metrics": overall,
            "fold_metric_summary": fold_summary,
            "fold_metrics": fold_metrics,
            "class_order": CLASSES,
            "confusion_matrix": matrix.tolist(),
            "classification_report": per_class,
            "runtime_seconds": runtime
        }

        comparison_rows.append({
            "model": model_name,
            **overall,
            "mean_fold_macro_f1": (
                fold_summary["f1_macro"]["mean"]
            ),
            "std_fold_macro_f1": (
                fold_summary["f1_macro"]["std"]
            ),
            "runtime_seconds": runtime
        })

        print("\nPOOLED OUT-OF-FOLD METRICS")

        for metric, value in overall.items():
            print(f"{metric}: {value:.4f}")

        print("\nCONFUSION MATRIX")
        print("Class order:", CLASSES)
        print(matrix)

    comparison = pd.DataFrame(
        comparison_rows
    ).sort_values(
        "f1_macro",
        ascending=False
    )

    predictions_df = pd.DataFrame(prediction_rows)

    if len(predictions_df) != len(df) * len(models):
        raise ValueError("Incorrect prediction count.")

    if predictions_df.duplicated(
        ["model", "specimen_id"]
    ).any():
        raise ValueError("Repeated evaluation predictions.")

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "out_of_fold_predictions.csv",
        index=False
    )

    pd.DataFrame(fold_rows).to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False
    )

    (OUTPUT_DIR / "split_manifest.json").write_text(
        json.dumps(
            split_manifest,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    total_runtime = round(
        time.perf_counter() - start, 2
    )

    summary = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "source_sha256": preparation["source_sha256"],
        "feature_sha256": calculate_sha256(FEATURE_FILE),
        "feature_extraction": "mean_spectrum_v1",
        "feature_columns": BANDS,
        "sample_count": len(df),
        "feature_count": X.shape[1],
        "class_order": CLASSES,
        "class_counts": EXPECTED_COUNTS,
        "evaluation_protocol": "leave_one_vineyard_out",
        "fold_count": len(splits),
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "model_count": len(models),
        "prediction_count": len(predictions_df),
        "models": results,
        "highest_observed_macro_f1_model": str(
            comparison.iloc[0]["model"]
        ),
        "hyperparameter_tuning_performed": False,
        "final_model_fitted": False,
        "model_artifacts_exported": False,
        "synthetic_data": False,
        "evaluation_status": "exploratory",
        "public_inference_eligible": False,
        "limitations": [
            "Biological plant identity is unverified.",
            "Original class definitions require verification.",
            "Exact wavelength mapping is unverified.",
            "Calibration and measurement units are unverified.",
            "Raw spectral duplicate audit is incomplete.",
            "No independent external validation dataset.",
            "Reported model ranking is exploratory."
        ],
        "runtime_seconds": total_runtime
    }

    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "mean_fold_macro_f1"
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nHighest observed macro F1 model:")
    print(comparison.iloc[0]["model"])

    print("\nTotal predictions:", len(predictions_df))
    print("Total runtime:", total_runtime, "seconds")

    print("\nGenerated reports:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.relative_to(ROOT))

    print("\nEvaluation status: EXPLORATORY")
    print("Public inference eligibility: FALSE")


if __name__ == "__main__":
    train_and_evaluate()
