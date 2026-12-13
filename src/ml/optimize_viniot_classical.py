
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import (
    StandardScaler,
    Normalizer,
    FunctionTransformer
)
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneGroupOut
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    make_scorer
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    ROOT / "data/processed/features"
    / "viniot_specimen_features.csv"
)

REPORT_DIR = ROOT / "data/processed/reports"

BASELINE_FILE = (
    REPORT_DIR / "viniot_classical"
    / "model_comparison.csv"
)

BASELINE_SUMMARY = (
    REPORT_DIR / "viniot_classical"
    / "evaluation_summary.json"
)

DUPLICATE_REPORT = (
    REPORT_DIR / "viniot_duplicate_audit.json"
)

OUTPUT_DIR = REPORT_DIR / "viniot_optimized"

BANDS = [f"Var{i}" for i in range(9, 213)]

CLASSES = ["non", "oui", "sain"]

RANDOM_STATE = 42

N_JOBS = 4


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def snv_transform(X):
    """
    Standard Normal Variate normalization.

    Each spectrum is normalized independently.
    No information from other specimens is used.
    """
    X = np.asarray(X, dtype=np.float64)

    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)

    std = np.where(std < 1e-12, 1.0, std)

    return (X - mean) / std


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(
        value,
        (str, int, float, bool, type(None))
    ):
        return value

    return str(value)


def load_dataset():

    audit = json.loads(
        DUPLICATE_REPORT.read_text(encoding="utf-8")
    )

    if audit["total_spectral_rows"] != 425847:
        raise ValueError("Unexpected audit row count.")

    if audit["cross_plot_repeats"] != 0:
        raise ValueError(
            "Cross-plot duplicate risk requires review."
        )

    if audit["repeated_spectral_rows"] != 0:
        raise ValueError(
            "Unexpected repeated spectral observations."
        )

    baseline = json.loads(
        BASELINE_SUMMARY.read_text(encoding="utf-8")
    )

    current_hash = sha256_file(FEATURE_FILE)

    if current_hash != baseline["feature_sha256"]:
        raise ValueError(
            "Feature dataset differs from baseline."
        )

    df = pd.read_csv(
        FEATURE_FILE,
        encoding="utf-8"
    )

    required = BANDS + [
        "specimen_id",
        "original_label",
        "plot",
        "image_ids",
        "feature_sha256"
    ]

    if df.shape != (204, 213):
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}"
        )

    if df[required].isna().any().any():
        raise ValueError("Missing dataset values.")

    if df["specimen_id"].duplicated().any():
        raise ValueError("Duplicate specimen IDs.")

    if df["feature_sha256"].duplicated().any():
        raise ValueError("Duplicate feature fingerprints.")

    df = df.sort_values(
        "specimen_id"
    ).reset_index(drop=True)

    X = df[BANDS].to_numpy(dtype=np.float64)
    y = df["original_label"].to_numpy(dtype=str)
    groups = df["plot"].to_numpy(dtype=str)

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite features.")

    if pd.DataFrame(X).duplicated().any():
        raise ValueError("Duplicate feature vectors.")

    expected_counts = {
        "non": 80,
        "oui": 80,
        "sain": 44
    }

    if (
        df["original_label"].value_counts().to_dict()
        != expected_counts
    ):
        raise ValueError("Unexpected class distribution.")

    if len(np.unique(groups)) != 5:
        raise ValueError("Expected five vineyard groups.")

    print("Feature matrix:", X.shape)
    print("Classes:", expected_counts)
    print("Vineyards:", np.unique(groups))
    print("Baseline feature fingerprint verified.")
    print("Exact spectral duplicate audit verified.")

    return df, X, y, groups, current_hash


def build_search_spaces():

    preprocessing = [
        "passthrough",
        Normalizer(norm="l2"),
        FunctionTransformer(
            snv_transform,
            validate=True
        )
    ]

    lr_pipeline = Pipeline([
        ("spectral", "passthrough"),
        ("scaler", StandardScaler()),
        ("pca", "passthrough"),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])

    lr_grid = {
        "spectral": preprocessing,
        "pca": [
            "passthrough",
            PCA(n_components=0.95, svd_solver="full")
        ],
        "classifier__C": [0.01, 0.1, 1.0, 10.0]
    }

    svm_pipeline = Pipeline([
        ("spectral", "passthrough"),
        ("scaler", StandardScaler()),
        ("pca", "passthrough"),
        ("classifier", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])

    svm_grid = {
        "spectral": preprocessing,
        "pca": [
            "passthrough",
            PCA(n_components=0.95, svd_solver="full")
        ],
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": ["scale", 0.001, 0.01]
    }

    rf_pipeline = Pipeline([
        ("spectral", "passthrough"),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])

    rf_grid = {
        "spectral": preprocessing,
        "classifier__max_depth": [None, 8],
        "classifier__min_samples_leaf": [1, 3, 5],
        "classifier__max_features": ["sqrt", 0.3]
    }

    return {
        "logistic_regression": (
            lr_pipeline,
            lr_grid
        ),
        "rbf_svm": (
            svm_pipeline,
            svm_grid
        ),
        "random_forest": (
            rf_pipeline,
            rf_grid
        )
    }


def evaluate(y_true, y_pred):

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


def validate_split(df, y, groups, train_idx, test_idx):

    if set(groups[train_idx]) & set(groups[test_idx]):
        raise ValueError("Vineyard overlap detected.")

    if set(y[train_idx]) != set(CLASSES):
        raise ValueError("Missing training class.")

    if set(y[test_idx]) != set(CLASSES):
        raise ValueError("Missing evaluation class.")

    train_ids = set(
        df.iloc[train_idx]["specimen_id"]
    )

    test_ids = set(
        df.iloc[test_idx]["specimen_id"]
    )

    if train_ids & test_ids:
        raise ValueError("Specimen overlap detected.")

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
        raise ValueError("Image overlap detected.")


def optimize_models():

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("VINIoT NESTED MODEL OPTIMIZATION")
    print("=" * 70)

    df, X, y, groups, feature_hash = load_dataset()

    outer_cv = LeaveOneGroupOut()

    outer_splits = list(
        outer_cv.split(X, y, groups)
    )

    scorer = make_scorer(
        f1_score,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    spaces = build_search_spaces()

    results = {}
    comparison_rows = []
    fold_rows = []
    prediction_rows = []
    parameter_rows = []

    for model_name, (pipeline, grid) in spaces.items():

        model_start = time.perf_counter()

        print("\n" + "=" * 70)
        print("MODEL:", model_name)
        print("=" * 70)

        oof_predictions = np.full(
            len(y), "", dtype=object
        )

        fold_results = []

        for fold, (train_idx, test_idx) in enumerate(
            outer_splits, 1
        ):

            validate_split(
                df, y, groups,
                train_idx, test_idx
            )

            X_train = X[train_idx]
            y_train = y[train_idx]
            groups_train = groups[train_idx]

            X_test = X[test_idx]
            y_test = y[test_idx]

            held_out_plot = str(groups[test_idx][0])

            inner_cv = LeaveOneGroupOut()

            inner_splits = list(
                inner_cv.split(
                    X_train,
                    y_train,
                    groups_train
                )
            )

            if len(inner_splits) != 4:
                raise ValueError(
                    "Expected four inner folds."
                )

            for inner_train, inner_test in inner_splits:

                validate_split(
                    df,
                    y,
                    groups,
                    train_idx[inner_train],
                    train_idx[inner_test]
                )

            print(
                f"\nOuter fold {fold}: "
                f"{held_out_plot}"
            )

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring=scorer,
                cv=inner_splits,
                n_jobs=N_JOBS,
                refit=True,
                error_score="raise",
                return_train_score=False
            )

            search.fit(
                X_train,
                y_train
            )

            predictions = search.predict(X_test)

            oof_predictions[test_idx] = predictions

            metrics = evaluate(
                y_test,
                predictions
            )

            best_params = json_safe(
                search.best_params_
            )

            fold_result = {
                "model": model_name,
                "fold": fold,
                "held_out_plot": held_out_plot,
                "train_count": len(train_idx),
                "test_count": len(test_idx),
                "inner_best_macro_f1": float(
                    search.best_score_
                ),
                "candidate_count": len(
                    search.cv_results_["params"]
                ),
                **metrics
            }

            fold_results.append(fold_result)
            fold_rows.append(fold_result)

            parameter_rows.append({
                "model": model_name,
                "fold": fold,
                "held_out_plot": held_out_plot,
                "best_parameters": best_params,
                "inner_best_macro_f1": float(
                    search.best_score_
                )
            })

            print("Best parameters:", best_params)

            print(
                "Inner CV macro F1:",
                round(search.best_score_, 4)
            )

            print(
                "Outer accuracy:",
                round(metrics["accuracy"], 4)
            )

            print(
                "Outer macro F1:",
                round(metrics["f1_macro"], 4)
            )

            for index, prediction in zip(
                test_idx,
                predictions
            ):
                prediction_rows.append({
                    "model": model_name,
                    "fold": fold,
                    "specimen_id": str(
                        df.iloc[index]["specimen_id"]
                    ),
                    "plot": str(groups[index]),
                    "actual_label": str(y[index]),
                    "predicted_label": str(prediction),
                    "correct": bool(
                        y[index] == prediction
                    )
                })

        if np.any(oof_predictions == ""):
            raise ValueError(
                "Incomplete out-of-fold predictions."
            )

        oof_predictions = np.asarray(
            oof_predictions,
            dtype=str
        )

        overall = evaluate(y, oof_predictions)

        fold_f1 = [
            item["f1_macro"]
            for item in fold_results
        ]

        matrix = confusion_matrix(
            y,
            oof_predictions,
            labels=CLASSES
        )

        runtime = round(
            time.perf_counter() - model_start,
            2
        )

        results[model_name] = {
            "out_of_fold_metrics": overall,
            "mean_fold_macro_f1": float(
                np.mean(fold_f1)
            ),
            "std_fold_macro_f1": float(
                np.std(fold_f1, ddof=1)
            ),
            "minimum_fold_macro_f1": float(
                np.min(fold_f1)
            ),
            "maximum_fold_macro_f1": float(
                np.max(fold_f1)
            ),
            "class_order": CLASSES,
            "confusion_matrix": matrix.tolist(),
            "classification_report": (
                classification_report(
                    y,
                    oof_predictions,
                    labels=CLASSES,
                    output_dict=True,
                    zero_division=0
                )
            ),
            "fold_metrics": fold_results,
            "runtime_seconds": runtime
        }

        comparison_rows.append({
            "model": model_name,
            **overall,
            "mean_fold_macro_f1": float(
                np.mean(fold_f1)
            ),
            "std_fold_macro_f1": float(
                np.std(fold_f1, ddof=1)
            ),
            "runtime_seconds": runtime
        })

        print("\nOVERALL METRICS")

        for key, value in overall.items():
            print(f"{key}: {value:.4f}")

        print("\nCONFUSION MATRIX")
        print(matrix)

    comparison = pd.DataFrame(
        comparison_rows
    )

    baseline = pd.read_csv(BASELINE_FILE)

    comparison = comparison.merge(
        baseline[
            ["model", "accuracy", "f1_macro"]
        ].rename(columns={
            "accuracy": "baseline_accuracy",
            "f1_macro": "baseline_f1_macro"
        }),
        on="model",
        how="left",
        validate="one_to_one"
    )

    comparison["accuracy_change"] = (
        comparison["accuracy"]
        - comparison["baseline_accuracy"]
    )

    comparison["macro_f1_change"] = (
        comparison["f1_macro"]
        - comparison["baseline_f1_macro"]
    )

    comparison = comparison.sort_values(
        "f1_macro",
        ascending=False
    )

    predictions = pd.DataFrame(
        prediction_rows
    )

    if len(predictions) != 612:
        raise ValueError(
            "Unexpected prediction count."
        )

    if predictions.duplicated(
        ["model", "specimen_id"]
    ).any():
        raise ValueError(
            "Repeated specimen evaluation."
        )

    comparison.to_csv(
        OUTPUT_DIR / "optimized_model_comparison.csv",
        index=False
    )

    pd.DataFrame(fold_rows).to_csv(
        OUTPUT_DIR / "optimized_fold_metrics.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "optimized_oof_predictions.csv",
        index=False
    )

    (OUTPUT_DIR / "best_parameters_by_fold.json").write_text(
        json.dumps(
            parameter_rows,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    elapsed = round(
        time.perf_counter() - start,
        2
    )

    summary = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "feature_sha256": feature_hash,
        "sample_count": len(df),
        "feature_count": X.shape[1],
        "class_order": CLASSES,
        "outer_fold_count": 5,
        "inner_fold_count": 4,
        "evaluation_protocol": (
            "nested_leave_one_vineyard_out"
        ),
        "selection_metric": "macro_f1",
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "prediction_count": len(predictions),
        "models": results,
        "highest_observed_macro_f1_model": str(
            comparison.iloc[0]["model"]
        ),
        "raw_exact_duplicate_audit_completed": True,
        "near_duplicate_audit_completed": False,
        "biological_identity_verified": False,
        "wavelength_vector_verified": False,
        "calibration_verified": False,
        "final_model_fitted": False,
        "model_artifacts_exported": False,
        "synthetic_data": False,
        "evaluation_status": "exploratory",
        "public_inference_eligible": False,
        "runtime_seconds": elapsed
    }

    (OUTPUT_DIR / "optimization_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("OPTIMIZED MODEL COMPARISON")
    print("=" * 70)

    columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "baseline_f1_macro",
        "f1_macro",
        "macro_f1_change",
        "std_fold_macro_f1"
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nHighest observed macro F1:")
    print(comparison.iloc[0]["model"])

    print("Total predictions:", len(predictions))
    print("Runtime:", elapsed, "seconds")

    print("\nGenerated reports:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path.relative_to(ROOT))

    print("\nEvaluation status: EXPLORATORY")
    print("Public inference eligibility: FALSE")


if __name__ == "__main__":
    optimize_models()
