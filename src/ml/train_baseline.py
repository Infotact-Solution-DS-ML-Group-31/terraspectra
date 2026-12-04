from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.ml.model_registry import create_unavailable_registry, save_registry
from src.ml.splitting import build_grouped_splits, validate_split_configuration


ROOT = Path(__file__).resolve().parents[2]


def build_model_pipelines(seed: int = 42) -> dict[str, Pipeline]:
    scaler = StandardScaler()
    return {
        "dummy": Pipeline(
            [("scaler", scaler), ("model", DummyClassifier(strategy="most_frequent"))]
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    records: Sequence[dict],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    folds = build_grouped_splits(records, n_splits=n_splits, random_state=seed)
    fold_rows = []
    model_scores: dict[str, list[float]] = {
        name: [] for name in build_model_pipelines(seed)
    }

    for fold_index, (train_idx, test_idx) in enumerate(folds):
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)
        test_records = [records[index] for index in test_idx]
        test_groups = sorted(
            {f"{record['dataset_id']}:{record['plant_id']}" for record in test_records}
        )

        for name, pipeline in build_model_pipelines(seed).items():
            pipeline.fit(features[train_idx], labels[train_idx])
            pred = pipeline.predict(features[test_idx])
            accuracy = float(accuracy_score(labels[test_idx], pred))
            balanced = float(balanced_accuracy_score(labels[test_idx], pred))
            macro_f1 = float(
                f1_score(labels[test_idx], pred, average="macro", zero_division=0)
            )
            model_scores[name].append(balanced)
            fold_rows.append(
                {
                    "fold": fold_index,
                    "model": name,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced,
                    "macro_f1": macro_f1,
                    "train_observations": len(train_idx),
                    "test_observations": len(test_idx),
                    "test_plant_count": len(test_groups),
                    "test_groups": "|".join(test_groups),
                }
            )

    fold_frame = pd.DataFrame(fold_rows)
    summary = {}
    for name, scores in model_scores.items():
        summary[name] = {
            "balanced_accuracy_mean": float(np.mean(scores)),
            "balanced_accuracy_std": float(np.std(scores)),
        }
    return fold_frame, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-fixture", action="store_true")
    args = parser.parse_args()

    reports_dir = ROOT / "data" / "processed" / "reports"
    ml_dir = ROOT / "data" / "processed" / "ml"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ml_dir.mkdir(parents=True, exist_ok=True)

    reason = (
        "Real supervised evaluation is blocked: only 3 of 904 candidate cubes are "
        "local, all 3 belong to B. pseudocinerea, and no verified healthy or "
        "B. cinerea cubes are available locally."
    )
    registry = create_unavailable_registry(
        reason=reason,
        dataset_source="Dataverse tomato Botrytis dataset; DOI 10.71782/DATA/MPCTZC",
    )
    registry["software"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
    }
    save_registry(registry, ml_dir / "model_registry.json")

    summary_path = reports_dir / "phase_f4_3_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "status": "NO-GO",
                "registry_status": "unavailable",
                "reason": reason,
                "task_readiness": {
                    "binary_disease_classification": "NO-GO",
                    "multiclass_classification": "NO-GO",
                    "disease_severity_estimation": "NO-GO",
                    "segmentation": "CONDITIONAL-GO",
                    "early_disease_detection": "CONDITIONAL-GO",
                    "temporal_forecasting": "NO-GO",
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(json.dumps({"status": "NO-GO", "registry": str(ml_dir / "model_registry.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
