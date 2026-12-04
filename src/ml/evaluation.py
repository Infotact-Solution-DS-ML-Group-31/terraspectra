from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_binary_metrics(
    y_true: Iterable[object],
    y_pred: Iterable[object],
    y_score: Iterable[float] | None = None,
) -> dict:
    truth = np.asarray(list(y_true))
    pred = np.asarray(list(y_pred))
    classes = np.unique(truth)
    if len(classes) != 2:
        raise ValueError("Binary metrics require exactly two observed classes.")

    result = {
        "accuracy": float(accuracy_score(truth, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "precision": float(precision_score(truth, pred, pos_label=classes[1])),
        "recall": float(recall_score(truth, pred, pos_label=classes[1])),
        "f1": float(f1_score(truth, pred, pos_label=classes[1])),
        "confusion_matrix": confusion_matrix(truth, pred, labels=classes).tolist(),
    }
    if y_score is not None:
        try:
            result["roc_auc"] = float(roc_auc_score(truth, list(y_score)))
        except ValueError:
            result["roc_auc"] = None
    return result
