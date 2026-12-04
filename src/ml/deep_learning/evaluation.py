from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_logits(
    y_true: Iterable[int],
    logits: np.ndarray,
    class_names: Optional[Mapping[int, str]] = None,
) -> dict:
    truth = np.asarray(list(y_true), dtype=np.int64)
    probabilities = np.asarray(logits)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(truth):
        raise ValueError("Logits must be a 2D array aligned with y_true.")
    pred = probabilities.argmax(axis=1)
    labels = np.arange(probabilities.shape[1])
    result = {
        "accuracy": float(accuracy_score(truth, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "precision_macro": float(
            precision_score(truth, pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(truth, pred, labels=labels, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(truth, pred, labels=labels).tolist(),
    }
    if class_names is not None:
        result["class_names"] = {
            str(index): class_names.get(index, str(index)) for index in labels
        }
    return result
