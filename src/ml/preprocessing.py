from __future__ import annotations

import numpy as np


def snv_transform(values: np.ndarray) -> np.ndarray:
    """Apply row-wise standard normal variate scaling."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"SNV expects a 2D feature matrix, got {array.shape}.")
    row_mean = array.mean(axis=1, keepdims=True)
    row_std = array.std(axis=1, keepdims=True)
    return (array - row_mean) / np.where(row_std > 0, row_std, 1.0)
