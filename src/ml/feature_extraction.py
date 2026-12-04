from __future__ import annotations

from typing import Optional

import numpy as np


def extract_spectrum_features(
    cube: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    include_derivative: bool = False,
    include_percentiles: bool = True,
) -> np.ndarray:
    """Extract mean/median dispersion features from a validated leaf ROI."""
    arr = np.asarray(cube)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D cube, got shape {arr.shape}.")
    if arr.dtype.kind not in ("i", "u", "f") or not np.isfinite(arr).all():
        raise ValueError("Cube must contain finite numeric values.")

    spatial = arr.reshape(-1, arr.shape[-1])
    if mask is not None:
        roi = np.asarray(mask)
        if roi.shape != arr.shape[:2]:
            raise ValueError(
                f"Mask shape {roi.shape} must match spatial cube shape {arr.shape[:2]}."
            )
        spatial = arr[roi.astype(bool), :]

    if spatial.size == 0:
        raise ValueError("No valid pixels remain after applying the ROI mask.")

    mean = spatial.mean(axis=0)
    median = np.median(spatial, axis=0)
    std = spatial.std(axis=0)
    features = [mean, median, std]
    if include_percentiles:
        features.extend(
            [
                np.percentile(spatial, 10, axis=0),
                np.percentile(spatial, 90, axis=0),
            ]
        )
    if include_derivative:
        features.append(np.gradient(mean))

    return np.concatenate(
        [np.atleast_1d(part).astype(np.float64) for part in features]
    )
