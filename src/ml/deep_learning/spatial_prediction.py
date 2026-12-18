"""Offline patch-grid prediction for the synthetic experiment."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.ml.deep_learning.synthetic_spatial_dataset import (
    BANDS,
    CLASS_NAMES,
    PATCH_SIZE,
    SyntheticScene,
    complete_patch_origins,
)


MAX_BATCH_SIZE = 8
UNSCORED_CLASS = -1


@dataclass(frozen=True)
class SpatialPrediction:
    probabilities: np.ndarray
    classes: np.ndarray
    patch_coverage: np.ndarray
    valid_pixels: np.ndarray
    pixel_coverage: np.ndarray

    def summary(self) -> dict:
        rows, cols = self.classes.shape
        height, width = self.valid_pixels.shape
        scored = int(self.patch_coverage.sum())
        return {
            "map_type": "Synthetic patch classification displayed on a pixel grid",
            "patch_size": [PATCH_SIZE, PATCH_SIZE],
            "patch_grid_shape": [rows, cols],
            "display_shape": [height, width],
            "full_patch_count": rows * cols,
            "scored_patch_count": scored,
            "skipped_invalid_full_patch_count": rows * cols - scored,
            "edge_pixel_count": height * width - rows * cols * PATCH_SIZE**2,
            "valid_pixel_count": int(self.valid_pixels.sum()),
            "covered_pixel_count": int(self.pixel_coverage.sum()),
            "patch_coverage": self.patch_coverage.tolist(),
            "class_grid": self.classes.tolist(),
            "unscored_class_value": UNSCORED_CLASS,
            "class_order": list(CLASS_NAMES),
            "class_probability_grid": [
                [self.probabilities[r, c].tolist() if self.patch_coverage[r, c] else None for c in range(cols)]
                for r in range(rows)
            ],
        }


def checked_logits(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)
    expected = (len(inputs), len(CLASS_NAMES))
    if not isinstance(logits, torch.Tensor) or logits.shape != expected or not logits.is_floating_point():
        raise ValueError(f"Model output must contain floating-point logits of shape {expected}.")
    if not torch.isfinite(logits).all():
        raise ValueError("Model output contains non-finite logits.")
    return logits


def predict_spatial(
    model: nn.Module,
    cube: np.ndarray,
    *,
    batch_size: int = MAX_BATCH_SIZE,
    valid_pixels: np.ndarray | None = None,
) -> SpatialPrediction:
    """Classify complete valid windows and leave incomplete edges uncovered."""
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"Prediction batch size must be between 1 and {MAX_BATCH_SIZE}.")
    if cube.ndim != 3 or min(cube.shape[:2]) <= 0 or cube.shape[2] != BANDS or cube.dtype != np.float32:
        raise ValueError(f"Prediction requires a nonempty HWC float32 cube with {BANDS} bands.")

    height, width = cube.shape[:2]
    valid = np.isfinite(cube).all(axis=2)
    if valid_pixels is not None:
        if valid_pixels.shape != valid.shape or valid_pixels.dtype != np.bool_:
            raise ValueError("Valid-pixel mask must be boolean and match the scene extent.")
        valid &= valid_pixels

    grid_shape = (height // PATCH_SIZE, width // PATCH_SIZE)
    probabilities = np.zeros((*grid_shape, len(CLASS_NAMES)), dtype=np.float32)
    classes = np.full(grid_shape, UNSCORED_CLASS, dtype=np.int8)
    patch_coverage = np.zeros(grid_shape, dtype=bool)
    pixel_coverage = np.zeros((height, width), dtype=bool)
    valid_origins = (
        (row, col) for row, col in complete_patch_origins(height, width)
        if valid[row:row + PATCH_SIZE, col:col + PATCH_SIZE].all()
    )
    model.eval()
    with torch.inference_mode():
        for origins in batched(valid_origins, batch_size):
            patches = np.stack([cube[r:r + PATCH_SIZE, c:c + PATCH_SIZE] for r, c in origins])
            inputs = torch.from_numpy(np.moveaxis(patches, -1, 1)).unsqueeze(1)
            scores = checked_logits(model, inputs).softmax(dim=1).cpu().numpy()
            if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1):
                raise ValueError("Model output contains invalid class probabilities.")
            for (row, col), score in zip(origins, scores, strict=True):
                grid_index = row // PATCH_SIZE, col // PATCH_SIZE
                probabilities[grid_index] = score
                classes[grid_index] = score.argmax()
                patch_coverage[grid_index] = True
                pixel_coverage[row:row + PATCH_SIZE, col:col + PATCH_SIZE] = True

    rows, cols = grid_shape
    fully_valid = valid[:rows * PATCH_SIZE, :cols * PATCH_SIZE].reshape(rows, PATCH_SIZE, cols, PATCH_SIZE)
    if not np.array_equal(patch_coverage, fully_valid.all(axis=(1, 3))):
        raise RuntimeError("Prediction coverage does not match the valid patch grid.")
    return SpatialPrediction(probabilities, classes, patch_coverage, valid, pixel_coverage)


def save_visualization(scene: SyntheticScene, prediction: SpatialPrediction, path: Path) -> None:
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure

    channels = (150, 95, 43)
    rgb = scene.cube[..., channels]
    minimum = rgb.min(axis=(0, 1), keepdims=True)
    span = np.ptp(rgb, axis=(0, 1), keepdims=True)
    rgb = np.clip((rgb - minimum) / np.maximum(span, 1e-6), 0, 1)
    height, width = scene.cube.shape[:2]
    extent = (0, width, height, 0)
    class_colors = ListedColormap(["#26567c", "#f1aa45"])
    class_norm = BoundaryNorm([-0.5, 0.5, 1.5], class_colors.N)

    def display_on_pixel_grid(grid: np.ndarray) -> np.ma.MaskedArray:
        display = np.zeros((height, width), dtype=grid.dtype)
        expanded = grid.repeat(PATCH_SIZE, axis=0).repeat(PATCH_SIZE, axis=1)
        display[:expanded.shape[0], :expanded.shape[1]] = expanded
        return np.ma.array(display, mask=~prediction.pixel_coverage)

    figure = Figure(figsize=(11, 9), layout="constrained")
    input_ax, truth_ax, score_ax, predicted_ax = figure.subplots(2, 2).flat
    input_ax.imshow(rgb, extent=extent, interpolation="nearest")
    input_ax.set_title("Synthetic input · three-band composite")
    truth_ax.imshow(scene.stress_mask, extent=extent, cmap=class_colors, norm=class_norm, interpolation="nearest")
    truth_ax.set_title("Procedural ground-truth mask")
    score_image = score_ax.imshow(
        display_on_pixel_grid(prediction.probabilities[..., 1]), extent=extent,
        cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
    )
    score_ax.set_title("Hybrid simulated-stress score per patch")
    figure.colorbar(score_image, ax=score_ax, label="Synthetic class softmax")
    class_image = predicted_ax.imshow(
        display_on_pixel_grid(prediction.classes), extent=extent,
        cmap=class_colors, norm=class_norm, interpolation="nearest",
    )
    predicted_ax.set_title("Predicted synthetic class regions")
    legend = figure.colorbar(class_image, ax=[truth_ax, predicted_ax], ticks=[0, 1])
    legend.set_ticklabels(["Simulated normal", "Simulated stress"])
    for axis in figure.axes[:4]:
        axis.set(xlabel="Scene column", ylabel="Scene row")
    figure.suptitle(
        "Synthetic data only · No real crop diagnosis\n"
        "Prediction panels show 8 × 8 patch scores and classes on the pixel grid"
    )
    figure.savefig(path, dpi=150)
