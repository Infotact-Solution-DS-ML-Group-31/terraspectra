from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PatchProvenance:
    observation_id: str
    plant_id: str
    dataset_id: str
    sample_id: str
    label: str
    source_path: Optional[str] = None


class HyperspectralPatchDataset:
    """Memory-conscious patch indexer using numpy fixtures or loaded cubes."""

    def __init__(
        self,
        samples: Sequence[Mapping[str, object]],
        *,
        patch_height: int = 32,
        patch_width: int = 32,
        spectral_bands: int = 204,
        spectral_axis: int = 2,
        stride: Optional[int] = None,
        seed: int = 42,
        label_to_id: Optional[Mapping[str, int]] = None,
    ) -> None:
        if patch_height <= 0 or patch_width <= 0 or spectral_bands <= 0:
            raise ValueError("Patch dimensions and spectral_band count must be positive.")
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.spectral_bands = spectral_bands
        self.spectral_axis = spectral_axis
        self.stride = stride or min(patch_height, patch_width)
        self.seed = seed
        self.label_to_id = dict(label_to_id or {})
        self._items = []

        for sample_index, sample in enumerate(samples):
            cube = np.asarray(sample["cube"], dtype=np.float32)
            if cube.ndim != 3:
                raise ValueError(f"Sample {sample_index}: expected 3D cube, got {cube.shape}.")
            if not np.isfinite(cube).all():
                raise ValueError(f"Sample {sample_index}: cube contains non-finite values.")

            if spectral_axis != 2:
                cube = np.moveaxis(cube, spectral_axis, 2)
            if cube.shape[2] != spectral_bands:
                raise ValueError(
                    f"Sample {sample_index}: expected {spectral_bands} bands, got {cube.shape[2]}."
                )
            mask = sample.get("mask")
            mask_array = None if mask is None else np.asarray(mask, dtype=bool)
            if mask_array is not None and mask_array.shape != cube.shape[:2]:
                raise ValueError(
                    f"Sample {sample_index}: mask shape {mask_array.shape} does not match cube."
                )
            if "plant_id" not in sample or "label" not in sample:
                raise ValueError("Every patch sample requires plant_id and label provenance.")
            label = str(sample["label"])
            if self.label_to_id and label not in self.label_to_id:
                raise ValueError(f"Label '{label}' is absent from the label mapping.")

            height, width, _ = cube.shape
            if height < patch_height or width < patch_width:
                raise ValueError(
                    f"Sample {sample_index}: cube {cube.shape[:2]} is smaller than "
                    f"patch {patch_height}x{patch_width}."
                )

            for row in range(0, height - patch_height + 1, self.stride):
                for col in range(0, width - patch_width + 1, self.stride):
                    patch = cube[row:row + patch_height, col:col + patch_width, :]
                    if mask_array is not None:
                        patch_mask = mask_array[
                            row:row + patch_height, col:col + patch_width
                        ]
                        if not patch_mask.any():
                            continue
                        patch_mask_fraction = float(patch_mask.mean())
                        if patch_mask_fraction < 0.25:
                            continue

                    self._items.append(
                        (
                        np.moveaxis(patch, -1, 0),
                        str(label),
                            PatchProvenance(
                                observation_id=str(sample.get("observation_id", sample_index)),
                                plant_id=str(sample["plant_id"]),
                                dataset_id=str(sample.get("dataset_id", "unknown")),
                                sample_id=str(sample.get("sample_id", sample_index)),
                                label=str(sample["label"]),
                                source_path=str(sample["source_path"]) if sample.get("source_path") else None,
                            ),
                        )
                    )

        if not self._items:
            raise ValueError("No valid patches remain after dimensions and ROI filtering.")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to consume deep-learning patches.") from exc
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        patch, label, provenance = self._items[index]
        tensor = torch.from_numpy(patch).unsqueeze(0)
        label_id = self.label_to_id.get(label) if self.label_to_id else label
        return tensor, label_id

    def get_provenance(self, index: int) -> PatchProvenance:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self._items[index][2]
