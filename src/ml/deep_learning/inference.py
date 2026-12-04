from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from src.ml.deep_learning.checkpoints import CheckpointError, load_checkpoint


class InferenceInterface:
    def __init__(
        self,
        *,
        model: nn.Module,
        checkpoint_path: Path,
        spectral_bands: int,
        num_classes: int,
        expected_checksum: str,
        class_mapping: Mapping[int, str],
    ) -> None:
        metadata = load_checkpoint(
            checkpoint_path,
            model=model,
            expected_spectral_bands=spectral_bands,
            expected_num_classes=num_classes,
            expected_checksum=expected_checksum,
        )
        if metadata.get("training_status") not in {
            "trained_not_validated",
            "evaluated_on_real_data",
        }:
            raise CheckpointError(
                "Inference rejected: checkpoint is synthetic, untrained or unavailable."
            )
        self.model = model.eval()
        self.class_mapping = dict(class_mapping)

    def predict_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 5:
            raise ValueError(
                "Inference input must have shape [batch, 1, spectral, height, width]."
            )
        with torch.no_grad():
            return self.model(tensor)

    def predict_probabilities(self, tensor: torch.Tensor) -> torch.Tensor:
        logits = self.predict_logits(tensor)
        return torch.softmax(logits, dim=1)
