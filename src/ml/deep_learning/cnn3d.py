from __future__ import annotations

import torch
from torch import Tensor, nn

from src.ml.deep_learning.config import CNN3DConfig


class Compact3DCNN(nn.Module):
    """Compact 3D-CNN for CPU-first hyperspectral patch smoke tests."""

    def __init__(self, config: CNN3DConfig) -> None:
        super().__init__()
        if config.spectral_bands <= 0 or config.num_classes <= 1:
            raise ValueError("spectral_bands must be positive and num_classes >= 2.")
        if config.embedding_dim <= 0 or config.base_channels <= 0:
            raise ValueError("embedding_dim and base_channels must be positive.")
        self.config = config
        c = config.base_channels
        self.features = nn.Sequential(
            nn.Conv3d(config.in_channels, c, kernel_size=(7, 3, 3), padding=(3, 1, 1)),
            nn.BatchNorm3d(c),
            nn.GELU(),
            nn.Conv3d(c, c * 2, kernel_size=(5, 3, 3), stride=(2, 2, 2), padding=(2, 1, 1)),
            nn.BatchNorm3d(c * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((1, 2, 2)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * 2 * 4, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [batch, 1, spectral, height, width], got {tuple(x.shape)}.")
        if x.shape[1] != self.config.in_channels:
            raise ValueError(f"Expected {self.config.in_channels} channel, got {x.shape[1]}.")
        if x.shape[2] != self.config.spectral_bands:
            raise ValueError(
                f"Expected {self.config.spectral_bands} spectral bands, got {x.shape[2]}."
            )
        embedding = self.projection(self.features(x))
        return self.classifier(embedding)

    def embed(self, x: Tensor) -> Tensor:
        return self.projection(self.features(x))
