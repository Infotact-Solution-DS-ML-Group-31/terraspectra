
from __future__ import annotations

import torch

from torch import Tensor, nn

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)


def validate_spectral_input(
    x: Tensor,
    expected_features: int,
) -> None:

    if not isinstance(x, Tensor):

        raise TypeError(
            "Spectral input must be a torch Tensor."
        )

    if (
        x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] != expected_features
    ):

        raise ValueError(
            f"Expected nonempty input shape "
            f"[batch, {expected_features}], "
            f"got {tuple(x.shape)}."
        )

    if x.dtype != torch.float32:

        raise ValueError(
            "Spectral input must use torch.float32."
        )

    if not torch.isfinite(x).all():

        raise ValueError(
            "Spectral input contains "
            "non-finite values."
        )


class CompactSpectralMLP(nn.Module):

    """Compact specimen-level spectral classifier."""

    def __init__(
        self,
        config: SpectralModelConfig,
    ) -> None:

        super().__init__()

        if config.architecture != "mlp":

            raise ValueError(
                "MLP requires the mlp configuration."
            )

        self.config = config

        self.encoder = nn.Sequential(

            nn.Linear(
                config.input_features,
                32,
            ),

            nn.ReLU(),

            nn.Dropout(config.dropout),

            nn.Linear(32, 16),

            nn.ReLU(),

            nn.Dropout(config.dropout),

        )

        self.classifier = nn.Linear(
            16,
            config.num_classes,
        )

    def embed(
        self,
        x: Tensor,
    ) -> Tensor:

        validate_spectral_input(
            x,
            self.config.input_features,
        )

        return self.encoder(x)

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:

        embedding = self.embed(x)

        return self.classifier(
            embedding
        )


class CompactSpectralCNN1D(nn.Module):

    """
    Compact 1D classifier operating along
    the original spectral feature order.

    No spatial dimensions are fabricated.
    """

    def __init__(
        self,
        config: SpectralModelConfig,
    ) -> None:

        super().__init__()

        if config.architecture != "cnn1d":

            raise ValueError(
                "CNN requires the cnn1d configuration."
            )

        self.config = config

        self.encoder = nn.Sequential(

            nn.Conv1d(
                in_channels=1,
                out_channels=8,
                kernel_size=5,
                padding=2,
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=2,
                stride=2,
            ),

            nn.Conv1d(
                in_channels=8,
                out_channels=16,
                kernel_size=5,
                padding=2,
            ),

            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(start_dim=1),

            nn.Dropout(config.dropout),

        )

        self.classifier = nn.Linear(
            16,
            config.num_classes,
        )

    def embed(
        self,
        x: Tensor,
    ) -> Tensor:

        validate_spectral_input(
            x,
            self.config.input_features,
        )

        # Add a channel dimension only.
        # [batch, 204] -> [batch, 1, 204]

        x = x.unsqueeze(1)

        return self.encoder(x)

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:

        embedding = self.embed(x)

        return self.classifier(
            embedding
        )


def build_spectral_model(
    config: SpectralModelConfig,
) -> nn.Module:

    if config.architecture == "mlp":

        return CompactSpectralMLP(
            config
        )

    if config.architecture == "cnn1d":

        return CompactSpectralCNN1D(
            config
        )

    raise ValueError(
        "Unsupported spectral architecture."
    )


def count_trainable_parameters(
    model: nn.Module,
) -> int:

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
