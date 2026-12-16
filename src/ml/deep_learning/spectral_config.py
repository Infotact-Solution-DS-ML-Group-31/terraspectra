
from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Literal


SpectralArchitecture = Literal[
    "mlp",
    "cnn1d",
]


@dataclass(frozen=True)
class SpectralModelConfig:

    architecture: SpectralArchitecture = "mlp"

    input_features: int = 204

    num_classes: int = 3

    dropout: float = 0.25

    def __post_init__(self):

        if self.architecture not in {
            "mlp",
            "cnn1d",
        }:

            raise ValueError(
                "Unsupported spectral architecture."
            )

        if (
            type(self.input_features) is not int
            or self.input_features != 204
        ):

            raise ValueError(
                "VINIoT models require exactly "
                "204 spectral features."
            )

        if (
            type(self.num_classes) is not int
            or self.num_classes != 3
        ):

            raise ValueError(
                "VINIoT models require exactly "
                "three output classes."
            )

        if (
            type(self.dropout) not in (int, float)
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):

            raise ValueError(
                "Dropout must be finite "
                "and in the range [0, 1)."
            )
