
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from sklearn.preprocessing import StandardScaler


Normalization = Literal[
    "identity",
    "l2",
    "snv",
]

FEATURE_COUNT = 204
SNV_EPSILON = 1e-12


@dataclass(frozen=True)
class SpectralPreprocessingConfig:

    normalization: Normalization = "identity"

    standardize: bool = True

    def __post_init__(self):

        if self.normalization not in {
            "identity",
            "l2",
            "snv",
        }:

            raise ValueError(
                "Unsupported spectral normalization."
            )

        if type(self.standardize) is not bool:

            raise ValueError(
                "standardize must be boolean."
            )


def validate_features(
    features: np.ndarray,
) -> np.ndarray:

    values = np.asarray(
        features,
        dtype=np.float64,
    )

    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != FEATURE_COUNT
    ):

        raise ValueError(
            "Expected a nonempty matrix "
            "with 204 spectral features."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite spectral features."
        )

    return values


def normalize_spectra(
    features: np.ndarray,
    normalization: Normalization,
) -> np.ndarray:

    values = validate_features(features)

    if normalization == "identity":

        result = values.copy()

    elif normalization == "l2":

        norms = np.linalg.norm(
            values,
            axis=1,
            keepdims=True,
        )

        epsilon = (
            10 * np.finfo(np.float64).eps
        )

        norms = np.where(
            norms < epsilon,
            1.0,
            norms,
        )

        result = values / norms

    elif normalization == "snv":

        means = values.mean(
            axis=1,
            keepdims=True,
        )

        deviations = values.std(
            axis=1,
            keepdims=True,
        )

        deviations = np.where(
            deviations < SNV_EPSILON,
            1.0,
            deviations,
        )

        result = (
            values - means
        ) / deviations

    else:

        raise ValueError(
            "Unsupported spectral normalization."
        )

    if not np.isfinite(result).all():

        raise ValueError(
            "Normalization produced non-finite values."
        )

    return result


class SpectralPreprocessor:

    def __init__(
        self,
        config: SpectralPreprocessingConfig,
    ):

        self.config = config

        self._mean = None
        self._scale = None
        self._fitted = False

    @property
    def fitted(self) -> bool:

        return self._fitted

    def fit(
        self,
        train_features: np.ndarray,
    ) -> SpectralPreprocessor:

        if self._fitted:

            raise RuntimeError(
                "Preprocessor is already fitted. "
                "Create a new instance for each fold."
            )

        normalized = normalize_spectra(
            train_features,
            self.config.normalization,
        )

        if self.config.standardize:

            scaler = StandardScaler()

            scaler.fit(normalized)

            mean = np.asarray(
                scaler.mean_,
                dtype=np.float64,
            ).copy()

            scale = np.asarray(
                scaler.scale_,
                dtype=np.float64,
            ).copy()

        else:

            mean = np.zeros(
                FEATURE_COUNT,
                dtype=np.float64,
            )

            scale = np.ones(
                FEATURE_COUNT,
                dtype=np.float64,
            )

        if (
            not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):

            raise ValueError(
                "Invalid fitted preprocessing statistics."
            )

        mean.setflags(write=False)
        scale.setflags(write=False)

        self._mean = mean
        self._scale = scale

        self._fitted = True

        return self

    def transform(
        self,
        features: np.ndarray,
    ) -> np.ndarray:

        if not self._fitted:

            raise RuntimeError(
                "Preprocessor has not been fitted."
            )

        normalized = normalize_spectra(
            features,
            self.config.normalization,
        )

        transformed = (
            normalized - self._mean
        ) / self._scale

        if not np.isfinite(transformed).all():

            raise ValueError(
                "Preprocessing produced "
                "non-finite values."
            )

        result = np.asarray(
            transformed,
            dtype=np.float32,
            order="C",
        )

        if not np.isfinite(result).all():

            raise ValueError(
                "Float32 conversion produced "
                "non-finite values."
            )

        return result

    def fit_transform(
        self,
        train_features: np.ndarray,
    ) -> np.ndarray:

        return self.fit(
            train_features
        ).transform(
            train_features
        )

    def export_state(self) -> dict:

        if not self._fitted:

            raise RuntimeError(
                "Preprocessor has not been fitted."
            )

        return {
            "normalization": (
                self.config.normalization
            ),
            "standardize": (
                self.config.standardize
            ),
            "feature_count": FEATURE_COUNT,
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
        }
