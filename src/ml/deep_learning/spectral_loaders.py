
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import torch

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
    SpectralDataset,
    GroupedFold,
    validate_grouped_split,
)

from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessor,
    SpectralPreprocessingConfig,
)


@dataclass(frozen=True)
class SpectralLoaderConfig:

    batch_size: int = 16

    seed: int = 42

    def __post_init__(self):

        if (
            type(self.batch_size) is not int
            or self.batch_size < 1
        ):

            raise ValueError(
                "Batch size must be a positive integer."
            )

        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**32
        ):

            raise ValueError(
                "Invalid random seed."
            )


@dataclass(frozen=True)
class PreparedSpectralFold:

    train_loader: DataLoader

    evaluation_loader: DataLoader

    class_weights: torch.Tensor

    preprocessor: SpectralPreprocessor

    train_count: int

    evaluation_count: int


def calculate_class_weights(
    targets: np.ndarray,
) -> torch.Tensor:

    values = np.asarray(targets)

    if (
        values.ndim != 1
        or values.size == 0
        or values.dtype.kind not in "iu"
    ):

        raise ValueError(
            "Invalid class targets."
        )

    class_count = len(CLASS_NAMES)

    if (
        np.any(values < 0)
        or np.any(values >= class_count)
    ):

        raise ValueError(
            "Target label outside class mapping."
        )

    counts = np.bincount(
        values.astype(np.int64),
        minlength=class_count,
    )

    if np.any(counts == 0):

        raise ValueError(
            "Training partition is missing a class."
        )

    weights = (
        len(values)
        / (class_count * counts)
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


def make_tensor_dataset(
    features: np.ndarray,
    targets: np.ndarray,
) -> TensorDataset:

    if (
        features.ndim != 2
        or features.shape[1] != 204
        or targets.ndim != 1
        or len(features) != len(targets)
        or len(targets) == 0
    ):

        raise ValueError(
            "Features and targets are misaligned."
        )

    if not np.isfinite(features).all():

        raise ValueError(
            "Non-finite tensor features."
        )

    if (
        targets.dtype.kind not in "iu"
        or np.any(targets < 0)
        or np.any(targets >= len(CLASS_NAMES))
    ):

        raise ValueError(
            "Invalid tensor targets."
        )

    feature_tensor = torch.tensor(
        features,
        dtype=torch.float32,
    )

    target_tensor = torch.tensor(
        targets,
        dtype=torch.long,
    )

    if not torch.isfinite(
        feature_tensor
    ).all():

        raise ValueError(
            "Tensor conversion produced "
            "non-finite values."
        )

    return TensorDataset(
        feature_tensor,
        target_tensor,
    )


def prepare_spectral_fold(
    dataset: SpectralDataset,
    fold: GroupedFold,
    preprocessing: SpectralPreprocessingConfig,
    loader_config: SpectralLoaderConfig,
) -> PreparedSpectralFold:

    train_indices = fold.train_indices

    evaluation_indices = fold.test_indices

    validate_grouped_split(
        dataset,
        train_indices,
        evaluation_indices,
    )

    train_features = dataset.features[
        train_indices
    ]

    train_targets = dataset.targets[
        train_indices
    ]

    evaluation_features = dataset.features[
        evaluation_indices
    ]

    evaluation_targets = dataset.targets[
        evaluation_indices
    ]

    preprocessor = SpectralPreprocessor(
        preprocessing
    )

    transformed_train = (
        preprocessor.fit_transform(
            train_features
        )
    )

    transformed_evaluation = (
        preprocessor.transform(
            evaluation_features
        )
    )

    train_dataset = make_tensor_dataset(
        transformed_train,
        train_targets,
    )

    evaluation_dataset = make_tensor_dataset(
        transformed_evaluation,
        evaluation_targets,
    )

    generator = torch.Generator()

    generator.manual_seed(
        loader_config.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=loader_config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )

    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=loader_config.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    class_weights = calculate_class_weights(
        train_targets
    )

    return PreparedSpectralFold(
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        class_weights=class_weights,
        preprocessor=preprocessor,
        train_count=len(train_dataset),
        evaluation_count=len(
            evaluation_dataset
        ),
    )
