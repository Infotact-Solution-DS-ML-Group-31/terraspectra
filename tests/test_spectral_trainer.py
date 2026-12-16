
from dataclasses import replace

import numpy as np
import pytest
import torch

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)

from src.ml.deep_learning.spectral_dataset import (
    load_spectral_dataset,
    build_nested_grouped_folds,
)

from src.ml.deep_learning.spectral_loaders import (
    SpectralLoaderConfig,
    prepare_spectral_fold,
)

from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessingConfig,
)

from src.ml.deep_learning.spectral_trainer import (
    SpectralTrainingConfig,
    classification_metrics,
    validate_class_weights,
    evaluate_spectral_model,
    fit_with_validation,
    fit_fixed_epochs,
)


ARCHITECTURES = (
    "mlp",
    "cnn1d",
)


@pytest.fixture(scope="module")
def dataset():

    return load_spectral_dataset()


@pytest.fixture(scope="module")
def nested_folds(dataset):

    return build_nested_grouped_folds(
        dataset
    )


@pytest.fixture
def config():

    return SpectralTrainingConfig(
        max_epochs=3,
        patience=2,
        seed=42,
    )


def prepare_inner(
    dataset,
    nested_folds,
    seed=42,
):

    # Only an inner training/validation split.
    # The outer test vineyard is not accessed.

    return prepare_spectral_fold(
        dataset,
        nested_folds[0].inner[0],
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(
            batch_size=16,
            seed=seed,
        ),
    )


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_inner_training(
    dataset,
    nested_folds,
    config,
    architecture,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    result = fit_with_validation(
        SpectralModelConfig(
            architecture=architecture,
        ),
        config,
        prepared.train_loader,
        prepared.evaluation_loader,
        prepared.class_weights,
    )

    assert result.training_mode == (
        "inner_validation"
    )

    assert 1 <= result.best_epoch <= 3

    assert (
        1 <= result.epochs_completed <= 3
    )

    assert (
        0 <= result.best_validation_macro_f1 <= 1
    )

    assert len(result.history) == (
        result.epochs_completed
    )

    for row in result.history:

        assert np.isfinite(
            row["train_loss"]
        )

        assert np.isfinite(
            row["validation_loss"]
        )

    evaluation = evaluate_spectral_model(
        result.model,
        prepared.evaluation_loader,
    )

    assert evaluation["metrics"][
        "f1_macro"
    ] == pytest.approx(
        result.best_validation_macro_f1
    )


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_fixed_epoch_training(
    dataset,
    nested_folds,
    config,
    architecture,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    result = fit_fixed_epochs(
        SpectralModelConfig(
            architecture=architecture,
        ),
        config,
        prepared.train_loader,
        prepared.class_weights,
        epochs=2,
    )

    assert result.epochs_completed == 2

    assert result.best_epoch == 2

    assert result.training_mode == (
        "fixed_epochs"
    )

    assert (
        result.best_validation_macro_f1
        is None
    )

    assert not result.stopped_early

    assert all(
        "validation_loss" not in row
        for row in result.history
    )


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_training_reproducibility(
    dataset,
    nested_folds,
    config,
    architecture,
):

    model_config = SpectralModelConfig(
        architecture=architecture,
    )

    def train():

        # A fresh loader is required because
        # shuffling advances its RNG state.

        prepared = prepare_inner(
            dataset,
            nested_folds,
            seed=config.seed,
        )

        result = fit_with_validation(
            model_config,
            config,
            prepared.train_loader,
            prepared.evaluation_loader,
            prepared.class_weights,
        )

        return result

    first = train()

    second = train()

    assert first.history == second.history

    assert (
        first.best_epoch
        == second.best_epoch
    )

    for a, b in zip(
        first.model.parameters(),
        second.model.parameters(),
    ):

        assert torch.equal(a, b)


def test_perfect_classification_metrics():

    labels = np.array(
        [0, 1, 2, 0, 1, 2]
    )

    metrics = classification_metrics(
        labels,
        labels,
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["f1_macro"] == 1.0

    assert metrics[
        "balanced_accuracy"
    ] == 1.0

    assert metrics[
        "confusion_matrix"
    ] == [
        [2, 0, 0],
        [0, 2, 0],
        [0, 0, 2],
    ]


def test_incorrect_classification_metrics():

    truth = np.array(
        [0, 1, 2]
    )

    predictions = np.array(
        [1, 2, 0]
    )

    metrics = classification_metrics(
        truth,
        predictions,
    )

    assert metrics["accuracy"] == 0.0

    assert metrics["f1_macro"] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1},
        {"max_epochs": 0},
        {"max_epochs": 1.5},
        {"patience": 0},
        {"gradient_clip_norm": 0},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_training_configuration(
    kwargs,
):

    with pytest.raises(ValueError):

        SpectralTrainingConfig(
            **kwargs
        )


@pytest.mark.parametrize(
    "weights",
    [
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([1.0, -1.0, 1.0]),
        torch.tensor([1.0, float("nan"), 1.0]),
    ],
)
def test_invalid_weights_rejected(
    weights,
):

    with pytest.raises(
        ValueError,
        match="Invalid class weights",
    ):

        validate_class_weights(
            weights
        )


@pytest.mark.parametrize(
    "epochs",
    [0, -1, 4, 1.5, True],
)
def test_invalid_fixed_epoch_count(
    dataset,
    nested_folds,
    config,
    epochs,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    with pytest.raises(
        ValueError,
        match="Invalid fixed epoch",
    ):

        fit_fixed_epochs(
            SpectralModelConfig(),
            config,
            prepared.train_loader,
            prepared.class_weights,
            epochs=epochs,
        )


def test_empty_training_loader(
    config,
):

    empty = TensorDataset(
        torch.zeros(0, 204),
        torch.zeros(
            0,
            dtype=torch.long,
        ),
    )

    loader = DataLoader(
        empty,
        batch_size=16,
    )

    with pytest.raises(
        ValueError,
        match="Empty data loader",
    ):

        fit_fixed_epochs(
            SpectralModelConfig(),
            config,
            loader,
            torch.ones(3),
            epochs=1,
        )


def test_same_dataset_validation_rejected(
    dataset,
    nested_folds,
    config,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    with pytest.raises(
        ValueError,
        match="must be separate",
    ):

        fit_with_validation(
            SpectralModelConfig(),
            config,
            prepared.train_loader,
            prepared.train_loader,
            prepared.class_weights,
        )


def test_early_stopping_and_tie_policy(
    dataset,
    nested_folds,
    config,
    monkeypatch,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    # Constant validation score simulates
    # an experiment that stops improving.

    def constant_evaluation(
        model,
        loader,
    ):

        return {
            "loss": 1.0,
            "metrics": {
                "f1_macro": 0.5,
                "accuracy": 0.5,
            },
        }

    monkeypatch.setattr(
        "src.ml.deep_learning.spectral_trainer."
        "evaluate_spectral_model",
        constant_evaluation,
    )

    result = fit_with_validation(
        SpectralModelConfig(),
        replace(
            config,
            max_epochs=10,
            patience=2,
        ),
        prepared.train_loader,
        prepared.evaluation_loader,
        prepared.class_weights,
    )

    assert result.best_epoch == 1

    assert result.epochs_completed == 3

    assert result.stopped_early

    assert (
        result.best_validation_macro_f1
        == 0.5
    )


def test_evaluation_output_alignment(
    dataset,
    nested_folds,
    config,
):

    prepared = prepare_inner(
        dataset,
        nested_folds,
    )

    result = fit_fixed_epochs(
        SpectralModelConfig(),
        config,
        prepared.train_loader,
        prepared.class_weights,
        epochs=1,
    )

    evaluation = evaluate_spectral_model(
        result.model,
        prepared.evaluation_loader,
    )

    count = prepared.evaluation_count

    assert evaluation[
        "logits"
    ].shape == (count, 3)

    assert evaluation[
        "probabilities"
    ].shape == (count, 3)

    assert evaluation[
        "predictions"
    ].shape == (count,)

    assert np.isfinite(
        evaluation["logits"]
    ).all()

    assert np.allclose(
        evaluation[
            "probabilities"
        ].sum(axis=1),
        1.0,
    )

    assert np.array_equal(
        evaluation["predictions"],
        evaluation["logits"].argmax(
            axis=1
        ),
    )

    expected = dataset.targets[
        nested_folds[0].inner[0].test_indices
    ]

    assert np.array_equal(
        evaluation["targets"],
        expected,
    )


def test_nonfinite_training_input_rejected(
    config,
):

    inputs = torch.zeros(
        3, 204
    )

    inputs[0, 0] = float("nan")

    targets = torch.tensor(
        [0, 1, 2],
        dtype=torch.long,
    )

    loader = DataLoader(
        TensorDataset(
            inputs,
            targets,
        ),
        batch_size=3,
    )

    with pytest.raises(
        ValueError,
        match="Non-finite input",
    ):

        fit_fixed_epochs(
            SpectralModelConfig(),
            config,
            loader,
            torch.ones(3),
            epochs=1,
        )


def test_invalid_metric_inputs():

    with pytest.raises(ValueError):

        classification_metrics(
            np.array([0, 1]),
            np.array([0]),
        )

    with pytest.raises(ValueError):

        classification_metrics(
            np.array([0, 1, 2]),
            np.array([0, 1, 3]),
        )
