
from __future__ import annotations

import copy
import math
import random

from dataclasses import dataclass

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)

from src.ml.deep_learning.spectral_models import (
    build_spectral_model,
)

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
)


@dataclass(frozen=True)
class SpectralTrainingConfig:

    learning_rate: float = 1e-3

    weight_decay: float = 1e-4

    max_epochs: int = 100

    patience: int = 15

    gradient_clip_norm: float = 1.0

    seed: int = 42

    def __post_init__(self):

        positive_values = {
            "learning_rate": self.learning_rate,
            "gradient_clip_norm": (
                self.gradient_clip_norm
            ),
        }

        for name, value in positive_values.items():

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):

                raise ValueError(
                    f"{name} must be finite "
                    "and positive."
                )

        if (
            type(self.weight_decay)
            not in (int, float)
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):

            raise ValueError(
                "Invalid weight decay."
            )

        for name, value in (
            ("max_epochs", self.max_epochs),
            ("patience", self.patience),
        ):

            if (
                type(value) is not int
                or value < 1
            ):

                raise ValueError(
                    f"{name} must be a "
                    "positive integer."
                )

        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**32
        ):

            raise ValueError(
                "Invalid training seed."
            )


@dataclass
class SpectralTrainingResult:

    model: nn.Module

    history: list[dict]

    best_epoch: int

    epochs_completed: int

    best_validation_macro_f1: float | None

    stopped_early: bool

    training_mode: str


def set_training_seed(seed: int) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.use_deterministic_algorithms(True)


def validate_loader(
    loader: DataLoader,
) -> None:

    if (
        len(loader.dataset) == 0
        or len(loader) == 0
    ):

        raise ValueError(
            "Empty data loader."
        )


def validate_class_weights(
    class_weights: torch.Tensor,
) -> torch.Tensor:

    if not isinstance(
        class_weights,
        torch.Tensor,
    ):

        raise TypeError(
            "Class weights must be a tensor."
        )

    weights = class_weights.detach().to(
        device="cpu",
        dtype=torch.float32,
    ).clone()

    if (
        weights.shape != (3,)
        or not torch.isfinite(weights).all()
        or torch.any(weights <= 0)
    ):

        raise ValueError(
            "Invalid class weights."
        )

    return weights


def validate_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> None:

    if (
        inputs.ndim != 2
        or inputs.shape[1] != 204
        or inputs.shape[0] == 0
        or inputs.dtype != torch.float32
    ):

        raise ValueError(
            "Invalid spectral input batch."
        )

    if (
        targets.ndim != 1
        or len(inputs) != len(targets)
        or targets.dtype != torch.long
    ):

        raise ValueError(
            "Invalid target batch."
        )

    if not torch.isfinite(inputs).all():

        raise ValueError(
            "Non-finite input batch."
        )

    if (
        torch.any(targets < 0)
        or torch.any(targets >= 3)
    ):

        raise ValueError(
            "Target outside class mapping."
        )


def validate_logits(
    logits: torch.Tensor,
    batch_size: int,
) -> None:

    if logits.shape != (batch_size, 3):

        raise RuntimeError(
            "Unexpected model output shape."
        )

    if not torch.isfinite(logits).all():

        raise RuntimeError(
            "Model produced non-finite logits."
        )


def classification_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict:

    truth = np.asarray(targets)
    predicted = np.asarray(predictions)

    if (
        truth.ndim != 1
        or predicted.ndim != 1
        or truth.shape != predicted.shape
        or truth.size == 0
    ):

        raise ValueError(
            "Invalid metric input dimensions."
        )

    labels = np.arange(
        len(CLASS_NAMES)
    )

    if (
        truth.dtype.kind not in "iu"
        or predicted.dtype.kind not in "iu"
        or not np.isin(truth, labels).all()
        or not np.isin(predicted, labels).all()
    ):

        raise ValueError(
            "Invalid classification labels."
        )

    return {

        "accuracy": float(
            accuracy_score(
                truth,
                predicted,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                truth,
                predicted,
            )
        ),

        "precision_macro": float(
            precision_score(
                truth,
                predicted,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "recall_macro": float(
            recall_score(
                truth,
                predicted,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_macro": float(
            f1_score(
                truth,
                predicted,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_weighted": float(
            f1_score(
                truth,
                predicted,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),

        "confusion_matrix": (
            confusion_matrix(
                truth,
                predicted,
                labels=labels,
            ).tolist()
        ),

        "class_order": list(
            CLASS_NAMES
        ),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    gradient_clip_norm: float,
) -> float:

    validate_loader(loader)

    model.train()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        reduction="sum",
    )

    total_loss = 0.0
    total_weight = 0.0

    for inputs, targets in loader:

        inputs = inputs.cpu()
        targets = targets.cpu()

        validate_batch(
            inputs,
            targets,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(inputs)

        validate_logits(
            logits,
            len(targets),
        )

        weighted_loss = criterion(
            logits,
            targets,
        )

        batch_weight = (
            class_weights[targets].sum()
        )

        loss = (
            weighted_loss / batch_weight
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip_norm,
            error_if_nonfinite=True,
        )

        optimizer.step()

        if any(
            not torch.isfinite(p).all()
            for p in model.parameters()
        ):

            raise RuntimeError(
                "Non-finite model parameters."
            )

        total_loss += float(
            weighted_loss.detach().item()
        )

        total_weight += float(
            batch_weight.item()
        )

    if total_weight <= 0:

        raise RuntimeError(
            "No training samples processed."
        )

    result = total_loss / total_weight

    if not math.isfinite(result):

        raise RuntimeError(
            "Non-finite epoch loss."
        )

    return result


def evaluate_spectral_model(
    model: nn.Module,
    loader: DataLoader,
) -> dict:

    validate_loader(loader)

    model.eval()

    criterion = nn.CrossEntropyLoss(
        reduction="sum",
    )

    total_loss = 0.0
    total_samples = 0

    target_batches = []
    logit_batches = []

    with torch.inference_mode():

        for inputs, targets in loader:

            inputs = inputs.cpu()
            targets = targets.cpu()

            validate_batch(
                inputs,
                targets,
            )

            logits = model(inputs)

            validate_logits(
                logits,
                len(targets),
            )

            loss = criterion(
                logits,
                targets,
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite evaluation loss."
                )

            total_loss += float(
                loss.item()
            )

            total_samples += len(targets)

            target_batches.append(
                targets.numpy().copy()
            )

            logit_batches.append(
                logits.numpy().copy()
            )

    if total_samples == 0:

        raise RuntimeError(
            "No evaluation samples processed."
        )

    targets = np.concatenate(
        target_batches
    )

    logits = np.concatenate(
        logit_batches,
        axis=0,
    )

    predictions = logits.argmax(
        axis=1
    ).astype(np.int64)

    probabilities = torch.softmax(
        torch.from_numpy(logits),
        dim=1,
    ).numpy()

    return {

        "loss": (
            total_loss / total_samples
        ),

        "targets": targets,

        "logits": logits,

        "predictions": predictions,

        "probabilities": probabilities,

        "metrics": classification_metrics(
            targets,
            predictions,
        ),
    }


def initialize_training(
    model_config: SpectralModelConfig,
    training_config: SpectralTrainingConfig,
):

    # Seed before constructing the model.

    set_training_seed(
        training_config.seed
    )

    model = build_spectral_model(
        model_config
    ).cpu()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=(
            training_config.weight_decay
        ),
    )

    return model, optimizer


def fit_with_validation(
    model_config: SpectralModelConfig,
    training_config: SpectralTrainingConfig,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    class_weights: torch.Tensor,
) -> SpectralTrainingResult:

    validate_loader(train_loader)

    validate_loader(validation_loader)

    if (
        train_loader.dataset
        is validation_loader.dataset
    ):

        raise ValueError(
            "Training and validation "
            "datasets must be separate."
        )

    weights = validate_class_weights(
        class_weights
    )

    model, optimizer = (
        initialize_training(
            model_config,
            training_config,
        )
    )

    history = []

    best_f1 = -math.inf

    best_epoch = 0

    best_state = None

    stale_epochs = 0

    for epoch in range(
        1,
        training_config.max_epochs + 1,
    ):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            weights,
            training_config.gradient_clip_norm,
        )

        validation = (
            evaluate_spectral_model(
                model,
                validation_loader,
            )
        )

        macro_f1 = validation[
            "metrics"
        ]["f1_macro"]

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "validation_loss": (
                validation["loss"]
            ),

            "validation_macro_f1": macro_f1,

            "validation_accuracy": (
                validation["metrics"][
                    "accuracy"
                ]
            ),
        })

        # Strict improvement keeps the
        # earliest epoch when scores tie.

        if macro_f1 > best_f1:

            best_f1 = macro_f1

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            stale_epochs = 0

        else:

            stale_epochs += 1

            if (
                stale_epochs
                >= training_config.patience
            ):

                break

    if best_state is None:

        raise RuntimeError(
            "No valid model state selected."
        )

    model.load_state_dict(
        best_state,
        strict=True,
    )

    model.eval()

    return SpectralTrainingResult(

        model=model,

        history=history,

        best_epoch=best_epoch,

        epochs_completed=len(history),

        best_validation_macro_f1=best_f1,

        stopped_early=(
            len(history)
            < training_config.max_epochs
        ),

        training_mode="inner_validation",
    )


def fit_fixed_epochs(
    model_config: SpectralModelConfig,
    training_config: SpectralTrainingConfig,
    train_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int,
) -> SpectralTrainingResult:

    if (
        type(epochs) is not int
        or not 1 <= epochs <= (
            training_config.max_epochs
        )
    ):

        raise ValueError(
            "Invalid fixed epoch count."
        )

    validate_loader(train_loader)

    weights = validate_class_weights(
        class_weights
    )

    model, optimizer = (
        initialize_training(
            model_config,
            training_config,
        )
    )

    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            weights,
            training_config.gradient_clip_norm,
        )

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,
        })

    model.eval()

    return SpectralTrainingResult(

        model=model,

        history=history,

        best_epoch=epochs,

        epochs_completed=epochs,

        best_validation_macro_f1=None,

        stopped_early=False,

        training_mode="fixed_epochs",
    )
