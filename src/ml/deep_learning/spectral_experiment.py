
from __future__ import annotations

import math
import time

from dataclasses import dataclass, replace
from statistics import median

import numpy as np

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
    ID_TO_LABEL,
    SpectralDataset,
    NestedGroupedFold,
    build_nested_grouped_folds,
    validate_grouped_split,
)

from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessingConfig,
)

from src.ml.deep_learning.spectral_loaders import (
    SpectralLoaderConfig,
    prepare_spectral_fold,
)

from src.ml.deep_learning.spectral_trainer import (
    SpectralTrainingConfig,
    classification_metrics,
    fit_with_validation,
    fit_fixed_epochs,
    evaluate_spectral_model,
)


ARCHITECTURES = (
    "mlp",
    "cnn1d",
)

NORMALIZATIONS = (
    "identity",
    "l2",
    "snv",
)

SEEDS = (
    42,
    123,
    2026,
)


@dataclass(frozen=True)
class SpectralExperimentConfig:

    architectures: tuple[str, ...] = ARCHITECTURES

    normalizations: tuple[str, ...] = NORMALIZATIONS

    seeds: tuple[int, ...] = SEEDS

    max_epochs: int = 100

    patience: int = 15

    batch_size: int = 16

    learning_rate: float = 1e-3

    weight_decay: float = 1e-4

    dropout: float = 0.25

    def __post_init__(self):

        for name, values, allowed in (
            (
                "architectures",
                self.architectures,
                ARCHITECTURES,
            ),
            (
                "normalizations",
                self.normalizations,
                NORMALIZATIONS,
            ),
        ):

            if (
                not values
                or len(set(values)) != len(values)
                or not set(values) <= set(allowed)
            ):

                raise ValueError(
                    f"Invalid {name}."
                )

        if (
            not self.seeds
            or len(set(self.seeds))
            != len(self.seeds)
        ):

            raise ValueError(
                "Invalid experiment seeds."
            )

        for seed in self.seeds:

            SpectralTrainingConfig(
                max_epochs=self.max_epochs,
                patience=self.patience,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
                seed=seed,
            )

            SpectralLoaderConfig(
                batch_size=self.batch_size,
                seed=seed,
            )

        SpectralModelConfig(
            architecture="mlp",
            dropout=self.dropout,
        )


def calculate_experiment_workload(
    config: SpectralExperimentConfig,
) -> dict:

    outer_runs = (
        len(config.architectures)
        * len(config.seeds)
        * 5
    )

    inner_runs = (
        outer_runs
        * len(config.normalizations)
        * 4
    )

    return {

        "inner_training_runs": inner_runs,

        "outer_training_runs": outer_runs,

        "total_training_runs": (
            inner_runs + outer_runs
        ),

        "maximum_possible_epochs": (
            (inner_runs + outer_runs)
            * config.max_epochs
        ),

        "expected_oof_predictions": (
            len(config.architectures)
            * len(config.seeds)
            * 204
        ),
    }


def select_candidate(
    candidates: list[dict],
    normalization_order: tuple[str, ...],
    max_epochs: int,
) -> dict:

    if not candidates:

        raise ValueError(
            "No normalization candidates."
        )

    seen = set()

    validated = []

    for candidate in candidates:

        normalization = candidate[
            "normalization"
        ]

        if (
            normalization not in normalization_order
            or normalization in seen
        ):

            raise ValueError(
                "Invalid candidate normalization."
            )

        seen.add(normalization)

        folds = candidate["inner_folds"]

        if len(folds) != 4:

            raise ValueError(
                "Expected four inner folds."
            )

        scores = [
            row["best_validation_macro_f1"]
            for row in folds
        ]

        epochs = [
            row["best_epoch"]
            for row in folds
        ]

        if any(
            not math.isfinite(score)
            or not 0 <= score <= 1
            for score in scores
        ):

            raise ValueError(
                "Invalid validation macro F1."
            )

        if any(
            type(epoch) is not int
            or not 1 <= epoch <= max_epochs
            for epoch in epochs
        ):

            raise ValueError(
                "Invalid best epoch."
            )

        score = float(
            np.mean(scores)
        )

        selected_epochs = int(
            math.floor(
                median(epochs) + 0.5
            )
        )

        validated.append({

            **candidate,

            "mean_inner_macro_f1": score,

            "std_inner_macro_f1": float(
                np.std(scores, ddof=1)
            ),

            "selected_epochs": selected_epochs,
        })

    if seen != set(normalization_order):

        raise ValueError(
            "Incomplete candidate evaluation."
        )

    # The predefined candidate order
    # resolves exact score ties.

    return sorted(
        validated,
        key=lambda row: (
            -row["mean_inner_macro_f1"],
            normalization_order.index(
                row["normalization"]
            ),
        ),
    )[0]


def validate_nested_fold(
    dataset: SpectralDataset,
    nested: NestedGroupedFold,
) -> None:

    outer = nested.outer

    validate_grouped_split(
        dataset,
        outer.train_indices,
        outer.test_indices,
    )

    outer_train = set(
        outer.train_indices.tolist()
    )

    outer_test = set(
        outer.test_indices.tolist()
    )

    if (
        outer_train | outer_test
        != set(range(dataset.sample_count))
    ):

        raise ValueError(
            "Incomplete outer partition."
        )

    actual_outer_groups = {
        dataset.groups[i]
        for i in outer.test_indices
    }

    if actual_outer_groups != {
        outer.held_out_group
    }:

        raise ValueError(
            "Invalid outer held-out vineyard."
        )

    if len(nested.inner) != 4:

        raise ValueError(
            "Expected four inner folds."
        )

    coverage = []

    for inner in nested.inner:

        validate_grouped_split(
            dataset,
            inner.train_indices,
            inner.test_indices,
        )

        inner_train = set(
            inner.train_indices.tolist()
        )

        inner_test = set(
            inner.test_indices.tolist()
        )

        if (
            inner_train & outer_test
            or inner_test & outer_test
        ):

            raise ValueError(
                "Outer test data accessed "
                "by inner validation."
            )

        if (
            inner_train | inner_test
            != outer_train
        ):

            raise ValueError(
                "Incomplete inner partition."
            )

        actual_inner_groups = {
            dataset.groups[i]
            for i in inner.test_indices
        }

        if actual_inner_groups != {
            inner.held_out_group
        }:

            raise ValueError(
                "Invalid inner held-out vineyard."
            )

        coverage.extend(
            inner.test_indices.tolist()
        )

    if sorted(coverage) != sorted(outer_train):

        raise ValueError(
            "Invalid inner validation coverage."
        )


def run_outer_fold(
    dataset: SpectralDataset,
    nested: NestedGroupedFold,
    architecture: str,
    seed: int,
    config: SpectralExperimentConfig,
    *,
    progress: bool = True,
) -> dict:

    if architecture not in config.architectures:

        raise ValueError(
            "Architecture is not configured."
        )

    if seed not in config.seeds:

        raise ValueError(
            "Seed is not configured."
        )

    validate_nested_fold(
        dataset,
        nested,
    )

    start = time.perf_counter()

    model_config = SpectralModelConfig(
        architecture=architecture,
        dropout=config.dropout,
    )

    training_config = SpectralTrainingConfig(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_epochs=config.max_epochs,
        patience=config.patience,
        seed=seed,
    )

    loader_config = SpectralLoaderConfig(
        batch_size=config.batch_size,
        seed=seed,
    )

    candidates = []

    outer = nested.outer

    if progress:

        print(
            f"\n{architecture} | seed={seed} | "
            f"outer={outer.held_out_group}",
            flush=True,
        )

    for normalization in config.normalizations:

        preprocessing = (
            SpectralPreprocessingConfig(
                normalization=normalization,
                standardize=True,
            )
        )

        inner_results = []

        for inner in nested.inner:

            prepared = prepare_spectral_fold(
                dataset,
                inner,
                preprocessing,
                loader_config,
            )

            result = fit_with_validation(
                model_config,
                training_config,
                prepared.train_loader,
                prepared.evaluation_loader,
                prepared.class_weights,
            )

            inner_results.append({

                "inner_fold": inner.fold,

                "held_out_group": (
                    inner.held_out_group
                ),

                "train_count": (
                    prepared.train_count
                ),

                "validation_count": (
                    prepared.evaluation_count
                ),

                "best_epoch": result.best_epoch,

                "epochs_completed": (
                    result.epochs_completed
                ),

                "best_validation_macro_f1": (
                    result.best_validation_macro_f1
                ),

                "stopped_early": (
                    result.stopped_early
                ),

                "history": result.history,
            })

            if progress:

                print(
                    f"  {normalization:8s} | "
                    f"{inner.held_out_group:15s} | "
                    f"F1="
                    f"{result.best_validation_macro_f1:.4f} | "
                    f"best_epoch={result.best_epoch}",
                    flush=True,
                )

        candidates.append({

            "normalization": normalization,

            "inner_folds": inner_results,
        })

    selected = select_candidate(
        candidates,
        config.normalizations,
        config.max_epochs,
    )

    # Only after candidate and epoch
    # selection is complete do we prepare
    # the outer training/evaluation split.

    selected_preprocessing = (
        SpectralPreprocessingConfig(
            normalization=selected["normalization"],
            standardize=True,
        )
    )

    prepared_outer = prepare_spectral_fold(
        dataset,
        outer,
        selected_preprocessing,
        loader_config,
    )

    refitted = fit_fixed_epochs(
        model_config,
        training_config,
        prepared_outer.train_loader,
        prepared_outer.class_weights,
        epochs=selected["selected_epochs"],
    )

    evaluation = evaluate_spectral_model(
        refitted.model,
        prepared_outer.evaluation_loader,
    )

    expected_targets = dataset.targets[
        outer.test_indices
    ]

    if not np.array_equal(
        evaluation["targets"],
        expected_targets,
    ):

        raise RuntimeError(
            "Outer evaluation target mismatch."
        )

    if len(evaluation["predictions"]) != len(
        outer.test_indices
    ):

        raise RuntimeError(
            "Outer prediction count mismatch."
        )

    predictions = []

    for offset, index in enumerate(
        outer.test_indices
    ):

        actual = int(
            dataset.targets[index]
        )

        predicted = int(
            evaluation["predictions"][offset]
        )

        probabilities = (
            evaluation["probabilities"][offset]
        )

        predictions.append({

            "architecture": architecture,

            "seed": seed,

            "fold": outer.fold,

            "specimen_id": (
                dataset.specimen_ids[index]
            ),

            "plot": dataset.groups[index],

            "actual_label": ID_TO_LABEL[actual],

            "predicted_label": (
                ID_TO_LABEL[predicted]
            ),

            "actual_id": actual,

            "predicted_id": predicted,

            "correct": actual == predicted,

            "score_non": float(probabilities[0]),

            "score_oui": float(probabilities[1]),

            "score_sain": float(probabilities[2]),
        })

    runtime = round(
        time.perf_counter() - start,
        3,
    )

    if progress:

        print(
            f"  Selected: {selected['normalization']} | "
            f"epochs={selected['selected_epochs']} | "
            f"outer F1="
            f"{evaluation['metrics']['f1_macro']:.4f} | "
            f"runtime={runtime}s",
            flush=True,
        )

    return {

        "architecture": architecture,

        "seed": seed,

        "outer_fold": outer.fold,

        "held_out_group": outer.held_out_group,

        "train_count": prepared_outer.train_count,

        "test_count": prepared_outer.evaluation_count,

        "normalization": selected["normalization"],

        "selected_epochs": selected["selected_epochs"],

        "mean_inner_macro_f1": (
            selected["mean_inner_macro_f1"]
        ),

        "std_inner_macro_f1": (
            selected["std_inner_macro_f1"]
        ),

        "candidates": candidates,

        "outer_training_history": refitted.history,

        "preprocessing_state": (
            prepared_outer.preprocessor.export_state()
        ),

        "class_weights": (
            prepared_outer.class_weights.tolist()
        ),

        "outer_loss": evaluation["loss"],

        "outer_metrics": evaluation["metrics"],

        "predictions": predictions,

        "runtime_seconds": runtime,

        "score_type": (
            "uncalibrated_class_probabilities"
        ),
    }


def aggregate_outer_results(
    dataset: SpectralDataset,
    results: list[dict],
    architecture: str,
    seed: int,
) -> dict:

    if len(results) != 5:

        raise ValueError(
            "Expected five outer fold results."
        )

    specimen_lookup = {
        identifier: index
        for index, identifier in enumerate(
            dataset.specimen_ids
        )
    }

    predicted = np.full(
        dataset.sample_count,
        -1,
        dtype=np.int64,
    )

    coverage = np.zeros(
        dataset.sample_count,
        dtype=np.int64,
    )

    fold_scores = []

    seen_groups = set()
    seen_folds = set()

    all_predictions = []

    for result in results:

        if (
            result["architecture"] != architecture
            or result["seed"] != seed
        ):

            raise ValueError(
                "Mixed experiment results."
            )

        group = result["held_out_group"]
        fold_number = result["outer_fold"]

        if group in seen_groups:

            raise ValueError(
                "Repeated outer vineyard."
            )

        if fold_number in seen_folds:

            raise ValueError(
                "Repeated outer fold number."
            )

        seen_groups.add(group)
        seen_folds.add(fold_number)

        fold_truth = []
        fold_predictions = []

        for row in result["predictions"]:

            identifier = row["specimen_id"]

            if identifier not in specimen_lookup:

                raise ValueError(
                    "Unknown predicted specimen."
                )

            index = specimen_lookup[identifier]

            if (
                row["architecture"] != architecture
                or row["seed"] != seed
                or row["fold"] != fold_number
                or row["plot"] != group
                or dataset.groups[index] != group
            ):

                raise ValueError(
                    "Prediction provenance mismatch."
                )

            actual = int(dataset.targets[index])

            if (
                row["actual_id"] != actual
                or row["actual_label"]
                != ID_TO_LABEL[actual]
            ):

                raise ValueError(
                    "Recorded target mismatch."
                )

            value = row["predicted_id"]

            if (
                type(value) is not int
                or value not in ID_TO_LABEL
                or row["predicted_label"]
                != ID_TO_LABEL[value]
            ):

                raise ValueError(
                    "Invalid predicted class."
                )

            if coverage[index] != 0:

                raise ValueError(
                    "Duplicate out-of-fold prediction."
                )

            scores = np.array([
                row["score_non"],
                row["score_oui"],
                row["score_sain"],
            ], dtype=np.float64)

            if (
                not np.isfinite(scores).all()
                or np.any(scores < 0)
                or np.any(scores > 1)
                or not np.isclose(
                    scores.sum(),
                    1.0,
                    atol=1e-6,
                    rtol=0,
                )
                or int(scores.argmax()) != value
            ):

                raise ValueError(
                    "Invalid prediction scores."
                )

            predicted[index] = value

            coverage[index] += 1

            fold_truth.append(actual)

            fold_predictions.append(value)

            all_predictions.append(row)

        expected_count = sum(
            item == group
            for item in dataset.groups
        )

        if len(fold_truth) != expected_count:

            raise ValueError(
                "Incomplete outer vineyard predictions."
            )

        recalculated = classification_metrics(
            np.asarray(fold_truth, dtype=np.int64),
            np.asarray(fold_predictions, dtype=np.int64),
        )

        reported_f1 = result[
            "outer_metrics"
        ]["f1_macro"]

        if not np.isclose(
            recalculated["f1_macro"],
            reported_f1,
            atol=1e-12,
            rtol=0,
        ):

            raise ValueError(
                "Outer fold metric mismatch."
            )

        fold_scores.append(
            recalculated["f1_macro"]
        )

    if not np.all(coverage == 1):

        raise ValueError(
            "Incomplete out-of-fold coverage."
        )

    if seen_groups != set(dataset.groups):

        raise ValueError(
            "Missing evaluated vineyard."
        )

    if seen_folds != set(range(1, 6)):

        raise ValueError(
            "Invalid outer fold numbering."
        )

    metrics = classification_metrics(
        dataset.targets,
        predicted,
    )

    return {

        "architecture": architecture,

        "seed": seed,

        "prediction_count": len(all_predictions),

        "out_of_fold_metrics": metrics,

        "mean_fold_macro_f1": float(
            np.mean(fold_scores)
        ),

        "std_fold_macro_f1": float(
            np.std(fold_scores, ddof=1)
        ),

        "minimum_fold_macro_f1": float(
            np.min(fold_scores)
        ),

        "maximum_fold_macro_f1": float(
            np.max(fold_scores)
        ),

        "fold_results": results,

        "predictions": all_predictions,

        "runtime_seconds": round(
            sum(
                row["runtime_seconds"]
                for row in results
            ),
            3,
        ),

        "evaluation_status": "exploratory",

        "public_inference_eligible": False,
    }
