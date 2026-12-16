
from dataclasses import replace

import numpy as np
import pytest
import torch

from sklearn.preprocessing import (
    StandardScaler,
)

from src.ml.deep_learning.spectral_dataset import (
    load_spectral_dataset,
    build_nested_grouped_folds,
    SpectralDatasetError,
)

from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessingConfig,
    SpectralPreprocessor,
    normalize_spectra,
)

from src.ml.deep_learning.spectral_loaders import (
    SpectralLoaderConfig,
    calculate_class_weights,
    make_tensor_dataset,
    prepare_spectral_fold,
)


@pytest.fixture(scope="module")
def dataset():

    return load_spectral_dataset()


@pytest.fixture(scope="module")
def folds(dataset):

    return build_nested_grouped_folds(
        dataset
    )


@pytest.fixture
def features():

    return np.random.default_rng(
        42
    ).normal(
        size=(20, 204)
    )


def test_identity_normalization(features):

    result = normalize_spectra(
        features,
        "identity",
    )

    assert np.array_equal(
        result,
        features,
    )

    assert not np.shares_memory(
        result,
        features,
    )


def test_l2_normalization(features):

    result = normalize_spectra(
        features,
        "l2",
    )

    assert np.allclose(
        np.linalg.norm(result, axis=1),
        1.0,
    )


def test_l2_zero_spectrum():

    values = np.zeros((2, 204))

    result = normalize_spectra(
        values,
        "l2",
    )

    assert np.array_equal(
        result,
        values,
    )


def test_snv_normalization(features):

    result = normalize_spectra(
        features,
        "snv",
    )

    assert np.allclose(
        result.mean(axis=1),
        0.0,
        atol=1e-10,
    )

    assert np.allclose(
        result.std(axis=1),
        1.0,
    )


def test_snv_constant_spectrum():

    values = np.full(
        (2, 204),
        5.0,
    )

    result = normalize_spectra(
        values,
        "snv",
    )

    assert np.isfinite(result).all()

    assert np.allclose(
        result,
        0.0,
    )


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
def test_normalization_is_specimen_independent(
    features,
    normalization,
):

    single = normalize_spectra(
        features[:1],
        normalization,
    )

    batch = normalize_spectra(
        features,
        normalization,
    )

    assert np.allclose(
        single[0],
        batch[0],
    )


def test_standardization_matches_sklearn(
    features,
):

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig()
    )

    result = processor.fit_transform(
        features
    )

    expected = StandardScaler().fit_transform(
        features
    )

    assert result.dtype == np.float32

    assert np.allclose(
        result,
        expected,
        atol=1e-6,
    )


def test_standardization_disabled(features):

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig(
            standardize=False,
        )
    )

    result = processor.fit_transform(
        features
    )

    assert np.array_equal(
        result,
        features.astype(np.float32),
    )


def test_transform_before_fit_rejected(
    features,
):

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig()
    )

    with pytest.raises(
        RuntimeError,
        match="not been fitted",
    ):

        processor.transform(features)


def test_refitting_rejected(features):

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig()
    )

    processor.fit(features)

    with pytest.raises(
        RuntimeError,
        match="already fitted",
    ):

        processor.fit(features)


def test_evaluation_does_not_change_statistics(
    features,
):

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig()
    )

    processor.fit(features)

    before = processor.export_state()

    processor.transform(
        features + 100
    )

    after = processor.export_state()

    assert before == after


def test_training_statistics_only(
    dataset,
    folds,
):

    outer = folds[0].outer

    processor = SpectralPreprocessor(
        SpectralPreprocessingConfig()
    )

    processor.fit(
        dataset.features[
            outer.train_indices
        ]
    )

    state = processor.export_state()

    expected = dataset.features[
        outer.train_indices
    ].mean(axis=0)

    assert np.allclose(
        state["mean"],
        expected,
    )


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((0, 204)),
        np.zeros((4, 203)),
        np.zeros(204),
        np.full((2, 204), np.nan),
        np.full((2, 204), np.inf),
    ],
)
def test_invalid_features_rejected(values):

    with pytest.raises(ValueError):

        normalize_spectra(
            values,
            "identity",
        )


def test_invalid_preprocessing_config():

    with pytest.raises(ValueError):

        SpectralPreprocessingConfig(
            normalization="invalid"
        )


def test_class_weight_formula():

    targets = np.array(
        [0, 0, 0, 1, 1, 2]
    )

    weights = calculate_class_weights(
        targets
    )

    expected = torch.tensor(
        [6 / 9, 1.0, 2.0],
        dtype=torch.float32,
    )

    assert torch.allclose(
        weights,
        expected,
    )


def test_missing_class_rejected():

    with pytest.raises(
        ValueError,
        match="missing a class",
    ):

        calculate_class_weights(
            np.array([0, 0, 1])
        )


@pytest.mark.parametrize(
    "targets",
    [
        np.array([]),
        np.array([-1, 0, 1]),
        np.array([0, 1, 3]),
        np.array([0.0, 1.0, 2.0]),
    ],
)
def test_invalid_class_targets(targets):

    with pytest.raises(ValueError):

        calculate_class_weights(targets)


def test_tensor_dataset_types(features):

    targets = np.arange(20) % 3

    dataset = make_tensor_dataset(
        features,
        targets,
    )

    x, y = dataset[0]

    assert x.shape == (204,)

    assert x.dtype == torch.float32

    assert y.dtype == torch.long


def test_invalid_tensor_alignment(features):

    with pytest.raises(
        ValueError,
        match="misaligned",
    ):

        make_tensor_dataset(
            features,
            np.array([0, 1, 2]),
        )


def test_fold_loader_sizes(
    dataset,
    folds,
):

    fold = folds[0].outer

    prepared = prepare_spectral_fold(
        dataset,
        fold,
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(),
    )

    assert prepared.train_count == 154

    assert prepared.evaluation_count == 50

    assert len(
        prepared.train_loader.dataset
    ) == 154

    assert len(
        prepared.evaluation_loader.dataset
    ) == 50


def test_all_training_samples_preserved(
    dataset,
    folds,
):

    prepared = prepare_spectral_fold(
        dataset,
        folds[0].outer,
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(),
    )

    count = sum(
        len(targets)
        for _, targets in (
            prepared.train_loader
        )
    )

    assert count == prepared.train_count


def test_evaluation_order_preserved(
    dataset,
    folds,
):

    fold = folds[0].outer

    prepared = prepare_spectral_fold(
        dataset,
        fold,
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(),
    )

    targets = torch.cat([
        y
        for _, y in (
            prepared.evaluation_loader
        )
    ]).numpy()

    assert np.array_equal(
        targets,
        dataset.targets[
            fold.test_indices
        ],
    )


def test_training_shuffle_reproducible(
    dataset,
    folds,
):

    def get_batches():

        prepared = prepare_spectral_fold(
            dataset,
            folds[0].outer,
            SpectralPreprocessingConfig(),
            SpectralLoaderConfig(seed=42),
        )

        return torch.cat([
            x
            for x, _ in (
                prepared.train_loader
            )
        ])

    assert torch.equal(
        get_batches(),
        get_batches(),
    )


def test_class_weights_use_training_only(
    dataset,
    folds,
):

    fold = folds[0].outer

    prepared = prepare_spectral_fold(
        dataset,
        fold,
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(),
    )

    expected = calculate_class_weights(
        dataset.targets[
            fold.train_indices
        ]
    )

    assert torch.equal(
        prepared.class_weights,
        expected,
    )


def test_evaluation_changes_do_not_affect_fit(
    dataset,
    folds,
):

    fold = folds[0].outer

    modified = dataset.features.copy()

    modified[
        fold.test_indices
    ] += 100.0

    altered_dataset = replace(
        dataset,
        features=modified,
    )

    def prepare(data):

        return prepare_spectral_fold(
            data,
            fold,
            SpectralPreprocessingConfig(),
            SpectralLoaderConfig(),
        )

    original = prepare(dataset)
    altered = prepare(altered_dataset)

    assert (
        original.preprocessor.export_state()
        == altered.preprocessor.export_state()
    )

    assert torch.equal(
        original.class_weights,
        altered.class_weights,
    )

    assert torch.equal(
        original.train_loader.dataset.tensors[0],
        altered.train_loader.dataset.tensors[0],
    )

    assert not torch.equal(
        original.evaluation_loader.dataset.tensors[0],
        altered.evaluation_loader.dataset.tensors[0],
    )


def test_overlapping_fold_rejected(
    dataset,
    folds,
):

    outer = folds[0].outer

    invalid = replace(
        outer,
        test_indices=outer.train_indices,
    )

    with pytest.raises(
        SpectralDatasetError,
        match="overlap",
    ):

        prepare_spectral_fold(
            dataset,
            invalid,
            SpectralPreprocessingConfig(),
            SpectralLoaderConfig(),
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 1.5, True],
)
def test_invalid_batch_size(batch_size):

    with pytest.raises(ValueError):

        SpectralLoaderConfig(
            batch_size=batch_size,
        )


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
def test_all_nested_folds_prepare(
    dataset,
    folds,
    normalization,
):

    for nested in folds:

        for fold in (
            nested.outer,
            *nested.inner,
        ):

            prepared = prepare_spectral_fold(
                dataset,
                fold,
                SpectralPreprocessingConfig(
                    normalization=normalization,
                ),
                SpectralLoaderConfig(),
            )

            assert prepared.train_count == len(
                fold.train_indices
            )

            assert prepared.evaluation_count == len(
                fold.test_indices
            )

            for loader in (
                prepared.train_loader,
                prepared.evaluation_loader,
            ):

                for x, y in loader:

                    assert x.shape[1] == 204

                    assert torch.isfinite(x).all()

                    assert x.dtype == torch.float32

                    assert y.dtype == torch.long
