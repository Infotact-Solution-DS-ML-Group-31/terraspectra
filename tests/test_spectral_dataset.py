
from pathlib import Path

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.ml.deep_learning.spectral_dataset import (
    CLASS_NAMES,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_FEATURE_SHA256,
    EXPECTED_GROUP_COUNTS,
    FEATURE_FILE,
    ID_TO_LABEL,
    LABEL_TO_ID,
    SPECTRAL_COLUMNS,
    SpectralDatasetError,
    build_nested_grouped_folds,
    load_spectral_dataset,
    validate_grouped_split,
)


@pytest.fixture(scope="module")
def dataset():
    return load_spectral_dataset()


def write_modified_dataset(
    tmp_path: Path,
    modifier,
):

    frame = pd.read_csv(FEATURE_FILE)

    modified = modifier(frame)

    if modified is not None:
        frame = modified

    path = tmp_path / "modified.csv"

    frame.to_csv(path, index=False)

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    return path, checksum


def test_real_dataset_dimensions(dataset):

    assert dataset.sample_count == 204
    assert dataset.feature_count == 204
    assert dataset.class_count == 3

    assert dataset.features.shape == (204, 204)
    assert dataset.targets.shape == (204,)

    assert dataset.features.dtype == np.float64
    assert dataset.targets.dtype == np.int64

    assert np.isfinite(dataset.features).all()


def test_dataset_fingerprint(dataset):

    assert (
        dataset.dataset_sha256
        == EXPECTED_FEATURE_SHA256
    )


def test_spectral_columns():

    assert len(SPECTRAL_COLUMNS) == 204

    assert SPECTRAL_COLUMNS[0] == "Var9"
    assert SPECTRAL_COLUMNS[-1] == "Var212"


def test_original_class_mapping(dataset):

    assert CLASS_NAMES == ("non", "oui", "sain")

    assert LABEL_TO_ID == {
        "non": 0,
        "oui": 1,
        "sain": 2,
    }

    for label, target in zip(
        dataset.labels,
        dataset.targets,
    ):
        assert ID_TO_LABEL[int(target)] == label


def test_class_distribution(dataset):

    actual = {
        label: dataset.labels.count(label)
        for label in CLASS_NAMES
    }

    assert actual == EXPECTED_CLASS_COUNTS


def test_vineyard_distribution(dataset):

    actual = {
        group: dataset.groups.count(group)
        for group in set(dataset.groups)
    }

    assert actual == EXPECTED_GROUP_COUNTS


def test_specimen_and_image_uniqueness(dataset):

    assert len(set(dataset.specimen_ids)) == 204

    images = [
        image
        for item in dataset.image_ids
        for image in item
    ]

    assert len(images) == 205
    assert len(set(images)) == 205


def test_feature_vectors_are_unique(dataset):

    assert len(
        np.unique(dataset.features, axis=0)
    ) == 204


def test_feature_and_target_arrays_readonly(dataset):

    assert not dataset.features.flags.writeable
    assert not dataset.targets.flags.writeable

    with pytest.raises(ValueError):
        dataset.features[0, 0] = 100


def test_missing_dataset(tmp_path):

    with pytest.raises(
        SpectralDatasetError,
        match="unavailable",
    ):
        load_spectral_dataset(
            tmp_path / "missing.csv"
        )


def test_tampered_dataset(tmp_path):

    path = tmp_path / "tampered.csv"

    path.write_bytes(
        FEATURE_FILE.read_bytes() + b"\n"
    )

    with pytest.raises(
        SpectralDatasetError,
        match="SHA-256",
    ):
        load_spectral_dataset(path)


def test_unexpected_column_order(tmp_path):

    def modify(frame):

        columns = frame.columns.tolist()

        columns[8], columns[9] = (
            columns[9],
            columns[8],
        )

        return frame.loc[:, columns].copy()

    path, checksum = write_modified_dataset(
        tmp_path,
        modify,
    )

    with pytest.raises(
        SpectralDatasetError,
        match="columns or order",
    ):
        load_spectral_dataset(
            path,
            expected_sha256=checksum,
        )


def test_duplicate_specimen_rejected(tmp_path):

    def modify(frame):
        frame.loc[1, "specimen_id"] = (
            frame.loc[0, "specimen_id"]
        )

    path, checksum = write_modified_dataset(
        tmp_path,
        modify,
    )

    with pytest.raises(
        SpectralDatasetError,
        match="Duplicate specimen",
    ):
        load_spectral_dataset(
            path,
            expected_sha256=checksum,
        )


def test_nonfinite_features_rejected(tmp_path):

    def modify(frame):
        frame.loc[0, "Var9"] = np.inf

    path, checksum = write_modified_dataset(
        tmp_path,
        modify,
    )

    with pytest.raises(
        SpectralDatasetError,
        match="Non-finite",
    ):
        load_spectral_dataset(
            path,
            expected_sha256=checksum,
        )


def test_duplicate_vectors_rejected(tmp_path):

    def modify(frame):

        frame.loc[
            1, list(SPECTRAL_COLUMNS)
        ] = frame.loc[
            0, list(SPECTRAL_COLUMNS)
        ].to_numpy()

    path, checksum = write_modified_dataset(
        tmp_path,
        modify,
    )

    with pytest.raises(
        SpectralDatasetError,
        match="Duplicate spectral",
    ):
        load_spectral_dataset(
            path,
            expected_sha256=checksum,
        )


def test_nested_fold_counts(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    assert len(folds) == 5

    assert sum(
        len(fold.inner)
        for fold in folds
    ) == 20


def test_outer_fold_coverage(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    all_test_indices = []

    for fold in folds:

        outer = fold.outer

        assert len(
            outer.test_indices
        ) == EXPECTED_GROUP_COUNTS[
            outer.held_out_group
        ]

        assert (
            len(outer.train_indices)
            + len(outer.test_indices)
            == 204
        )

        all_test_indices.extend(
            outer.test_indices.tolist()
        )

    assert sorted(
        all_test_indices
    ) == list(range(204))


def test_outer_vineyard_separation(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    for fold in folds:

        train = {
            dataset.groups[i]
            for i in fold.outer.train_indices
        }

        test = {
            dataset.groups[i]
            for i in fold.outer.test_indices
        }

        assert len(train) == 4
        assert len(test) == 1
        assert not train.intersection(test)


def test_inner_folds_never_use_outer_test(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    for fold in folds:

        outer_train = set(
            fold.outer.train_indices
        )

        outer_test = set(
            fold.outer.test_indices
        )

        for inner in fold.inner:

            inner_train = set(
                inner.train_indices
            )

            inner_test = set(
                inner.test_indices
            )

            assert not inner_train & outer_test
            assert not inner_test & outer_test

            assert not inner_train & inner_test

            assert (
                inner_train | inner_test
            ) == outer_train


def test_inner_validation_coverage(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    for fold in folds:

        inner_indices = []

        for inner in fold.inner:

            inner_indices.extend(
                inner.test_indices.tolist()
            )

        assert sorted(
            inner_indices
        ) == sorted(
            fold.outer.train_indices.tolist()
        )


def test_all_folds_contain_all_classes(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    for nested in folds:

        for fold in (
            nested.outer,
            *nested.inner,
        ):

            assert set(
                dataset.targets[
                    fold.train_indices
                ]
            ) == {0, 1, 2}

            assert set(
                dataset.targets[
                    fold.test_indices
                ]
            ) == {0, 1, 2}


def test_overlapping_indices_rejected(dataset):

    with pytest.raises(
        SpectralDatasetError,
        match="overlap",
    ):

        validate_grouped_split(
            dataset,
            np.array([0, 1, 2]),
            np.array([2, 3, 4]),
        )


def test_vineyard_overlap_rejected(dataset):

    group = dataset.groups[0]

    indices = [
        index
        for index, value in enumerate(
            dataset.groups
        )
        if value == group
    ]

    with pytest.raises(
        SpectralDatasetError,
        match="Vineyard overlap",
    ):

        validate_grouped_split(
            dataset,
            np.array([indices[0]]),
            np.array([indices[1]]),
        )


@pytest.mark.parametrize(
    "indices",
    [
        np.array([], dtype=np.int64),
        np.array([-1]),
        np.array([204]),
        np.array([0, 0]),
        np.array([0.5]),
    ],
)
def test_invalid_split_indices(
    dataset,
    indices,
):

    with pytest.raises(
        SpectralDatasetError,
        match="indices",
    ):

        validate_grouped_split(
            dataset,
            indices,
            np.array([1]),
        )


def test_split_indices_are_readonly(dataset):

    folds = build_nested_grouped_folds(
        dataset
    )

    for nested in folds:

        for fold in (
            nested.outer,
            *nested.inner,
        ):

            assert not (
                fold.train_indices.flags.writeable
            )

            assert not (
                fold.test_indices.flags.writeable
            )


def test_split_generation_is_reproducible(dataset):

    first = build_nested_grouped_folds(
        dataset
    )

    second = build_nested_grouped_folds(
        dataset
    )

    for left, right in zip(first, second):

        assert (
            left.outer.held_out_group
            == right.outer.held_out_group
        )

        assert np.array_equal(
            left.outer.train_indices,
            right.outer.train_indices,
        )

        assert np.array_equal(
            left.outer.test_indices,
            right.outer.test_indices,
        )

        for a, b in zip(
            left.inner,
            right.inner,
        ):

            assert np.array_equal(
                a.train_indices,
                b.train_indices,
            )

            assert np.array_equal(
                a.test_indices,
                b.test_indices,
            )
