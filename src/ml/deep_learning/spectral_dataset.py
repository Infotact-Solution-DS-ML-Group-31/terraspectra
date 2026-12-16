
from __future__ import annotations

import hashlib
import io

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut


ROOT = Path(__file__).resolve().parents[3]

FEATURE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "features"
    / "viniot_specimen_features.csv"
)

EXPECTED_FEATURE_SHA256 = (
    "77dd1a08fff84ba42c96349d9db24cae7"
    "fde673fbbe38b1ab43d3abfdd336611"
)

SOURCE_DOI = "10.17632/b33r2dzng8.1"

SPECTRAL_COLUMNS = tuple(
    f"Var{i}" for i in range(9, 213)
)

METADATA_COLUMNS = (
    "specimen_id",
    "original_label",
    "plot",
    "variety",
    "image_count",
    "image_ids",
    "spectral_observations",
    "mean_spectral_std",
)

EXPECTED_COLUMNS = (
    METADATA_COLUMNS
    + SPECTRAL_COLUMNS
    + ("feature_sha256",)
)

CLASS_NAMES = ("non", "oui", "sain")

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}

ID_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_ID.items()
}

EXPECTED_CLASS_COUNTS = {
    "non": 80,
    "oui": 80,
    "sain": 44,
}

EXPECTED_GROUP_COUNTS = {
    "Couffouleux": 50,
    "DEVT": 50,
    "LISLE SUR TARN": 35,
    "Rabastens": 46,
    "Terral": 23,
}

MAX_FEATURE_FILE_BYTES = 4 * 1024 * 1024


class SpectralDatasetError(ValueError):
    """Invalid or unavailable spectral training data."""


@dataclass(frozen=True)
class SpectralDataset:
    features: np.ndarray
    targets: np.ndarray
    labels: tuple[str, ...]
    specimen_ids: tuple[str, ...]
    groups: tuple[str, ...]
    varieties: tuple[str, ...]
    image_ids: tuple[tuple[str, ...], ...]
    feature_fingerprints: tuple[str, ...]
    dataset_sha256: str

    @property
    def sample_count(self) -> int:
        return len(self.targets)

    @property
    def feature_count(self) -> int:
        return self.features.shape[1]

    @property
    def class_count(self) -> int:
        return len(CLASS_NAMES)


@dataclass(frozen=True)
class GroupedFold:
    fold: int
    held_out_group: str
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True)
class NestedGroupedFold:
    outer: GroupedFold
    inner: tuple[GroupedFold, ...]


def readonly_array(values, dtype) -> np.ndarray:
    result = np.array(
        values,
        dtype=dtype,
        copy=True,
        order="C",
    )

    result.setflags(write=False)

    return result


def load_spectral_dataset(
    path: Path = FEATURE_FILE,
    *,
    expected_sha256: str = EXPECTED_FEATURE_SHA256,
) -> SpectralDataset:

    path = Path(path)

    try:
        with path.open("rb") as handle:
            raw = handle.read(
                MAX_FEATURE_FILE_BYTES + 1
            )

    except OSError as exc:
        raise SpectralDatasetError(
            "Spectral feature dataset is unavailable."
        ) from exc

    if not raw or len(raw) > MAX_FEATURE_FILE_BYTES:
        raise SpectralDatasetError(
            "Invalid spectral feature file size."
        )

    actual_sha256 = hashlib.sha256(
        raw
    ).hexdigest()

    if actual_sha256 != expected_sha256:
        raise SpectralDatasetError(
            "Spectral dataset SHA-256 mismatch."
        )

    try:
        frame = pd.read_csv(
            io.BytesIO(raw),
            encoding="utf-8",
            dtype={
                "specimen_id": str,
                "original_label": str,
                "plot": str,
                "variety": str,
                "image_ids": str,
                "feature_sha256": str,
            },
        )

    except (ValueError, UnicodeError) as exc:
        raise SpectralDatasetError(
            "Spectral dataset parsing failed."
        ) from exc

    if tuple(frame.columns) != EXPECTED_COLUMNS:
        raise SpectralDatasetError(
            "Unexpected spectral dataset columns or order."
        )

    if frame.shape != (204, 213):
        raise SpectralDatasetError(
            f"Unexpected dataset shape: {frame.shape}."
        )

    if frame.isna().any().any():
        raise SpectralDatasetError(
            "Missing spectral dataset values."
        )

    string_columns = (
        "specimen_id",
        "original_label",
        "plot",
        "variety",
        "image_ids",
        "feature_sha256",
    )

    for column in string_columns:
        if frame[column].str.strip().eq("").any():
            raise SpectralDatasetError(
                f"Empty metadata value: {column}."
            )

        if (
            frame[column] != frame[column].str.strip()
        ).any():
            raise SpectralDatasetError(
                f"Unexpected surrounding whitespace: {column}."
            )

    if frame["specimen_id"].duplicated().any():
        raise SpectralDatasetError(
            "Duplicate specimen identifiers."
        )

    if frame["feature_sha256"].duplicated().any():
        raise SpectralDatasetError(
            "Duplicate feature fingerprints."
        )

    if not frame["feature_sha256"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).all():
        raise SpectralDatasetError(
            "Invalid feature fingerprints."
        )

    class_counts = (
        frame["original_label"]
        .value_counts()
        .to_dict()
    )

    if class_counts != EXPECTED_CLASS_COUNTS:
        raise SpectralDatasetError(
            "Unexpected class distribution."
        )

    group_counts = (
        frame["plot"]
        .value_counts()
        .to_dict()
    )

    if group_counts != EXPECTED_GROUP_COUNTS:
        raise SpectralDatasetError(
            "Unexpected vineyard distribution."
        )

    frame = frame.sort_values(
        "specimen_id",
        kind="stable",
    ).reset_index(drop=True)

    try:
        features = frame[
            list(SPECTRAL_COLUMNS)
        ].to_numpy(dtype=np.float64)

        image_counts = frame[
            "image_count"
        ].to_numpy(dtype=np.float64)

        observations = frame[
            "spectral_observations"
        ].to_numpy(dtype=np.float64)

        spectral_std = frame[
            "mean_spectral_std"
        ].to_numpy(dtype=np.float64)

    except (ValueError, TypeError) as exc:
        raise SpectralDatasetError(
            "Invalid numerical dataset values."
        ) from exc

    if not np.isfinite(features).all():
        raise SpectralDatasetError(
            "Non-finite spectral features."
        )

    if len(np.unique(features, axis=0)) != len(frame):
        raise SpectralDatasetError(
            "Duplicate spectral feature vectors."
        )

    for values in (image_counts, observations):

        if (
            not np.isfinite(values).all()
            or np.any(values < 1)
            or np.any(values != np.floor(values))
        ):
            raise SpectralDatasetError(
                "Invalid observation or image counts."
            )

    if (
        not np.isfinite(spectral_std).all()
        or np.any(spectral_std < 0)
    ):
        raise SpectralDatasetError(
            "Invalid spectral standard deviations."
        )

    all_images = set()
    specimen_images = []

    for value, count in zip(
        frame["image_ids"],
        image_counts,
    ):

        images = tuple(value.split("|"))

        if any(
            not image
            or image != image.strip()
            for image in images
        ):
            raise SpectralDatasetError(
                "Invalid image identifier."
            )

        if (
            len(images) != int(count)
            or len(images) != len(set(images))
        ):
            raise SpectralDatasetError(
                "Image count or uniqueness mismatch."
            )

        if all_images.intersection(images):
            raise SpectralDatasetError(
                "Image shared by multiple specimens."
            )

        all_images.update(images)
        specimen_images.append(images)

    if len(all_images) != 205:
        raise SpectralDatasetError(
            "Unexpected total unique image count."
        )

    labels = tuple(
        frame["original_label"].tolist()
    )

    groups = tuple(
        frame["plot"].tolist()
    )

    targets = [
        LABEL_TO_ID[label]
        for label in labels
    ]

    for group in EXPECTED_GROUP_COUNTS:

        group_labels = {
            label
            for label, plot in zip(labels, groups)
            if plot == group
        }

        if group_labels != set(CLASS_NAMES):
            raise SpectralDatasetError(
                f"Missing classes in vineyard: {group}."
            )

    return SpectralDataset(
        features=readonly_array(
            features, np.float64
        ),
        targets=readonly_array(
            targets, np.int64
        ),
        labels=labels,
        specimen_ids=tuple(
            frame["specimen_id"].tolist()
        ),
        groups=groups,
        varieties=tuple(
            frame["variety"].tolist()
        ),
        image_ids=tuple(specimen_images),
        feature_fingerprints=tuple(
            frame["feature_sha256"].tolist()
        ),
        dataset_sha256=actual_sha256,
    )


def validate_grouped_split(
    dataset: SpectralDataset,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> None:

    train = np.asarray(train_indices)
    test = np.asarray(test_indices)

    for indices in (train, test):

        if (
            indices.ndim != 1
            or indices.size == 0
            or indices.dtype.kind not in "iu"
        ):
            raise SpectralDatasetError(
                "Invalid split indices."
            )

        if (
            np.any(indices < 0)
            or np.any(indices >= dataset.sample_count)
            or len(np.unique(indices)) != len(indices)
        ):
            raise SpectralDatasetError(
                "Invalid or repeated split indices."
            )

    train_set = set(train.tolist())
    test_set = set(test.tolist())

    if train_set & test_set:
        raise SpectralDatasetError(
            "Sample index overlap detected."
        )

    train_groups = {
        dataset.groups[i] for i in train
    }

    test_groups = {
        dataset.groups[i] for i in test
    }

    if train_groups & test_groups:
        raise SpectralDatasetError(
            "Vineyard overlap detected."
        )

    train_specimens = {
        dataset.specimen_ids[i] for i in train
    }

    test_specimens = {
        dataset.specimen_ids[i] for i in test
    }

    if train_specimens & test_specimens:
        raise SpectralDatasetError(
            "Specimen overlap detected."
        )

    train_images = {
        image
        for i in train
        for image in dataset.image_ids[i]
    }

    test_images = {
        image
        for i in test
        for image in dataset.image_ids[i]
    }

    if train_images & test_images:
        raise SpectralDatasetError(
            "Image overlap detected."
        )

    expected = set(range(len(CLASS_NAMES)))

    if set(dataset.targets[train]) != expected:
        raise SpectralDatasetError(
            "Missing training class."
        )

    if set(dataset.targets[test]) != expected:
        raise SpectralDatasetError(
            "Missing evaluation class."
        )


def build_nested_grouped_folds(
    dataset: SpectralDataset,
) -> tuple[NestedGroupedFold, ...]:

    groups = np.asarray(dataset.groups)

    outer_cv = LeaveOneGroupOut()

    result = []
    outer_coverage = np.zeros(
        dataset.sample_count,
        dtype=np.int64,
    )

    for fold, (train, test) in enumerate(
        outer_cv.split(
            dataset.features,
            dataset.targets,
            groups,
        ),
        start=1,
    ):

        validate_grouped_split(
            dataset, train, test
        )

        outer_coverage[test] += 1

        outer = GroupedFold(
            fold=fold,
            held_out_group=str(groups[test[0]]),
            train_indices=readonly_array(
                train, np.int64
            ),
            test_indices=readonly_array(
                test, np.int64
            ),
        )

        inner_cv = LeaveOneGroupOut()
        inner_folds = []

        inner_coverage = np.zeros(
            dataset.sample_count,
            dtype=np.int64,
        )

        for inner_number, (
            relative_train,
            relative_test,
        ) in enumerate(
            inner_cv.split(
                dataset.features[train],
                dataset.targets[train],
                groups[train],
            ),
            start=1,
        ):

            inner_train = train[relative_train]
            inner_test = train[relative_test]

            validate_grouped_split(
                dataset,
                inner_train,
                inner_test,
            )

            if (
                set(inner_train) | set(inner_test)
            ) != set(train):
                raise SpectralDatasetError(
                    "Incomplete inner split."
                )

            inner_coverage[inner_test] += 1

            inner_folds.append(
                GroupedFold(
                    fold=inner_number,
                    held_out_group=str(
                        groups[inner_test[0]]
                    ),
                    train_indices=readonly_array(
                        inner_train, np.int64
                    ),
                    test_indices=readonly_array(
                        inner_test, np.int64
                    ),
                )
            )

        if len(inner_folds) != 4:
            raise SpectralDatasetError(
                "Expected four inner vineyard folds."
            )

        if (
            not np.all(inner_coverage[train] == 1)
            or np.any(inner_coverage[test] != 0)
        ):
            raise SpectralDatasetError(
                "Invalid inner validation coverage."
            )

        result.append(
            NestedGroupedFold(
                outer=outer,
                inner=tuple(inner_folds),
            )
        )

    if (
        len(result) != 5
        or not np.all(outer_coverage == 1)
    ):
        raise SpectralDatasetError(
            "Invalid outer evaluation coverage."
        )

    return tuple(result)
