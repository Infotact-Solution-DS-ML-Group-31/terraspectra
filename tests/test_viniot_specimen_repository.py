
import hashlib

import numpy as np
import pandas as pd
import pytest

from backend.app.services.viniot_specimen_repository import (
    VINIoTSpecimenRepository,
    SpecimenRepositoryError,
    EXPECTED_COLUMNS,
    EXPECTED_CLASS_COUNTS,
    SPECTRAL_COLUMNS,
    MAX_FEATURE_FILE_BYTES,
)


def build_dataframe():

    rng = np.random.default_rng(42)

    features = rng.normal(
        0.5,
        0.15,
        size=(204, 204),
    )

    labels = (
        ["non"] * 80
        + ["oui"] * 80
        + ["sain"] * 44
    )

    plots = [
        "Couffouleux",
        "DEVT",
        "LISLE SUR TARN",
        "Rabastens",
        "Terral",
    ]

    rows = []

    for index in range(204):

        spectrum = features[index]

        row = {
            "specimen_id": f"specimen-{index:03d}",

            "original_label": labels[index],

            "plot": plots[index % 5],

            "variety": "software-fixture",

            "image_count": 1,

            "image_ids": f"image-{index:03d}",

            "spectral_observations": 100,

            "mean_spectral_std": 0.05,
        }

        row.update({
            band: float(value)
            for band, value in zip(
                SPECTRAL_COLUMNS,
                spectrum,
            )
        })

        row["feature_sha256"] = (
            hashlib.sha256(
                spectrum.astype(
                    "<f8"
                ).tobytes()
            ).hexdigest()
        )

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=EXPECTED_COLUMNS,
    )


def repository_from_dataframe(
    tmp_path,
    df,
):

    path = tmp_path / "features.csv"

    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    repository = VINIoTSpecimenRepository(
        path,
        expected_sha256=checksum,
    )

    return repository, path


@pytest.fixture
def repository_fixture(tmp_path):

    return repository_from_dataframe(
        tmp_path,
        build_dataframe(),
    )


def test_verified_dataset_status(
    repository_fixture,
):

    repository, _ = repository_fixture

    status = repository.status()

    assert status.available is True

    assert status.integrity_verified is True

    assert status.specimen_count == 204

    assert status.spectral_features == 204

    assert status.class_counts == (
        EXPECTED_CLASS_COUNTS
    )

    assert status.public_inference_enabled is False


def test_list_verified_specimens(
    repository_fixture,
):

    repository, _ = repository_fixture

    specimens = repository.list_specimens()

    assert len(specimens) == 204

    assert specimens[0].specimen_id == (
        "specimen-000"
    )

    assert specimens[-1].specimen_id == (
        "specimen-203"
    )

    assert all(
        specimen.included_in_final_training
        for specimen in specimens
    )


def test_get_verified_specimen(
    repository_fixture,
):

    repository, _ = repository_fixture

    specimen = repository.get_specimen(
        "specimen-000"
    )

    assert specimen.summary.specimen_id == (
        "specimen-000"
    )

    assert specimen.summary.original_label == "non"

    assert specimen.spectrum.shape == (204,)

    assert specimen.spectrum.dtype == np.float64

    assert np.isfinite(
        specimen.spectrum
    ).all()

    assert len(
        specimen.feature_sha256
    ) == 64

    assert specimen.dataset_sha256 == (
        repository.expected_sha256
    )


def test_spectrum_is_read_only(
    repository_fixture,
):

    repository, _ = repository_fixture

    specimen = repository.get_specimen(
        "specimen-000"
    )

    with pytest.raises(ValueError):

        specimen.spectrum[0] = 123.0


def test_unknown_specimen_rejected(
    repository_fixture,
):

    repository, _ = repository_fixture

    with pytest.raises(
        SpecimenRepositoryError
    ) as error:

        repository.get_specimen(
            "does-not-exist"
        )

    assert error.value.code == (
        "specimen_not_found"
    )

    assert error.value.status_code == 404


def test_missing_dataset_graceful_status(
    tmp_path,
):

    repository = VINIoTSpecimenRepository(
        tmp_path / "missing.csv"
    )

    status = repository.status()

    assert status.available is False

    assert status.integrity_verified is False

    assert status.specimen_count == 0


def test_missing_dataset_rejects_listing(
    tmp_path,
):

    repository = VINIoTSpecimenRepository(
        tmp_path / "missing.csv"
    )

    with pytest.raises(
        SpecimenRepositoryError
    ) as error:

        repository.list_specimens()

    assert error.value.code == (
        "feature_dataset_unavailable"
    )


def test_modified_dataset_rejected(
    repository_fixture,
):

    repository, path = repository_fixture

    with path.open("ab") as handle:

        handle.write(b"\n")

    with pytest.raises(
        SpecimenRepositoryError
    ) as error:

        repository.get_specimen(
            "specimen-000"
        )

    assert error.value.code == (
        "feature_checksum_mismatch"
    )


def test_modified_dataset_status_unavailable(
    repository_fixture,
):

    repository, path = repository_fixture

    path.write_bytes(b"modified")

    status = repository.status()

    assert status.available is False

    assert status.integrity_verified is False


def test_incorrect_column_order_rejected(
    tmp_path,
):

    df = build_dataframe()

    columns = df.columns.tolist()

    columns[8], columns[9] = (
        columns[9],
        columns[8],
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df[columns],
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_incorrect_dataset_shape_rejected(
    tmp_path,
):

    df = build_dataframe().iloc[:-1]

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_duplicate_specimen_id_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[1, "specimen_id"] = (
        df.loc[0, "specimen_id"]
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_duplicate_feature_vector_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[1, SPECTRAL_COLUMNS] = (
        df.loc[0, SPECTRAL_COLUMNS]
        .to_numpy()
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_duplicate_feature_hash_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[1, "feature_sha256"] = (
        df.loc[0, "feature_sha256"]
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_invalid_feature_hash_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[0, "feature_sha256"] = (
        "invalid-checksum"
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_nonfinite_features_rejected(
    tmp_path,
    invalid_value,
):

    df = build_dataframe()

    df.loc[0, "Var9"] = invalid_value

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_invalid_class_distribution_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[0, "original_label"] = "sain"

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_unknown_vineyard_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[0, "plot"] = "unknown-plot"

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


@pytest.mark.parametrize(
    "column",
    [
        "image_count",
        "spectral_observations",
    ],
)
def test_invalid_observation_count_rejected(
    tmp_path,
    column,
):

    df = build_dataframe()

    df.loc[0, column] = 0

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_invalid_specimen_path_rejected(
    tmp_path,
):

    df = build_dataframe()

    df.loc[0, "specimen_id"] = (
        "../untrusted"
    )

    repository, _ = (
        repository_from_dataframe(
            tmp_path,
            df,
        )
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_oversized_feature_file_rejected(
    tmp_path,
):

    path = tmp_path / "large.csv"

    path.write_bytes(
        b"x" * (
            MAX_FEATURE_FILE_BYTES + 1
        )
    )

    repository = VINIoTSpecimenRepository(
        path
    )

    with pytest.raises(
        SpecimenRepositoryError
    ) as error:

        repository.list_specimens()

    assert error.value.code == (
        "invalid_feature_file_size"
    )


def test_empty_feature_file_rejected(
    tmp_path,
):

    path = tmp_path / "empty.csv"

    path.write_bytes(b"")

    repository = VINIoTSpecimenRepository(
        path
    )

    with pytest.raises(
        SpecimenRepositoryError
    ):

        repository.list_specimens()


def test_invalid_expected_checksum_rejected(
    tmp_path,
):

    with pytest.raises(ValueError):

        VINIoTSpecimenRepository(
            tmp_path / "features.csv",

            expected_sha256="invalid",
        )
