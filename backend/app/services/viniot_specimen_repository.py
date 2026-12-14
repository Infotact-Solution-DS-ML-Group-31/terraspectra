
"""Verified local VINIoT specimen feature repository."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import hashlib
import re

import numpy as np
import pandas as pd

from backend.app.schemas.experimental import (
    ExperimentalDatasetStatus,
    ExperimentalSpecimenSummary,
)


ROOT = Path(__file__).resolve().parents[3]


FEATURE_FILE = (
    ROOT
    / "data/processed/features"
    / "viniot_specimen_features.csv"
)


EXPECTED_FEATURE_SHA256 = (
    "77dd1a08fff84ba42c96349d9db24cae7"
    "fde673fbbe38b1ab43d3abfdd336611"
)


EXPECTED_SPECIMENS = 204

EXPECTED_FEATURE_COUNT = 204

MAX_FEATURE_FILE_BYTES = 4 * 1024 * 1024


EXPECTED_CLASS_COUNTS = {
    "non": 80,
    "oui": 80,
    "sain": 44,
}


EXPECTED_PLOTS = {
    "Couffouleux",
    "DEVT",
    "LISLE SUR TARN",
    "Rabastens",
    "Terral",
}


METADATA_COLUMNS = [
    "specimen_id",
    "original_label",
    "plot",
    "variety",
    "image_count",
    "image_ids",
    "spectral_observations",
    "mean_spectral_std",
]


SPECTRAL_COLUMNS = [
    f"Var{i}"
    for i in range(9, 213)
]


EXPECTED_COLUMNS = (
    METADATA_COLUMNS
    + SPECTRAL_COLUMNS
    + ["feature_sha256"]
)


SHA256_RE = re.compile(
    r"^[a-f0-9]{64}$"
)


class SpecimenRepositoryError(ValueError):

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 503,
    ):

        super().__init__(message)

        self.code = code

        self.status_code = status_code


@dataclass(frozen=True)
class VerifiedSpecimen:

    summary: ExperimentalSpecimenSummary

    spectrum: np.ndarray

    feature_sha256: str

    dataset_sha256: str


class VINIoTSpecimenRepository:

    def __init__(
        self,
        feature_path: Path = FEATURE_FILE,
        *,
        expected_sha256: str = EXPECTED_FEATURE_SHA256,
    ):

        if not SHA256_RE.fullmatch(
            expected_sha256
        ):

            raise ValueError(
                "Invalid expected dataset checksum."
            )

        self.feature_path = Path(
            feature_path
        )

        self.expected_sha256 = (
            expected_sha256
        )

    def _read_verified_bytes(
        self,
    ) -> tuple[bytes, str]:

        path = self.feature_path

        if path.is_symlink():

            raise SpecimenRepositoryError(
                "unsafe_feature_file",
                "Symbolic-link feature files are not permitted.",
            )

        if not path.is_file():

            raise SpecimenRepositoryError(
                "feature_dataset_unavailable",
                "The verified local VINIoT feature dataset "
                "is not installed.",
            )

        try:

            with path.open("rb") as handle:

                raw = handle.read(
                    MAX_FEATURE_FILE_BYTES + 1
                )

        except OSError as exc:

            raise SpecimenRepositoryError(
                "feature_dataset_unavailable",
                "The local feature dataset could not be read.",
            ) from exc

        if (
            len(raw) == 0
            or len(raw) > MAX_FEATURE_FILE_BYTES
        ):

            raise SpecimenRepositoryError(
                "invalid_feature_file_size",
                "The feature dataset exceeds supported size limits "
                "or is empty.",
            )

        actual_sha256 = hashlib.sha256(
            raw
        ).hexdigest()

        if (
            actual_sha256
            != self.expected_sha256
        ):

            raise SpecimenRepositoryError(
                "feature_checksum_mismatch",
                "The local feature dataset differs from "
                "the verified training feature dataset.",
            )

        return raw, actual_sha256

    def _validate_dataframe(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        if df.shape != (204, 213):

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Unexpected VINIoT feature dataset dimensions.",
            )

        if df.columns.tolist() != EXPECTED_COLUMNS:

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Unexpected feature columns or column ordering.",
            )

        if df.isna().any().any():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "The feature dataset contains missing values.",
            )

        for column in [
            "specimen_id",
            "original_label",
            "plot",
            "variety",
            "image_ids",
            "feature_sha256",
        ]:

            values = df[column].astype(str)

            if values.str.strip().eq("").any():

                raise SpecimenRepositoryError(
                    "invalid_feature_dataset",
                    "The feature dataset contains empty metadata.",
                )

            if values.ne(values.str.strip()).any():

                raise SpecimenRepositoryError(
                    "invalid_feature_dataset",
                    "The feature dataset contains invalid "
                    "metadata whitespace.",
                )

        specimen_ids = df["specimen_id"].astype(str)

        if specimen_ids.duplicated().any():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Duplicate specimen identifiers detected.",
            )

        for value in specimen_ids:

            if (
                len(value) > 128
                or any(
                    token in value
                    for token in [
                        "/", "\\", "..", "\x00",
                    ]
                )
                or any(
                    ord(character) < 32
                    for character in value
                )
            ):

                raise SpecimenRepositoryError(
                    "invalid_feature_dataset",
                    "Invalid specimen identifier detected.",
                )

        class_counts = (
            df["original_label"]
            .value_counts()
            .to_dict()
        )

        if class_counts != EXPECTED_CLASS_COUNTS:

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Unexpected VINIoT class distribution.",
            )

        if set(df["plot"]) != EXPECTED_PLOTS:

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Unexpected vineyard groups.",
            )

        for column in [
            "image_count",
            "spectral_observations",
        ]:

            try:

                values = pd.to_numeric(
                    df[column],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                )

            except (
                ValueError,
                TypeError,
                OverflowError,
            ) as exc:

                raise SpecimenRepositoryError(
                    "invalid_feature_dataset",
                    "Invalid specimen observation counts.",
                ) from exc

            if (
                not np.isfinite(values).all()
                or np.any(values < 1)
                or np.any(values != np.floor(values))
                or np.any(values > 425847)
            ):

                raise SpecimenRepositoryError(
                    "invalid_feature_dataset",
                    "Specimen observation counts are invalid.",
                )

        try:

            features = df[
                SPECTRAL_COLUMNS
            ].to_numpy(
                dtype=np.float64
            )

            spectral_std = df[
                "mean_spectral_std"
            ].to_numpy(
                dtype=np.float64
            )

        except (
            ValueError,
            TypeError,
            OverflowError,
        ) as exc:

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Spectral measurements are not numeric.",
            ) from exc

        if features.shape != (
            EXPECTED_SPECIMENS,
            EXPECTED_FEATURE_COUNT,
        ):

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Unexpected spectral feature matrix.",
            )

        if not np.isfinite(features).all():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Nonfinite spectral measurements detected.",
            )

        if (
            not np.isfinite(spectral_std).all()
            or np.any(spectral_std < 0)
        ):

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Invalid spectral variability metadata.",
            )

        if pd.DataFrame(features).duplicated().any():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Duplicate spectral feature vectors detected.",
            )

        hashes = df[
            "feature_sha256"
        ].astype(str)

        if not hashes.map(
            lambda value: bool(
                SHA256_RE.fullmatch(value)
            )
        ).all():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Invalid specimen feature fingerprints.",
            )

        if hashes.duplicated().any():

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "Duplicate specimen feature fingerprints.",
            )

        return df.sort_values(
            "specimen_id"
        ).reset_index(drop=True)

    def _load_verified_dataset(
        self,
    ) -> tuple[pd.DataFrame, str]:

        raw, checksum = (
            self._read_verified_bytes()
        )

        try:

            df = pd.read_csv(
                BytesIO(raw),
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

        except (
            UnicodeError,
            ValueError,
            pd.errors.ParserError,
        ) as exc:

            raise SpecimenRepositoryError(
                "invalid_feature_dataset",
                "The verified feature CSV could not be parsed.",
            ) from exc

        return (
            self._validate_dataframe(df),
            checksum,
        )

    @staticmethod
    def _summary_from_row(
        row,
    ) -> ExperimentalSpecimenSummary:

        return ExperimentalSpecimenSummary(
            specimen_id=str(
                row["specimen_id"]
            ),

            original_label=str(
                row["original_label"]
            ),

            plot=str(
                row["plot"]
            ),

            variety=str(
                row["variety"]
            ),

            image_count=int(
                row["image_count"]
            ),

            spectral_observations=int(
                row["spectral_observations"]
            ),
        )

    def status(
        self,
    ) -> ExperimentalDatasetStatus:

        try:

            df, checksum = (
                self._load_verified_dataset()
            )

        except SpecimenRepositoryError as exc:

            return ExperimentalDatasetStatus(
                available=False,

                integrity_verified=False,

                message=str(exc),
            )

        return ExperimentalDatasetStatus(
            available=True,

            integrity_verified=True,

            feature_sha256=checksum,

            specimen_count=len(df),

            class_counts=(
                df["original_label"]
                .value_counts()
                .to_dict()
            ),

            message=(
                "Local VINIoT training specimen features "
                "passed integrity verification. "
                "Experimental replay only; not independent "
                "scientific evaluation."
            ),
        )

    def list_specimens(
        self,
    ) -> list[ExperimentalSpecimenSummary]:

        df, _ = (
            self._load_verified_dataset()
        )

        return [
            self._summary_from_row(row)
            for _, row in df.iterrows()
        ]

    def get_specimen(
        self,
        specimen_id: str,
    ) -> VerifiedSpecimen:

        df, checksum = (
            self._load_verified_dataset()
        )

        matches = df.loc[
            df["specimen_id"] == specimen_id
        ]

        if len(matches) != 1:

            raise SpecimenRepositoryError(
                "specimen_not_found",
                "The requested VINIoT specimen was not found.",
                404,
            )

        row = matches.iloc[0]

        spectrum = row[
            SPECTRAL_COLUMNS
        ].to_numpy(
            dtype=np.float64,
            copy=True,
        )

        spectrum.setflags(
            write=False
        )

        return VerifiedSpecimen(
            summary=self._summary_from_row(
                row
            ),

            spectrum=spectrum,

            feature_sha256=str(
                row["feature_sha256"]
            ),

            dataset_sha256=checksum,
        )


viniot_specimen_repository = (
    VINIoTSpecimenRepository()
)
