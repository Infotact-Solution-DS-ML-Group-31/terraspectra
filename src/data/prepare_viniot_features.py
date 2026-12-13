
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data/raw/external/viniot_grapevine"
    / "tab_all_expended_element.csv"
)

FEATURE_DIR = ROOT / "data/processed/features"
REPORT_DIR = ROOT / "data/processed/reports"

FEATURE_FILE = FEATURE_DIR / "viniot_specimen_features.csv"
REPORT_FILE = REPORT_DIR / "viniot_feature_preparation.json"

CSV_ENCODING = "cp1252"
CHUNK_SIZE = 20000

BANDS = [f"Var{i}" for i in range(9, 213)]

META = [
    "Var1",
    "Var2",
    "flavescenceDor",
    "parcelle",
    "cepage"
]

EXPECTED_LABELS = {"sain", "oui", "non"}

EXPECTED_SHA256 = (
    "86908a7353423d96e770de2edd260439d"
    "d0bf103633db7a7ec0270946bb99b79"
)


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def prepare_features():
    start = time.perf_counter()

    if not DATASET.is_file():
        raise FileNotFoundError(DATASET)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("VINIoT SPECIMEN FEATURE PREPARATION")
    print("=" * 65)

    print("Verifying source dataset fingerprint...")

    source_hash = calculate_sha256(DATASET)

    if source_hash != EXPECTED_SHA256:
        raise ValueError("Source dataset checksum mismatch.")

    print("Source fingerprint verified.")

    groups = {}
    total_rows = 0

    dtype_map = {col: "string" for col in META}
    dtype_map.update({col: np.float64 for col in BANDS})

    reader = pd.read_csv(
        DATASET,
        usecols=META + BANDS,
        dtype=dtype_map,
        chunksize=CHUNK_SIZE,
        encoding=CSV_ENCODING,
        encoding_errors="strict"
    )

    for chunk_number, chunk in enumerate(reader, 1):

        for column in META:
            chunk[column] = chunk[column].str.strip()

            if (
                chunk[column].isna().any()
                or chunk[column].eq("").any()
            ):
                raise ValueError(
                    f"Missing metadata in {column}"
                )

        chunk["flavescenceDor"] = (
            chunk["flavescenceDor"].str.lower()
        )

        observed_labels = set(
            chunk["flavescenceDor"].unique()
        )

        if not observed_labels.issubset(EXPECTED_LABELS):
            raise ValueError(
                f"Unexpected labels: {observed_labels}"
            )

        total_rows += len(chunk)

        for specimen_id, sample in chunk.groupby("Var2"):

            spectra = sample[BANDS].to_numpy(
                dtype=np.float64
            )

            if not np.isfinite(spectra).all():
                raise ValueError(
                    f"Nonfinite values in {specimen_id}"
                )

            if specimen_id not in groups:
                groups[specimen_id] = {
                    "sum": np.zeros(len(BANDS)),
                    "sum_squared": np.zeros(len(BANDS)),
                    "count": 0,
                    "images": set(),
                    "labels": set(),
                    "plots": set(),
                    "varieties": set()
                }

            group = groups[specimen_id]

            group["sum"] += spectra.sum(axis=0)

            group["sum_squared"] += np.square(
                spectra
            ).sum(axis=0)

            group["count"] += len(spectra)

            group["images"].update(sample["Var1"])
            group["labels"].update(sample["flavescenceDor"])
            group["plots"].update(sample["parcelle"])
            group["varieties"].update(sample["cepage"])

        if chunk_number == 1 or chunk_number % 5 == 0:
            print(
                f"Chunk {chunk_number:3d} | "
                f"Rows {total_rows:,} | "
                f"Specimens {len(groups)}"
            )

    feature_rows = []

    for specimen_id, group in sorted(groups.items()):

        if (
            len(group["labels"]) != 1
            or len(group["plots"]) != 1
            or len(group["varieties"]) != 1
        ):
            raise ValueError(
                f"Conflicting metadata: {specimen_id}"
            )

        mean = group["sum"] / group["count"]

        variance = (
            group["sum_squared"] / group["count"]
            - np.square(mean)
        )

        std = np.sqrt(np.maximum(variance, 0))

        row = {
            "specimen_id": str(specimen_id),
            "original_label": next(iter(group["labels"])),
            "plot": next(iter(group["plots"])),
            "variety": next(iter(group["varieties"])),
            "image_count": len(group["images"]),
            "image_ids": "|".join(sorted(group["images"])),
            "spectral_observations": group["count"],
            "mean_spectral_std": float(std.mean())
        }

        for index, value in enumerate(mean):
            row[BANDS[index]] = float(value)

        # Fingerprint the mean spectrum for detecting
        # exact duplicate aggregated feature vectors.
        row["feature_sha256"] = hashlib.sha256(
            np.asarray(mean, dtype="<f8").tobytes()
        ).hexdigest()

        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)

    if features.empty:
        raise ValueError("No specimen features generated.")

    if features["spectral_observations"].sum() != total_rows:
        raise ValueError("Spectral row accounting mismatch.")

    if features["specimen_id"].duplicated().any():
        raise ValueError("Duplicate specimen identifiers.")

    duplicate_features = features[
        features["feature_sha256"].duplicated(keep=False)
    ]

    features.to_csv(
        FEATURE_FILE,
        index=False
    )

    class_counts = {
        str(key): int(value)
        for key, value in
        features["original_label"].value_counts().items()
    }

    plot_distribution = pd.crosstab(
        features["plot"],
        features["original_label"]
    )

    variety_distribution = pd.crosstab(
        features["variety"],
        features["original_label"]
    )

    report = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "source_sha256": source_hash,
        "source_spectral_rows": int(total_rows),
        "candidate_specimen_count": int(len(features)),
        "spectral_feature_count": len(BANDS),
        "spectral_columns": BANDS,
        "feature_extraction": "mean_spectrum_v1",
        "aggregation": "Mean across all rows sharing Var2",
        "class_distribution": class_counts,
        "plot_distribution": json.loads(
            plot_distribution.to_json()
        ),
        "variety_distribution": json.loads(
            variety_distribution.to_json()
        ),
        "multi_image_specimens": int(
            (features["image_count"] > 1).sum()
        ),
        "duplicate_aggregated_feature_rows": int(
            len(duplicate_features)
        ),
        "duplicate_specimen_ids": (
            duplicate_features["specimen_id"].tolist()
        ),
        "feature_file": FEATURE_FILE.relative_to(
            ROOT
        ).as_posix(),
        "wavelength_vector_verified": False,
        "biological_identity_verified": False,
        "raw_duplicate_content_audit_completed": False,
        "training_readiness": "CONDITIONAL",
        "public_inference_eligible": False,
        "runtime_seconds": round(
            time.perf_counter() - start, 2
        )
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FEATURE PREPARATION COMPLETE")
    print("=" * 65)

    print("Source rows:", total_rows)
    print("Candidate specimens:", len(features))
    print("Spectral features:", len(BANDS))
    print("Class distribution:", class_counts)

    print("\nSPECIMENS PER VINEYARD AND CLASS")
    print(plot_distribution.to_string())

    print("\nSPECIMENS PER VARIETY AND CLASS")
    print(variety_distribution.to_string())

    print("\nDuplicate aggregated spectra:")
    print(len(duplicate_features))

    print("\nSpecimens with multiple images:")
    print(
        features.loc[
            features["image_count"] > 1,
            [
                "specimen_id",
                "image_count",
                "image_ids"
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print(FEATURE_FILE.relative_to(ROOT))
    print(REPORT_FILE.relative_to(ROOT))

    print("\nTraining readiness: CONDITIONAL")


if __name__ == "__main__":
    prepare_features()
