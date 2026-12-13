
from pathlib import Path
from collections import Counter
import csv
import json

import pandas as pd
import numpy as np


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "external"
    / "viniot_grapevine"
    / "tab_all_expended_element.csv"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "reports"
    / "viniot_initial_inspection.json"
)

SAMPLE_ROWS = 10000


def inspect_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    file_size = DATASET_PATH.stat().st_size

    print("=" * 70)
    print("VINIoT GRAPEVINE DATASET INSPECTION")
    print("=" * 70)

    print(f"\nFile: {DATASET_PATH.name}")
    print(f"File size: {file_size / 1024**2:.2f} MiB")

    # Inspect a bounded section to detect CSV delimiter.
    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        errors="strict"
    ) as file:
        sample = file.read(131072)

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        )
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    print(f"Detected delimiter: {repr(delimiter)}")

    # Read only a small sample, not the complete CSV.
    df = pd.read_csv(
        DATASET_PATH,
        sep=delimiter,
        nrows=SAMPLE_ROWS,
        encoding="utf-8-sig"
    )

    print("\nSample shape:", df.shape)

    print("\nCOLUMN NAMES")
    print("-" * 70)

    for index, column in enumerate(df.columns):
        print(f"{index + 1}. {column}")

    print("\nFIRST FIVE ROWS (FIRST 20 COLUMNS)")
    print("-" * 70)
    print(df.iloc[:5, :20].to_string(index=False))

    print("\nDATA TYPE SUMMARY")
    print("-" * 70)
    print(df.dtypes.astype(str).value_counts())

    # Identify possible wavelength columns.
    wavelength_candidates = []

    for column in df.columns:
        try:
            wavelength = float(
                str(column).strip().replace(",", ".")
            )

            if 300 <= wavelength <= 2500:
                wavelength_candidates.append(
                    {
                        "column": str(column),
                        "possible_wavelength_nm": wavelength
                    }
                )
        except ValueError:
            continue

    print("\nPOSSIBLE WAVELENGTH COLUMNS")
    print("-" * 70)
    print("Candidate count:", len(wavelength_candidates))

    if wavelength_candidates:
        wavelengths = [
            item["possible_wavelength_nm"]
            for item in wavelength_candidates
        ]

        print("Minimum candidate:", min(wavelengths))
        print("Maximum candidate:", max(wavelengths))

    # Identify potential labels and biological identifiers.
    metadata_keywords = [
        "class",
        "label",
        "disease",
        "symptom",
        "plant",
        "leaf",
        "sample",
        "image",
        "variety",
        "date",
        "id",
        "pixel",
        "stress",
        "treatment",
        "replicate"
    ]

    metadata_candidates = [
        str(column)
        for column in df.columns
        if any(
            keyword in str(column).lower()
            for keyword in metadata_keywords
        )
    ]

    print("\nPOSSIBLE METADATA COLUMNS")
    print("-" * 70)
    print(metadata_candidates)

    metadata_summary = {}

    for column in metadata_candidates:
        series = df[column]

        counts = series.astype("string").fillna(
            "<missing>"
        ).value_counts().head(20)

        metadata_summary[column] = {
            "sample_unique_values": int(
                series.nunique(dropna=True)
            ),
            "sample_missing_values": int(
                series.isna().sum()
            ),
            "top_values": {
                str(key): int(value)
                for key, value in counts.items()
            }
        }

        print(f"\nColumn: {column}")
        print("Unique values:", series.nunique())
        print(counts.to_string())

    # Missing values and duplicate rows in sample.
    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]

    duplicate_rows = int(df.duplicated().sum())

    numeric = df.select_dtypes(include=[np.number])
    numeric_values = numeric.to_numpy(dtype=np.float64)

    print("\nSAMPLE QUALITY CHECKS")
    print("-" * 70)
    print("Numeric columns:", numeric.shape[1])
    print("Missing cells:", int(df.isna().sum().sum()))
    print("Duplicate rows:", duplicate_rows)
    print(
        "Infinite numeric values:",
        int(np.isinf(numeric_values).sum())
    )

    # Save initial inspection report.
    report = {
        "dataset_name": "VINIoT grapevine spectral dataset",
        "source_doi": "10.17632/b33r2dzng8.1",
        "license": "CC BY 4.0",
        "dataset_path": DATASET_PATH.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "file_size_bytes": file_size,
        "delimiter": delimiter,
        "inspection_scope": "first rows only",
        "sample_rows_inspected": len(df),
        "column_count": len(df.columns),
        "columns": [str(c) for c in df.columns],
        "dtype_summary": {
            str(key): int(value)
            for key, value in
            df.dtypes.astype(str).value_counts().items()
        },
        "possible_wavelength_column_count": len(
            wavelength_candidates
        ),
        "possible_wavelength_columns": wavelength_candidates,
        "metadata_candidates": metadata_summary,
        "missing_cells_in_sample": int(
            df.isna().sum().sum()
        ),
        "missing_values_by_column": {
            str(key): int(value)
            for key, value in missing_counts.items()
        },
        "duplicate_rows_in_sample": duplicate_rows,
        "infinite_numeric_values_in_sample": int(
            np.isinf(numeric_values).sum()
        ),
        "training_readiness": "UNKNOWN",
        "limitations": [
            "Only an initial sample has been inspected.",
            "Wavelength column interpretation is provisional.",
            "Biological group identity is not yet verified.",
            "Sample class distribution may not represent the full dataset.",
            "Disease label provenance requires verification."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("INITIAL INSPECTION COMPLETE")
    print("Report saved to:", REPORT_PATH.relative_to(PROJECT_ROOT))
    print("Training readiness: UNKNOWN")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
