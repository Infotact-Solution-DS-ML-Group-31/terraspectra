
from pathlib import Path
from collections import Counter, defaultdict
import json
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data/raw/external/viniot_grapevine"
    / "tab_all_expended_element.csv"
)

REPORT_DIR = ROOT / "data/processed/reports"

REPORT_FILE = REPORT_DIR / "viniot_full_analysis.json"

INVENTORY_FILE = REPORT_DIR / "viniot_sample_inventory.csv"

IMAGE_INVENTORY = REPORT_DIR / "viniot_image_inventory.csv"

CHUNK_SIZE = 20000

CSV_ENCODING = "cp1252"

METADATA_COLUMNS = [
    "Var1",
    "Var2",
    "flavescenceDor",
    "parcelle",
    "cepage",
    "chL",
    "flav",
    "nbi"
]

SPECTRAL_COLUMNS = [
    f"Var{i}" for i in range(9, 213)
]

REQUIRED_COLUMNS = (
    METADATA_COLUMNS + SPECTRAL_COLUMNS
)

GROUP_COLUMNS = [
    "Var1",
    "Var2",
    "flavescenceDor",
    "parcelle",
    "cepage"
]


def counter_to_dict(counter):
    return {
        str(key): int(value)
        for key, value in counter.items()
    }


def analyze_dataset():
    start = time.perf_counter()

    if not DATASET.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {DATASET}"
        )

    header = pd.read_csv(DATASET, nrows=0, encoding=CSV_ENCODING)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in header.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("=" * 70)
    print("VINIoT FULL DATASET ANALYSIS")
    print("=" * 70)

    print("Spectral candidate columns:", len(SPECTRAL_COLUMNS))
    print("Chunk size:", CHUNK_SIZE)
    print("File size:", DATASET.stat().st_size)

    total_rows = 0
    valid_spectral_rows = 0
    invalid_spectral_rows = 0
    missing_spectral_cells = 0
    infinite_spectral_cells = 0

    negative_values = 0
    values_above_one = 0
    finite_values = 0

    spectral_minimum = float("inf")
    spectral_maximum = float("-inf")

    class_counts = Counter()
    image_counts = Counter()
    specimen_counts = Counter()
    plot_counts = Counter()
    variety_counts = Counter()

    missing_metadata = Counter()

    image_labels = defaultdict(set)
    specimen_labels = defaultdict(set)

    specimen_images = defaultdict(set)
    specimen_plots = defaultdict(set)

    image_specimens = defaultdict(set)

    group_counts = Counter()

    label_plot_counts = Counter()
    label_variety_counts = Counter()

    dates = Counter()

    dtype_map = {
        col: "string"
        for col in GROUP_COLUMNS
    }

    dtype_map.update({
        col: np.float64
        for col in SPECTRAL_COLUMNS
    })

    reader = pd.read_csv(
        DATASET,
        usecols=REQUIRED_COLUMNS,
        dtype=dtype_map,
        chunksize=CHUNK_SIZE,
        encoding=CSV_ENCODING,
        encoding_errors="strict"
        )

    for chunk_number, chunk in enumerate(reader, 1):

        total_rows += len(chunk)

        # Record metadata missingness before replacing
        # missing values for reporting.
        for column in METADATA_COLUMNS:
            missing_metadata[column] += int(
                chunk[column].isna().sum()
            )

        for column in GROUP_COLUMNS:
            chunk[column] = (
                chunk[column]
                .str.strip()
                .replace("", pd.NA)
                .fillna("<missing>")
            )

        chunk["flavescenceDor"] = (
            chunk["flavescenceDor"].str.lower()
        )

        # Count observations by metadata attributes.
        class_counts.update(
            chunk["flavescenceDor"].tolist()
        )

        image_counts.update(
            chunk["Var1"].tolist()
        )

        specimen_counts.update(
            chunk["Var2"].tolist()
        )

        plot_counts.update(
            chunk["parcelle"].tolist()
        )

        variety_counts.update(
            chunk["cepage"].tolist()
        )

        # Inspect potential acquisition dates.
        extracted_dates = chunk["Var1"].str.extract(
            r"(\d{4}-\d{2}-\d{2})",
            expand=False
        )

        dates.update(
            extracted_dates.dropna().tolist()
        )

        # Spectral quality analysis.
        spectra = chunk[SPECTRAL_COLUMNS].to_numpy(
            dtype=np.float64
        )

        finite_mask = np.isfinite(spectra)

        row_validity = finite_mask.all(axis=1)

        valid_spectral_rows += int(
            row_validity.sum()
        )

        invalid_spectral_rows += int(
            (~row_validity).sum()
        )

        missing_spectral_cells += int(
            np.isnan(spectra).sum()
        )

        infinite_spectral_cells += int(
            np.isinf(spectra).sum()
        )

        finite_spectra = spectra[finite_mask]

        if finite_spectra.size:

            finite_values += int(
                finite_spectra.size
            )

            spectral_minimum = min(
                spectral_minimum,
                float(finite_spectra.min())
            )

            spectral_maximum = max(
                spectral_maximum,
                float(finite_spectra.max())
            )

            negative_values += int(
                (finite_spectra < 0).sum()
            )

            values_above_one += int(
                (finite_spectra > 1).sum()
            )

        # Group-level counts.
        grouped = chunk.groupby(
            GROUP_COLUMNS,
            dropna=False
        ).size()

        for group_key, count in grouped.items():

            image_id, specimen_id, label, plot, variety = (
                str(value) for value in group_key
            )

            count = int(count)

            group_counts[
                (
                    image_id,
                    specimen_id,
                    label,
                    plot,
                    variety
                )
            ] += count

            image_labels[image_id].add(label)

            specimen_labels[specimen_id].add(label)

            specimen_images[specimen_id].add(
                image_id
            )

            specimen_plots[specimen_id].add(plot)

            image_specimens[image_id].add(
                specimen_id
            )

            label_plot_counts[(label, plot)] += count

            label_variety_counts[(label, variety)] += count

        if chunk_number == 1 or chunk_number % 10 == 0:
            print(
                f"Chunk {chunk_number:4d} | "
                f"Rows: {total_rows:,} | "
                f"Images: {len(image_counts):,} | "
                f"Specimen IDs: {len(specimen_counts):,}"
            )

    # Identify metadata inconsistencies.

    mixed_label_images = {
        key: sorted(values)
        for key, values in image_labels.items()
        if len(values) > 1
    }

    mixed_label_specimens = {
        key: sorted(values)
        for key, values in specimen_labels.items()
        if len(values) > 1
    }

    multi_image_specimens = {
        key: sorted(values)
        for key, values in specimen_images.items()
        if len(values) > 1
    }

    multi_plot_specimens = {
        key: sorted(values)
        for key, values in specimen_plots.items()
        if len(values) > 1
    }

    multi_specimen_images = {
        key: sorted(values)
        for key, values in image_specimens.items()
        if len(values) > 1
    }

    # Count image and specimen identifiers by label.
    class_image_ids = defaultdict(set)

    class_specimen_ids = defaultdict(set)

    class_plot_ids = defaultdict(set)

    class_varieties = defaultdict(set)

    inventory_rows = []

    for group_key, count in sorted(group_counts.items()):

        image_id, specimen_id, label, plot, variety = (
            group_key
        )

        class_image_ids[label].add(image_id)
        class_specimen_ids[label].add(specimen_id)
        class_plot_ids[label].add(plot)
        class_varieties[label].add(variety)

        inventory_rows.append({
            "image_id": image_id,
            "candidate_specimen_id": specimen_id,
            "original_label": label,
            "plot": plot,
            "variety": variety,
            "spectral_observations": int(count),
            "biological_identity_verified": False
        })

    inventory = pd.DataFrame(inventory_rows)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    inventory.to_csv(
        INVENTORY_FILE,
        index=False
    )

    image_rows = []

    for image_id, count in sorted(image_counts.items()):

        image_rows.append({
            "image_id": image_id,
            "spectral_observations": int(count),
            "candidate_specimen_ids": "|".join(
                sorted(image_specimens[image_id])
            ),
            "original_labels": "|".join(
                sorted(image_labels[image_id])
            )
        })

    pd.DataFrame(image_rows).to_csv(
        IMAGE_INVENTORY,
        index=False
    )

    class_summary = {}

    for label in sorted(class_counts):

        class_summary[label] = {
            "spectral_observations": int(
                class_counts[label]
            ),
            "unique_image_ids": len(
                class_image_ids[label] - {"<missing>"}
            ),
            "unique_candidate_specimen_ids": len(
                class_specimen_ids[label] - {"<missing>"}
            ),
            "plots": sorted(class_plot_ids[label]),
            "varieties": sorted(
                class_varieties[label]
            )
        }

    plot_distribution = [
        {
            "label": label,
            "plot": plot,
            "spectral_observations": int(count)
        }
        for (label, plot), count
        in sorted(label_plot_counts.items())
    ]

    variety_distribution = [
        {
            "label": label,
            "variety": variety,
            "spectral_observations": int(count)
        }
        for (label, variety), count
        in sorted(label_variety_counts.items())
    ]

    elapsed = time.perf_counter() - start

    report = {
        "dataset": "VINIoT grapevine spectral dataset",
        "source_doi": "10.17632/b33r2dzng8.1",
        "file_encoding": CSV_ENCODING,
        "file_size_bytes": DATASET.stat().st_size,
        "total_rows": total_rows,
        "total_columns": len(header.columns),
        "candidate_spectral_band_count": len(
            SPECTRAL_COLUMNS
        ),
        "spectral_columns": SPECTRAL_COLUMNS,
        "wavelength_vector_verified": False,
        "measurement_units_verified": False,
        "calibration_verified": False,
        "valid_spectral_rows": valid_spectral_rows,
        "invalid_spectral_rows": invalid_spectral_rows,
        "missing_spectral_cells": missing_spectral_cells,
        "infinite_spectral_cells": infinite_spectral_cells,
        "spectral_minimum": (
            spectral_minimum if finite_values else None
        ),
        "spectral_maximum": (
            spectral_maximum if finite_values else None
        ),
        "finite_spectral_values": finite_values,
        "negative_spectral_values": negative_values,
        "spectral_values_above_one": values_above_one,
        "missing_metadata": counter_to_dict(
            missing_metadata
        ),
        "class_distribution": class_summary,
        "unique_image_ids": len(
            set(image_counts) - {"<missing>"}
        ),
        "unique_candidate_specimen_ids": len(
            set(specimen_counts) - {"<missing>"}
        ),
        "unique_plots": len(
            set(plot_counts) - {"<missing>"}
        ),
        "unique_varieties": len(
            set(variety_counts) - {"<missing>"}
        ),
        "candidate_acquisition_dates": counter_to_dict(
            dates
        ),
        "image_label_conflicts": mixed_label_images,
        "specimen_label_conflicts": mixed_label_specimens,
        "specimens_with_multiple_images": (
            multi_image_specimens
        ),
        "specimens_with_multiple_plots": (
            multi_plot_specimens
        ),
        "images_with_multiple_specimens": (
            multi_specimen_images
        ),
        "label_plot_distribution": plot_distribution,
        "label_variety_distribution": variety_distribution,
        "full_duplicate_content_audit_performed": False,
        "biological_group_identity_verified": False,
        "training_readiness": "UNKNOWN",
        "runtime_seconds": round(elapsed, 2)
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FULL DATASET ANALYSIS RESULTS")
    print("=" * 70)

    print(f"Total spectral rows: {total_rows:,}")
    print("Spectral candidates:", len(SPECTRAL_COLUMNS))
    print("Unique images:", report["unique_image_ids"])
    print(
        "Candidate specimen IDs:",
        report["unique_candidate_specimen_ids"]
    )

    print("Unique plots:", report["unique_plots"])
    print("Unique varieties:", report["unique_varieties"])

    print("\nCLASS DISTRIBUTION")

    for label, details in class_summary.items():

        print(f"\nLabel: {label}")
        print(
            "  Spectral rows:",
            details["spectral_observations"]
        )
        print(
            "  Images:",
            details["unique_image_ids"]
        )
        print(
            "  Candidate specimens:",
            details["unique_candidate_specimen_ids"]
        )
        print("  Plots:", details["plots"])
        print("  Varieties:", details["varieties"])

    print("\nSPECTRAL QUALITY")
    print("Valid rows:", valid_spectral_rows)
    print("Invalid rows:", invalid_spectral_rows)
    print("Missing cells:", missing_spectral_cells)
    print("Infinite cells:", infinite_spectral_cells)
    print("Minimum:", report["spectral_minimum"])
    print("Maximum:", report["spectral_maximum"])
    print("Negative values:", negative_values)
    print("Values above one:", values_above_one)

    print("\nGROUPING AUDIT")

    print(
        "Images with multiple labels:",
        len(mixed_label_images)
    )

    print(
        "Specimens with multiple labels:",
        len(mixed_label_specimens)
    )

    print(
        "Specimens with multiple images:",
        len(multi_image_specimens)
    )

    print(
        "Specimens across multiple plots:",
        len(multi_plot_specimens)
    )

    print(
        "Images with multiple specimens:",
        len(multi_specimen_images)
    )

    print("\nACQUISITION DATES")

    for date, count in sorted(dates.items()):
        print(date, ":", count)

    print("\nGenerated files:")

    for path in [
        REPORT_FILE,
        INVENTORY_FILE,
        IMAGE_INVENTORY
    ]:
        print(path.relative_to(ROOT))

    print(f"\nRuntime: {elapsed:.2f} seconds")
    print("Training readiness: UNKNOWN")


if __name__ == "__main__":
    analyze_dataset()
