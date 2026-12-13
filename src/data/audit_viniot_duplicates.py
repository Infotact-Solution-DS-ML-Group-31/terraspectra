
from pathlib import Path
from collections import Counter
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

REPORT_DIR = ROOT / "data/processed/reports"

REPORT_FILE = (
    REPORT_DIR / "viniot_duplicate_audit.json"
)

DETAIL_FILE = (
    REPORT_DIR / "viniot_cross_specimen_duplicates.csv"
)

BANDS = [f"Var{i}" for i in range(9, 213)]

META = [
    "Var1",
    "Var2",
    "flavescenceDor",
    "parcelle"
]

CHUNK_SIZE = 20000

CSV_ENCODING = "cp1252"


def audit_duplicates():

    start = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("VINIoT RAW SPECTRAL DUPLICATE AUDIT")
    print("=" * 65)

    # Each spectral fingerprint maps to its first
    # observed metadata record.
    seen = {}

    duplicate_details = []

    total_rows = 0
    repeated_spectra = 0

    within_specimen_repeats = 0
    cross_specimen_repeats = 0
    cross_plot_repeats = 0
    conflicting_label_repeats = 0

    affected_specimens = set()

    repeat_counts = Counter()

    dtype_map = {
        col: "string" for col in META
    }

    dtype_map.update({
        col: np.float64 for col in BANDS
    })

    reader = pd.read_csv(
        DATASET,
        usecols=META + BANDS,
        dtype=dtype_map,
        encoding=CSV_ENCODING,
        encoding_errors="strict",
        chunksize=CHUNK_SIZE
    )

    for chunk_number, chunk in enumerate(reader, 1):

        if chunk[META].isna().any().any():
            raise ValueError("Missing grouping metadata.")

        for col in META:
            chunk[col] = chunk[col].str.strip()

        chunk["flavescenceDor"] = (
            chunk["flavescenceDor"].str.lower()
        )

        spectra = np.ascontiguousarray(
            chunk[BANDS].to_numpy(),
            dtype="<f8"
        )

        if not np.isfinite(spectra).all():
            raise ValueError("Invalid spectral values.")

        # Canonicalize positive and negative zero.
        spectra[spectra == 0] = 0.0

        metadata = chunk[META].itertuples(
            index=False,
            name=None
        )

        for spectrum, record in zip(spectra, metadata):

            total_rows += 1

            image, specimen, label, plot = record

            fingerprint = hashlib.sha256(
                spectrum.tobytes()
            ).digest()

            current = (
                str(image),
                str(specimen),
                str(label),
                str(plot)
            )

            if fingerprint not in seen:

                seen[fingerprint] = current
                continue

            previous = seen[fingerprint]

            old_image, old_specimen, old_label, old_plot = (
                previous
            )

            repeated_spectra += 1
            repeat_counts[fingerprint] += 1

            same_specimen = specimen == old_specimen
            different_plot = plot != old_plot
            different_label = label != old_label

            if same_specimen:
                within_specimen_repeats += 1
            else:
                cross_specimen_repeats += 1

                affected_specimens.update([
                    str(specimen),
                    old_specimen
                ])

                duplicate_details.append({
                    "spectral_sha256": fingerprint.hex(),
                    "first_image": old_image,
                    "first_specimen": old_specimen,
                    "first_label": old_label,
                    "first_plot": old_plot,
                    "repeated_image": str(image),
                    "repeated_specimen": str(specimen),
                    "repeated_label": str(label),
                    "repeated_plot": str(plot),
                    "cross_plot": different_plot,
                    "conflicting_label": different_label
                })

            if different_plot:
                cross_plot_repeats += 1

            if different_label:
                conflicting_label_repeats += 1

        if chunk_number == 1 or chunk_number % 5 == 0:

            print(
                f"Chunk {chunk_number:3d} | "
                f"Rows: {total_rows:,} | "
                f"Repeated spectra: {repeated_spectra:,}"
            )

    if total_rows != 425847:
        raise ValueError(
            f"Unexpected source row count: {total_rows}"
        )

    if len(seen) + repeated_spectra != total_rows:
        raise ValueError("Row accounting mismatch.")

    detail_columns = [
        "spectral_sha256",
        "first_image",
        "first_specimen",
        "first_label",
        "first_plot",
        "repeated_image",
        "repeated_specimen",
        "repeated_label",
        "repeated_plot",
        "cross_plot",
        "conflicting_label"
    ]

    pd.DataFrame(
        duplicate_details,
        columns=detail_columns
    ).to_csv(
        DETAIL_FILE,
        index=False
    )

    elapsed = round(
        time.perf_counter() - start, 2
    )

    report = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "total_spectral_rows": total_rows,
        "spectral_band_count": len(BANDS),
        "unique_spectral_fingerprints": len(seen),
        "repeated_spectral_rows": repeated_spectra,
        "duplicate_fingerprint_groups": len(repeat_counts),
        "within_specimen_repeats": within_specimen_repeats,
        "cross_specimen_repeats": cross_specimen_repeats,
        "cross_plot_repeats": cross_plot_repeats,
        "conflicting_label_repeats": (
            conflicting_label_repeats
        ),
        "affected_specimen_count": len(
            affected_specimens
        ),
        "affected_specimens": sorted(
            affected_specimens
        ),
        "method": (
            "SHA-256 of ordered float64 spectral values; "
            "repetitions compared against first occurrence"
        ),
        "cross_plot_duplicate_risk_detected": (
            cross_plot_repeats > 0
        ),
        "near_duplicate_audit_completed": False,
        "public_inference_eligible": False,
        "runtime_seconds": elapsed
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("DUPLICATE AUDIT RESULTS")
    print("=" * 65)

    for key, value in report.items():

        if key != "affected_specimens":
            print(f"{key}: {value}")

    print("\nGenerated reports:")
    print(REPORT_FILE.relative_to(ROOT))
    print(DETAIL_FILE.relative_to(ROOT))


if __name__ == "__main__":
    audit_duplicates()
