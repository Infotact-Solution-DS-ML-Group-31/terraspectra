from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

import pandas as pd


class DatasetManifestError(ValueError):
    """Raised when a dataset manifest cannot support a supervised experiment."""


@dataclass(frozen=True)
class MLRecord:
    observation_id: str
    plant_id: str
    label: str
    dataset_id: str
    source_path: Optional[str] = None
    spectral_axis: Optional[int] = None


def build_dataset_manifest(
    records: Iterable[Mapping[str, object]],
    *,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Validate and namespace provenance fields before any feature extraction."""
    rows = []
    for index, record in enumerate(records):
        required = ("observation_id", "plant_id", "label", "dataset_id")
        missing = [key for key in required if record.get(key) in (None, "", "unknown", "nan")]
        if missing:
            raise DatasetManifestError(
                f"Record {index} is missing required fields: {', '.join(missing)}"
            )
        rows.append(
            {
                "observation_id": str(record["observation_id"]).strip(),
                "plant_id": str(record["plant_id"]).strip(),
                "label": str(record["label"]).strip(),
                "dataset_id": str(record["dataset_id"]).strip(),
                "source_path": record.get("source_path"),
                "spectral_axis": record.get("spectral_axis"),
            }
        )

    if not rows:
        raise DatasetManifestError("No dataset records were provided.")

    frame = pd.DataFrame(rows)
    if frame.duplicated(subset=["dataset_id", "observation_id"]).any():
        raise DatasetManifestError("Observation identifiers must be unique within each dataset.")
    conflicting_labels = frame.groupby(["dataset_id", "plant_id"])["label"].nunique()
    if (conflicting_labels > 1).any():
        raise DatasetManifestError("A biological plant cannot have conflicting class labels.")

    if frame["label"].nunique() < 2:
        raise DatasetManifestError(
            "At least two documented disease classes are required for supervised classification."
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    return frame
