from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from src.data.ingestion.grouping import (
    GroupingError,
    audit_biological_groups,
    create_plant_level_splits,
)


def validate_split_configuration(
    records: Sequence[Mapping[str, object]],
    *,
    n_splits: int = 5,
) -> dict:
    audit = audit_biological_groups(
        records,
        plant_id_key="plant_id",
        label_key="label",
        dataset_key="dataset_id",
        n_splits=n_splits,
        min_plants_per_class=5,
    )
    return {
        "can_perform_grouped_split": audit.can_perform_grouped_split,
        "unique_plant_count": audit.unique_plant_count,
        "class_plant_counts": audit.class_plant_counts,
        "blocking_reasons": audit.blocking_reasons,
        "warnings": audit.warnings,
    }


def build_grouped_splits(
    records: Sequence[Mapping[str, object]],
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[list[int], list[int]]]:
    folds = create_plant_level_splits(
        records,
        plant_id_key="plant_id",
        label_key="label",
        dataset_key="dataset_id",
        n_splits=n_splits,
        stratify=True,
        random_state=random_state,
        require_all_classes_per_fold=True,
    )
    fingerprint_keys = ("content_sha256", "array_sha256", "fingerprint")
    for fold_index, (train_idx, test_idx) in enumerate(folds):
        for key in fingerprint_keys:
            if key not in records[0]:
                continue
            train_fingerprints = {
                str(records[index][key])
                for index in train_idx
                if records[index].get(key) not in (None, "")
            }
            test_fingerprints = {
                str(records[index][key])
                for index in test_idx
                if records[index].get(key) not in (None, "")
            }
            overlap = sorted(train_fingerprints & test_fingerprints)
            if overlap:
                raise GroupingError(
                    f"Duplicate-content leakage detected in fold {fold_index}: "
                    f"{len(overlap)} fingerprint(s) appear on both sides."
                )
    return folds
