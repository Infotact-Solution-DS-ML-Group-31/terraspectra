"""
Biological sample grouping and plant-level split validation utilities (Phase F4.2 Step 5).
Prevents pseudoreplication, cross-dataset identifier collisions, and plant-level data leakage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.data.ingestion.exceptions import GroupingError


class GroupingAuditResult(BaseModel):
    """Audit summary for biological plant grouping and split feasibility."""

    total_observations: int
    missing_plant_id_count: int
    missing_plant_id_records: List[str] = Field(default_factory=list)
    unique_plant_count: int
    class_observation_counts: Dict[str, int] = Field(default_factory=dict)
    class_plant_counts: Dict[str, int] = Field(default_factory=dict)
    imbalance_ratio: Optional[float] = None
    min_class_plant_count: int = 0
    can_perform_grouped_split: bool = False
    blocking_reasons: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "unknown", "na"}:
        return None
    return text


def _namespaced_plant_id(
    rec: Mapping[str, Any],
    *,
    plant_id_key: str,
    dataset_key: Optional[str],
) -> Optional[str]:
    pid = _clean_str(rec.get(plant_id_key))
    if pid is None:
        return None
    if dataset_key:
        ds = _clean_str(rec.get(dataset_key))
        if ds and ":" not in pid:
            return f"{ds}:{pid}"
    return pid


def audit_biological_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    plant_id_key: str = "plant_id",
    label_key: str = "label",
    obs_id_key: str = "observation_id",
    dataset_key: Optional[str] = "dataset_id",
    n_splits: int = 5,
    min_plants_per_class: int = 2,
) -> GroupingAuditResult:
    """
    Audit biological sample grouping, missing plant IDs, class imbalance, and split feasibility.
    Namespaces plant identifiers by dataset when dataset_key is present to prevent collisions.
    Never infers biological plant identity from filenames.
    """
    total = len(records)
    missing_records: List[str] = []
    obs_counts: Counter[str] = Counter()
    plant_to_labels: Dict[str, set[str]] = defaultdict(set)
    label_to_plants: Dict[str, set[str]] = defaultdict(set)

    for idx, rec in enumerate(records):
        obs_id = _clean_str(rec.get(obs_id_key)) or f"row_{idx}"
        pid = _namespaced_plant_id(rec, plant_id_key=plant_id_key, dataset_key=dataset_key)
        lbl = _clean_str(rec.get(label_key)) or "unknown"
        obs_counts[lbl] += 1
        if pid is None:
            missing_records.append(obs_id)
        else:
            plant_to_labels[pid].add(lbl)
            label_to_plants[lbl].add(pid)

    unique_plants = len(plant_to_labels)
    class_plant_counts = {lbl: len(pids) for lbl, pids in sorted(label_to_plants.items())}
    min_class_plants = min(class_plant_counts.values()) if class_plant_counts else 0

    imbalance_ratio: Optional[float] = None
    if len(class_plant_counts) >= 2 and min_class_plants > 0:
        imbalance_ratio = round(max(class_plant_counts.values()) / min_class_plants, 3)

    blocking: List[str] = []
    warnings: List[str] = []

    if total == 0:
        blocking.append("No observation records provided.")
    if missing_records:
        blocking.append(
            f"{len(missing_records)} observation(s) lack a verified '{plant_id_key}'."
        )
    multi_label_plants = [pid for pid, lbls in plant_to_labels.items() if len(lbls) > 1]
    if multi_label_plants:
        blocking.append(
            f"{len(multi_label_plants)} plant_id(s) have conflicting class labels: {multi_label_plants[:5]}."
        )
    if len(class_plant_counts) < 2:
        blocking.append(
            f"At least 2 distinct classes are required for classification splitting; found {len(class_plant_counts)}."
        )
    if unique_plants < n_splits:
        blocking.append(
            f"Only {unique_plants} unique biological plant(s) available, fewer than n_splits={n_splits}."
        )
    if class_plant_counts and min_class_plants < min_plants_per_class:
        blocking.append(
            f"Minority class has only {min_class_plants} plant(s), below minimum {min_plants_per_class}."
        )
    if imbalance_ratio is not None and imbalance_ratio >= 3.0:
        warnings.append(
            f"Severe plant-level class imbalance detected (ratio={imbalance_ratio}:1)."
        )
    if total > unique_plants and unique_plants > 0:
        warnings.append(
            f"Repeated observations detected ({total} observations across {unique_plants} unique plants); "
            "strict plant-level grouping is mandatory."
        )

    return GroupingAuditResult(
        total_observations=total,
        missing_plant_id_count=len(missing_records),
        missing_plant_id_records=missing_records,
        unique_plant_count=unique_plants,
        class_observation_counts=dict(sorted(obs_counts.items())),
        class_plant_counts=class_plant_counts,
        imbalance_ratio=imbalance_ratio,
        min_class_plant_count=min_class_plants,
        can_perform_grouped_split=(len(blocking) == 0),
        blocking_reasons=blocking,
        warnings=warnings,
    )


def verify_no_plant_leakage(
    train_records: Iterable[Mapping[str, Any]],
    test_records: Iterable[Mapping[str, Any]],
    *,
    plant_id_key: str = "plant_id",
    dataset_key: Optional[str] = "dataset_id",
) -> bool:
    """Verify that train and test sets share zero biological plant identifiers (dataset-namespaced)."""
    train_plants: set[str] = set()
    test_plants: set[str] = set()

    for idx, rec in enumerate(train_records):
        pid = _namespaced_plant_id(rec, plant_id_key=plant_id_key, dataset_key=dataset_key)
        if pid is None:
            raise GroupingError(f"Train record at index {idx} is missing '{plant_id_key}'.")
        train_plants.add(pid)

    for idx, rec in enumerate(test_records):
        pid = _namespaced_plant_id(rec, plant_id_key=plant_id_key, dataset_key=dataset_key)
        if pid is None:
            raise GroupingError(f"Test record at index {idx} is missing '{plant_id_key}'.")
        test_plants.add(pid)

    overlap = sorted(train_plants & test_plants)
    if overlap:
        raise GroupingError(
            f"Plant-level data leakage detected: {len(overlap)} plant_id(s) appear in both train and test: {overlap[:5]}"
        )
    return True


def create_plant_level_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    plant_id_key: str = "plant_id",
    label_key: str = "label",
    dataset_key: Optional[str] = "dataset_id",
    n_splits: int = 5,
    stratify: bool = True,
    random_state: Optional[int] = 42,
    require_all_classes_per_fold: bool = True,
) -> List[Tuple[List[int], List[int]]]:
    """
    Generate deterministic plant-level cross-validation folds using GroupKFold or StratifiedGroupKFold.
    Fails safely with GroupingError if plant IDs are missing, groups are insufficient,
    or a fold lacks required classes.
    """
    audit = audit_biological_groups(
        records,
        plant_id_key=plant_id_key,
        label_key=label_key,
        dataset_key=dataset_key,
        n_splits=n_splits,
    )
    if not audit.can_perform_grouped_split:
        raise GroupingError(
            "Cannot create safe plant-level splits: " + "; ".join(audit.blocking_reasons)
        )

    groups = np.array(
        [_namespaced_plant_id(r, plant_id_key=plant_id_key, dataset_key=dataset_key) for r in records],
        dtype=object,
    )
    labels = np.array([_clean_str(r.get(label_key)) for r in records], dtype=object)
    expected_classes = set(labels.tolist())
    indices = np.arange(len(records))

    if stratify:
        if audit.min_class_plant_count < n_splits:
            raise GroupingError(
                f"Stratified grouped split with n_splits={n_splits} requires at least {n_splits} "
                f"plants per class, but minority class has {audit.min_class_plant_count}."
            )
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=(random_state is not None),
            random_state=random_state,
        )
    else:
        splitter = GroupKFold(n_splits=n_splits)

    folds: List[Tuple[List[int], List[int]]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(indices, labels, groups)):
        train_recs = [records[i] for i in train_idx]
        test_recs = [records[i] for i in test_idx]
        verify_no_plant_leakage(
            train_recs, test_recs, plant_id_key=plant_id_key, dataset_key=dataset_key
        )
        if require_all_classes_per_fold:
            test_classes = set(labels[test_idx].tolist())
            missing_cls = expected_classes - test_classes
            if missing_cls:
                raise GroupingError(
                    f"Fold {fold_idx} test split is missing required class(es): {sorted(missing_cls)}."
                )
        folds.append((train_idx.tolist(), test_idx.tolist()))
    return folds
