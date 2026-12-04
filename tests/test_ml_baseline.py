from pathlib import Path

import joblib
import numpy as np
import pytest

from src.data.ingestion.exceptions import GroupingError
from src.ml.dataset_builder import DatasetManifestError, build_dataset_manifest
from src.ml.evaluation import calculate_binary_metrics
from src.ml.feature_extraction import extract_spectrum_features
from src.ml.model_registry import create_unavailable_registry, save_registry
from src.ml.preprocessing import snv_transform
from src.ml.splitting import build_grouped_splits, validate_split_configuration
from src.ml.train_baseline import build_model_pipelines, cross_validate


def test_feature_extraction_and_roi(tmp_path: Path):
    rng = np.random.default_rng(7)
    cube = rng.uniform(0.1, 0.8, size=(6, 7, 10)).astype(np.float32)
    mask = np.zeros((6, 7), dtype=bool)
    mask[1:5, 2:6] = True

    features = extract_spectrum_features(cube, mask=mask)
    assert features.shape == (50,)
    assert np.isfinite(features).all()
    with pytest.raises(ValueError, match="Mask shape"):
        extract_spectrum_features(cube, mask=np.ones((3, 3), dtype=bool))


def test_invalid_manifest_and_missing_labels():
    with pytest.raises(DatasetManifestError, match="missing required"):
        build_dataset_manifest(
            [{"observation_id": "o1", "plant_id": None, "label": "healthy", "dataset_id": "x"}]
        )


def test_manifest_rejects_duplicate_observations_and_conflicting_plant_labels():
    with pytest.raises(DatasetManifestError, match="unique"):
        build_dataset_manifest(
            [
                {"observation_id": "o1", "plant_id": "p1", "label": "healthy", "dataset_id": "d"},
                {"observation_id": "o1", "plant_id": "p2", "label": "diseased", "dataset_id": "d"},
            ]
        )
    with pytest.raises(DatasetManifestError, match="conflicting"):
        build_dataset_manifest(
            [
                {"observation_id": "o1", "plant_id": "p1", "label": "healthy", "dataset_id": "d"},
                {"observation_id": "o2", "plant_id": "p1", "label": "diseased", "dataset_id": "d"},
            ]
        )


def test_binary_metrics_support_string_class_labels():
    result = calculate_binary_metrics(
        ["healthy", "diseased", "healthy", "diseased"],
        ["healthy", "diseased", "diseased", "diseased"],
    )
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    with pytest.raises(DatasetManifestError, match="At least two"):
        build_dataset_manifest(
            [
                {"observation_id": "o1", "plant_id": "p1", "label": "healthy", "dataset_id": "x"},
                {"observation_id": "o2", "plant_id": "p2", "label": "healthy", "dataset_id": "x"},
            ]
        )


def test_group_leakage_and_invalid_folds():
    records = []
    for plant in range(10):
        label = "control" if plant < 5 else "inoculated"
        for obs in range(2):
            records.append(
                {
                    "observation_id": f"o_{plant}_{obs}",
                    "plant_id": f"p{plant}",
                    "dataset_id": "fixture",
                    "label": label,
                }
            )

    audit = validate_split_configuration(records, n_splits=5)
    assert audit["can_perform_grouped_split"] is True
    folds = build_grouped_splits(records, n_splits=5)
    assert len(folds) == 5
    for train_idx, test_idx in folds:
        train_groups = {records[i]["plant_id"] for i in train_idx}
        test_groups = {records[i]["plant_id"] for i in test_idx}
        assert train_groups.isdisjoint(test_groups)

    incomplete = records[:2]
    with pytest.raises(GroupingError):
        build_grouped_splits(incomplete, n_splits=2)


def test_snv_and_pipeline_serialization(tmp_path: Path):
    values = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    transformed = snv_transform(values)
    assert transformed.shape == values.shape
    assert np.allclose(transformed.mean(axis=1), 0.0)

    pipeline = build_model_pipelines(seed=11)["logistic_regression"]
    x = np.array([[0.0, 0.0], [0.1, 0.2], [1.0, 1.0], [1.1, 1.2]])
    y = np.array(["a", "a", "b", "b"])
    pipeline.fit(x, y)
    model_path = tmp_path / "fixture.joblib"
    joblib.dump(pipeline, model_path)
    loaded = joblib.load(model_path)
    assert loaded.predict([[0.1, 0.1]]).shape == (1,)


def test_deterministic_synthetic_cross_validation():
    rng = np.random.default_rng(42)
    records = []
    features = []
    labels = []
    for plant in range(10):
        label = "control" if plant < 5 else "inoculated"
        center = 0.0 if label == "control" else 1.0
        for obs in range(2):
            records.append(
                {
                    "observation_id": f"o_{plant}_{obs}",
                    "plant_id": f"p{plant}",
                    "dataset_id": "synthetic_fixture",
                    "label": label,
                }
            )
            features.append(rng.normal(center, 0.25, size=8))
            labels.append(label)

    fold_a, summary_a = cross_validate(
        np.asarray(features), np.asarray(labels), records, n_splits=5, seed=42
    )
    fold_b, summary_b = cross_validate(
        np.asarray(features), np.asarray(labels), records, n_splits=5, seed=42
    )
    assert fold_a.equals(fold_b)
    assert summary_a.keys() == summary_b.keys()


def test_duplicate_content_fingerprint_cannot_cross_fold():
    records = [
        {"observation_id": "c1", "plant_id": "p0", "dataset_id": "fixture", "label": "control", "array_sha256": "X"},
        {"observation_id": "c2", "plant_id": "p1", "dataset_id": "fixture", "label": "control", "array_sha256": "X"},
        {"observation_id": "i1", "plant_id": "p2", "dataset_id": "fixture", "label": "inoculated", "array_sha256": "Y"},
        {"observation_id": "i2", "plant_id": "p3", "dataset_id": "fixture", "label": "inoculated", "array_sha256": "Y"},
    ]
    with pytest.raises(GroupingError, match="Duplicate-content"):
        build_grouped_splits(records, n_splits=2)


def test_unavailable_registry(tmp_path: Path):
    registry = create_unavailable_registry(
        reason="No real labelled observations",
        dataset_source="fixture",
    )
    assert registry["status"] == "unavailable"
    path = save_registry(registry, tmp_path / "registry.json")
    assert path.exists()
