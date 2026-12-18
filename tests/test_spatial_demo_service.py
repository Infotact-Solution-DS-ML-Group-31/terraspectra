import hashlib
import json
import shutil

import pytest

from backend.app.services.spatial_demo_service import (
    DEMO_ROOT, FILE_LIMITS, IMAGE_NAME, SpatialDemoService, SpatialDemoUnavailable,
    _approved_pins,
)


@pytest.fixture
def evidence(tmp_path):
    if not DEMO_ROOT.is_dir():
        pytest.skip("Approved full-run spatial reports are not present.")
    root = tmp_path / "reports"
    root.mkdir()
    for name in FILE_LIMITS:
        shutil.copyfile(DEMO_ROOT / name, root / name)
    return root, _approved_pins()


def test_approved_bundle(evidence):
    root, pins = evidence
    bundle = SpatialDemoService(root, pins=pins).load()
    assert bundle.image == (root / IMAGE_NAME).read_bytes()
    assert sum(model.metrics.predicted_class_counts["simulated_stress"] for model in bundle.evaluation.models.values()) == 36
    assert bundle.prediction_map.ground_truth_class_grid is None
    assert bundle.prediction_map.patch_grid_shape == [4, 4]


def test_missing_report_directory(tmp_path):
    with pytest.raises(SpatialDemoUnavailable, match="^report_missing$"):
        SpatialDemoService(tmp_path / "absent").load()


def test_missing_required_file(evidence):
    root, pins = evidence
    (root / IMAGE_NAME).unlink()
    with pytest.raises(SpatialDemoUnavailable, match="^report_missing$"):
        SpatialDemoService(root, pins=pins).load()


@pytest.mark.parametrize("name", ["evaluation_summary.json", IMAGE_NAME, "test_predictions.csv"])
def test_corruption_rejected_by_pinned_fingerprint(evidence, name):
    root, pins = evidence
    (root / name).write_bytes(b"unapproved modification")
    with pytest.raises(SpatialDemoUnavailable, match="^report_integrity_failed$"):
        SpatialDemoService(root, pins=pins).load()


@pytest.mark.parametrize("name, data", [
    ("evaluation_summary.json", b"{malformed"),
    ("evaluation_summary.json", b'{"seed": 42, "seed": 42}'),
    ("evaluation_summary.json", b'{"total_seconds": NaN}'),
    ("evaluation_summary.json", b'{"total_seconds": Infinity}'),
    ("evaluation_summary.json", b'{"total_seconds": 1e400}'),
])
def test_strict_parser_rejects_invalid_json_even_with_matching_digest(evidence, name, data):
    root, pins = evidence
    (root / name).write_bytes(data)
    pins[name] = hashlib.sha256(data).hexdigest()
    with pytest.raises(SpatialDemoUnavailable, match="^report_invalid$"):
        SpatialDemoService(root, pins=pins).load()


@pytest.mark.parametrize("name, keys, value", [
    ("experiment_config.json", ("data_provenance",), "real"),
    ("evaluation_summary.json", ("public_inference_eligible",), True),
    ("dataset_summary.json", ("scientific_validation",), 0),
    ("evaluation_summary.json", ("models", "vit", "test_metrics", "accuracy"), 1.2),
    ("evaluation_summary.json", ("models", "hybrid", "test_metrics", "confusion_matrix", 0, 0), 45),
    ("dataset_summary.json", ("partitions", "test", "class_counts", "simulated_stress"), -1),
    ("spatial_prediction_summary.json", ("patch_grid_shape",), [5, 4]),
    ("spatial_prediction_summary.json", ("class_grid", 0, 0), False),
    ("spatial_prediction_summary.json", ("class_probability_grid", 0, 0), [0.6, 0.6]),
    ("spatial_prediction_summary.json", ("covered_pixel_count",), 1023),
])
def test_schema_and_cross_report_validation(evidence, name, keys, value):
    root, pins = evidence
    content = json.loads((root / name).read_bytes())
    cursor = content
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = value
    updated = json.dumps(content).encode()
    (root / name).write_bytes(updated)
    pins[name] = hashlib.sha256(updated).hexdigest()
    with pytest.raises(SpatialDemoUnavailable, match="^report_invalid$"):
        SpatialDemoService(root, pins=pins).load()


def test_oversized_file_is_rejected_before_hashing(evidence):
    root, pins = evidence
    name = "dataset_summary.json"
    (root / name).write_bytes(b"x" * (FILE_LIMITS[name] + 1))
    with pytest.raises(SpatialDemoUnavailable, match="^report_oversized$"):
        SpatialDemoService(root, pins=pins).load()


@pytest.mark.parametrize("name", ["../report.json", "../synthetic_spatial/dataset_summary.json", "https://example.invalid/test"])
def test_read_allowlist_rejects_escape_paths(tmp_path, name):
    with pytest.raises(SpatialDemoUnavailable, match="^report_unsafe$"):
        SpatialDemoService(tmp_path)._read_report(name, "0" * 64)


@pytest.mark.parametrize("root_link", [False, True])
def test_symlink_escape(evidence, tmp_path, root_link):
    root, pins = evidence
    try:
        if root_link:
            link = tmp_path / "linked-root"
            link.symlink_to(root, target_is_directory=True)
            root = link
        else:
            link = root / IMAGE_NAME
            target = tmp_path / IMAGE_NAME
            link.rename(target)
            link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable in this environment.")
    with pytest.raises(SpatialDemoUnavailable, match="^report_unsafe$"):
        SpatialDemoService(root, pins=pins).load()
