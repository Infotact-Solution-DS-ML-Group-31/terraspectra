from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from backend.app.api.temporal_demo import get_temporal_demo_service
from backend.app.main import app
from backend.app.services.temporal_demo_service import DEMO_ROOT, FILE_LIMITS, MANIFEST, TemporalDemoService
from src.ml.temporal_demo import (
    EVALUATION_EVIDENCE, HELD_OUT_DAYS, HISTORICAL_DAYS, HISTORY_EVIDENCE, HORIZONS, PROJECTION_EVIDENCE, PROVENANCE,
)


BASE = "/api/temporal-demo"
DATA_ENDPOINTS = ("timeline", "observations/0", "projection", "evaluation")


@pytest.fixture
def copied_reports(tmp_path):
    root = tmp_path / "private-temporal-report-dir"
    root.mkdir()
    for filename in FILE_LIMITS:
        shutil.copyfile(DEMO_ROOT / filename, root / filename)
    return root


def use_service(monkeypatch, root: Path, pins=None):
    monkeypatch.setitem(app.dependency_overrides, get_temporal_demo_service, lambda: TemporalDemoService(root, pins=pins))


def local_pins(root):
    """Authorize temporary malformed fixtures long enough to exercise strict validation."""
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in FILE_LIMITS}


def assert_provenance(payload):
    assert payload["experiment_id"] == "synthetic_temporal"
    assert all(payload[key] is value if isinstance(value, bool) else payload[key] == value for key, value in PROVENANCE.items())
    assert any("three-week" in line for line in payload["limitations"])


def test_reviewed_pins_and_routes():
    pinned = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert pinned["sha256"] == local_pins(DEMO_ROOT)
    with TestClient(app) as client:
        status_response = client.get(f"{BASE}/status")
        assert status_response.status_code == 200
        status = status_response.json()
        assert_provenance(status)
        assert status["available"] is True and status["report_availability"] == "verified"

        timeline_response = client.get(f"{BASE}/timeline")
        assert timeline_response.status_code == 200
        timeline = timeline_response.json()
        assert_provenance(timeline)
        assert timeline["seed"] == 42 and timeline["observation_interval_days"] == 7
        assert timeline["scene_shape_hwc"] == [32, 32, 204] and timeline["spectral_band_count"] == 204
        assert timeline["band_axis"] == "zero_based_band_index"
        assert timeline["coordinate_system"] == "scene_row_column"
        assert tuple(timeline["historical_days"]) == HISTORICAL_DAYS
        assert tuple(timeline["projection_horizons_days"]) == HORIZONS
        assert "held_out_days" not in timeline and "crs" not in timeline

        counts = []
        for day in HISTORICAL_DAYS:
            response = client.get(f"{BASE}/observations/{day}")
            assert response.status_code == 200
            observation = response.json()
            assert_provenance(observation)
            assert observation["evidence_type"] == HISTORY_EVIDENCE and observation["simulation_day"] == day
            assert observation["scene_id"] == timeline["scene_id"] and observation["sequence_id"] == status["sequence_id"]
            assert len(observation["mean_spectrum"]) == 204
            mask = observation["simulated_stress_mask"]
            assert len(mask) == 32 and all(len(row) == 32 and all(type(cell) is bool for cell in row) for row in mask)
            counts.append(sum(map(sum, mask)))
            assert counts[-1] == observation["simulated_stress_pixel_count"]
            assert counts[-1] / 1024 == observation["simulated_stress_fraction"]
        assert counts == [127, 159, 187, 221, 253]

        forecast_response = client.get(f"{BASE}/projection")
        assert forecast_response.status_code == 200
        projection = forecast_response.json()
        assert_provenance(projection)
        assert projection["evidence_type"] == PROJECTION_EVIDENCE
        assert projection["forecast_origin_day"] == 28 and tuple(projection["fitting_days"]) == HISTORICAL_DAYS
        assert "metrics" not in projection and "simulated_stress_mask" not in forecast_response.text
        predictions = projection["predictions"]
        assert [point["trend_fraction"] for point in predictions] == pytest.approx([0.276953125, 0.3076171875, 0.33828125])
        assert all(point["persistence_fraction"] == 253 / 1024 and point["trend_clipped"] is False for point in predictions)

        evaluation_response = client.get(f"{BASE}/evaluation")
        assert evaluation_response.status_code == 200
        evaluation = evaluation_response.json()
        assert_provenance(evaluation)
        assert evaluation["evidence_type"] == EVALUATION_EVIDENCE and evaluation["error_unit"] == "fraction"
        assert tuple(row["simulation_day"] for row in evaluation["results"]) == HELD_OUT_DAYS
        assert [row["simulated_stress_pixel_count"] for row in evaluation["results"]] == [291, 334, 377]
        assert evaluation["metrics"]["trend"]["mae"] == pytest.approx(0.0185546875)
        assert evaluation["metrics"]["persistence"]["rmse"] == pytest.approx(0.08621264252203102)
        assert "simulated_stress_mask" not in evaluation_response.text
        assert client.post(f"{BASE}/projection").status_code == 405


@pytest.mark.parametrize("day", [1, *HELD_OUT_DAYS, 56])
def test_unavailable_historical_observation(day):
    with TestClient(app) as client:
        response = client.get(f"{BASE}/observations/{day}")
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == "historical_observation_not_found"


@pytest.mark.parametrize("day", ["-1", "7.0", "007", "tomorrow"])
def test_malformed_day(day):
    with TestClient(app) as client:
        assert client.get(f"{BASE}/observations/{day}").status_code == 422


def assert_unavailable(code, status):
    with TestClient(app) as client:
        response = client.get(f"{BASE}/status")
        assert response.status_code == 200
        assert_provenance(response.json())
        assert response.json()["report_availability"] == status and response.json()["available"] is False
        for endpoint in DATA_ENDPOINTS:
            response = client.get(f"{BASE}/{endpoint}")
            assert response.status_code == 503
            assert response.json()["detail"]["error"] == code
            assert response.json()["detail"]["data_provenance"] == "synthetic_only"
            assert "private-temporal-report-dir" not in response.text


def test_missing_evidence(tmp_path, monkeypatch):
    use_service(monkeypatch, tmp_path / "private-temporal-report-dir")
    assert_unavailable("report_missing", "missing")


@pytest.mark.parametrize("filename", ["historical_observations.json", "temporal_projection.png", "temporal_predictions.csv"])
def test_integrity_fingerprint_mismatch(copied_reports, monkeypatch, filename):
    with (copied_reports / filename).open("ab") as handle:
        handle.write(b"tampered")
    use_service(monkeypatch, copied_reports)
    assert_unavailable("report_integrity_failed", "invalid")


@pytest.mark.parametrize("bad_content", [b"{", b'{"duplicate": 1, "duplicate": 2}', b'{"log": NaN}', b'{"log": 1e400}', b"\xff"])
def test_invalid_json_even_when_digest_matches(copied_reports, monkeypatch, bad_content):
    (copied_reports / "projection_results.json").write_bytes(bad_content)
    use_service(monkeypatch, copied_reports, local_pins(copied_reports))
    assert_unavailable("report_invalid", "invalid")


@pytest.mark.parametrize(("filename", "keys", "replacement"), [
    ("historical_observations.json", ("observations", 0, "simulated_stress_mask"), [[False]]),
    ("historical_observations.json", ("observations", 1, "simulated_stress_fraction"), 0.1),
    ("historical_observations.json", ("observations", 2, "simulation_day"), 35),
    ("sequence_summary.json", ("scene_shape_hwc",), [32, 32, 203]),
    ("sequence_summary.json", ("scientific_validation",), 0),
    ("projection_results.json", ("predictions", 0, "persistence_fraction"), 0.2),
    ("evaluation_summary.json", ("metrics", "trend", "rmse"), 0.3),
])
def test_schema_and_cross_report_validation(copied_reports, monkeypatch, filename, keys, replacement):
    path = copied_reports / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    cursor = payload
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = replacement
    path.write_text(json.dumps(payload), encoding="utf-8")
    use_service(monkeypatch, copied_reports, local_pins(copied_reports))
    assert_unavailable("report_invalid", "invalid")


def test_oversized_report(copied_reports, monkeypatch):
    filename = "historical_observations.json"
    (copied_reports / filename).write_bytes(b" " * (FILE_LIMITS[filename] + 1))
    use_service(monkeypatch, copied_reports)
    assert_unavailable("report_oversized", "invalid")


def test_extra_pinned_filename_is_rejected(copied_reports, monkeypatch):
    pins = local_pins(copied_reports)
    pins["../elsewhere.json"] = "0" * 64
    use_service(monkeypatch, copied_reports, pins)
    assert_unavailable("report_invalid", "invalid")


def test_symlink_escape_is_rejected(tmp_path, copied_reports, monkeypatch):
    path = copied_reports / "experiment_config.json"
    outside = tmp_path / "outside.json"
    path.rename(outside)
    try:
        path.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable.")
        raise
    use_service(monkeypatch, copied_reports)
    assert_unavailable("report_unsafe", "invalid")


def test_spatial_compatibility_and_public_inference_gate():
    with TestClient(app) as client:
        response = client.get("/api/spatial-demo/status")
        assert response.status_code == 200 and response.json()["available"] is True
        assert client.get("/api/spatial-demo/prediction-map/image").status_code == 200
        response = client.post("/api/inference/predict", json={
            "model_id": "viniot-spectral-mlp-nested", "catalog_dataset_id": "2436",
        })
        assert response.status_code == 503 and response.json()["detail"]["error"] == "model_unavailable"


def test_temporal_api_does_not_import_torch_or_offline_experiment():
    script = '''
import importlib.abc
import sys

class BlockOfflineCode(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name == "torch" or name.startswith("torch.") or name in (
            "src.ml.temporal_demo.experiment", "src.ml.temporal_demo.synthetic_sequence",
        ):
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, BlockOfflineCode())
from fastapi.testclient import TestClient
from backend.app.main import app
with TestClient(app) as client:
    for route in ("status", "timeline", "observations/28", "projection", "evaluation"):
        assert client.get("/api/temporal-demo/" + route).status_code == 200
assert "torch" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
