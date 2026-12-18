import math
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from backend.app.api.experimental import EXPERIMENTAL_ENV_VARIABLE
from backend.app.api.spatial_demo import get_spatial_demo_service
from backend.app.main import app
from backend.app.services.spatial_demo_service import DEMO_ROOT, IMAGE_NAME, PROVENANCE, SpatialDemoService


BASE = "/api/spatial-demo"


@pytest.fixture
def demo_client():
    if not DEMO_ROOT.is_dir():
        pytest.skip("Approved full-run spatial reports are not present.")
    with TestClient(app) as client:
        yield client


def assert_provenance(response):
    assert all(response[key] == value for key, value in PROVENANCE.items())
    assert any("21-day" in note for note in response["limitations"])


def test_status_and_evaluation(demo_client):
    status_response = demo_client.get(f"{BASE}/status")
    assert status_response.status_code == 200
    status = status_response.json()
    assert_provenance(status)
    assert status["available"] is True and status["report_availability"] == "verified"
    assert status["experiment_id"] == "synthetic_spatial"
    assert status["available_architectures"] == ["Compact3DCNN", "CompactVisionTransformer", "Hybrid3DCNNViT"]

    response = demo_client.get(f"{BASE}/evaluation")
    assert response.status_code == 200
    data = response.json()
    assert_provenance(data)
    assert data["class_mapping"] == {"0": "simulated_normal", "1": "simulated_stress"}
    assert [data["partitions"][name]["scene_count"] for name in ("train", "validation", "test")] == [12, 4, 4]
    assert isinstance(data["partitions"]["train"]["scenes"][0]["generator_seed"], str)
    models = data["models"]
    for name, matrix in {"cnn3d": [[45, 3], [0, 16]], "vit": [[48, 0], [16, 0]], "hybrid": [[46, 2], [1, 15]]}.items():
        model = models[name]
        metrics = model["metrics"]
        assert metrics["confusion_matrix"] == matrix
        assert metrics["accuracy"] == (matrix[0][0] + matrix[1][1]) / 64
        assert metrics["per_class"]["simulated_stress"]["support"] == 16
        assert sum(metrics["predicted_class_counts"].values()) == 64
        assert model["optimizer_steps"] == 240 and len(model["history"]) == 10
    assert models["vit"]["metrics"]["per_class"]["simulated_stress"]["recall"] == 0
    assert models["hybrid"]["metrics"]["per_class"]["simulated_stress"]["recall"] == 15 / 16
    baseline = data["majority_baseline"]
    assert baseline["majority_class"] == "simulated_normal" and baseline["selection_partition"] == "train"
    assert baseline["metrics"] == models["vit"]["metrics"]


def test_map_and_image(demo_client):
    response = demo_client.get(f"{BASE}/prediction-map")
    assert response.status_code == 200
    data = response.json()
    assert_provenance(data)
    assert data["scene_id"] == "full-visualization-01"
    assert data["generator_seed"] == "5733221785059196228"
    assert data["scene_shape_hwc"] == [32, 32, 204]
    assert data["display_shape"] == [32, 32] and data["patch_size"] == [8, 8]
    assert data["patch_grid_shape"] == [4, 4] and data["patch_coverage"] == [[True] * 4] * 4
    assert data["scored_patch_count"] == 16 and data["valid_pixel_count"] == data["covered_pixel_count"] == 1024
    assert data["predicted_class_counts"] == {"simulated_normal": 10, "simulated_stress": 6}
    for row in data["class_probability_grid"]:
        assert len(row) == 4 and all(len(p) == 2 and math.isclose(sum(p), 1, abs_tol=1e-6) for p in row)
    assert data["ground_truth_class_grid"] is None
    image = demo_client.get(data["image_url"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.headers["x-data-provenance"] == "synthetic_only"
    assert image.content == (DEMO_ROOT / IMAGE_NAME).read_bytes()
    assert demo_client.get(f"{data['image_url']}/%2e%2e/private.txt").status_code == 404


def test_missing_demo_has_sanitized_responses(tmp_path, monkeypatch):
    path = tmp_path / "private-directory"
    monkeypatch.setitem(app.dependency_overrides, get_spatial_demo_service, lambda: SpatialDemoService(path))
    with TestClient(app) as client:
        status = client.get(f"{BASE}/status")
        assert status.status_code == 200 and status.json()["report_availability"] == "missing"
        assert status.json()["available"] is False
        for path_suffix in ("evaluation", "prediction-map", "prediction-map/image"):
            response = client.get(f"{BASE}/{path_suffix}")
            assert response.status_code == 503 and response.json()["detail"]["error"] == "report_missing"
            assert "private-directory" not in response.text


def test_existing_public_and_restricted_inference_gates(monkeypatch):
    with TestClient(app) as client:
        monkeypatch.delenv(EXPERIMENTAL_ENV_VARIABLE, raising=False)
        assert client.get("/api/experimental/viniot/status").status_code == 503
        monkeypatch.setenv(EXPERIMENTAL_ENV_VARIABLE, "true")
        model = "viniot-logistic-regression-optimized-fitted"
        assert client.get("/api/experimental/viniot/status").status_code == 200
        replay = client.post("/api/experimental/viniot/predict", json={
            "model_id": model, "model_version": "1.0.0", "specimen_id": "Noga11",
            "acknowledge_research_only": True,
        })
        assert replay.status_code == 200
        public = client.post("/api/inference/predict", json={"model_id": model, "catalog_dataset_id": "2436"})
        assert public.status_code == 503


def test_demo_routes_work_with_torch_imports_blocked(demo_client):
    script = '''
import importlib.abc
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockTorch())
from fastapi.testclient import TestClient
from backend.app.main import app
with TestClient(app) as client:
    for route in ("status", "evaluation", "prediction-map", "prediction-map/image"):
        assert client.get("/api/spatial-demo/" + route).status_code == 200
assert "torch" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
