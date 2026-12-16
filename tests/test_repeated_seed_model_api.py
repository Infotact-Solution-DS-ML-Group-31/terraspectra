"""
Targeted API, schema, and compatibility tests for Phase F6.11.8A.3:
repeated-seed neural evaluation evidence exposure via /api/models.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.services.model_service import model_service
from src.ml.model_artifacts import evaluation_compatibility

client = TestClient(app)

EXPECTED_MLP_CM = {
    "42": [[33, 28, 19], [8, 64, 8], [5, 2, 37]],
    "123": [[41, 22, 17], [7, 65, 8], [3, 4, 37]],
    "2026": [[35, 26, 19], [11, 61, 8], [3, 3, 38]],
}

EXPECTED_CNN_CM = {
    "42": [[30, 25, 25], [45, 25, 10], [3, 3, 38]],
    "123": [[34, 22, 24], [45, 31, 4], [7, 7, 30]],
    "2026": [[32, 20, 28], [43, 24, 13], [1, 6, 37]],
}


def test_registry_status_and_disabled_public_inference():
    res = client.get("/api/models/status")
    assert res.status_code == 200
    status = res.json()
    assert status["model_count"] == 25
    assert status["model_family_count"] == 9
    assert status["evaluated_model_count"] == 9
    assert status["invalid_manifest_count"] == 0
    assert status["eligible_trained_model_count"] == 0
    assert status["eligible_model_ids"] == []
    assert status["scientific_inference_available"] is False


def test_neural_detail_parameter_counts_and_ineligibility():
    for model_id, expected_params in (
        ("viniot-spectral-mlp-nested", 7139),
        ("viniot-spectral-cnn1d-nested", 755),
    ):
        res = client.get(f"/api/models/{model_id}")
        assert res.status_code == 200
        detail = res.json()
        assert detail["parameter_count"] == expected_params
        assert detail["inference_eligible"] is False
        assert detail["synthetic_data"] is False


@pytest.mark.parametrize(
    ("model_id", "expected_acc", "expected_bacc", "expected_f1", "expected_std", "expected_cms"),
    [
        (
            "viniot-spectral-mlp-nested",
            0.6715686274509803,
            0.6981060606060606,
            0.6651620712457932,
            0.02572875209180488,
            EXPECTED_MLP_CM,
        ),
        (
            "viniot-spectral-cnn1d-nested",
            0.4591503267973856,
            0.5095959595959596,
            0.4702260980408628,
            0.00924767463404563,
            EXPECTED_CNN_CM,
        ),
    ],
)
def test_neural_repeated_seed_evaluation_endpoints(
    model_id: str,
    expected_acc: float,
    expected_bacc: float,
    expected_f1: float,
    expected_std: float,
    expected_cms: dict[str, list[list[int]]],
):
    res = client.get(f"/api/models/{model_id}/evaluation")
    assert res.status_code == 200
    ev = res.json()

    assert ev["model_id"] == model_id
    assert ev["evaluation_status"] == "evaluated"
    assert ev["evaluation_sample_count"] == 204
    assert ev["evaluation_seed_count"] == 3
    assert ev["evaluation_prediction_count"] == 612
    assert ev["evaluation_seeds"] == [42, 123, 2026]
    assert ev["aggregation_method"] == "mean_seed_pooled_metrics"
    assert ev["confusion_matrix"] is None
    assert ev["confusion_matrix_labels"] == ["non", "oui", "sain"]
    assert ev["independent_biological_group_count"] is None
    assert ev["synthetic_metrics_are_not_reported"] is False

    metrics = ev["metrics"]
    assert metrics["accuracy"] == pytest.approx(expected_acc)
    assert metrics["balanced_accuracy"] == pytest.approx(expected_bacc)
    assert metrics["macro_f1"] == pytest.approx(expected_f1)
    assert ev["seed_macro_f1_std"] == pytest.approx(expected_std)

    assert set(ev["seed_metrics"].keys()) == {"42", "123", "2026"}
    assert set(ev["seed_confusion_matrices"].keys()) == {"42", "123", "2026"}
    for seed_key, expected_cm in expected_cms.items():
        seed_m = ev["seed_metrics"][seed_key]
        assert 0.0 <= seed_m["accuracy"] <= 1.0
        assert 0.0 <= seed_m["macro_f1"] <= 1.0

        cm = ev["seed_confusion_matrices"][seed_key]
        assert len(cm) == 3
        assert all(len(row) == 3 for row in cm)
        assert sum(sum(row) for row in cm) == 204
        assert cm == expected_cm


def test_legacy_classical_synthetic_and_missing_evaluations():
    # Classical real evaluated model preserves legacy single-matrix schema
    res_cls = client.get("/api/models/viniot-logistic-regression-nested/evaluation")
    assert res_cls.status_code == 200
    cls_ev = res_cls.json()
    assert cls_ev["evaluation_status"] == "evaluated"
    assert cls_ev["confusion_matrix"] is not None
    assert cls_ev["aggregation_method"] is None
    assert cls_ev["evaluation_seed_count"] is None
    assert cls_ev["evaluation_prediction_count"] is None
    assert cls_ev["evaluation_seeds"] is None
    assert cls_ev["seed_metrics"] is None
    assert cls_ev["seed_confusion_matrices"] is None
    assert cls_ev["seed_macro_f1_std"] is None

    # Synthetic model does not report repeated-seed fields and flags synthetic status
    res_syn = client.get("/api/models/compact-3d-cnn/evaluation")
    assert res_syn.status_code == 200
    syn_ev = res_syn.json()
    assert syn_ev["synthetic_metrics_are_not_reported"] is True
    assert syn_ev["aggregation_method"] is None
    assert syn_ev["seed_metrics"] is None

    # Unavailable and missing models
    res_unavail = client.get("/api/models/dummy-classifier/evaluation")
    assert res_unavail.status_code == 200
    assert res_unavail.json()["evaluation_status"] == "not_evaluated"
    assert res_unavail.json()["aggregation_method"] is None

    assert client.get("/api/models/nonexistent-model-id/evaluation").status_code == 404


def test_evaluation_compatibility_separates_single_seed_and_repeated_seed():
    mlp = model_service.get_model("viniot-spectral-mlp-nested")
    cnn = model_service.get_model("viniot-spectral-cnn1d-nested")
    logreg = model_service.get_model("viniot-logistic-regression-nested")
    assert mlp is not None and cnn is not None and logreg is not None

    # Repeated-seed MLP and CNN share the exact repeated-seed protocol
    assert evaluation_compatibility(mlp, cnn) == (True, None)

    # Single-seed classical model must NOT be silently treated as compatible with repeated-seed neural
    compat, reason = evaluation_compatibility(logreg, mlp)
    assert compat is False
    assert reason == "evaluation aggregation methods differ"

    # Different seed counts / sets must be rejected
    cnn_modified = {
        **cnn,
        "evaluation": {
            **cnn["evaluation"],
            "evaluation_seed_count": 2,
            "evaluation_seeds": [42, 123],
        },
    }
    assert evaluation_compatibility(mlp, cnn_modified) == (False, "evaluation seed counts differ")


def test_experimental_nine_models_accessible_with_flag(monkeypatch):
    monkeypatch.setenv("TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS", "true")
    res = client.get("/api/experimental/viniot/models")
    assert res.status_code == 200
    models = res.json()
    assert len(models) == 9
