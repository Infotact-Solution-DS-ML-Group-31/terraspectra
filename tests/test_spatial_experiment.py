import csv
import json
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml.deep_learning import spatial_experiment as experiment
from src.ml.deep_learning.checkpoints import CheckpointError, sha256_file
from src.ml.deep_learning.inference import InferenceInterface
from src.ml.inference_runtime import PUBLIC_REAL_INFERENCE_ENABLED


@pytest.mark.parametrize("keywords", [{"mode": "other"}, {"threads": 0}, {"max_epochs": 2},
                                     {"mode": "full", "max_epochs": 11}, {"seed": -1}])
def test_invalid_experiment_settings(keywords):
    with pytest.raises(ValueError):
        experiment.SpatialExperimentConfig(**keywords)


def test_projection_covers_the_final_spectral_window():
    config = experiment.VIT
    assert experiment.validate_transformer_coverage(config) == (17, 2, 2)
    for invalid in (replace(config, patch_spectral=16), replace(config, patch_width=3)):
        with pytest.raises(ValueError, match="cover all"):
            experiment.validate_transformer_coverage(invalid)
    model = experiment.CompactVisionTransformer(config).eval()
    initial = torch.zeros(1, 1, 204, 8, 8)
    tail_changed = initial.clone()
    tail_changed[:, :, -12:] = 1
    with torch.inference_mode():
        original_tokens = model.patch_projection(initial)
        new_tokens = model.patch_projection(tail_changed)
        assert original_tokens.shape == (1, 16, 17, 2, 2)
        torch.testing.assert_close(original_tokens[:, :, :-1], new_tokens[:, :, :-1])
        assert not torch.equal(original_tokens[:, :, -1], new_tokens[:, :, -1])


def test_selection_restores_best_f1_and_keeps_earliest_tie(monkeypatch):
    model = nn.Linear(3, 2)
    before = model.weight.detach().clone()
    loader = DataLoader(TensorDataset(torch.ones(4, 3), torch.zeros(4, dtype=torch.long)), batch_size=2)
    candidates = iter(((0.6, 0.8), (0.8, 0.7), (0.8, 0.1)))
    evaluated_weights = []

    def simulated_validation(current_model, validation_loader):
        assert validation_loader is loader
        evaluated_weights.append(current_model.weight.detach().clone())
        f1, loss = next(candidates)
        return {"f1_macro": f1, "loss": loss}, None, None

    monkeypatch.setattr(experiment, "_evaluate", simulated_validation)
    result = experiment.fit_select(model, loader, loader, epochs=3)
    assert result["selected_epoch"] == 2 and result["optimizer_steps"] == 6
    assert not torch.equal(before, model.weight)
    assert not torch.equal(evaluated_weights[2], model.weight)
    torch.testing.assert_close(model.weight, evaluated_weights[1])


def test_smoke_reproduces_metrics_with_synthetic_checkpoint_restrictions(tmp_path):
    settings = experiment.SpatialExperimentConfig(threads=2)
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first = experiment.run_experiment(settings, first_dir)
    second = experiment.run_experiment(settings, second_dir)
    assert first["public_inference_eligible"] is PUBLIC_REAL_INFERENCE_ENABLED is False
    for name, result in first["models"].items():
        assert result["test_metrics"] == second["models"][name]["test_metrics"]
        assert result["selected_epoch"] == result["epochs_completed"] == 1
        assert result["optimizer_steps"] == 4
        assert sum(result["test_metrics"]["per_class_support"].values()) == 32
        assert result["trainable_parameter_count"] > 0
        path = first_dir / result["checkpoint_path"]
        digest = result["checkpoint_sha256"]
        assert sha256_file(path) == digest
        metadata = experiment._checkpoint_metadata(name, settings, selected_epoch=1)
        trained = experiment._restore_selected(name, path, metadata, digest)
        model_type, config = experiment.MODELS[name]
        torch.manual_seed(settings.seed)
        initial = model_type(config)
        assert any(not torch.equal(before, after) for before, after in zip(initial.parameters(), trained.parameters()))
    assert (first_dir / "test_predictions.csv").read_bytes() == (second_dir / "test_predictions.csv").read_bytes()
    with (first_dir / "test_predictions.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 96
    spatial = json.loads((first_dir / "spatial_prediction_summary.json").read_text(encoding="utf-8"))
    assert spatial["patch_grid_shape"] == [4, 4] and spatial["covered_pixel_count"] == 1024
    assert (first_dir / spatial["image_path"]).is_file()

    hybrid = first["models"]["hybrid"]
    path = first_dir / hybrid["checkpoint_path"]
    metadata = json.loads(path.with_suffix(".pt.json").read_text(encoding="utf-8"))
    assert metadata["training_status"] == "synthetic_smoke_test_only"
    assert metadata["public_inference_eligible"] is False
    assert metadata["architecture_config"]["transformer"]["patch_spectral"] == 12
    with pytest.raises(CheckpointError, match="Inference rejected"):
        InferenceInterface(
            model=experiment.Hybrid3DCNNViT(experiment.HYBRID), checkpoint_path=path,
            spectral_bands=204, num_classes=2,
            expected_checksum=hybrid["checkpoint_sha256"], class_mapping=experiment.CLASS_MAP,
        )
    with pytest.raises(CheckpointError, match="checksum"):
        experiment._restore_selected("hybrid", path, metadata, "0" * 64)
    with pytest.raises(FileExistsError):
        experiment.run_experiment(settings, first_dir)


def test_strict_json_does_not_create_file_for_nonfinite_data(tmp_path):
    target = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        experiment.write_json(target, {"loss": float("nan")})
    assert not target.exists()
