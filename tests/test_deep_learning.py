from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.ml.deep_learning.checkpoints import CheckpointError, load_checkpoint, save_checkpoint
from src.ml.deep_learning.cnn3d import Compact3DCNN
from src.ml.deep_learning.config import CNN3DConfig, HybridConfig, VisionTransformerConfig
from src.ml.deep_learning.hybrid_model import Hybrid3DCNNViT
from src.ml.deep_learning.inference import InferenceInterface
from src.ml.deep_learning.patch_dataset import HyperspectralPatchDataset
from src.ml.deep_learning.trainer import Trainer, TrainerConfig
from src.ml.deep_learning.vision_transformer import CompactVisionTransformer
from src.data.ingestion.exceptions import GroupingError
from src.ml.splitting import build_grouped_splits


def make_models():
    cnn_config = CNN3DConfig(
        spectral_bands=16, num_classes=2, base_channels=4, embedding_dim=8
    )
    vit_config = VisionTransformerConfig(
        spectral_bands=16,
        num_classes=2,
        embedding_dim=8,
        depth=1,
        num_heads=2,
        mlp_dim=16,
        patch_spectral=8,
        patch_height=4,
        patch_width=4,
    )
    return (
        Compact3DCNN(cnn_config),
        CompactVisionTransformer(vit_config),
        Hybrid3DCNNViT(
            HybridConfig(
                cnn=cnn_config,
                transformer=vit_config,
                fusion_dim=8,
                num_classes=2,
            )
        ),
    )


def make_204_band_models():
    cnn_config = CNN3DConfig(spectral_bands=204, num_classes=2)
    vit_config = VisionTransformerConfig(spectral_bands=204, num_classes=2)
    return (
        Compact3DCNN(cnn_config),
        CompactVisionTransformer(vit_config),
        Hybrid3DCNNViT(
            HybridConfig(
                cnn=cnn_config,
                transformer=vit_config,
                fusion_dim=64,
                num_classes=2,
            )
        ),
    )


def test_patch_orientation_provenance_and_mask():
    rng = np.random.default_rng(3)
    cube = rng.uniform(0.1, 0.9, size=(8, 8, 16)).astype(np.float32)
    mask = np.ones((8, 8), dtype=bool)
    dataset = HyperspectralPatchDataset(
        [
            {
                "cube": cube,
                "mask": mask,
                "plant_id": "p1",
                "dataset_id": "fixture",
                "observation_id": "o1",
                "sample_id": "s1",
                "label": "healthy",
                "source_path": "fixture.npz",
            }
        ],
        patch_height=8,
        patch_width=8,
        spectral_bands=16,
        label_to_id={"healthy": 0},
    )
    tensor, label = dataset[0]
    provenance = dataset.get_provenance(0)
    assert tensor.shape == (1, 16, 8, 8)
    assert label == 0
    assert provenance.plant_id == "p1"
    assert torch.isfinite(tensor).all()

    with pytest.raises(ValueError, match="non-finite"):
        bad = cube.copy()
        bad[0, 0, 0] = np.nan
        HyperspectralPatchDataset(
            [{"cube": bad, "plant_id": "p2", "label": "healthy"}],
            patch_height=8,
            patch_width=8,
            spectral_bands=16,
        )

    with pytest.raises(ValueError, match="bands"):
        HyperspectralPatchDataset(
            [{"cube": cube, "plant_id": "p3", "label": "healthy"}],
            patch_height=8,
            patch_width=8,
            spectral_bands=15,
        )


@pytest.mark.parametrize("model_index", [0, 1, 2])
def test_forward_backward_and_parameter_update(model_index):
    models = make_models()
    model = models[model_index]
    inputs = torch.randn(2, 1, 16, 8, 8)
    targets = torch.tensor([0, 1])
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    logits = model(inputs)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.step()
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )


@pytest.mark.parametrize("model_index", [0, 1, 2])
def test_204_band_forward_update_and_checkpoint_round_trip(model_index, tmp_path: Path):
    models = make_204_band_models()
    model = models[model_index]
    inputs = torch.randn(1, 1, 204, 8, 8)
    targets = torch.tensor([1])
    before = [parameter.detach().clone() for parameter in model.parameters()]

    logits = model(inputs)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    loss.backward()
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    assert any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, model.parameters())
    )

    model.eval()
    with torch.no_grad():
        expected = model(inputs)
    checkpoint = tmp_path / f"model-{model_index}.pt"
    saved = save_checkpoint(
        checkpoint,
        model=model,
        metadata={
            "spectral_bands": 204,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
        },
    )
    restored = make_204_band_models()[model_index]
    load_checkpoint(
        checkpoint,
        model=restored,
        expected_spectral_bands=204,
        expected_num_classes=2,
        expected_checksum=saved["artifact_checksum_sha256"],
    )
    restored.eval()
    with torch.no_grad():
        actual = restored(inputs)
    assert torch.allclose(expected, actual)


def test_invalid_model_configuration_and_input():
    with pytest.raises(ValueError):
        Compact3DCNN(CNN3DConfig(spectral_bands=0, num_classes=1))
    cnn = Compact3DCNN(CNN3DConfig(spectral_bands=16, num_classes=2))
    with pytest.raises(ValueError, match="spectral"):
        cnn(torch.randn(1, 1, 15, 8, 8))
    with pytest.raises(ValueError, match="Expected"):
        cnn(torch.randn(1, 16, 8, 8))


def test_checkpoint_round_trip_and_rejection(tmp_path: Path):
    model = make_models()[0]
    checkpoint = tmp_path / "model.pt"
    metadata = save_checkpoint(
        checkpoint,
        model=model,
        metadata={
            "architecture": "compact_3d_cnn",
            "spectral_bands": 16,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
        },
    )
    assert metadata["artifact_checksum_sha256"]

    restored = make_models()[0]
    loaded_metadata = load_checkpoint(
        checkpoint,
        model=restored,
        expected_spectral_bands=16,
        expected_num_classes=2,
        expected_checksum=metadata["artifact_checksum_sha256"],
    )
    assert loaded_metadata["training_status"] == "synthetic_smoke_test_only"

    inputs = torch.randn(1, 1, 16, 8, 8)
    model.eval()
    restored.eval()
    assert torch.allclose(model(inputs), restored(inputs))

    incompatible = tmp_path / "incompatible.pt"
    incompatible_metadata = save_checkpoint(
        incompatible,
        model=model,
        metadata={
            "architecture": "compact_3d_cnn",
            "spectral_bands": 204,
            "num_classes": 2,
            "training_status": "trained_not_validated",
        },
    )
    with pytest.raises(CheckpointError, match="spectral"):
        load_checkpoint(
            incompatible,
            model=restored,
            expected_spectral_bands=16,
            expected_num_classes=2,
            expected_checksum=incompatible_metadata["artifact_checksum_sha256"],
        )


def test_checkpoint_checksum_required_before_loading(tmp_path: Path):
    model = make_models()[0]
    checkpoint = tmp_path / "trusted.pt"
    saved = save_checkpoint(
        checkpoint,
        model=model,
        metadata={
            "spectral_bands": 16,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
        },
    )
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    with pytest.raises(CheckpointError, match="SHA-256"):
        load_checkpoint(
            checkpoint,
            model=make_models()[0],
            expected_spectral_bands=16,
            expected_num_classes=2,
            expected_checksum=saved["artifact_checksum_sha256"],
        )

    with pytest.raises(CheckpointError, match="does not exist"):
        load_checkpoint(
            tmp_path / "missing.pt",
            model=make_models()[0],
            expected_spectral_bands=16,
            expected_num_classes=2,
            expected_checksum=saved["artifact_checksum_sha256"],
        )


def test_synthetic_checkpoint_cannot_be_used_for_inference(tmp_path: Path):
    model = make_models()[0]
    checkpoint = tmp_path / "synthetic.pt"
    saved = save_checkpoint(
        checkpoint,
        model=model,
        metadata={
            "spectral_bands": 16,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
        },
    )
    with pytest.raises(CheckpointError, match="synthetic"):
        InferenceInterface(
            model=make_models()[0],
            checkpoint_path=checkpoint,
            spectral_bands=16,
            num_classes=2,
            expected_checksum=saved["artifact_checksum_sha256"],
            class_mapping={0: "healthy", 1: "diseased"},
        )


def test_unvalidated_checkpoint_runs_internal_inference_only(tmp_path: Path):
    model = make_models()[0]
    inputs = torch.randn(2, 1, 16, 8, 8)
    targets = torch.tensor([0, 1])
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()

    checkpoint = tmp_path / "unvalidated.pt"
    saved = save_checkpoint(
        checkpoint,
        model=model,
        metadata={
            "spectral_bands": 16,
            "num_classes": 2,
            "training_status": "trained_not_validated",
            "data_provenance": "synthetic unit test only",
        },
    )
    inference = InferenceInterface(
        model=make_models()[0],
        checkpoint_path=checkpoint,
        spectral_bands=16,
        num_classes=2,
        expected_checksum=saved["artifact_checksum_sha256"],
        class_mapping={0: "synthetic_class_a", 1: "synthetic_class_b"},
    )
    logits = inference.predict_logits(inputs)
    probabilities = inference.predict_probabilities(inputs)

    assert logits.shape == (2, 2)
    assert probabilities.shape == (2, 2)
    assert torch.isfinite(logits).all()
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(2))


def test_deep_learning_package_exports_are_lazy():
    from src.ml.deep_learning import CNN3DConfig as ExportedCNNConfig
    from src.ml.deep_learning import HyperspectralPatchDataset as ExportedDataset

    assert ExportedCNNConfig is CNN3DConfig
    assert ExportedDataset is HyperspectralPatchDataset


def test_trainer_smoke_loop():
    cube = np.random.default_rng(11).uniform(0.1, 0.9, size=(8, 8, 16)).astype(np.float32)
    dataset = HyperspectralPatchDataset(
        [
            {
                "cube": cube,
                "plant_id": "p0",
                "dataset_id": "fixture",
                "label": "healthy",
            },
            {
                "cube": cube + 0.1,
                "plant_id": "p1",
                "dataset_id": "fixture",
                "label": "diseased",
            },
        ],
        patch_height=8,
        patch_width=8,
        spectral_bands=16,
        label_to_id={"healthy": 0, "diseased": 1},
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    model = make_models()[0]
    trained, result = Trainer(
        TrainerConfig(learning_rate=1e-3, epochs=2, device="cpu", seed=42)
    ).fit(model, loader, loader)
    assert len(result["history"]) >= 1
    assert torch.isfinite(
        trained(torch.randn(2, 1, 16, 8, 8))
    ).all()
