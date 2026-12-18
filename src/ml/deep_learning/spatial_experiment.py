"""Reproducible CPU comparison of spatial models using synthetic scenes."""

from __future__ import annotations

import copy
import csv
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.ml.deep_learning.checkpoints import CheckpointError, load_checkpoint, save_checkpoint
from src.ml.deep_learning.cnn3d import Compact3DCNN
from src.ml.deep_learning.config import CNN3DConfig, HybridConfig, VisionTransformerConfig
from src.ml.deep_learning.evaluation import evaluate_logits
from src.ml.deep_learning.hybrid_model import Hybrid3DCNNViT
from src.ml.deep_learning.spatial_prediction import MAX_BATCH_SIZE, checked_logits, predict_spatial, save_visualization
from src.ml.deep_learning.synthetic_spatial_dataset import (
    BANDS,
    CLASS_NAMES,
    GENERATOR,
    PATCH_LABEL_POLICY,
    PATCH_SIZE,
    SCENE_SHAPE,
    SYNTHETIC_PROVENANCE,
    SyntheticPatchDataset,
    generate_partitions,
)
from src.ml.deep_learning.trainer import set_deterministic_seed
from src.ml.deep_learning.vision_transformer import CompactVisionTransformer


CNN = CNN3DConfig(spectral_bands=BANDS, base_channels=4, embedding_dim=16)
VIT = VisionTransformerConfig(
    spectral_bands=BANDS, embedding_dim=16, depth=1, num_heads=2, mlp_dim=32,
    patch_spectral=12, patch_height=4, patch_width=4,
)
HYBRID = HybridConfig(cnn=CNN, transformer=VIT, fusion_dim=16)
MODELS = {
    "cnn3d": (Compact3DCNN, CNN),
    "vit": (CompactVisionTransformer, VIT),
    "hybrid": (Hybrid3DCNNViT, HYBRID),
}
CLASS_MAP = dict(enumerate(CLASS_NAMES))
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
GRADIENT_CLIP_NORM = 1.0
SELECTION_RULE = "Highest validation macro F1; earliest epoch wins exact ties."


@dataclass(frozen=True)
class SpatialExperimentConfig:
    mode: str = "smoke"
    seed: int = 42
    threads: int = 4
    noise_std: float = 0.015
    max_epochs: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("smoke", "full"):
            raise ValueError("Mode must be smoke or full.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("CPU thread count must be a positive integer.")
        if not math.isfinite(self.noise_std) or not 0 <= self.noise_std <= 1:
            raise ValueError("Observation noise must be finite and between 0 and 1.")
        cap = 1 if self.mode == "smoke" else 10
        if self.max_epochs is not None and (type(self.max_epochs) is not int or not 1 <= self.max_epochs <= cap):
            raise ValueError(f"{self.mode} mode supports at most {cap} epochs.")

    @property
    def epochs(self) -> int:
        return self.max_epochs or (1 if self.mode == "smoke" else 10)


def validate_transformer_coverage(config: VisionTransformerConfig) -> tuple[int, int, int]:
    if config.spectral_bands != BANDS:
        raise ValueError(f"The experiment requires {BANDS} spectral bands.")
    axes = (BANDS, PATCH_SIZE, PATCH_SIZE)
    sizes = (config.patch_spectral, config.patch_height, config.patch_width)
    if any(size <= 0 or axis % size for axis, size in zip(axes, sizes)):
        raise ValueError("Transformer projection must cover all spectral bands and spatial positions.")
    spectral, rows, cols = (axis // size for axis, size in zip(axes, sizes))
    if spectral * rows * cols + 1 > 1025:
        raise ValueError("Transformer projection exceeds positional embedding capacity.")
    return spectral, rows, cols


def _loader(dataset: SyntheticPatchDataset, *, shuffle_seed: int | None = None) -> DataLoader:
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    return DataLoader(dataset, batch_size=MAX_BATCH_SIZE, shuffle=generator is not None, generator=generator)


def _evaluate(model: nn.Module, loader: DataLoader) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    logits_all, truth_all = [], []
    total_loss = 0.0
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = checked_logits(model, inputs)
            total_loss += float(nn.functional.cross_entropy(logits, targets, reduction="sum"))
            logits_all.append(logits.cpu())
            truth_all.append(targets.cpu())
        logits = torch.cat(logits_all)
        truth = torch.cat(truth_all).numpy()
        probabilities = logits.softmax(dim=1).numpy()
    if not math.isfinite(total_loss) or not np.isfinite(probabilities).all():
        raise ValueError("Evaluation produced a non-finite loss or probability.")
    metrics = evaluate_logits(truth, logits.numpy(), CLASS_MAP)
    metrics["loss"] = total_loss / len(truth)
    metrics["per_class_support"] = {
        name: int(np.count_nonzero(truth == index)) for index, name in CLASS_MAP.items()
    }
    return metrics, truth, probabilities


def fit_select(
    model: nn.Module, train: DataLoader, validation: DataLoader, epochs: int,
) -> dict:
    """Fit with AdamW and restore the earliest epoch with the best validation F1."""
    if epochs < 1 or not len(train) or not len(validation):
        raise ValueError("Fitting requires at least one epoch and nonempty loaders.")
    start = perf_counter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    steps = 0
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    updated_parameter_count = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        samples = 0
        for inputs, targets in train:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(checked_logits(model, inputs), targets)
            if not torch.isfinite(loss):
                raise ValueError("Training produced a non-finite loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total_loss += float(loss.detach()) * len(targets)
            samples += len(targets)
        validation_metrics, _, _ = _evaluate(model, validation)
        f1 = validation_metrics["f1_macro"]
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / samples,
            "validation_loss": validation_metrics["loss"],
            "validation_f1_macro": f1,
            "optimizer_steps_cumulative": steps,
        })
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            updated_parameter_count = sum(p.numel() for p in model.parameters() if p.grad is not None)

    model.load_state_dict(best_state)
    return {
        "history": history,
        "selected_epoch": best_epoch,
        "selected_validation_f1_macro": best_f1,
        "epochs_completed": len(history),
        "optimizer_steps": steps,
        "training_seconds": perf_counter() - start,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "parameters_with_gradients": updated_parameter_count,
    }


def _checkpoint_metadata(architecture: str, settings: SpatialExperimentConfig, selected_epoch: int) -> dict:
    return {
        **SYNTHETIC_PROVENANCE,
        "architecture": architecture,
        "architecture_config": asdict(MODELS[architecture][1]),
        "training_status": "synthetic_smoke_test_only",
        "evaluation_status": "synthetic_software_only",
        "spectral_bands": BANDS,
        "band_order": "generator order, zero-based indices 0–203",
        "input_layout": [1, BANDS, PATCH_SIZE, PATCH_SIZE],
        "preprocessing": "none",
        "num_classes": len(CLASS_NAMES),
        "class_order": list(CLASS_NAMES),
        "seed": settings.seed,
        "experiment_mode": settings.mode,
        "selected_epoch": selected_epoch,
    }


def _restore_selected(architecture: str, path: Path, metadata: dict, trusted_checksum: str) -> nn.Module:
    model_type, config = MODELS[architecture]
    model = model_type(config)
    loaded = load_checkpoint(
        path, model=model, expected_spectral_bands=BANDS,
        expected_num_classes=len(CLASS_NAMES), expected_checksum=trusted_checksum,
    )
    if loaded != metadata or any(loaded.get(key) != value for key, value in SYNTHETIC_PROVENANCE.items()):
        raise CheckpointError("Checkpoint does not match the pinned synthetic run metadata.")
    if loaded.get("training_status") != "synthetic_smoke_test_only":
        raise CheckpointError("Checkpoint is not marked for synthetic-only execution.")
    return model.eval()


def write_json(path: Path, report: dict) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _prediction_rows(architecture: str, dataset: SyntheticPatchDataset, truth: np.ndarray, scores: np.ndarray) -> list[dict]:
    return [
        {
            "architecture": architecture,
            "scene_id": record.scene_id,
            "row": record.row,
            "col": record.col,
            "stress_pixels": record.stress_pixels,
            "target": CLASS_NAMES[target],
            "prediction": CLASS_NAMES[score.argmax()],
            "simulated_normal_probability": float(score[0]),
            "simulated_stress_probability": float(score[1]),
        }
        for record, target, score in zip(dataset.records, truth, scores, strict=True)
    ]


def run_experiment(settings: SpatialExperimentConfig, output: Path) -> dict:
    """Train all architectures, freeze selection, evaluate and export one run."""
    start = perf_counter()
    grid = validate_transformer_coverage(VIT)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(settings.threads)
    partitions = generate_partitions(settings.mode, settings.seed, settings.noise_std)
    write_json(output / "experiment_config.json", {
        **SYNTHETIC_PROVENANCE,
        **asdict(settings),
        "epochs": settings.epochs,
        "device": "cpu",
        "batch_size": MAX_BATCH_SIZE,
        "num_workers": 0,
        "interop_threads": torch.get_num_interop_threads(),
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "loss": "cross_entropy",
        "generator": GENERATOR,
        "preprocessing": "none",
        "scene_shape_hwc": list(SCENE_SHAPE),
        "patch_size": PATCH_SIZE,
        "patch_stride": PATCH_SIZE,
        "patch_label_policy": PATCH_LABEL_POLICY,
        "mixed_patch_interpretation": "One label summarizes all 64 pixels. Ties are retained.",
        "checkpoint_selection": SELECTION_RULE,
        "class_order": list(CLASS_NAMES),
        "transformer_projection_grid": list(grid),
        "architectures": {name: asdict(config) for name, (_, config) in MODELS.items()},
        "software": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
    })
    write_json(output / "dataset_summary.json", {
        **SYNTHETIC_PROVENANCE,
        "partitions": {split: dataset.summary() for split, dataset in partitions.items()},
    })

    (output / "checkpoints").mkdir()
    fitting, manifests = {}, {}
    validation = _loader(partitions["validation"])
    for name, (model_type, config) in MODELS.items():
        set_deterministic_seed(settings.seed)
        train = _loader(partitions["train"], shuffle_seed=settings.seed)
        model = model_type(config)
        metrics = fit_select(model, train, validation, settings.epochs)
        fitting[name] = metrics
        path = output / "checkpoints" / f"{name}.pt"
        metadata = _checkpoint_metadata(name, settings, metrics["selected_epoch"])
        artifact = save_checkpoint(path, model=model, metadata=metadata)
        manifests[name] = path, metadata, artifact["artifact_checksum_sha256"]

    test = _loader(partitions["test"])
    tested, predictions, comparisons = {}, [], []
    for name, (path, metadata, digest) in manifests.items():
        model = _restore_selected(name, path, metadata, digest)
        metrics, truth, probabilities = _evaluate(model, test)
        summary = {key: value for key, value in fitting[name].items() if key != "history"}
        tested[name] = {
            **summary,
            "test_metrics": metrics,
            "checkpoint_path": path.relative_to(output).as_posix(),
            "checkpoint_sha256": digest,
        }
        comparisons.append({
            "architecture": name, **summary,
            **{key: value for key, value in metrics.items() if isinstance(value, float)},
        })
        predictions.extend(_prediction_rows(name, partitions["test"], truth, probabilities))

    scene = partitions["visualization"].scenes[0]
    hybrid = _restore_selected("hybrid", *manifests["hybrid"])
    spatial = predict_spatial(hybrid, scene.cube)
    image = output / "synthetic_spatial_prediction.png"
    save_visualization(scene, spatial, image)
    write_json(output / "spatial_prediction_summary.json", {
        **SYNTHETIC_PROVENANCE,
        "scene_id": scene.scene_id,
        "generator_seed": scene.seed,
        "checkpoint_sha256": manifests["hybrid"][2],
        "image_path": image.name,
        **spatial.summary(),
    })
    write_json(output / "training_histories.json", {name: result["history"] for name, result in fitting.items()})
    _write_csv(output / "model_comparison.csv", comparisons)
    _write_csv(output / "test_predictions.csv", predictions)
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    result = {
        **SYNTHETIC_PROVENANCE,
        "evaluation_unit": "8 x 8 patch; patches are grouped within held-out synthetic scenes",
        "seed": settings.seed,
        "mode": settings.mode,
        "models": tested,
        "total_seconds": perf_counter() - start,
        "peak_process_working_set_bytes": peak,
    }
    write_json(output / "evaluation_summary.json", result)
    return result
