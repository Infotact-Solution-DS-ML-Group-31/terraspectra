"""Read and verify the approved spatial demo without importing model code."""

from collections import Counter
from dataclasses import dataclass
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from pydantic import TypeAdapter

from backend.app.config import REPORTS_DIR
from backend.app.schemas.spatial_demo import (
    CLASS_ORDER, MODEL_NAMES, DatasetEvidence, EvaluatedMetrics, ExperimentConfiguration,
    MajorityBaseline, ModelEvaluation, SavedEvaluation, SavedMap, SpatialDemoEvaluation,
    SpatialDemoMap, TrainingEpoch,
)


PROVENANCE = {
    "data_provenance": "synthetic_only", "scientific_validation": False,
    "independent_real_validation": False, "public_inference_eligible": False,
}
DEMO_ROOT = REPORTS_DIR / "synthetic_spatial"
MANIFEST = Path(__file__).with_name("spatial_demo_integrity.json")
IMAGE_NAME = "synthetic_spatial_prediction.png"
IMAGE_URL = "/api/spatial-demo/prediction-map/image"
TEXT_LIMIT = 256 * 1024
FILE_LIMITS = {
    "experiment_config.json": TEXT_LIMIT,
    "dataset_summary.json": TEXT_LIMIT,
    "evaluation_summary.json": TEXT_LIMIT,
    "training_histories.json": TEXT_LIMIT,
    "test_predictions.csv": TEXT_LIMIT,
    "spatial_prediction_summary.json": TEXT_LIMIT,
    IMAGE_NAME: 2 * 1024 * 1024,
}
CLASS_MAPPING = {str(index): name for index, name in enumerate(CLASS_ORDER)}
METRIC_NAMES = ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro")
HISTORY_ADAPTER = TypeAdapter(dict[str, list[TrainingEpoch]])
CSV_COLUMNS = (
    "architecture", "scene_id", "row", "col", "stress_pixels", "target", "prediction",
    "simulated_normal_probability", "simulated_stress_probability",
)


class SpatialDemoUnavailable(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _check(condition: bool) -> None:
    if not condition:
        raise SpatialDemoUnavailable("report_invalid")


def _read_bounded(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise SpatialDemoUnavailable("report_missing")
    if path.stat().st_size > limit:
        raise SpatialDemoUnavailable("report_oversized")
    with path.open("rb") as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise SpatialDemoUnavailable("report_oversized")
    return content


def _json(content: bytes):
    def finite_float(value: str) -> float:
        result = float(value)
        _check(math.isfinite(result))
        return result

    def reject_constant(_: str):
        raise SpatialDemoUnavailable("report_invalid")

    def unique_keys(pairs: list[tuple[str, object]]) -> dict:
        result = dict(pairs)
        _check(len(result) == len(pairs))
        return result

    return json.loads(content.decode("utf-8"), parse_float=finite_float,
                      parse_constant=reject_constant, object_pairs_hook=unique_keys)


def _approved_pins() -> dict[str, str]:
    manifest = _json(_read_bounded(MANIFEST, 8192))
    _check(isinstance(manifest, dict) and manifest.get("experiment_id") == "synthetic_spatial")
    return manifest["sha256"]


@dataclass(frozen=True)
class SpatialDemoBundle:
    evaluation: SpatialDemoEvaluation
    prediction_map: SpatialDemoMap
    image: bytes


class SpatialDemoService:
    def __init__(self, root: Path = DEMO_ROOT, *, pins: dict[str, str] | None = None):
        self.root = root.absolute()
        self._pins = pins

    def _read_report(self, name: str, expected_digest: str) -> bytes:
        if name not in FILE_LIMITS:
            raise SpatialDemoUnavailable("report_unsafe")
        expected_path = self.root / name
        resolved = expected_path.resolve()
        if self.root.resolve() != self.root or resolved != expected_path or resolved.parent != self.root:
            raise SpatialDemoUnavailable("report_unsafe")
        data = _read_bounded(resolved, FILE_LIMITS[name])
        if hashlib.sha256(data).hexdigest() != expected_digest:
            raise SpatialDemoUnavailable("report_integrity_failed")
        return data

    def load(self) -> SpatialDemoBundle:
        try:
            pins = _approved_pins() if self._pins is None else self._pins
            _check(isinstance(pins, dict) and set(pins) == set(FILE_LIMITS))
            _check(all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in pins.values()))
            contents = {name: self._read_report(name, pins[name]) for name in FILE_LIMITS}
            return _validate_bundle(contents)
        except SpatialDemoUnavailable:
            raise
        except FileNotFoundError:
            raise SpatialDemoUnavailable("report_missing") from None
        except (ValueError, KeyError, TypeError, OverflowError, OSError, RuntimeError, csv.Error):
            raise SpatialDemoUnavailable("report_invalid") from None


def _validate_partitions(dataset: DatasetEvidence, config: ExperimentConfiguration) -> None:
    counts = {"train": 12, "validation": 4, "test": 4, "visualization": 1}
    _check(set(dataset.partitions) == set(counts))
    height, width, _ = config.scene_shape_hwc
    patches_per_scene = (height // config.patch_size) * (width // config.patch_size)
    all_scenes = []
    for name, part in dataset.partitions.items():
        _check(part.scene_count == len(part.scenes) == counts[name])
        _check(part.patch_count == patches_per_scene * part.scene_count)
        for record in [part, *part.scenes]:
            _check(set(record.class_counts) == set(CLASS_ORDER) and sum(record.class_counts.values()) == record.patch_count)
            _check(record.tie_patch_count <= record.mixed_patch_count <= record.patch_count and record.excluded_patch_count == 0)
        for scene in part.scenes:
            _check(scene.patch_count == patches_per_scene)
        for label in CLASS_ORDER:
            _check(part.class_counts[label] == sum(scene.class_counts[label] for scene in part.scenes))
            _check(part.class_counts[label] > 0)
        for field in ("mixed_patch_count", "tie_patch_count"):
            _check(getattr(part, field) == sum(getattr(scene, field) for scene in part.scenes))
        all_scenes.extend(part.scenes)
    for field in ("scene_id", "generator_seed", "cube_sha256"):
        _check(len({getattr(scene, field) for scene in all_scenes}) == len(all_scenes))


def _valid_scores(values: list[float]) -> bool:
    return len(values) == 2 and all(0 <= value <= 1 for value in values) and math.isclose(sum(values), 1, abs_tol=1e-6)


def _prediction_matrices(content: bytes, config: ExperimentConfiguration, dataset: DatasetEvidence) -> dict:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""), strict=True)
    _check(tuple(reader.fieldnames or []) == CSV_COLUMNS)
    scenes = dataset.partitions["test"].scenes
    patch = config.patch_size
    height, width, _ = config.scene_shape_hwc
    expected = {(scene.scene_id, row, col) for scene in scenes
                for row in range(0, height, patch) for col in range(0, width, patch)}
    matrices = {model: [[0, 0], [0, 0]] for model in MODEL_NAMES}
    seen = {model: set() for model in MODEL_NAMES}
    truth_by_patch = {}
    for row in reader:
        _check(set(row) == set(CSV_COLUMNS) and all(value is not None for value in row.values()))
        model = row["architecture"]
        key = (row["scene_id"], int(row["row"]), int(row["col"]))
        _check(model in matrices and key in expected and key not in seen[model])
        stress = int(row["stress_pixels"])
        target = CLASS_ORDER.index(row["target"])
        prediction = CLASS_ORDER.index(row["prediction"])
        _check(0 <= stress <= patch**2 and target == int(2 * stress > patch**2))
        _check(truth_by_patch.setdefault(key, stress) == stress)
        scores = [float(row[f"{label}_probability"]) for label in CLASS_ORDER]
        _check(_valid_scores(scores) and prediction == int(scores[1] > scores[0]))
        seen[model].add(key)
        matrices[model][target][prediction] += 1
    _check(all(keys == expected for keys in seen.values()))
    class_counts = {scene.scene_id: Counter() for scene in scenes}
    for (scene_id, _, _), stress in truth_by_patch.items():
        class_counts[scene_id][CLASS_ORDER[int(2 * stress > patch**2)]] += 1
    _check(all(class_counts[scene.scene_id] == scene.class_counts for scene in scenes))
    return matrices


def _metrics(matrix: list[list[int]]) -> EvaluatedMetrics:
    support = [sum(row) for row in matrix]
    predicted = [sum(col) for col in zip(*matrix)]
    correct = [matrix[index][index] for index in range(2)]
    by_class = {}
    for label, actual, guessed, hits in zip(CLASS_ORDER, support, predicted, correct):
        by_class[label] = {
            "support": actual, "precision": hits / guessed if guessed else 0.0,
            "recall": hits / actual if actual else 0.0,
            "f1": 2 * hits / (actual + guessed) if actual + guessed else 0.0,
        }
    macro = {name: sum(row[name] for row in by_class.values()) / 2 for name in ("precision", "recall", "f1")}
    return EvaluatedMetrics(
        accuracy=sum(correct) / sum(support), balanced_accuracy=macro["recall"],
        precision_macro=macro["precision"], recall_macro=macro["recall"], f1_macro=macro["f1"],
        confusion_matrix=matrix, per_class=by_class, predicted_class_counts=dict(zip(CLASS_ORDER, predicted)),
    )


def _models(saved, histories, matrices, config, dataset) -> dict[str, ModelEvaluation]:
    _check(set(saved.models) == set(histories) == set(MODEL_NAMES))
    steps = math.ceil(dataset.partitions["train"].patch_count / config.batch_size)
    test_counts = dataset.partitions["test"].class_counts
    models = {}
    for name, model in saved.models.items():
        history = histories[name]
        _check(len(history) == model.epochs_completed == config.epochs and 1 <= config.epochs <= config.max_epochs)
        for index, entry in enumerate(history, start=1):
            _check(entry.epoch == index and entry.optimizer_steps_cumulative == index * steps)
        selected = max(history, key=lambda entry: entry.validation_f1_macro)
        _check(model.selected_epoch == selected.epoch and model.selected_validation_f1_macro == selected.validation_f1_macro)
        _check(model.optimizer_steps == history[-1].optimizer_steps_cumulative)
        _check(model.parameters_with_gradients <= model.trainable_parameter_count <= model.parameter_count)
        metrics = _metrics(matrices[name])
        recorded = model.test_metrics
        _check(recorded.class_names == CLASS_MAPPING and recorded.confusion_matrix == metrics.confusion_matrix)
        _check(recorded.per_class_support == test_counts == {label: row.support for label, row in metrics.per_class.items()})
        _check(all(math.isclose(getattr(recorded, key), getattr(metrics, key), abs_tol=1e-12) for key in METRIC_NAMES))
        models[name] = ModelEvaluation(
            **model.model_dump(exclude={"test_metrics", "checkpoint_path"}),
            architecture=MODEL_NAMES[name], metrics=metrics, test_loss=recorded.loss, history=history,
        )
    return models


def _map_view(saved: SavedMap, config: ExperimentConfiguration, dataset: DatasetEvidence, hybrid_digest: str) -> SpatialDemoMap:
    scene = dataset.partitions["visualization"].scenes[0]
    rows, cols = saved.patch_grid_shape
    height, width, _ = config.scene_shape_hwc
    patch = config.patch_size
    _check(saved.scene_id == scene.scene_id and saved.generator_seed == scene.generator_seed)
    _check(saved.checkpoint_sha256 == hybrid_digest and tuple(saved.class_order) == CLASS_ORDER)
    _check(saved.patch_size == [patch, patch] and saved.display_shape == [height, width])
    _check((rows, cols) == (height // patch, width // patch))
    for grid in (saved.class_grid, saved.patch_coverage, saved.class_probability_grid):
        _check(len(grid) == rows and all(len(row) == cols for row in grid))
    predictions = Counter()
    for class_row, coverage_row, score_row in zip(saved.class_grid, saved.patch_coverage, saved.class_probability_grid):
        for label, covered, scores in zip(class_row, coverage_row, score_row):
            if covered:
                _check(scores is not None and _valid_scores(scores) and label == int(scores[1] > scores[0]))
                predictions[CLASS_ORDER[label]] += 1
            else:
                _check(label == saved.unscored_class_value and scores is None)
    scored = sum(predictions.values())
    _check(rows * cols == saved.full_patch_count == scene.patch_count)
    _check(scored == saved.scored_patch_count and saved.skipped_invalid_full_patch_count == rows * cols - scored)
    _check(saved.edge_pixel_count == height * width - rows * cols * patch**2)
    _check(saved.covered_pixel_count == scored * patch**2 <= saved.valid_pixel_count <= height * width)
    return SpatialDemoMap(
        **saved.model_dump(exclude={"image_path"}), scene_shape_hwc=config.scene_shape_hwc,
        class_mapping=CLASS_MAPPING, predicted_class_counts={name: predictions[name] for name in CLASS_ORDER},
        ground_truth_availability="Aggregate labels are recorded for this scene. A machine-readable patch label grid was not saved.",
        display_semantics="One classification per patch, expanded to its pixel footprint for display. No independent pixel classifications.",
        image_url=IMAGE_URL,
    )


def _validate_bundle(contents: dict[str, bytes]) -> SpatialDemoBundle:
    config = ExperimentConfiguration.model_validate(_json(contents["experiment_config.json"]))
    dataset = DatasetEvidence.model_validate(_json(contents["dataset_summary.json"]))
    saved = SavedEvaluation.model_validate(_json(contents["evaluation_summary.json"]))
    histories = HISTORY_ADAPTER.validate_python(_json(contents["training_histories.json"]), strict=True)
    spatial = SavedMap.model_validate(_json(contents["spatial_prediction_summary.json"]))
    image = contents[IMAGE_NAME]
    _check(image.startswith(b"\x89PNG\r\n\x1a\n"))
    _check(config.seed == saved.seed and config.mode == saved.mode and config.patch_stride == config.patch_size)
    _check(config.scene_shape_hwc == [32, 32, 204] and config.patch_size == 8)
    _check(tuple(config.class_order) == CLASS_ORDER and set(config.architectures) == set(MODEL_NAMES))
    _validate_partitions(dataset, config)
    matrices = _prediction_matrices(contents["test_predictions.csv"], config, dataset)
    models = _models(saved, histories, matrices, config, dataset)
    train_counts = dataset.partitions["train"].class_counts
    test_counts = dataset.partitions["test"].class_counts
    majority = max(CLASS_ORDER, key=train_counts.__getitem__)
    matrix = [[test_counts[label] if predicted == majority else 0 for predicted in CLASS_ORDER] for label in CLASS_ORDER]
    evaluation = SpatialDemoEvaluation(
        **PROVENANCE, configuration=config, partitions=dataset.partitions,
        class_mapping=CLASS_MAPPING, models=models, evaluation_unit=saved.evaluation_unit,
        majority_baseline=MajorityBaseline(majority_class=majority, metrics=_metrics(matrix)),
        evaluation_methodology=(
            "The run assigned scenes to disjoint partitions before extracting non-overlapping patches. "
            "Validation macro F1 selected checkpoints before test evaluation. Metrics pool patches across "
            "four held-out scenes. Division by zero yields zero for per-class precision, recall or F1. "
            "The majority baseline uses training patch counts, with class order breaking ties."
        ),
        total_seconds=saved.total_seconds, peak_process_working_set_bytes=saved.peak_process_working_set_bytes,
    )
    return SpatialDemoBundle(evaluation, _map_view(spatial, config, dataset, models["hybrid"].checkpoint_sha256), image)
