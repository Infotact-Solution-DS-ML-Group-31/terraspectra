"""Schemas for the pinned synthetic spatial experiment and its API views."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_serializer, model_validator


CLASS_ORDER = ("simulated_normal", "simulated_stress")
MODEL_NAMES = {"cnn3d": "Compact3DCNN", "vit": "CompactVisionTransformer", "hybrid": "Hybrid3DCNNViT"}
LIMITATIONS = (
    "The models were trained using generated synthetic hyperspectral scenes.",
    "Evaluation used four held-out synthetic scenes. Patches within each scene are correlated observations.",
    "These results do not establish real crop disease accuracy.",
    "Patch classification is not validated disease segmentation.",
    "No 21-day disease forecast has been validated.",
)

Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Rate = Annotated[float, Field(ge=0, le=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Shape2 = Annotated[list[Positive], Field(min_length=2, max_length=2)]
Shape3 = Annotated[list[Positive], Field(min_length=3, max_length=3)]
ClassName = Literal["simulated_normal", "simulated_stress"]
ClassCounts = dict[ClassName, Count]
ProbabilityPair = Annotated[list[Rate], Field(min_length=2, max_length=2)]
ConfusionRow = Annotated[list[Count], Field(min_length=2, max_length=2)]
ConfusionMatrix = Annotated[list[ConfusionRow], Field(min_length=2, max_length=2)]
ClassId = Annotated[int, Field(ge=-1, le=1)]


class EvidenceModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Provenance(EvidenceModel):
    data_provenance: Literal["synthetic_only"]
    scientific_validation: Literal[False]
    independent_real_validation: Literal[False]
    public_inference_eligible: Literal[False]

    @model_validator(mode="before")
    @classmethod
    def exact_flags(cls, data):
        if isinstance(data, dict) and any(data.get(key) is not False for key in (
            "scientific_validation", "independent_real_validation", "public_inference_eligible",
        )):
            raise ValueError("Synthetic evidence flags must be false.")
        return data


class ExperimentConfiguration(Provenance):
    mode: Literal["full"]
    seed: Count
    threads: Positive
    noise_std: Nonnegative
    max_epochs: Positive
    epochs: Positive
    device: Literal["cpu"]
    batch_size: Positive
    num_workers: Count
    interop_threads: Positive
    optimizer: str
    learning_rate: Nonnegative
    weight_decay: Nonnegative
    gradient_clip_norm: Nonnegative
    loss: str
    generator: str
    preprocessing: str
    scene_shape_hwc: Shape3
    patch_size: Positive
    patch_stride: Positive
    patch_label_policy: str
    mixed_patch_interpretation: str
    checkpoint_selection: str
    class_order: list[ClassName]
    transformer_projection_grid: Shape3
    architectures: dict[str, dict[str, JsonValue]]
    software: dict[str, str]


class PatchCounts(EvidenceModel):
    patch_count: Count
    class_counts: ClassCounts
    mixed_patch_count: Count
    tie_patch_count: Count
    excluded_patch_count: Count


class SceneEvidence(PatchCounts):
    scene_id: str
    generator_seed: Count
    cube_sha256: Digest
    stress_mask_sha256: Digest

    @field_serializer("generator_seed", when_used="json")
    def serialize_seed(self, seed: int) -> str:
        return str(seed)


class PartitionEvidence(PatchCounts):
    scene_count: Positive
    scenes: list[SceneEvidence]


class DatasetEvidence(Provenance):
    partitions: dict[str, PartitionEvidence]


class AggregateMetrics(EvidenceModel):
    accuracy: Rate
    balanced_accuracy: Rate
    precision_macro: Rate
    recall_macro: Rate
    f1_macro: Rate
    confusion_matrix: ConfusionMatrix


class SavedMetrics(AggregateMetrics):
    class_names: dict[str, ClassName]
    loss: Nonnegative
    per_class_support: ClassCounts


class ClassMetrics(EvidenceModel):
    precision: Rate
    recall: Rate
    f1: Rate
    support: Count


class EvaluatedMetrics(AggregateMetrics):
    per_class: dict[ClassName, ClassMetrics]
    predicted_class_counts: ClassCounts


class TrainingSummary(EvidenceModel):
    selected_epoch: Positive
    selected_validation_f1_macro: Rate
    epochs_completed: Positive
    optimizer_steps: Positive
    training_seconds: Nonnegative
    parameter_count: Positive
    trainable_parameter_count: Positive
    parameters_with_gradients: Count
    checkpoint_sha256: Digest


class SavedModel(TrainingSummary):
    test_metrics: SavedMetrics
    checkpoint_path: str


class SavedEvaluation(Provenance):
    evaluation_unit: str
    seed: Count
    mode: Literal["full"]
    models: dict[str, SavedModel]
    total_seconds: Nonnegative
    peak_process_working_set_bytes: Count | None


class TrainingEpoch(EvidenceModel):
    epoch: Positive
    train_loss: Nonnegative
    validation_loss: Nonnegative
    validation_f1_macro: Rate
    optimizer_steps_cumulative: Positive


class ModelEvaluation(TrainingSummary):
    architecture: str
    metrics: EvaluatedMetrics
    test_loss: Nonnegative
    history: list[TrainingEpoch]


class MajorityBaseline(EvidenceModel):
    majority_class: ClassName
    selection_partition: Literal["train"] = "train"
    metrics: EvaluatedMetrics


class MapData(Provenance):
    scene_id: str
    generator_seed: Count
    checkpoint_sha256: Digest
    map_type: str
    patch_size: Shape2
    patch_grid_shape: Shape2
    display_shape: Shape2
    full_patch_count: Count
    scored_patch_count: Count
    skipped_invalid_full_patch_count: Count
    edge_pixel_count: Count
    valid_pixel_count: Count
    covered_pixel_count: Count
    patch_coverage: list[list[bool]]
    class_grid: list[list[ClassId]]
    unscored_class_value: Literal[-1]
    class_order: list[ClassName]
    class_probability_grid: list[list[ProbabilityPair | None]]

    @field_serializer("generator_seed", when_used="json")
    def serialize_seed(self, seed: int) -> str:
        return str(seed)


class SavedMap(MapData):
    image_path: Literal["synthetic_spatial_prediction.png"]


class DemoResponse(Provenance):
    experiment_id: Literal["synthetic_spatial"] = "synthetic_spatial"
    limitations: tuple[str, ...] = LIMITATIONS


class SpatialDemoStatus(DemoResponse):
    available: bool
    report_availability: Literal["verified", "missing", "invalid"]
    available_architectures: list[str]


class SpatialDemoEvaluation(DemoResponse):
    configuration: ExperimentConfiguration
    partitions: dict[str, PartitionEvidence]
    class_mapping: dict[str, ClassName]
    models: dict[str, ModelEvaluation]
    majority_baseline: MajorityBaseline
    evaluation_unit: str
    evaluation_methodology: str
    total_seconds: Nonnegative
    peak_process_working_set_bytes: Count | None


class SpatialDemoMap(DemoResponse, MapData):
    scene_shape_hwc: Shape3
    class_mapping: dict[str, ClassName]
    predicted_class_counts: ClassCounts
    ground_truth_class_grid: None = None
    ground_truth_availability: str
    display_semantics: str
    image_url: str
