export const SPATIAL_MODEL_IDS = ['cnn3d', 'vit', 'hybrid'] as const;
export type SpatialModelId = typeof SPATIAL_MODEL_IDS[number];
export type SpatialClass = 'simulated_normal' | 'simulated_stress';
export type SpatialClassId = -1 | 0 | 1;
export type SpatialClassCounts = Record<SpatialClass, number>;
export type SpatialShape = [height: number, width: number];
export type SpatialSceneShape = [...SpatialShape, bands: number];
export type SpatialScorePair = [number, number];

export interface SpatialDemoRequestOptions {
  signal?: AbortSignal;
}

interface SpatialProvenance {
  data_provenance: 'synthetic_only';
  scientific_validation: false;
  independent_real_validation: false;
  public_inference_eligible: false;
}

interface SpatialDemoResponse extends SpatialProvenance {
  experiment_id: 'synthetic_spatial';
  limitations: string[];
}

export interface SpatialDemoStatus extends SpatialDemoResponse {
  available: boolean;
  report_availability: 'verified' | 'missing' | 'invalid';
  available_architectures: string[];
}

type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

interface SpatialExperimentConfiguration extends SpatialProvenance {
  mode: 'full';
  seed: number;
  threads: number;
  noise_std: number;
  max_epochs: number;
  epochs: number;
  device: 'cpu';
  batch_size: number;
  num_workers: number;
  interop_threads: number;
  optimizer: string;
  learning_rate: number;
  weight_decay: number;
  gradient_clip_norm: number;
  loss: string;
  generator: string;
  preprocessing: string;
  scene_shape_hwc: SpatialSceneShape;
  patch_size: number;
  patch_stride: number;
  patch_label_policy: string;
  mixed_patch_interpretation: string;
  checkpoint_selection: string;
  class_order: SpatialClass[];
  transformer_projection_grid: SpatialSceneShape;
  architectures: Record<string, Record<string, JsonValue>>;
  software: Record<string, string>;
}

interface SpatialPatchCounts {
  patch_count: number;
  class_counts: SpatialClassCounts;
  mixed_patch_count: number;
  tie_patch_count: number;
  excluded_patch_count: number;
}

interface SpatialSceneEvidence extends SpatialPatchCounts {
  scene_id: string;
  generator_seed: string;
  cube_sha256: string;
  stress_mask_sha256: string;
}

interface SpatialPartitionEvidence extends SpatialPatchCounts {
  scene_count: number;
  scenes: SpatialSceneEvidence[];
}

interface SpatialClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface SpatialEvaluatedMetrics {
  accuracy: number;
  balanced_accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  confusion_matrix: [[number, number], [number, number]];
  per_class: Record<SpatialClass, SpatialClassMetrics>;
  predicted_class_counts: SpatialClassCounts;
}

interface SpatialTrainingEpoch {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  validation_f1_macro: number;
  optimizer_steps_cumulative: number;
}

export interface SpatialModelEvaluation {
  architecture: string;
  metrics: SpatialEvaluatedMetrics;
  test_loss: number;
  history: SpatialTrainingEpoch[];
  selected_epoch: number;
  selected_validation_f1_macro: number;
  epochs_completed: number;
  optimizer_steps: number;
  training_seconds: number;
  parameter_count: number;
  trainable_parameter_count: number;
  parameters_with_gradients: number;
  checkpoint_sha256: string;
}

type SpatialClassMapping = Record<'0' | '1', SpatialClass>;

export interface SpatialDemoEvaluation extends SpatialDemoResponse {
  configuration: SpatialExperimentConfiguration;
  partitions: Record<'train' | 'validation' | 'test' | 'visualization', SpatialPartitionEvidence>;
  class_mapping: SpatialClassMapping;
  models: Record<SpatialModelId, SpatialModelEvaluation>;
  majority_baseline: {
    majority_class: SpatialClass;
    selection_partition: 'train';
    metrics: SpatialEvaluatedMetrics;
  };
  evaluation_unit: string;
  evaluation_methodology: string;
  total_seconds: number;
  peak_process_working_set_bytes: number | null;
}

export interface SpatialDemoMap extends SpatialDemoResponse {
  scene_id: string;
  generator_seed: string;
  checkpoint_sha256: string;
  map_type: string;
  scene_shape_hwc: SpatialSceneShape;
  patch_size: SpatialShape;
  patch_grid_shape: SpatialShape;
  display_shape: SpatialShape;
  full_patch_count: number;
  scored_patch_count: number;
  skipped_invalid_full_patch_count: number;
  edge_pixel_count: number;
  valid_pixel_count: number;
  covered_pixel_count: number;
  patch_coverage: boolean[][];
  class_grid: SpatialClassId[][];
  unscored_class_value: -1;
  class_order: SpatialClass[];
  class_mapping: SpatialClassMapping;
  class_probability_grid: (SpatialScorePair | null)[][];
  predicted_class_counts: SpatialClassCounts;
  ground_truth_class_grid: null;
  ground_truth_availability: string;
  display_semantics: string;
  image_url: string;
}
