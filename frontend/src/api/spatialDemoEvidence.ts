import { ApiError, SPATIAL_DEMO_IMAGE_PATH, api } from './client';
import { SPATIAL_MODEL_IDS, type SpatialDemoEvaluation, type SpatialDemoMap, type SpatialDemoStatus } from '../types/spatialDemo';

const classes = ['simulated_normal', 'simulated_stress'] as const;
const partitions = ['train', 'validation', 'test', 'visualization'] as const;

class EvidenceError extends Error {}

function requireEvidence(valid: boolean, message = 'The spatial demonstration returned invalid evidence.'): void {
  if (!valid) throw new EvidenceError(message);
}

function count(value: number): boolean {
  return Number.isSafeInteger(value) && value >= 0;
}

function nonnegative(value: number): boolean {
  return Number.isFinite(value) && value >= 0;
}

function rate(value: number): boolean {
  return nonnegative(value) && value <= 1;
}

function label(value: unknown): boolean {
  return typeof value === 'string' && value.trim().length > 0;
}

function dimensions(values: number[], length: number): boolean {
  return Array.isArray(values) && values.length === length && values.every((value) => count(value) && value > 0);
}

function verifyMetrics(metrics: SpatialDemoEvaluation['majority_baseline']['metrics']): boolean {
  return [metrics.accuracy, metrics.balanced_accuracy, metrics.precision_macro, metrics.recall_macro, metrics.f1_macro].every(rate)
    && metrics.confusion_matrix.length === classes.length
    && metrics.confusion_matrix.every((row) => row.length === classes.length && row.every(count))
    && classes.every((className, index) => {
      const row = metrics.per_class[className];
      return [row.precision, row.recall, row.f1].every(rate) && count(row.support)
        && row.support === metrics.confusion_matrix[index].reduce((sum, value) => sum + value, 0)
        && metrics.predicted_class_counts[className] === metrics.confusion_matrix.reduce((sum, values) => sum + values[index], 0);
    });
}

function verifyEvaluation(evaluation: SpatialDemoEvaluation): void {
  const { configuration: config, models, majority_baseline: baseline } = evaluation;
  requireEvidence(dimensions(config.scene_shape_hwc, 3) && count(config.patch_size) && config.patch_size > 0
    && config.patch_stride === config.patch_size && count(config.seed) && label(config.generator)
    && nonnegative(evaluation.total_seconds) && label(evaluation.evaluation_unit) && label(evaluation.evaluation_methodology)
    && classes.every((name, index) => config.class_order[index] === name)
    && evaluation.class_mapping['0'] === classes[0] && evaluation.class_mapping['1'] === classes[1]
    && (evaluation.peak_process_working_set_bytes == null || count(evaluation.peak_process_working_set_bytes))
    && partitions.every((key) => count(evaluation.partitions[key].scene_count) && count(evaluation.partitions[key].patch_count))
    && classes.includes(baseline.majority_class) && baseline.selection_partition === 'train'
    && verifyMetrics(baseline.metrics));

  for (const id of SPATIAL_MODEL_IDS) {
    const model = models[id];
    requireEvidence(label(model.architecture) && count(model.parameter_count) && model.parameter_count > 0
      && count(model.selected_epoch) && model.selected_epoch > 0 && nonnegative(model.training_seconds)
      && nonnegative(model.test_loss) && rate(model.selected_validation_f1_macro) && verifyMetrics(model.metrics)
      && typeof model.checkpoint_sha256 === 'string' && /^[a-f0-9]{64}$/.test(model.checkpoint_sha256)
      && Array.isArray(model.history) && model.history.every((entry, index) => entry.epoch === index + 1
        && nonnegative(entry.train_loss) && nonnegative(entry.validation_loss) && rate(entry.validation_f1_macro))
      && (!model.history.length || model.history.some((entry) => entry.epoch === model.selected_epoch
        && entry.validation_f1_macro === model.selected_validation_f1_macro)));
  }
}

function matchingGrid<T>(grid: T[][], rows: number, cols: number): boolean {
  return Array.isArray(grid) && grid.length === rows
    && grid.every((row) => Array.isArray(row) && row.length === cols);
}

function verifyMap(map: SpatialDemoMap, evaluation: SpatialDemoEvaluation): void {
  const [rows, cols] = map.patch_grid_shape;
  const [height, width] = map.scene_shape_hwc;
  const [patchHeight, patchWidth] = map.patch_size;
  requireEvidence(dimensions(map.patch_grid_shape, 2) && dimensions(map.scene_shape_hwc, 3)
    && dimensions(map.patch_size, 2) && map.patch_size.every((size) => size === evaluation.configuration.patch_size)
    && map.scene_shape_hwc.every((size, index) => size === evaluation.configuration.scene_shape_hwc[index])
    && rows === Math.floor(height / patchHeight) && cols === Math.floor(width / patchWidth)
    && map.class_order.length === classes.length && classes.every((name, index) => map.class_order[index] === name)
    && map.class_mapping['0'] === classes[0] && map.class_mapping['1'] === classes[1]
    && label(map.scene_id) && map.checkpoint_sha256 === evaluation.models.hybrid.checkpoint_sha256
    && map.ground_truth_class_grid === null && map.unscored_class_value === -1
    && label(map.ground_truth_availability) && label(map.display_semantics)
    && map.image_url === SPATIAL_DEMO_IMAGE_PATH
    && matchingGrid(map.class_grid, rows, cols) && matchingGrid(map.patch_coverage, rows, cols)
    && matchingGrid(map.class_probability_grid, rows, cols));

  const predicted = { simulated_normal: 0, simulated_stress: 0 };
  map.class_grid.forEach((row, rowIndex) => row.forEach((id, colIndex) => {
    const covered = map.patch_coverage[rowIndex][colIndex];
    const scores = map.class_probability_grid[rowIndex][colIndex];
    if (covered === false) {
      requireEvidence(id === map.unscored_class_value && scores === null);
      return;
    }
    requireEvidence(covered === true && (id === 0 || id === 1) && (scores === null
      || (Array.isArray(scores) && scores.length === 2 && scores.every(rate)
        && Math.abs(scores[0] + scores[1] - 1) <= 1e-6 && id === (scores[1] > scores[0] ? 1 : 0))));
    if (id !== -1) predicted[map.class_order[id]] += 1;
  }));

  requireEvidence(classes.every((name) => predicted[name] === map.predicted_class_counts[name])
    && map.full_patch_count === rows * cols && map.scored_patch_count === predicted.simulated_normal + predicted.simulated_stress
    && map.covered_pixel_count === map.scored_patch_count * patchHeight * patchWidth);
}

export async function loadSpatialDemo(signal: AbortSignal) {
  const status = await api.getSpatialDemoStatus({ signal });
  verifyProvenance(status);
  if (status.available === false && status.report_availability === 'missing') {
    throw new EvidenceError('The verified spatial demonstration evidence is missing.');
  }
  requireEvidence(status.available === true && status.report_availability === 'verified'
    && Array.isArray(status.available_architectures) && status.available_architectures.length === SPATIAL_MODEL_IDS.length);

  const [evaluation, map] = await Promise.all([
    api.getSpatialDemoEvaluation({ signal }), api.getSpatialDemoMap({ signal }),
  ]);
  try {
    verifyProvenance(evaluation);
    verifyProvenance(map);
    verifyEvaluation(evaluation);
    requireEvidence(SPATIAL_MODEL_IDS.every((id) => status.available_architectures.includes(evaluation.models[id].architecture)));
    verifyMap(map, evaluation);
  } catch (error) {
    if (error instanceof TypeError) throw new EvidenceError('The spatial demonstration returned invalid evidence.');
    throw error;
  }
  return { evaluation, map };
}

function verifyProvenance(response: SpatialDemoEvaluation | SpatialDemoMap | SpatialDemoStatus): void {
  requireEvidence(response?.experiment_id === 'synthetic_spatial' && response.data_provenance === 'synthetic_only'
    && response.scientific_validation === false && response.independent_real_validation === false
    && response.public_inference_eligible === false && Array.isArray(response.limitations)
    && response.limitations.every(label));
}

export function spatialDemoError(error: unknown): string {
  if (error instanceof EvidenceError) return error.message;
  if (error instanceof ApiError && error.status === 503) {
    return 'Verified spatial demonstration evidence is unavailable (HTTP 503).';
  }
  if (error instanceof SyntaxError) {
    return 'The spatial demonstration returned invalid evidence.';
  }
  return error instanceof ApiError
    ? `The spatial demonstration backend returned HTTP ${error.status}.`
    : 'The spatial demonstration backend is unavailable.';
}
