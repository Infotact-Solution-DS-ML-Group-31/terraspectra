/**
 * TypeScript interfaces matching TerraSpectra backend API schemas.
 * All types are strictly derived from FastAPI Pydantic models.
 */

// ─────────────────────────── Health ───────────────────────────────────────
export interface HealthResponse {
  status: 'healthy' | 'degraded';
  version: string;
  platform: string;
  timestamp: string;
  local_cubes_available: number;
  metadata_records: number;
}

// ─────────────────────────── Datasets ─────────────────────────────────────
export interface DatasetSummary {
  image_id: string;
  shape: [number, number, number];
  spectral_bands: number;
  data_type: string;
  file_size_mb: number;
  calibration_status: string;
  has_wavelength_calibration: boolean;
  pathogen: string;
  replicate: number;
  sample: number;
  part: string;
  date: string;
}

export interface DatasetMetadata {
  image_id: string;
  replicate: number;
  pathogen: string;
  sample: number;
  part: string;
  date: string;
  imaging_distance_cm: number | null;
  integration_time_ms: number;
  weather: string;
  plant_id: string;
  organ_id: string;
  calibration_status: string;
  verified_wavelengths: boolean;
  scientific_disclaimer: string;
}

// ─────────────────────────── Spectral ─────────────────────────────────────
export interface SpectralBandPoint {
  band_index: number;
  wavelength_nm: number | null;
  mean: number;
  median: number;
  std: number | null;
  q25: number | null;
  q75: number | null;
}

export interface SpectralProfileResponse {
  image_id: string;
  spectral_axis: 'wavelength_nm' | 'zero_based_band_indices';
  total_bands: number;
  has_verified_wavelengths: boolean;
  data: SpectralBandPoint[];
  scientific_notes: string[];
}

// ─────────────────────────── ROI ──────────────────────────────────────────
export interface RoiPixelCounts {
  visible_necrotic_lesion: number;
  visually_unaffected_adjacent_stem: number;
  preserved_comparison_stem: number;
  lesion_bearing_stem_total: number;
  unannotated_stem_margin: number;
  overlap_pixels: number;
}

export interface DivergenceStats {
  max_abs_diff_band: number;
  max_abs_diff_value: number;
  lesion_mean_at_max_band?: number;
  comparison_mean_at_max_band?: number;
  unaffected_mean_at_max_band?: number;
  mean_abs_diff_all_bands: number;
  top_5_divergent_bands: number[];
}

export interface RoiAnalysisResponse {
  image_id: string;
  spectral_axis: string;
  wavelength_calibration: string;
  region_pixel_counts: RoiPixelCounts;
  pairwise_divergence: Record<
    'lesion_vs_adjacent_unaffected' | 'lesion_vs_comparison_stem' | 'adjacent_unaffected_vs_comparison_stem',
    DivergenceStats
  >;
  scientific_disclaimers: string[];
}

// ─────────────────────────── Quality ──────────────────────────────────────
export interface QualityMetricsResponse {
  image_id: string;
  nan_count: number;
  inf_count: number;
  min_value: number;
  max_value: number;
  values_exceeding_1_count: number;
  values_exceeding_1_percentage: number;
  has_values_exceeding_1: boolean;
  affected_bands_exceeding_1: number[];
  warnings: string[];
  scientific_notes: string[];
}

// ─────────────────────────── Reports ──────────────────────────────────────
export interface ReportSummary {
  id: string;
  title: string;
  type: 'json' | 'markdown';
  description: string;
  filename: string;
}

export interface ReportDetail {
  id: string;
  title: string;
  type: 'json' | 'markdown';
  content: string | Record<string, unknown>;
}

// ─────────────────────────── App State ────────────────────────────────────
export type ViewId =
  | 'overview'
  | 'dataset-explorer'
  | 'spectral-analytics'
  | 'roi-comparison'
  | 'pca-analysis'
  | 'clustering'
  | 'quality-reports'
  | 'dataset-upload'
  | 'model-explorer'
  | 'spatial-intelligence'
  | 'temporal-intelligence'
  | 'disease-prediction'
  | 'gis-dashboard';

interface GeospatialAreaUnits {
  square_metres: number;
  hectares: number;
  acres: number;
}

export interface GeospatialAnomalyArea {
  raster_id: string;
  provenance: 'synthetic' | 'uploaded';
  threshold: number;
  comparison: 'greater_than_or_equal';
  score_method: string;
  area_method: 'projected_affine_pixel_area';
  crs: string;
  pixel_area_square_metres: number;
  valid_pixel_count: number;
  anomalous_pixel_count: number;
  anomaly_coverage_fraction: number | null;
  anomalous_area: GeospatialAreaUnits;
  valid_area: GeospatialAreaUnits;
}

export type CubeId = '2436' | '2973' | '3079';

export interface PcaSpectralAxis {
  axis_type: 'wavelength_nm' | 'zero_based_band_index';
  axis_label: string;
  values: Array<number>;
  calibration_status: string;
}

export interface PcaCubeSummary {
  image_id: string;
  status: 'analyzed' | 'skipped';
  available: boolean;
  spectral_axis?: PcaSpectralAxis;
  spectral_features_per_pixel?: number;
  valid_pixel_count?: number;
  fit_sample_count?: number;
  cumulative_explained_variance_ratio?: number;
  region_distributions_available: boolean;
  region_distributions_reason?: string;
  scientific_disclaimer: string;
}

export interface PcaExplainedVariancePoint {
  component: 'PC1' | 'PC2' | 'PC3';
  explained_variance_ratio: number;
  cumulative_explained_variance_ratio: number;
}

export interface PcaExplainedVarianceResponse {
  image_id: string;
  independent_fit: boolean;
  cumulative_explained_variance_ratio: number;
  data: PcaExplainedVariancePoint[];
  spectral_axis: PcaSpectralAxis;
}

export interface PcaLoadingPoint {
  spectral_position: number;
  pc1: number;
  pc2: number;
  pc3: number;
}

export interface PcaLoadingResponse {
  image_id: string;
  independent_fit: boolean;
  spectral_axis: PcaSpectralAxis;
  data: PcaLoadingPoint[];
}

export interface PcaSpatialPoint {
  row: number;
  column: number;
  pc1: number | null;
  pc2: number | null;
  pc3: number | null;
  valid_pixel_count: number;
}

export interface PcaSpatialScoresResponse {
  image_id: string;
  independent_fit: boolean;
  width: number;
  height: number;
  downsampled_width: number;
  downsampled_height: number;
  data: PcaSpatialPoint[];
  spectral_axis: PcaSpectralAxis;
}

// ─────────────────────────── Clustering (Phase F3) ────────────────────────
export interface ClusteringSpectralAxis {
  axis_type: 'wavelength_nm' | 'zero_based_band_index';
  axis_label: string;
  values: number[];
  calibration_status: string;
}

export interface ClusterSizeInfo {
  cluster_id: number;
  pixel_count: number;
  percentage: number;
  mean_within_cluster_std: number;
}

export interface PosthocRoiComparison {
  note: string;
  contingency_counts: Record<string, Record<string, number>>;
  adjusted_rand_index_vs_visual_roi: number | null;
  normalized_mutual_info_vs_visual_roi: number | null;
}

export interface ClusteringKResult {
  k: number;
  inertia_standardized: number;
  silhouette_score: number | null;
  silhouette_sample_size: number;
  cluster_sizes: ClusterSizeInfo[];
  seed_stability_ari_mean: number | null;
  seed_stability_ari_min: number | null;
  spatial_block_stability_ari: number | null;
  posthoc_roi_comparison?: PosthocRoiComparison | null;
}

export interface ClusteringCubeSummary {
  image_id: string;
  status: 'analyzed' | 'skipped';
  available: boolean;
  reason?: string | null;
  spectral_axis?: ClusteringSpectralAxis | null;
  valid_pixel_count?: number | null;
  fit_sample_count?: number | null;
  silhouette_sample_size?: number | null;
  k_values: number[];
  k_results: Record<string, ClusteringKResult>;
  scientific_disclaimer: string;
}

export interface ClusterProfileSeries {
  cluster_id: number;
  pixel_count: number;
  percentage: number;
  mean_profile: number[];
  std_profile: number[];
}

export interface ClusteringProfilesResponse {
  image_id: string;
  k: number;
  independent_fit: boolean;
  spectral_axis: ClusteringSpectralAxis;
  clusters: ClusterProfileSeries[];
  scientific_disclaimer: string;
}

export interface ClusteringSpatialPoint {
  row: number;
  column: number;
  cluster_id: number | null;
  valid_pixel_count: number;
}

export interface ClusteringSpatialMapResponse {
  image_id: string;
  k: number;
  independent_fit: boolean;
  width: number;
  height: number;
  downsampled_width: number;
  downsampled_height: number;
  data: ClusteringSpatialPoint[];
  spectral_axis: ClusteringSpectralAxis;
  scientific_disclaimer: string;
}

export interface ModelMetrics {
  accuracy: number | null;
  balanced_accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  macro_precision: number | null;
  macro_recall: number | null;
  macro_f1: number | null;
  roc_auc: number | null;
  per_class: Record<string, Record<string, number | null>>;
}

export interface ModelEvaluation {
  model_id: string;
  model_version: string | null;
  evaluation_status: string;
  metrics: ModelMetrics | null;
  confusion_matrix: number[][] | null;
  confusion_matrix_labels: string[] | null;
  evaluation_sample_count: number | null;
  independent_biological_group_count: number | null;
  dataset_id: string | null;
  dataset_domain: string | null;
  protocol: string | null;
  training_curves: Record<string, number[]> | null;
  aggregation_method?: 'mean_seed_pooled_metrics' | null;
  evaluation_seed_count?: number | null;
  evaluation_prediction_count?: number | null;
  evaluation_seeds?: number[] | null;
  seed_metrics?: Record<string, ModelMetrics> | null;
  seed_confusion_matrices?: Record<string, number[][]> | null;
  seed_macro_f1_std?: number | null;
  reason: string | null;
  synthetic_metrics_are_not_reported: boolean;
  comparison_compatible: boolean;
}

export interface ModelEntry {
  model_id: string;
  model_family: string | null;
  display_name: string;
  architecture_type: string;
  model_version: string | null;
  availability_status: string;
  artifact_availability: string;
  artifact_checksum_status: string;
  artifact_checksum_sha256?: string | null;
  training_status: string;
  evaluation_status: string;
  training_dataset_id: string | null;
  dataset_provenance: string | null;
  crop_species?: string | null;
  task_definition?: string | null;
  disease_classes: string[] | null;
  class_mapping: Record<string, string> | null;
  biological_group_counts?: Record<string, number> | null;
  training_sample_count?: number | null;
  evaluation_sample_count?: number | null;
  evaluation_protocol?: string | null;
  framework?: string | null;
  framework_version?: string | null;
  expected_spectral_dimensions: Array<string | number> | null;
  input_dimensions?: Array<string | number> | null;
  required_spectral_bands: number | null;
  verified_wavelengths_required?: boolean | null;
  measurement_units?: string | null;
  calibration_requirements?: string[] | null;
  required_preprocessing: string[];
  preprocessing_config: Record<string, unknown>;
  architecture_config: Record<string, unknown>;
  evaluation: ModelEvaluation | null;
  parameter_count: number | null;
  synthetic_data: boolean;
  validation_status: string;
  inference_eligible: boolean;
  eligibility_rejection_reasons: string[];
  limitations: string[];
}

export interface ModelStatus {
  eligible_trained_model_count: number;
  eligible_model_ids: string[];
  model_count: number;
  model_family_count: number;
  trained_model_count: number;
  evaluated_model_count: number;
  synthetic_model_count: number;
  unavailable_model_count: number;
  invalid_manifest_count: number;
  invalid_manifests: Array<{ manifest: string; error: string; model_id?: string }>;
  scientific_inference_available: boolean;
}


/* VINIoT restricted experimental prediction */

export type VINIoTLabel = 'non' | 'oui' | 'sain';

export type ExperimentalModelFamily =
  | 'dummy_classifier'
  | 'logistic_regression'
  | 'random_forest'
  | 'rbf_svm'
  | 'spectral_mlp'
  | 'spectral_cnn1d';

export type ExperimentalArtifactFormat =
  | 'safe-classical-json-v1'
  | 'safe-classical-json-v2'
  | 'safe-spectral-neural-json-v1';

export type ExperimentalScoreType =
  | 'uncalibrated_class_probabilities'
  | 'decision_scores';

export interface ExperimentalDatasetStatus {
  dataset_id: string;
  dataset_name: string;
  source_doi: string;
  available: boolean;
  integrity_verified: boolean;
  feature_sha256: string | null;
  specimen_count: number;
  spectral_features: number;
  class_counts: Record<string, number>;
  verified_wavelengths: false;
  verified_measurement_units: false;
  verified_calibration: false;
  independent_biological_validation: false;
  public_inference_enabled: false;
  message: string;
}

export interface ExperimentalModelSummary {
  model_id: string;
  model_version: '1.0.0';
  display_name: string;
  model_family: ExperimentalModelFamily;
  configuration: 'baseline' | 'optimized' | 'final_spectral';
  artifact_format: ExperimentalArtifactFormat;
  artifact_checksum_sha256: string;
  spectral_features: number;
  training_sample_count: number;
  artifact_verified: true;
  validation_status: 'not_validated';
  public_inference_eligible: false;
  research_only: true;
}

export interface ExperimentalSpecimenSummary {
  specimen_id: string;
  original_label: VINIoTLabel;
  plot: string;
  variety: string;
  image_count: number;
  spectral_observations: number;
  spectral_features: number;
  included_in_final_training: true;
}

export interface ExperimentalPredictRequest {
  model_id: string;
  model_version: '1.0.0';
  specimen_id: string;
  acknowledge_research_only: true;
}

export interface ExperimentalPredictionResult {
  result_id: string;
  execution_mode: 'viniot_training_specimen_replay';
  dataset_id: string;
  source_doi: string;

  model_id: string;
  model_version: '1.0.0';
  model_family: ExperimentalModelFamily;
  artifact_format: ExperimentalArtifactFormat;

  artifact_checksum_sha256: string;
  manifest_sha256: string;
  feature_dataset_sha256: string;
  specimen_feature_sha256: string;

  specimen_id: string;
  plot: string;
  variety: string;
  input_feature_count: number;

  predicted_class: VINIoTLabel;
  recorded_label: VINIoTLabel;
  matches_recorded_label: boolean;

  scores: Record<VINIoTLabel, number> | null;
  score_type: ExperimentalScoreType | null;

  preprocessing_config: Record<string, unknown>;
  inference_duration_ms: number;
  created_at: string;

  included_in_final_training: true;
  independent_evaluation: false;
  verified_wavelengths: false;
  verified_measurement_units: false;
  verified_calibration: false;
  research_only: true;
  synthetic_data: false;
  validation_status: 'not_validated';
  public_inference_eligible: false;
  diagnostic_use_permitted: false;

  warnings: string[];
}
