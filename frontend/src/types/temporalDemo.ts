interface TemporalEvidence {
  experiment_id: 'synthetic_temporal';
  data_provenance: 'synthetic_only';
  scientific_validation: false;
  independent_real_validation: false;
  public_inference_eligible: false;
  limitations: string[];
}

export interface TemporalStatus extends TemporalEvidence {
  available: boolean;
  report_availability: 'verified' | 'missing' | 'invalid';
  sequence_id: string | null;
}

interface SequenceEvidence extends TemporalEvidence {
  sequence_id: string;
}

interface SequenceMetadata extends SequenceEvidence {
  scene_id: string;
  seed: number;
  generator_version: string;
  scene_shape_hwc: [height: number, width: number, bands: number];
  spectral_band_count: number;
  cube_dtype: 'float32';
  coordinate_system: 'scene_row_column';
  band_axis: 'zero_based_band_index';
  spectral_measurement_scale: 'dimensionless_simulated_values';
  mask_method: 'procedural_ellipse_boundary';
  spectral_indicator: {
    method: 'mean_gain_bands_minus_mean_loss_bands';
    gain_band_indices_inclusive: [number, number];
    loss_band_indices_inclusive: [number, number];
  };
}

export interface TemporalTimeline extends SequenceMetadata {
  observation_interval_days: number;
  historical_days: number[];
  forecast_origin_day: number;
  projection_horizons_days: number[];
}

interface PixelCounts {
  valid_pixel_count: number;
  simulated_stress_pixel_count: number;
  simulated_normal_pixel_count: number;
}

export interface TemporalObservation extends SequenceMetadata, PixelCounts {
  evidence_type: 'procedural_synthetic_history';
  simulation_day: number;
  simulated_stress_fraction: number;
  mean_spectrum: number[];
  mean_simulated_normal_spectrum: number[] | null;
  mean_simulated_stress_spectrum: number[] | null;
  spectral_contrast: number;
  simulated_stress_mask: boolean[][];
}

interface Horizon {
  simulation_day: number;
  horizon_days: number;
}

interface ProjectionPoint extends Horizon {
  trend_raw_fraction: number;
  trend_fraction: number;
  trend_clipped: boolean;
  persistence_fraction: number;
}

export interface TemporalProjection extends SequenceEvidence {
  evidence_type: 'model_synthetic_projection';
  forecast_origin_day: number;
  fitting_days: number[];
  trend_model: {
    method: 'ordinary_least_squares';
    intercept_fraction_at_day_zero: number;
    slope_fraction_per_day: number;
    bounding: 'clip_to_unit_interval';
  };
  persistence_model: { method: 'last_historical_fraction'; anchor_fraction: number };
  predictions: ProjectionPoint[];
}

interface EvaluationPoint extends Horizon, PixelCounts {
  observed_stress_fraction: number;
  trend_fraction: number;
  persistence_fraction: number;
  trend_signed_error: number;
  trend_absolute_error: number;
  persistence_signed_error: number;
  persistence_absolute_error: number;
}

export interface TemporalMetrics {
  mae: number;
  rmse: number;
  mean_signed_error: number;
}

export interface TemporalEvaluation extends SequenceEvidence {
  evidence_type: 'held_out_synthetic_evaluation';
  forecast_origin_day: number;
  error_unit: 'fraction';
  signed_error_definition: 'predicted_minus_observed';
  metrics: { trend: TemporalMetrics; persistence: TemporalMetrics };
  results: EvaluationPoint[];
}
