import { api, ApiError } from './client';
import type {
  TemporalEvaluation, TemporalObservation, TemporalProjection, TemporalStatus, TemporalTimeline,
} from '../types/temporalDemo';

class TemporalEvidenceError extends Error {}

const rate = (value: number) => Number.isFinite(value) && value >= 0 && value <= 1;
const signedFraction = (value: number) => Number.isFinite(value) && Math.abs(value) <= 1;

function requireEvidence(valid: boolean, message = 'The temporal demonstration returned invalid evidence.'): void {
  if (!valid) throw new TemporalEvidenceError(message);
}

function verifyProvenance(response: TemporalStatus | TemporalTimeline | TemporalProjection | TemporalEvaluation | TemporalObservation) {
  requireEvidence(response?.experiment_id === 'synthetic_temporal' && response.data_provenance === 'synthetic_only'
    && response.scientific_validation === false && response.independent_real_validation === false
    && response.public_inference_eligible === false);
}

export async function loadTemporalEvidence(signal: AbortSignal) {
  const status = await api.getTemporalStatus(signal);
  verifyProvenance(status);
  requireEvidence(status.available && status.report_availability === 'verified', status.report_availability === 'missing'
    ? 'Verified temporal evidence is missing.' : 'The temporal demonstration evidence failed verification.');

  const [timeline, projection, evaluation] = await Promise.all([
    api.getTemporalTimeline(signal), api.getTemporalProjection(signal), api.getTemporalEvaluation(signal),
  ]);
  for (const response of [timeline, projection, evaluation]) {
    verifyProvenance(response);
    requireEvidence(typeof response.sequence_id === 'string' && response.sequence_id === status.sequence_id);
  }
  const { historical_days: days, projection_horizons_days: horizons, forecast_origin_day: origin } = timeline;
  requireEvidence(typeof timeline.scene_id === 'string' && timeline.scene_id.length > 0
    && Number.isSafeInteger(timeline.seed) && Number.isSafeInteger(timeline.observation_interval_days)
    && timeline.observation_interval_days > 0 && Array.isArray(timeline.limitations)
    && timeline.limitations.every((note) => typeof note === 'string')
    && Array.isArray(timeline.scene_shape_hwc) && timeline.scene_shape_hwc.length === 3
    && timeline.scene_shape_hwc.every((dimension) => Number.isSafeInteger(dimension) && dimension > 0)
    && timeline.scene_shape_hwc[2] === timeline.spectral_band_count
    && timeline.coordinate_system === 'scene_row_column' && timeline.band_axis === 'zero_based_band_index'
    && Array.isArray(days) && days.length > 1 && days[days.length - 1] === origin
    && days.every((day, index) => Number.isSafeInteger(day) && day >= 0 && (index === 0 || day > days[index - 1]))
    && Array.isArray(horizons) && horizons.length > 0
    && projection.evidence_type === 'model_synthetic_projection' && evaluation.evidence_type === 'held_out_synthetic_evaluation'
    && projection.forecast_origin_day === origin && evaluation.forecast_origin_day === origin
    && Array.isArray(projection.fitting_days) && projection.fitting_days.length === days.length
    && projection.fitting_days.every((day, index) => day === days[index])
    && Array.isArray(projection.predictions) && projection.predictions.length === horizons.length
    && Array.isArray(evaluation.results) && evaluation.results.length === horizons.length);
  requireEvidence(horizons.every((horizon, index) => {
    const prediction = projection.predictions[index];
    const measured = evaluation.results[index];
    return Number.isSafeInteger(horizon) && horizon > 0 && (index === 0 || horizon > horizons[index - 1])
      && prediction?.horizon_days === horizon && measured?.horizon_days === horizon
      && prediction.simulation_day === origin + horizon && measured.simulation_day === prediction.simulation_day
      && [prediction.trend_fraction, prediction.persistence_fraction, measured.observed_stress_fraction].every(rate)
      && prediction.trend_fraction === measured.trend_fraction && prediction.persistence_fraction === measured.persistence_fraction
      && [measured.trend_absolute_error, measured.persistence_absolute_error].every(rate)
      && [measured.trend_signed_error, measured.persistence_signed_error].every(signedFraction);
  }) && evaluation.error_unit === 'fraction' && evaluation.signed_error_definition === 'predicted_minus_observed');
  requireEvidence([evaluation.metrics?.trend, evaluation.metrics?.persistence].every((metrics) =>
    metrics && rate(metrics.mae) && rate(metrics.rmse) && signedFraction(metrics.mean_signed_error)));
  return { timeline, projection, evaluation };
}

export async function loadTemporalFrame(day: number, timeline: TemporalTimeline, signal: AbortSignal) {
  const frame = await api.getTemporalObservation(day, signal);
  verifyProvenance(frame);
  const [height, width, bands] = timeline.scene_shape_hwc;
  const mask = frame.simulated_stress_mask;
  const spectrum = (values: number[] | null) => Array.isArray(values) && values.length === bands && values.every(Number.isFinite);
  requireEvidence(frame.evidence_type === 'procedural_synthetic_history' && frame.sequence_id === timeline.sequence_id
    && frame.scene_id === timeline.scene_id && frame.simulation_day === day
    && Array.isArray(frame.scene_shape_hwc) && frame.scene_shape_hwc.length === 3
    && frame.scene_shape_hwc.every((dimension, index) => dimension === timeline.scene_shape_hwc[index])
    && frame.spectral_band_count === bands && frame.band_axis === timeline.band_axis
    && Array.isArray(mask) && mask.length === height
    && mask.every((row) => Array.isArray(row) && row.length === width && row.every((cell) => typeof cell === 'boolean'))
    && spectrum(frame.mean_spectrum)
    && (frame.mean_simulated_normal_spectrum === null || spectrum(frame.mean_simulated_normal_spectrum))
    && (frame.mean_simulated_stress_spectrum === null || spectrum(frame.mean_simulated_stress_spectrum)));
  const stressPixels = mask.reduce((total, row) => total + row.filter(Boolean).length, 0);
  requireEvidence(frame.valid_pixel_count === height * width && frame.simulated_stress_pixel_count === stressPixels
    && frame.simulated_normal_pixel_count === frame.valid_pixel_count - stressPixels
    && frame.simulated_stress_fraction === stressPixels / frame.valid_pixel_count);
  return frame;
}

export function temporalError(error: unknown): string {
  if (error instanceof TemporalEvidenceError) return error.message;
  if (error instanceof ApiError) {
    if (error.status === 503) return 'Verified temporal evidence is unavailable (HTTP 503).';
    if (error.status === 404) return 'This historical observation is unavailable (HTTP 404).';
    return `The temporal demonstration could not be loaded (HTTP ${error.status}).`;
  }
  if (error instanceof SyntaxError) return 'The temporal demonstration returned invalid evidence.';
  return 'The temporal demonstration backend could not be reached.';
}
