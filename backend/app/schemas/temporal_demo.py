"""Strict JSON contracts for the approved synthetic temporal experiment."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
Rate = Annotated[float, Field(ge=0, le=1)]
SignedError = Annotated[float, Field(ge=-1, le=1)]
Name = Annotated[str, Field(min_length=1, max_length=128)]
Limitation = Annotated[str, Field(min_length=1, max_length=320)]
Shape = Annotated[list[Positive], Field(min_length=3, max_length=3)]
SpectralWindow = Annotated[list[Count], Field(min_length=2, max_length=2)]
Spectrum = Annotated[list[float], Field(min_length=204, max_length=204)]
MaskRow = Annotated[list[bool], Field(min_length=32, max_length=32)]
StressMask = Annotated[list[MaskRow], Field(min_length=32, max_length=32)]
HistoricalDays = Annotated[list[Count], Field(min_length=5, max_length=5)]
FutureDays = Annotated[list[Positive], Field(min_length=3, max_length=3)]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class TemporalEvidence(StrictModel):
    experiment_id: Literal["synthetic_temporal"]
    data_provenance: Literal["synthetic_only"]
    scientific_validation: Literal[False]
    independent_real_validation: Literal[False]
    public_inference_eligible: Literal[False]
    limitations: Annotated[list[Limitation], Field(min_length=1, max_length=12)]

    @model_validator(mode="before")
    @classmethod
    def exact_flags(cls, data):
        if isinstance(data, dict) and any(data.get(key) is not False for key in (
            "scientific_validation", "independent_real_validation", "public_inference_eligible",
        )):
            raise ValueError("Synthetic evidence flags must be false.")
        return data


class TemporalStatus(TemporalEvidence):
    available: bool
    report_availability: Literal["verified", "missing", "invalid"]
    sequence_id: Name | None = None


class SequenceEvidence(TemporalEvidence):
    sequence_id: Name


class GeneratorParameters(StrictModel):
    base_ellipse_radii_pixels: Annotated[list[Annotated[float, Field(gt=0)]], Field(min_length=2, max_length=2)]
    radius_growth_divisor_days: Positive
    initial_stress_strength: Rate
    stress_strength_growth_divisor_days: Positive
    uniform_noise_absolute_limit: Rate


class ExperimentConfiguration(SequenceEvidence):
    seed: Seed
    generator_version: Name
    historical_days: HistoricalDays
    held_out_days: FutureDays
    generator_parameters: GeneratorParameters
    numpy_version: Name
    matplotlib_version: Name


class SpectralIndicator(StrictModel):
    method: Literal["mean_gain_bands_minus_mean_loss_bands"]
    gain_band_indices_inclusive: SpectralWindow
    loss_band_indices_inclusive: SpectralWindow


class SequenceMetadata(SequenceEvidence):
    scene_id: Name
    seed: Seed
    generator_version: Name
    scene_shape_hwc: Shape
    spectral_band_count: Positive
    cube_dtype: Literal["float32"]
    coordinate_system: Literal["scene_row_column"]
    band_axis: Literal["zero_based_band_index"]
    spectral_measurement_scale: Literal["dimensionless_simulated_values"]
    mask_method: Literal["procedural_ellipse_boundary"]
    spectral_indicator: SpectralIndicator


class TemporalTimeline(SequenceMetadata):
    observation_interval_days: Positive
    historical_days: HistoricalDays
    forecast_origin_day: Count
    projection_horizons_days: FutureDays


class PixelCounts(StrictModel):
    valid_pixel_count: Positive
    simulated_stress_pixel_count: Count
    simulated_normal_pixel_count: Count


class ObservationData(PixelCounts):
    simulation_day: Count
    simulated_stress_fraction: Rate
    mean_spectrum: Spectrum
    mean_simulated_normal_spectrum: Spectrum | None
    mean_simulated_stress_spectrum: Spectrum | None
    spectral_contrast: float
    simulated_stress_mask: StressMask


class HistoricalObservations(SequenceEvidence):
    evidence_type: Literal["procedural_synthetic_history"]
    scene_id: Name
    observations: Annotated[list[ObservationData], Field(min_length=5, max_length=5)]


class TemporalObservation(SequenceMetadata, ObservationData):
    evidence_type: Literal["procedural_synthetic_history"]


class Horizon(StrictModel):
    simulation_day: Positive
    horizon_days: Positive


class ProjectionPoint(Horizon):
    trend_raw_fraction: float
    trend_fraction: Rate
    trend_clipped: bool
    persistence_fraction: Rate


class TrendModel(StrictModel):
    method: Literal["ordinary_least_squares"]
    intercept_fraction_at_day_zero: float
    slope_fraction_per_day: float
    bounding: Literal["clip_to_unit_interval"]


class PersistenceModel(StrictModel):
    method: Literal["last_historical_fraction"]
    anchor_fraction: Rate


class TemporalProjection(SequenceEvidence):
    evidence_type: Literal["model_synthetic_projection"]
    forecast_origin_day: Count
    fitting_days: HistoricalDays
    trend_model: TrendModel
    persistence_model: PersistenceModel
    predictions: Annotated[list[ProjectionPoint], Field(min_length=3, max_length=3)]


class EvaluationPoint(Horizon, PixelCounts):
    observed_stress_fraction: Rate
    trend_fraction: Rate
    persistence_fraction: Rate
    trend_signed_error: SignedError
    trend_absolute_error: Rate
    persistence_signed_error: SignedError
    persistence_absolute_error: Rate


class ModelMetrics(StrictModel):
    mae: Rate
    rmse: Rate
    mean_signed_error: SignedError


class TemporalMetrics(StrictModel):
    trend: ModelMetrics
    persistence: ModelMetrics


class TemporalEvaluation(SequenceEvidence):
    evidence_type: Literal["held_out_synthetic_evaluation"]
    forecast_origin_day: Count
    error_unit: Literal["fraction"]
    signed_error_definition: Literal["predicted_minus_observed"]
    metrics: TemporalMetrics
    results: Annotated[list[EvaluationPoint], Field(min_length=3, max_length=3)]
