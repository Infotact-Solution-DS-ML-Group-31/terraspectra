"""Load approved temporal reports without generating data or fitting a model."""

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from math import fsum, isclose, isfinite, prod
from pathlib import Path
import re
from stat import S_ISREG

from backend.app.config import REPORTS_DIR
from backend.app.schemas.temporal_demo import (
    ExperimentConfiguration, HistoricalObservations, ObservationData, PixelCounts,
    SequenceMetadata, TemporalEvaluation, TemporalObservation, TemporalProjection, TemporalTimeline,
)
from src.ml.temporal_demo import (
    EXPERIMENT_ID, FORECAST_ORIGIN_DAY, GAIN_BANDS, GENERATOR_VERSION, HELD_OUT_DAYS,
    HISTORICAL_DAYS, HISTORY_EVIDENCE, HORIZONS, LIMITATIONS, LOSS_BANDS,
    OBSERVATION_INTERVAL_DAYS, SCENE_SHAPE, sequence_id,
)
from src.ml.temporal_demo.projection import bounded_fraction, error_metrics, prediction_csv_rows


DEMO_ROOT = REPORTS_DIR / EXPERIMENT_ID
MANIFEST = Path(__file__).with_name("temporal_demo_integrity.json")
FILE_LIMITS = {
    "experiment_config.json": 16 * 1024,
    "sequence_summary.json": 16 * 1024,
    "historical_observations.json": 256 * 1024,
    "projection_results.json": 16 * 1024,
    "evaluation_summary.json": 16 * 1024,
    "temporal_predictions.csv": 8 * 1024,
    "spectral_progression.png": 1024 * 1024,
    "temporal_projection.png": 1024 * 1024,
}


class TemporalDemoUnavailable(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _check(valid: bool) -> None:
    if not valid:
        raise TemporalDemoUnavailable("report_invalid")


def _read_bounded(path: Path, limit: int) -> bytes:
    if path.resolve() != path:
        raise TemporalDemoUnavailable("report_unsafe")
    info = path.lstat()
    if not S_ISREG(info.st_mode):
        raise TemporalDemoUnavailable("report_unsafe")
    if info.st_size > limit:
        raise TemporalDemoUnavailable("report_oversized")
    with path.open("rb") as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise TemporalDemoUnavailable("report_oversized")
    return content


def _strict_json(content: bytes):
    def finite_float(value: str) -> float:
        number = float(value)
        _check(isfinite(number))
        return number

    def reject_constant(_: str):
        raise TemporalDemoUnavailable("report_invalid")

    def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value = dict(pairs)
        _check(len(pairs) == len(value))
        return value

    return json.loads(content.decode("utf-8"), parse_float=finite_float, parse_constant=reject_constant,
                      object_pairs_hook=unique_keys)


def _approved_pins() -> dict[str, str]:
    manifest = _strict_json(_read_bounded(MANIFEST.absolute(), 8 * 1024))
    _check(isinstance(manifest, dict) and set(manifest) == {"experiment_id", "sha256"}
           and manifest["experiment_id"] == EXPERIMENT_ID)
    return manifest["sha256"]


def _close(actual: float, expected: float) -> bool:
    return isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def _verify_counts(counts: PixelCounts, fraction: float) -> None:
    _check(counts.valid_pixel_count == prod(SCENE_SHAPE[:2]))
    _check(counts.simulated_normal_pixel_count + counts.simulated_stress_pixel_count == counts.valid_pixel_count)
    _check(_close(fraction, counts.simulated_stress_pixel_count / counts.valid_pixel_count))


def _verify_observation(observation: ObservationData) -> None:
    _verify_counts(observation, observation.simulated_stress_fraction)
    _check(sum(map(sum, observation.simulated_stress_mask)) == observation.simulated_stress_pixel_count)
    normal, stress = observation.mean_simulated_normal_spectrum, observation.mean_simulated_stress_spectrum
    _check((normal is None) == (observation.simulated_normal_pixel_count == 0))
    _check((stress is None) == (observation.simulated_stress_pixel_count == 0))
    for index, mean in enumerate(observation.mean_spectrum):
        component_sum = 0.0
        if normal is not None:
            component_sum += normal[index] * observation.simulated_normal_pixel_count
        if stress is not None:
            component_sum += stress[index] * observation.simulated_stress_pixel_count
        _check(_close(mean, component_sum / observation.valid_pixel_count))

    gain = observation.mean_spectrum[GAIN_BANDS[0]:GAIN_BANDS[1] + 1]
    loss = observation.mean_spectrum[LOSS_BANDS[0]:LOSS_BANDS[1] + 1]
    _check(_close(observation.spectral_contrast, fsum(gain) / len(gain) - fsum(loss) / len(loss)))


def _verify_projection(projection: TemporalProjection, evaluation: TemporalEvaluation, last_fraction: float) -> None:
    _check(projection.forecast_origin_day == evaluation.forecast_origin_day == FORECAST_ORIGIN_DAY)
    _check(tuple(projection.fitting_days) == HISTORICAL_DAYS)
    _check(_close(projection.persistence_model.anchor_fraction, last_fraction))
    for day, horizon, projected, measured in zip(HELD_OUT_DAYS, HORIZONS, projection.predictions, evaluation.results, strict=True):
        _check(projected.simulation_day == measured.simulation_day == day)
        _check(projected.horizon_days == measured.horizon_days == horizon)
        _verify_counts(measured, measured.observed_stress_fraction)
        raw = projection.trend_model.intercept_fraction_at_day_zero + projection.trend_model.slope_fraction_per_day * day
        _check(_close(projected.trend_raw_fraction, raw) and _close(projected.trend_fraction, bounded_fraction(raw)))
        _check(projected.trend_clipped == (projected.trend_raw_fraction != projected.trend_fraction))
        _check(_close(projected.persistence_fraction, last_fraction) and _close(measured.persistence_fraction, last_fraction))
        _check(_close(projected.trend_fraction, measured.trend_fraction))
        for model in ("trend", "persistence"):
            signed = getattr(measured, f"{model}_fraction") - measured.observed_stress_fraction
            _check(_close(getattr(measured, f"{model}_signed_error"), signed))
            _check(_close(getattr(measured, f"{model}_absolute_error"), abs(signed)))
    for model in ("trend", "persistence"):
        metrics = getattr(evaluation.metrics, model)
        signed_errors = [getattr(point, f"{model}_signed_error") for point in evaluation.results]
        _check(all(_close(getattr(metrics, key), expected) for key, expected in error_metrics(signed_errors).items()))


@dataclass(frozen=True)
class TemporalDemoBundle:
    timeline: TemporalTimeline
    observations: dict[int, TemporalObservation]
    projection: TemporalProjection
    evaluation: TemporalEvaluation


def _validate_bundle(contents: dict[str, bytes]) -> TemporalDemoBundle:
    config = ExperimentConfiguration.model_validate(_strict_json(contents["experiment_config.json"]))
    timeline = TemporalTimeline.model_validate(_strict_json(contents["sequence_summary.json"]))
    history = HistoricalObservations.model_validate(_strict_json(contents["historical_observations.json"]))
    projection = TemporalProjection.model_validate(_strict_json(contents["projection_results.json"]))
    evaluation = TemporalEvaluation.model_validate(_strict_json(contents["evaluation_summary.json"]))

    identity = sequence_id(config.seed)
    for report in (config, timeline, history, projection, evaluation):
        _check(report.sequence_id == identity and tuple(report.limitations) == LIMITATIONS)
    _check(config.seed == timeline.seed and config.generator_version == timeline.generator_version == GENERATOR_VERSION)
    _check(timeline.scene_id == history.scene_id == f"{identity}-scene")
    _check(tuple(timeline.scene_shape_hwc) == SCENE_SHAPE and timeline.spectral_band_count == SCENE_SHAPE[2])
    _check(timeline.observation_interval_days == OBSERVATION_INTERVAL_DAYS and timeline.forecast_origin_day == FORECAST_ORIGIN_DAY)
    _check(tuple(timeline.historical_days) == tuple(config.historical_days) == HISTORICAL_DAYS)
    _check(tuple(config.held_out_days) == HELD_OUT_DAYS and tuple(timeline.projection_horizons_days) == HORIZONS)
    _check(tuple(timeline.spectral_indicator.gain_band_indices_inclusive) == GAIN_BANDS)
    _check(tuple(timeline.spectral_indicator.loss_band_indices_inclusive) == LOSS_BANDS)
    _check(tuple(row.simulation_day for row in history.observations) == HISTORICAL_DAYS)

    metadata = timeline.model_dump(include=set(SequenceMetadata.model_fields))
    observations = {}
    for row in history.observations:
        _verify_observation(row)
        observations[row.simulation_day] = TemporalObservation(
            **metadata, **row.model_dump(), evidence_type=HISTORY_EVIDENCE,
        )
    _verify_projection(projection, evaluation, observations[FORECAST_ORIGIN_DAY].simulated_stress_fraction)

    expected_csv = prediction_csv_rows(identity, [row.model_dump() for row in projection.predictions],
                                       [row.model_dump() for row in evaluation.results])
    # The experiment writer owns column order. Pydantic serialization may order inherited fields differently.
    with io.StringIO(contents["temporal_predictions.csv"].decode("utf-8"), newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        _check(reader.fieldnames is not None and len(reader.fieldnames) == len(expected_csv[0])
               and set(reader.fieldnames) == set(expected_csv[0]))
        _check(list(reader) == [{key: str(value) for key, value in row.items()} for row in expected_csv])
    for filename in ("spectral_progression.png", "temporal_projection.png"):
        _check(contents[filename].startswith(b"\x89PNG\r\n\x1a\n"))
    return TemporalDemoBundle(timeline, observations, projection, evaluation)


class TemporalDemoService:
    def __init__(self, root: Path = DEMO_ROOT, *, pins: dict[str, str] | None = None):
        self.root = root.absolute()
        self._pins = pins

    def load(self) -> TemporalDemoBundle:
        try:
            pins = _approved_pins() if self._pins is None else self._pins
            _check(isinstance(pins, dict) and set(pins) == set(FILE_LIMITS))
            _check(all(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) for digest in pins.values()))
            if self.root.resolve() != self.root:
                raise TemporalDemoUnavailable("report_unsafe")
            contents = {}
            for filename, limit in FILE_LIMITS.items():
                content = _read_bounded(self.root / filename, limit)
                if sha256(content).hexdigest() != pins[filename]:
                    raise TemporalDemoUnavailable("report_integrity_failed")
                contents[filename] = content
            return _validate_bundle(contents)
        except TemporalDemoUnavailable:
            raise
        except FileNotFoundError:
            raise TemporalDemoUnavailable("report_missing") from None
        except (ValueError, KeyError, TypeError, OverflowError, OSError, RuntimeError, csv.Error):
            raise TemporalDemoUnavailable("report_invalid") from None
