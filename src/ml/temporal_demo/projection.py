"""Fit an ordinary least-squares trend and evaluate against persistence."""

from collections.abc import Mapping, Sequence
from math import fsum, isfinite, sqrt
from numbers import Real

from . import EVALUATION_EVIDENCE, FORECAST_ORIGIN_DAY, HELD_OUT_DAYS, HISTORICAL_DAYS, PROVENANCE


def bounded_fraction(raw: float) -> float:
    if not isfinite(raw):
        raise ValueError("A projected fraction must be finite.")
    return min(1.0, max(0.0, raw))


def fit_projection(history: Sequence[tuple[int, float]]) -> dict:
    """Fit exactly the protocol's five historical fractions in chronological order."""
    if tuple(day for day, _ in history) != HISTORICAL_DAYS or any(
        type(day) is not int or not _valid_fraction(fraction)
        for day, fraction in history
    ):
        raise ValueError("Fitting requires one bounded fraction for each ordered historical day.")

    mean_day = fsum(HISTORICAL_DAYS) / len(history)
    mean_fraction = fsum(fraction for _, fraction in history) / len(history)
    slope = fsum((day - mean_day) * (fraction - mean_fraction) for day, fraction in history) / fsum(
        (day - mean_day) ** 2 for day in HISTORICAL_DAYS
    )
    intercept = mean_fraction - slope * mean_day
    persistence = float(history[-1][1])

    predictions = []
    for day in HELD_OUT_DAYS:
        raw = intercept + slope * day
        projected = bounded_fraction(raw)
        predictions.append({
            "simulation_day": day,
            "horizon_days": day - FORECAST_ORIGIN_DAY,
            "trend_raw_fraction": raw,
            "trend_fraction": projected,
            "trend_clipped": raw != projected,
            "persistence_fraction": persistence,
        })

    return {
        "forecast_origin_day": FORECAST_ORIGIN_DAY,
        "fitting_days": list(HISTORICAL_DAYS),
        "trend_model": {
            "method": "ordinary_least_squares",
            "intercept_fraction_at_day_zero": intercept,
            "slope_fraction_per_day": slope,
            "bounding": "clip_to_unit_interval",
        },
        "persistence_model": {"method": "last_historical_fraction", "anchor_fraction": persistence},
        "predictions": predictions,
    }


def error_metrics(signed_errors: Sequence[float]) -> dict[str, float]:
    if not signed_errors or any(not isfinite(error) for error in signed_errors):
        raise ValueError("Metrics require at least one finite signed error.")
    size = len(signed_errors)
    return {
        "mae": fsum(abs(error) for error in signed_errors) / size,
        "rmse": sqrt(fsum(error**2 for error in signed_errors) / size),
        "mean_signed_error": fsum(signed_errors) / size,
    }


def _valid_fraction(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 1


def evaluate_projection(predictions: Sequence[Mapping], holdout: Sequence[Mapping]) -> dict:
    if any(tuple(row["simulation_day"] for row in rows) != HELD_OUT_DAYS for rows in (predictions, holdout)):
        raise ValueError("Evaluation requires one prediction and one observation for each ordered held-out day.")

    results = []
    for prediction, actual in zip(predictions, holdout, strict=True):
        observed = actual["simulated_stress_fraction"]
        trend, persistence = prediction["trend_fraction"], prediction["persistence_fraction"]
        if not all(_valid_fraction(value) for value in (observed, trend, persistence)):
            raise ValueError("Evaluation requires bounded observed and predicted fractions.")
        trend_error, persistence_error = trend - observed, persistence - observed
        results.append({
            "simulation_day": prediction["simulation_day"],
            "horizon_days": prediction["horizon_days"],
            "valid_pixel_count": actual["valid_pixel_count"],
            "simulated_stress_pixel_count": actual["simulated_stress_pixel_count"],
            "simulated_normal_pixel_count": actual["simulated_normal_pixel_count"],
            "observed_stress_fraction": observed,
            "trend_fraction": trend,
            "persistence_fraction": persistence,
            "trend_signed_error": trend_error,
            "trend_absolute_error": abs(trend_error),
            "persistence_signed_error": persistence_error,
            "persistence_absolute_error": abs(persistence_error),
        })

    return {
        "forecast_origin_day": FORECAST_ORIGIN_DAY,
        "error_unit": "fraction",
        "signed_error_definition": "predicted_minus_observed",
        "metrics": {
            "trend": error_metrics([row["trend_signed_error"] for row in results]),
            "persistence": error_metrics([row["persistence_signed_error"] for row in results]),
        },
        "results": results,
    }


def prediction_csv_rows(sequence: str, predictions: Sequence[Mapping], results: Sequence[Mapping]) -> list[dict]:
    return [
        {
            **PROVENANCE,
            "evidence_type": EVALUATION_EVIDENCE,
            "sequence_id": sequence,
            **result,
            "trend_raw_fraction": prediction["trend_raw_fraction"],
            "trend_clipped": prediction["trend_clipped"],
        }
        for prediction, result in zip(predictions, results, strict=True)
    ]
