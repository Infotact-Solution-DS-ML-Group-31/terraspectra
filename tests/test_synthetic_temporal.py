from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from src.ml.temporal_demo import GAIN_BANDS, HELD_OUT_DAYS, HISTORICAL_DAYS, HORIZONS, LOSS_BANDS, SCENE_SHAPE
from src.ml.temporal_demo import experiment
from src.ml.temporal_demo.projection import bounded_fraction, evaluate_projection, fit_projection
from src.ml.temporal_demo.synthetic_sequence import SyntheticSequence, summarize_observation


def test_reproducible_aligned_weekly_observations():
    sequence = SyntheticSequence(42)
    history = list(sequence.history())
    holdout = list(sequence.holdout())
    assert tuple(row.simulation_day for row in history) == HISTORICAL_DAYS
    assert tuple(row.simulation_day for row in holdout) == HELD_OUT_DAYS
    replay = SyntheticSequence(42)
    previous = np.zeros(SCENE_SHAPE[:2], dtype=bool)
    for row in history + holdout:
        assert row.sequence_id == sequence.sequence_id and row.scene_id == sequence.scene_id
        assert row.cube.shape == SCENE_SHAPE and row.cube.dtype == np.float32
        assert np.isfinite(row.cube).all()
        assert row.stress_mask.shape == SCENE_SHAPE[:2] and row.stress_mask.dtype == np.bool_
        same_day = replay.observe(row.simulation_day)
        np.testing.assert_array_equal(row.cube, same_day.cube)
        np.testing.assert_array_equal(row.stress_mask, same_day.stress_mask)
        assert row.stress_mask.sum() > previous.sum()
        assert np.all(row.stress_mask[previous])
        previous = row.stress_mask
    other = SyntheticSequence(43).observe(0)
    assert other.scene_id != history[0].scene_id
    assert not np.array_equal(other.stress_mask, history[0].stress_mask)


def test_spectral_summaries_match_scene_data():
    row = SyntheticSequence().observe(14)
    summary = summarize_observation(row)
    assert summary["valid_pixel_count"] == 1024
    assert summary["simulated_stress_pixel_count"] == int(row.stress_mask.sum())
    assert summary["simulated_normal_pixel_count"] == int((~row.stress_mask).sum())
    assert summary["simulated_stress_fraction"] == row.stress_mask.mean()
    assert 0 <= summary["simulated_stress_fraction"] <= 1
    np.testing.assert_array_equal(summary["simulated_stress_mask"], row.stress_mask)
    np.testing.assert_allclose(summary["mean_spectrum"], row.cube.mean(axis=(0, 1), dtype=np.float64))
    np.testing.assert_allclose(summary["mean_simulated_stress_spectrum"], row.cube[row.stress_mask].mean(axis=0, dtype=np.float64))
    np.testing.assert_allclose(summary["mean_simulated_normal_spectrum"], row.cube[~row.stress_mask].mean(axis=0, dtype=np.float64))
    gain = row.cube[..., GAIN_BANDS[0]:GAIN_BANDS[1] + 1].mean(dtype=np.float64)
    loss = row.cube[..., LOSS_BANDS[0]:LOSS_BANDS[1] + 1].mean(dtype=np.float64)
    assert summary["spectral_contrast"] == pytest.approx(gain - loss)


@pytest.mark.parametrize("all_stress", [False, True])
def test_missing_class_has_no_spectrum(all_stress):
    row = SyntheticSequence().observe(0)
    row = replace(row, stress_mask=np.full(SCENE_SHAPE[:2], all_stress, dtype=bool))
    summary = summarize_observation(row)
    missing, present = ("normal", "stress") if all_stress else ("stress", "normal")
    assert summary[f"mean_simulated_{missing}_spectrum"] is None
    assert summary[f"simulated_{missing}_pixel_count"] == 0
    assert summary["simulated_stress_fraction"] == int(all_stress)
    assert summary[f"mean_simulated_{present}_spectrum"] == summary["mean_spectrum"]


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="Seed"):
        SyntheticSequence(seed)


@pytest.mark.parametrize("day", [True, 7.0, 1, 56])
def test_invalid_simulation_day(day):
    with pytest.raises(ValueError, match="scheduled"):
        SyntheticSequence().observe(day)


def test_invalid_cube_and_mask():
    row = SyntheticSequence().observe(0)
    with pytest.raises(ValueError, match="float32"):
        summarize_observation(replace(row, cube=row.cube.astype(np.float64)))
    with pytest.raises(ValueError, match="aligned"):
        summarize_observation(replace(row, stress_mask=row.stress_mask[:-1]))
    row.cube[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize_observation(row)


def test_trend_fitting_and_persistence_use_only_the_historical_schedule():
    history = list(zip(HISTORICAL_DAYS, (0.1, 0.2, 0.3, 0.4, 0.5), strict=True))
    data = fit_projection(history)
    assert data["forecast_origin_day"] == 28
    assert tuple(data["fitting_days"]) == HISTORICAL_DAYS
    assert [row["horizon_days"] for row in data["predictions"]] == list(HORIZONS)
    assert [row["trend_fraction"] for row in data["predictions"]] == pytest.approx([0.6, 0.7, 0.8])
    assert [row["persistence_fraction"] for row in data["predictions"]] == [0.5] * 3
    with pytest.raises(ValueError, match="historical day"):
        fit_projection(history + [(35, 0.7)])
    with pytest.raises(ValueError, match="historical day"):
        fit_projection(list(reversed(history)))
    for invalid in (float("nan"), float("inf"), -0.1, "0.5", True):
        with pytest.raises(ValueError, match="bounded fraction"):
            fit_projection(history[:-1] + [(28, invalid)])


@pytest.mark.parametrize(("values", "bound"), [([0.1, 0.3, 0.5, 0.7, 0.9], 1), ([0.9, 0.7, 0.5, 0.3, 0.1], 0)])
def test_clipping_preserves_raw_outputs(values, bound):
    projection = fit_projection(list(zip(HISTORICAL_DAYS, values, strict=True)))
    for row in projection["predictions"]:
        assert row["trend_raw_fraction"] > 1 if bound == 1 else row["trend_raw_fraction"] < 0
        assert row["trend_fraction"] == bound
        assert row["trend_clipped"] is True
    with pytest.raises(ValueError, match="finite"):
        bounded_fraction(float("inf"))


def test_held_out_errors_and_signed_error_direction():
    predictions = fit_projection(list(zip(HISTORICAL_DAYS, (0.1, 0.2, 0.3, 0.4, 0.5), strict=True)))["predictions"]
    holdout = [
        {"simulation_day": day, "simulated_stress_fraction": fraction, "valid_pixel_count": 10,
         "simulated_stress_pixel_count": count, "simulated_normal_pixel_count": 10 - count}
        for day, fraction, count in zip(HELD_OUT_DAYS, (0.7, 0.7, 0.6), (7, 7, 6), strict=True)
    ]
    evaluation = evaluate_projection(predictions, holdout)
    assert evaluation["error_unit"] == "fraction"
    assert evaluation["signed_error_definition"] == "predicted_minus_observed"
    assert [row["trend_signed_error"] for row in evaluation["results"]] == pytest.approx([-0.1, 0.0, 0.2])
    assert [row["trend_absolute_error"] for row in evaluation["results"]] == pytest.approx([0.1, 0.0, 0.2])
    assert [row["persistence_absolute_error"] for row in evaluation["results"]] == pytest.approx([0.2, 0.2, 0.1])
    assert evaluation["metrics"]["trend"] == pytest.approx({
        "mae": 0.1, "rmse": sqrt(0.05 / 3), "mean_signed_error": 0.1 / 3,
    })
    assert evaluation["metrics"]["persistence"] == pytest.approx({
        "mae": 0.5 / 3, "rmse": sqrt(0.09 / 3), "mean_signed_error": -0.5 / 3,
    })
    with pytest.raises(ValueError, match="held-out day"):
        evaluate_projection(predictions, list(reversed(holdout)))


def test_offline_run_fits_before_generating_holdout_and_reserves_output(tmp_path, monkeypatch):
    order = []
    original_holdout = SyntheticSequence.holdout

    def record_fit(history):
        assert tuple(day for day, _ in history) == HISTORICAL_DAYS
        order.append("fit")
        return fit_projection(history)

    def record_holdout(sequence):
        assert order == ["fit"]
        order.append("holdout")
        return original_holdout(sequence)

    monkeypatch.setattr(experiment, "fit_projection", record_fit)
    monkeypatch.setattr(SyntheticSequence, "holdout", record_holdout)
    output = tmp_path / "temporal"
    metrics = experiment.run_experiment(73, output)["metrics"]
    assert order == ["fit", "holdout"] and set(metrics) == {"trend", "persistence"}
    assert len(list(output.iterdir())) == 8
    snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        experiment.run_experiment(43, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == snapshot
