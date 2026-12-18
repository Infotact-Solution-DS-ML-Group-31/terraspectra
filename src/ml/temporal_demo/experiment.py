"""Run the offline experiment and write only derived temporal evidence."""

import csv
import json
from pathlib import Path

import matplotlib
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
import numpy as np

from . import (
    EVALUATION_EVIDENCE, EVIDENCE, FORECAST_ORIGIN_DAY, GAIN_BANDS, GENERATOR_VERSION,
    HELD_OUT_DAYS, HISTORICAL_DAYS, HISTORY_EVIDENCE, HORIZONS, LOSS_BANDS,
    OBSERVATION_INTERVAL_DAYS, PROJECTION_EVIDENCE, SCENE_SHAPE,
)
from .projection import evaluate_projection, fit_projection, prediction_csv_rows
from .synthetic_sequence import (
    BASE_RADII_PIXELS, INITIAL_STRESS_STRENGTH, NOISE_LIMIT, RADIUS_GROWTH_DAYS,
    STRENGTH_GROWTH_DAYS, SyntheticSequence, summarize_observation,
)


def _write_json(path: Path, content: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run_experiment(seed: int, output: Path) -> dict:
    sequence = SyntheticSequence(seed)
    output.mkdir(parents=True, exist_ok=False)

    history = [summarize_observation(observation) for observation in sequence.history()]
    # Freeze the fit and predictions before generating or reading any holdout targets.
    projection = fit_projection([(row["simulation_day"], row["simulated_stress_fraction"]) for row in history])
    holdout = [summarize_observation(observation) for observation in sequence.holdout()]
    evaluation = evaluate_projection(projection["predictions"], holdout)

    sequence_evidence = {**EVIDENCE, "sequence_id": sequence.sequence_id}
    _write_json(output / "experiment_config.json", {
        **sequence_evidence,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "historical_days": list(HISTORICAL_DAYS),
        "held_out_days": list(HELD_OUT_DAYS),
        "generator_parameters": {
            "base_ellipse_radii_pixels": list(BASE_RADII_PIXELS),
            "radius_growth_divisor_days": RADIUS_GROWTH_DAYS,
            "initial_stress_strength": INITIAL_STRESS_STRENGTH,
            "stress_strength_growth_divisor_days": STRENGTH_GROWTH_DAYS,
            "uniform_noise_absolute_limit": NOISE_LIMIT,
        },
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
    })
    _write_json(output / "sequence_summary.json", {
        **sequence_evidence,
        "scene_id": sequence.scene_id,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "scene_shape_hwc": list(SCENE_SHAPE),
        "spectral_band_count": SCENE_SHAPE[2],
        "cube_dtype": "float32",
        "coordinate_system": "scene_row_column",
        "band_axis": "zero_based_band_index",
        "spectral_measurement_scale": "dimensionless_simulated_values",
        "mask_method": "procedural_ellipse_boundary",
        "observation_interval_days": OBSERVATION_INTERVAL_DAYS,
        "historical_days": list(HISTORICAL_DAYS),
        "forecast_origin_day": FORECAST_ORIGIN_DAY,
        "projection_horizons_days": list(HORIZONS),
        "spectral_indicator": {
            "method": "mean_gain_bands_minus_mean_loss_bands",
            "gain_band_indices_inclusive": list(GAIN_BANDS),
            "loss_band_indices_inclusive": list(LOSS_BANDS),
        },
    })
    _write_json(output / "historical_observations.json", {
        **sequence_evidence, "evidence_type": HISTORY_EVIDENCE, "scene_id": sequence.scene_id,
        "observations": history,
    })
    _write_json(output / "projection_results.json", {
        **sequence_evidence, "evidence_type": PROJECTION_EVIDENCE, **projection,
    })
    _write_json(output / "evaluation_summary.json", {
        **sequence_evidence, "evidence_type": EVALUATION_EVIDENCE, **evaluation,
    })
    rows = prediction_csv_rows(sequence.sequence_id, projection["predictions"], evaluation["results"])
    with (output / "temporal_predictions.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    _plot_history(history, output / "spectral_progression.png")
    _plot_projection(history, evaluation["results"], output / "temporal_projection.png")
    return evaluation


def _plot_history(history: list[dict], path: Path) -> None:
    figure = Figure(figsize=(11, 6.8), layout="constrained")
    grid = figure.add_gridspec(2, len(history), height_ratios=(2.2, 1))
    spectra = figure.add_subplot(grid[0, :])
    colors = ("#253c78", "#176d86", "#197a62", "#89661b", "#a62c23")
    for observation, color in zip(history, colors, strict=True):
        spectra.plot(observation["mean_spectrum"], color=color, label=f"Day {observation['simulation_day']}")
    spectra.axvspan(*GAIN_BANDS, color="#f1aa45", alpha=0.15, label="Gain band window")
    spectra.axvspan(*LOSS_BANDS, color="#26567c", alpha=0.12, label="Loss band window")
    spectra.set(xlabel="Zero-based band index", ylabel="Mean simulated value (dimensionless)", xlim=(0, SCENE_SHAPE[2] - 1))
    spectra.legend(ncol=4, frameon=False)
    spectra.grid(alpha=0.2)

    class_colors = ListedColormap(["#26567c", "#f1aa45"])
    class_norm = BoundaryNorm([-0.5, 0.5, 1.5], class_colors.N)
    for index, observation in enumerate(history):
        axis = figure.add_subplot(grid[1, index])
        image = axis.imshow(observation["simulated_stress_mask"], cmap=class_colors, norm=class_norm,
                            origin="upper", interpolation="nearest")
        axis.set(title=f"Day {observation['simulation_day']}\n{observation['simulated_stress_fraction']:.1%}",
                 xlabel="Scene column", xticks=(0, 15, 31), yticks=(0, 15, 31))
        if index == 0:
            axis.set_ylabel("Scene row")
    legend = figure.colorbar(image, ax=figure.axes[1:], ticks=[0, 1], location="right", fraction=0.04)
    legend.set_ticklabels(["Simulated normal", "Simulated stress"])
    figure.suptitle("Historical spectra and procedural masks · Synthetic observations only")
    figure.supxlabel("Percentages show simulated stress coverage within each scene.", fontsize=9)
    figure.savefig(path, dpi=135)


def _plot_projection(history: list[dict], results: list[dict], path: Path) -> None:
    figure = Figure(figsize=(10, 6.8), layout="constrained")
    projection_axis, error_axis = figure.subplots(2, 1, gridspec_kw={"height_ratios": (2.2, 1)})
    future_days = [row["simulation_day"] for row in results]
    future_ticks = [row["horizon_days"] for row in results]
    projection_axis.plot(HISTORICAL_DAYS, [row["simulated_stress_fraction"] for row in history],
                         color="#26567c", marker="o", label="Procedural historical observations")
    projection_axis.axvspan(FORECAST_ORIGIN_DAY, future_days[-1] + 2, color="#26567c", alpha=0.05)
    projection_axis.axvline(FORECAST_ORIGIN_DAY, color="#64748b", linewidth=1, label="Projection origin")
    projection_axis.scatter(future_days, [row["observed_stress_fraction"] for row in results],
                            color="#222222", marker="D", label="Held-out procedural observations", zorder=4)
    projection_axis.plot(future_days, [row["trend_fraction"] for row in results],
                         color="#007c69", linestyle="--", marker="o", label="Linear trend projection")
    projection_axis.plot(future_days, [row["persistence_fraction"] for row in results],
                         color="#a64b12", linestyle=":", marker="s", label="Persistence baseline")
    projection_axis.set(xlabel="Simulation day", ylabel="Simulated stress fraction", xticks=HISTORICAL_DAYS + HELD_OUT_DAYS,
                        xlim=(-2, future_days[-1] + 2), ylim=(0, 1))
    projection_axis.legend(loc="upper left", ncol=2, frameon=False)
    projection_axis.grid(axis="y", alpha=0.25)

    error_axis.bar(np.array(future_ticks) - 0.7, [row["trend_absolute_error"] for row in results],
                   width=1.25, color="#007c69", label="Linear trend")
    error_axis.bar(np.array(future_ticks) + 0.7, [row["persistence_absolute_error"] for row in results],
                   width=1.25, color="#a64b12", label="Persistence")
    error_axis.set(xlabel="Projection horizon (days)", ylabel="Absolute error (fraction)", xticks=future_ticks)
    error_axis.legend(frameon=False)
    figure.suptitle("21-day stress-fraction projection · Single synthetic sequence")
    figure.savefig(path, dpi=135)
