"""Generate aligned synthetic hyperspectral observations of one persistent scene."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import GAIN_BANDS, HELD_OUT_DAYS, HISTORICAL_DAYS, LOSS_BANDS, SCENE_SHAPE, sequence_id


BASE_RADII_PIXELS = (7.5, 5.5)
RADIUS_GROWTH_DAYS = 70
INITIAL_STRESS_STRENGTH = 0.60
STRENGTH_GROWTH_DAYS = 140
NOISE_LIMIT = 0.012


@dataclass(frozen=True)
class SyntheticObservation:
    sequence_id: str
    scene_id: str
    simulation_day: int
    cube: NDArray[np.float32]
    stress_mask: NDArray[np.bool_]


class SyntheticSequence:
    """Fix the geometry and underlying spectra once, then sample them at weekly visits."""

    def __init__(self, seed: int = 42):
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        self.seed = seed
        self.sequence_id = sequence_id(seed)
        self.scene_id = f"{self.sequence_id}-scene"

        layout = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
        rows, cols = np.indices(SCENE_SHAPE[:2], dtype=np.float64)
        center_row, center_col = layout.uniform(13.5, 17.5, size=2)
        orientation = layout.uniform(0, np.pi)
        dy, dx = rows - center_row, cols - center_col
        y = dy * np.cos(orientation) + dx * np.sin(orientation)
        x = -dy * np.sin(orientation) + dx * np.cos(orientation)
        self._distance_squared = (y / BASE_RADII_PIXELS[0]) ** 2 + (x / BASE_RADII_PIXELS[1]) ** 2

        band_position = np.linspace(0.0, 1.0, SCENE_SHAPE[2])
        transition_center = layout.uniform(0.53, 0.61)
        baseline = (
            0.24 + 0.31 / (1 + np.exp(-15 * (band_position - transition_center)))
            + 0.03 * np.sin(2 * np.pi * band_position + layout.uniform(0, 1))
        )
        row_slope, col_slope = layout.uniform(-0.07, 0.07, size=2)
        phase = layout.uniform(0, 2 * np.pi)
        self._illumination = (
            1 + (row_slope * (rows - 15.5) + col_slope * (cols - 15.5)) / 31
            + 0.035 * np.sin(rows / 6 + cols / 8 + phase)
        )[..., None]
        self._baseline = baseline
        self._perturbation = (
            0.10 * np.exp(-((band_position - 0.45) / 0.12) ** 2)
            - 0.14 * np.exp(-((band_position - 0.80) / 0.15) ** 2)
        )

    def observe(self, day: int) -> SyntheticObservation:
        if type(day) is not int or day not in HISTORICAL_DAYS + HELD_OUT_DAYS:
            raise ValueError("Day must be a scheduled weekly simulation observation.")
        radius_scale = 1 + day / RADIUS_GROWTH_DAYS
        distance = self._distance_squared / radius_scale**2
        stress_mask = distance <= 1
        stress_strength = INITIAL_STRESS_STRENGTH + day / STRENGTH_GROWTH_DAYS
        stress_field = stress_strength / (1 + np.exp(np.clip(5 * (distance - 1), -40, 40)))
        noise = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(1, day)))
        cube = self._illumination * (self._baseline + stress_field[..., None] * self._perturbation)
        cube += noise.uniform(-NOISE_LIMIT, NOISE_LIMIT, size=SCENE_SHAPE)
        return SyntheticObservation(self.sequence_id, self.scene_id, day, cube.astype(np.float32), stress_mask)

    def history(self) -> Iterator[SyntheticObservation]:
        return (self.observe(day) for day in HISTORICAL_DAYS)

    def holdout(self) -> Iterator[SyntheticObservation]:
        return (self.observe(day) for day in HELD_OUT_DAYS)


def summarize_observation(observation: SyntheticObservation) -> dict:
    cube, mask = observation.cube, observation.stress_mask
    if cube.shape != SCENE_SHAPE or cube.dtype != np.float32 or not np.isfinite(cube).all():
        raise ValueError("Observation must have a finite float32 cube with shape (32, 32, 204).")
    if mask.shape != SCENE_SHAPE[:2] or mask.dtype != np.bool_:
        raise ValueError("Stress mask must be boolean and aligned with the observation.")

    valid_pixel_count = mask.size
    stress_pixel_count = int(mask.sum())
    normal_pixel_count = valid_pixel_count - stress_pixel_count
    mean_spectrum = cube.mean(axis=(0, 1), dtype=np.float64)
    gain = mean_spectrum[GAIN_BANDS[0]:GAIN_BANDS[1] + 1].mean()
    loss = mean_spectrum[LOSS_BANDS[0]:LOSS_BANDS[1] + 1].mean()
    return {
        "simulation_day": observation.simulation_day,
        "valid_pixel_count": valid_pixel_count,
        "simulated_stress_pixel_count": stress_pixel_count,
        "simulated_normal_pixel_count": normal_pixel_count,
        "simulated_stress_fraction": stress_pixel_count / valid_pixel_count,
        "mean_spectrum": mean_spectrum.tolist(),
        "mean_simulated_normal_spectrum": cube[~mask].mean(axis=0, dtype=np.float64).tolist() if normal_pixel_count else None,
        "mean_simulated_stress_spectrum": cube[mask].mean(axis=0, dtype=np.float64).tolist() if stress_pixel_count else None,
        "spectral_contrast": float(gain - loss),
        "simulated_stress_mask": mask.tolist(),
    }
