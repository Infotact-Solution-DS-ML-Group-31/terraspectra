"""Deterministic synthetic scenes and scene-grouped spatial patch datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


BANDS = 204
PATCH_SIZE = 8
SCENE_SHAPE = (32, 32, BANDS)
CLASS_NAMES = ("simulated_normal", "simulated_stress")
PATCH_LABEL_POLICY = "Strict majority of stress pixels; ties are simulated_normal."
GENERATOR = "smooth spectra with a spatially coherent elliptical stress field v1"
SYNTHETIC_PROVENANCE = {
    "data_provenance": "synthetic_only",
    "scientific_validation": False,
    "independent_real_validation": False,
    "public_inference_eligible": False,
}


@dataclass(frozen=True)
class SyntheticScene:
    scene_id: str
    seed: int
    cube: np.ndarray
    stress_mask: np.ndarray


def generate_scene(scene_id: str, seed: int, noise_std: float = 0.015) -> SyntheticScene:
    """Generate a smooth spectrum and a continuous, local spectral change.

    An elliptical field with random location, orientation and extent describes
    simulated stress. The field attenuates one broad spectral feature and raises
    another. Its half-strength contour defines the binary ground-truth mask.
    Baseline, illumination and observation noise vary independently of that mask.
    Band coordinates are dimensionless and have no instrument calibration.
    """
    if not scene_id.strip() or type(seed) is not int or seed < 0:
        raise ValueError("A nonempty scene ID and a non-negative integer seed are required.")
    if not np.isfinite(noise_std) or not 0 <= noise_std <= 1:
        raise ValueError("Observation noise must be finite and between 0 and 1.")

    rng = np.random.default_rng(seed)
    row, col = np.indices(SCENE_SHAPE[:2], dtype=np.float32)
    center_row, center_col = rng.uniform(10, 21, size=2)
    radius_row, radius_col = rng.uniform(8, 13, size=2)
    theta = rng.uniform(0, np.pi)
    y, x = row - center_row, col - center_col
    major = (y * np.cos(theta) + x * np.sin(theta)) / radius_row
    minor = (-y * np.sin(theta) + x * np.cos(theta)) / radius_col
    distance_squared = major**2 + minor**2
    stress_field = 1 / (1 + np.exp(np.clip(5 * (distance_squared - 1), -40, 40)))

    bands = np.linspace(0, 1, BANDS, dtype=np.float32)
    transition = 0.34 / (1 + np.exp(-16 * (bands - rng.uniform(0.53, 0.61))))
    baseline = 0.18 + transition + 0.035 * np.sin(2 * np.pi * bands + rng.uniform(0, 1))
    perturbation = (
        0.12 * np.exp(-((bands - 0.45) / 0.14) ** 2)
        - 0.16 * np.exp(-((bands - 0.80) / 0.16) ** 2)
    )
    slope_y, slope_x = rng.uniform(-0.09, 0.09, size=2)
    illumination = rng.uniform(0.9, 1.1) + (slope_y * row + slope_x * col) / 31
    cube = illumination[..., None] * (
        baseline + rng.uniform(0.8, 1.2) * stress_field[..., None] * perturbation
    )
    cube += rng.normal(0, noise_std, size=SCENE_SHAPE)
    return SyntheticScene(scene_id, seed, cube.astype(np.float32), distance_squared <= 1)


def complete_patch_origins(height: int, width: int) -> Iterator[tuple[int, int]]:
    for row in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):
        for col in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):
            yield row, col


def _fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


@dataclass(frozen=True)
class PatchRecord:
    scene_id: str
    row: int
    col: int
    target: int
    stress_pixels: int


class SyntheticPatchDataset(Dataset):
    def __init__(self, scenes: Sequence[SyntheticScene]) -> None:
        if not scenes:
            raise ValueError("A partition must contain scenes.")
        self.scenes = tuple(scenes)
        self.records: list[PatchRecord] = []
        self._patches: list[np.ndarray] = []
        self.scene_summaries: list[dict] = []
        for scene in scenes:
            self._index_scene(scene)
        if {record.target for record in self.records} != {0, 1}:
            raise ValueError("Both patch classes are required in each partition.")

    def _index_scene(self, scene: SyntheticScene) -> None:
        if not scene.scene_id.strip() or type(scene.seed) is not int or scene.seed < 0:
            raise ValueError("Invalid scene identifier or seed.")
        if scene.cube.shape != SCENE_SHAPE or scene.cube.dtype != np.float32:
            raise ValueError(f"{scene.scene_id} must be a float32 scene of shape {SCENE_SHAPE}.")
        if not np.isfinite(scene.cube).all():
            raise ValueError(f"{scene.scene_id} contains non-finite measurements.")
        if scene.stress_mask.shape != SCENE_SHAPE[:2] or scene.stress_mask.dtype != np.bool_:
            raise ValueError(f"{scene.scene_id} must have an aligned boolean stress mask.")

        records = []
        for row, col in complete_patch_origins(*SCENE_SHAPE[:2]):
            rows = slice(row, row + PATCH_SIZE)
            cols = slice(col, col + PATCH_SIZE)
            stress_pixels = int(scene.stress_mask[rows, cols].sum())
            target = int(2 * stress_pixels > PATCH_SIZE**2)
            records.append(PatchRecord(scene.scene_id, row, col, target, stress_pixels))
            self._patches.append(scene.cube[rows, cols])
        self.records.extend(records)
        self.scene_summaries.append({
            "scene_id": scene.scene_id,
            "generator_seed": scene.seed,
            "cube_sha256": _fingerprint(scene.cube),
            "stress_mask_sha256": _fingerprint(scene.stress_mask),
            **_patch_counts(records),
        })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        patch = torch.from_numpy(np.moveaxis(self._patches[index], -1, 0))
        return patch.unsqueeze(0), self.records[index].target

    def patch_fingerprints(self) -> set[str]:
        return {_fingerprint(patch) for patch in self._patches}

    def summary(self) -> dict:
        return {
            "scene_count": len(self.scenes),
            "scenes": self.scene_summaries,
            **_patch_counts(self.records),
        }


def _patch_counts(records: Sequence[PatchRecord]) -> dict:
    stress_count = sum(record.target for record in records)
    return {
        "patch_count": len(records),
        "class_counts": dict(zip(CLASS_NAMES, (len(records) - stress_count, stress_count))),
        "mixed_patch_count": sum(0 < record.stress_pixels < PATCH_SIZE**2 for record in records),
        "tie_patch_count": sum(2 * record.stress_pixels == PATCH_SIZE**2 for record in records),
        "excluded_patch_count": 0,
    }


def build_partitions(
    scenes_by_split: Mapping[str, Sequence[SyntheticScene]],
) -> dict[str, SyntheticPatchDataset]:
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    seen_cubes: set[str] = set()
    seen_patches: set[str] = set()
    partitions = {}
    for split, scenes in scenes_by_split.items():
        dataset = SyntheticPatchDataset(scenes)
        for scene in dataset.scene_summaries:
            scene_id, seed, digest = scene["scene_id"], scene["generator_seed"], scene["cube_sha256"]
            if scene_id in seen_ids or seed in seen_seeds or digest in seen_cubes:
                raise ValueError(f"Duplicate scene identifier, seed or cube content in {split}.")
            seen_ids.add(scene_id)
            seen_seeds.add(seed)
            seen_cubes.add(digest)
        patch_hashes = dataset.patch_fingerprints()
        if seen_patches & patch_hashes:
            raise ValueError(f"Duplicate patch content crosses partitions in {split}.")
        seen_patches.update(patch_hashes)
        partitions[split] = dataset
    return partitions


def generate_partitions(mode: str, seed: int, noise_std: float) -> dict[str, SyntheticPatchDataset]:
    counts = {"smoke": (2, 2, 2), "full": (12, 4, 4)}
    if mode not in counts:
        raise ValueError("Mode must be smoke or full.")
    root = np.random.SeedSequence(seed, spawn_key=(int(mode == "full"),))
    scenes_by_split = {}
    for split, count, stream in zip(
        ("train", "validation", "test", "visualization"), (*counts[mode], 1), root.spawn(4)
    ):
        scenes_by_split[split] = [
            generate_scene(f"{mode}-{split}-{index:02d}", int(child.generate_state(1, dtype=np.uint64)[0]), noise_std)
            for index, child in enumerate(stream.spawn(count), start=1)
        ]
    return build_partitions(scenes_by_split)
