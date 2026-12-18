from dataclasses import replace

import numpy as np
import pytest
import torch

from src.ml.deep_learning.synthetic_spatial_dataset import (
    SyntheticPatchDataset,
    build_partitions,
    generate_partitions,
    generate_scene,
)


def test_scene_generation_and_patch_labels():
    scene = generate_scene("scene-a", 42)
    renamed = generate_scene("alternate-id", 42)
    np.testing.assert_array_equal(scene.cube, renamed.cube)
    np.testing.assert_array_equal(scene.stress_mask, renamed.stress_mask)
    assert scene.cube.shape == (32, 32, 204) and scene.cube.dtype == np.float32
    assert np.isfinite(scene.cube).all()
    assert scene.stress_mask.any() and not scene.stress_mask.all()
    assert not np.array_equal(scene.cube, generate_scene("scene-a", 43).cube)
    clean = generate_scene("scene-a", 42, noise_std=0)
    assert not np.array_equal(scene.cube, clean.cube)
    np.testing.assert_array_equal(scene.stress_mask, clean.stress_mask)

    dataset = SyntheticPatchDataset([scene])
    patch, target = dataset[0]
    assert patch.shape == (1, 204, 8, 8) and patch.dtype == torch.float32
    np.testing.assert_array_equal(patch[0].numpy(), scene.cube[:8, :8].transpose(2, 0, 1))
    assert target == int(scene.stress_mask[:8, :8].sum() > 32)
    for record in dataset.records:
        mask = scene.stress_mask[record.row:record.row + 8, record.col:record.col + 8]
        assert record.stress_pixels == mask.sum() and record.target == int(mask.sum() > 32)


def test_tied_patch_is_retained_as_normal():
    scene = generate_scene("tie", 8)
    mask = scene.stress_mask.copy()
    mask[:8, :8] = False
    mask[:4, :8] = True
    dataset = SyntheticPatchDataset([replace(scene, stress_mask=mask)])
    assert len(dataset) == 16
    assert dataset.records[0].stress_pixels == 32 and dataset[0][1] == 0
    assert dataset.summary()["tie_patch_count"] >= 1


@pytest.mark.parametrize("mode, counts", [("smoke", (32, 32, 32, 16)), ("full", (192, 64, 64, 16))])
def test_partition_counts_and_disjointness(mode, counts):
    partitions = generate_partitions(mode, 42, 0.015)
    assert tuple(map(len, partitions.values())) == counts
    seen_ids, seen_seeds, seen_hashes = set(), set(), set()
    for dataset in partitions.values():
        assert all(dataset.summary()["class_counts"].values())
        hashes = dataset.patch_fingerprints()
        assert not seen_hashes & hashes
        seen_hashes.update(hashes)
        for scene in dataset.scenes:
            assert scene.scene_id not in seen_ids and scene.seed not in seen_seeds
            seen_ids.add(scene.scene_id)
            seen_seeds.add(scene.seed)


def test_duplicate_ids_seeds_content_and_patches_are_rejected():
    first = generate_scene("a", 10)
    second = generate_scene("b", 11)
    for duplicate in (replace(second, scene_id="a"), replace(second, seed=10), replace(second, cube=first.cube)):
        with pytest.raises(ValueError, match="Duplicate scene"):
            build_partitions({"train": [first], "test": [duplicate]})
    second.cube[:8, :8] = first.cube[:8, :8]
    with pytest.raises(ValueError, match="Duplicate patch"):
        build_partitions({"train": [first], "test": [second]})


def test_invalid_scene_and_generator_configuration():
    with pytest.raises(ValueError, match="noise"):
        generate_scene("a", 8, float("inf"))
    scene = generate_scene("invalid", 8)
    with pytest.raises(ValueError, match="float32 scene"):
        SyntheticPatchDataset([replace(scene, cube=scene.cube[..., :-1])])
    with pytest.raises(ValueError, match="Both patch classes"):
        SyntheticPatchDataset([replace(scene, stress_mask=np.zeros((32, 32), dtype=bool))])
    scene.cube[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        SyntheticPatchDataset([scene])
