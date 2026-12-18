import numpy as np
import pytest
import torch
from torch import nn

from src.ml.deep_learning.spatial_prediction import predict_spatial


class PatchMeanModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, inputs):
        assert not self.training and torch.is_inference_mode_enabled()
        assert inputs.shape[1:] == (1, 204, 8, 8)
        self.batch_sizes.append(len(inputs))
        score = inputs[:, 0, 0].mean(dim=(1, 2))
        return torch.stack((-score, score), dim=1)


def test_tiled_reconstruction_edges_invalid_pixels_and_batch_bounds():
    cube = np.full((19, 27, 204), -2, dtype=np.float32)
    cube[:8, 8:16] = 2
    cube[8:16, 16:24] = 3
    cube[9, 0, 5] = np.nan
    valid = np.ones(cube.shape[:2], dtype=bool)
    valid[0, 17] = False

    model = PatchMeanModel()
    result = predict_spatial(model, cube, batch_size=3, valid_pixels=valid)
    assert model.batch_sizes == [3, 1]
    expected = np.array([[0, 1, -1], [-1, 0, 1]])
    np.testing.assert_array_equal(result.classes, expected)
    np.testing.assert_array_equal(result.patch_coverage, expected >= 0)
    assert not result.valid_pixels[0, 17] and not result.valid_pixels[9, 0]
    assert result.pixel_coverage.sum() == 4 * 64
    assert not result.pixel_coverage[16:, :].any() and not result.pixel_coverage[:, 24:].any()
    np.testing.assert_allclose(result.probabilities[result.patch_coverage].sum(axis=1), 1)
    assert result.summary()["class_probability_grid"][0][2] is None

    one_batch = predict_spatial(PatchMeanModel(), cube, batch_size=8, valid_pixels=valid)
    np.testing.assert_array_equal(one_batch.classes, result.classes)
    np.testing.assert_allclose(one_batch.probabilities, result.probabilities)


@pytest.mark.parametrize("failure", ["shape", "non-finite"])
def test_rejects_malformed_model_output(failure):
    class BrokenModel(nn.Module):
        def forward(self, inputs):
            if failure == "shape":
                return torch.zeros(len(inputs), 3)
            return torch.full((len(inputs), 2), float("nan"))

    with pytest.raises(ValueError, match=failure):
        predict_spatial(BrokenModel(), np.zeros((8, 8, 204), dtype=np.float32))


def test_small_scene_has_no_complete_patches_and_invalid_configuration_fails():
    model = PatchMeanModel()
    cube = np.zeros((7, 11, 204), dtype=np.float32)
    result = predict_spatial(model, cube)
    assert result.classes.shape == (0, 1)
    assert not result.pixel_coverage.any() and model.batch_sizes == []
    with pytest.raises(ValueError, match="batch size"):
        predict_spatial(model, cube, batch_size=9)
    with pytest.raises(ValueError, match="mask"):
        predict_spatial(model, cube, valid_pixels=np.zeros((7, 10), dtype=bool))
