
import numpy as np
import pytest
import torch

from torch import nn

from src.ml.deep_learning.spectral_config import (
    SpectralModelConfig,
)

from src.ml.deep_learning.spectral_models import (
    CompactSpectralMLP,
    CompactSpectralCNN1D,
    build_spectral_model,
    count_trainable_parameters,
)

from src.ml.deep_learning.spectral_dataset import (
    load_spectral_dataset,
    build_nested_grouped_folds,
)

from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessingConfig,
)

from src.ml.deep_learning.spectral_loaders import (
    SpectralLoaderConfig,
    prepare_spectral_fold,
)


ARCHITECTURES = (
    "mlp",
    "cnn1d",
)


@pytest.fixture(
    params=ARCHITECTURES
)
def model(request):

    torch.manual_seed(42)

    return build_spectral_model(
        SpectralModelConfig(
            architecture=request.param,
        )
    )


@pytest.fixture(scope="module")
def prepared_fold():

    dataset = load_spectral_dataset()

    folds = build_nested_grouped_folds(
        dataset
    )

    return prepare_spectral_fold(
        dataset,
        folds[0].outer,
        SpectralPreprocessingConfig(),
        SpectralLoaderConfig(),
    )


@pytest.mark.parametrize(
    "architecture,expected_type",
    [
        ("mlp", CompactSpectralMLP),
        ("cnn1d", CompactSpectralCNN1D),
    ],
)
def test_model_factory(
    architecture,
    expected_type,
):

    model = build_spectral_model(
        SpectralModelConfig(
            architecture=architecture,
        )
    )

    assert isinstance(
        model,
        expected_type,
    )


@pytest.mark.parametrize(
    "architecture,expected_count",
    [
        ("mlp", 7139),
        ("cnn1d", 755),
    ],
)
def test_parameter_counts(
    architecture,
    expected_count,
):

    model = build_spectral_model(
        SpectralModelConfig(
            architecture=architecture,
        )
    )

    assert count_trainable_parameters(
        model
    ) == expected_count


@pytest.mark.parametrize(
    "batch_size",
    [1, 16, 32],
)
def test_forward_output_shape(
    model,
    batch_size,
):

    inputs = torch.randn(
        batch_size,
        204,
    )

    logits = model(inputs)

    assert logits.shape == (
        batch_size,
        3,
    )

    assert torch.isfinite(logits).all()

    assert logits.dtype == torch.float32


def test_embedding_shape(model):

    inputs = torch.randn(4, 204)

    embeddings = model.embed(
        inputs
    )

    assert embeddings.shape == (
        4,
        16,
    )

    assert torch.isfinite(
        embeddings
    ).all()


def test_single_sample_prediction(model):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.randn(1, 204)
        )

    assert logits.shape == (1, 3)

    predictions = logits.argmax(
        dim=1
    )

    assert predictions.item() in {
        0, 1, 2
    }


def test_probability_conversion(model):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.randn(4, 204)
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    assert probabilities.shape == (
        4,
        3,
    )

    assert torch.all(
        probabilities >= 0
    )

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(4),
    )


def test_forward_backward_and_update(
    model,
):

    model.train()

    inputs = torch.randn(6, 204)

    targets = torch.tensor(
        [0, 1, 2, 0, 1, 2],
        dtype=torch.long,
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    logits = model(inputs)

    loss = nn.CrossEntropyLoss()(
        logits,
        targets,
    )

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    optimizer.step()

    assert any(
        not torch.equal(
            old,
            new.detach(),
        )
        for old, new in zip(
            before,
            model.parameters(),
        )
    )


def test_real_training_batch_compatibility(
    model,
    prepared_fold,
):

    inputs, targets = next(
        iter(prepared_fold.train_loader)
    )

    logits = model(inputs)

    criterion = nn.CrossEntropyLoss(
        weight=prepared_fold.class_weights
    )

    loss = criterion(
        logits,
        targets,
    )

    assert logits.shape == (
        len(targets),
        3,
    )

    assert torch.isfinite(loss)

    loss.backward()

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )


def test_real_evaluation_loader_compatibility(
    model,
    prepared_fold,
):

    model.eval()

    predictions = []

    with torch.no_grad():

        for inputs, targets in (
            prepared_fold.evaluation_loader
        ):

            logits = model(inputs)

            assert torch.isfinite(
                logits
            ).all()

            assert logits.shape == (
                len(targets),
                3,
            )

            predictions.extend(
                logits.argmax(
                    dim=1
                ).tolist()
            )

    assert len(predictions) == 50

    assert set(predictions) <= {
        0, 1, 2
    }


@pytest.mark.parametrize(
    "shape",
    [
        (204,),
        (2, 203),
        (2, 205),
        (2, 1, 204),
        (0, 204),
    ],
)
def test_invalid_input_shape(
    model,
    shape,
):

    with pytest.raises(
        ValueError,
        match="Expected nonempty",
    ):

        model(
            torch.zeros(shape)
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_input_rejected(
    model,
    invalid_value,
):

    inputs = torch.zeros(2, 204)

    inputs[0, 0] = invalid_value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):

        model(inputs)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float64,
        torch.int64,
    ],
)
def test_invalid_input_dtype(
    model,
    dtype,
):

    with pytest.raises(
        ValueError,
        match="float32",
    ):

        model(
            torch.zeros(
                2,
                204,
                dtype=dtype,
            )
        )


def test_non_tensor_input_rejected(
    model,
):

    with pytest.raises(
        TypeError,
        match="torch Tensor",
    ):

        model(
            np.zeros(
                (2, 204),
                dtype=np.float32,
            )
        )


def test_evaluation_is_repeatable(
    model,
):

    inputs = torch.randn(8, 204)

    model.eval()

    with torch.no_grad():

        first = model(inputs)

        second = model(inputs)

    assert torch.equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_seeded_initialization(
    architecture,
):

    config = SpectralModelConfig(
        architecture=architecture,
    )

    torch.manual_seed(123)

    first = build_spectral_model(
        config
    )

    torch.manual_seed(123)

    second = build_spectral_model(
        config
    )

    for left, right in zip(
        first.parameters(),
        second.parameters(),
    ):

        assert torch.equal(
            left,
            right,
        )


@pytest.mark.parametrize(
    "architecture",
    ARCHITECTURES,
)
def test_state_dict_round_trip(
    architecture,
):

    config = SpectralModelConfig(
        architecture=architecture,
    )

    original = build_spectral_model(
        config
    )

    restored = build_spectral_model(
        config
    )

    restored.load_state_dict(
        original.state_dict(),
        strict=True,
    )

    original.eval()
    restored.eval()

    inputs = torch.randn(4, 204)

    with torch.no_grad():

        expected = original(inputs)

        actual = restored(inputs)

    assert torch.equal(
        expected,
        actual,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"architecture": "unknown"},
        {"input_features": 203},
        {"input_features": 204.0},
        {"num_classes": 2},
        {"num_classes": 3.0},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"dropout": float("nan")},
        {"dropout": float("inf")},
        {"dropout": True},
    ],
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        SpectralModelConfig(
            **kwargs
        )


def test_mlp_configuration_mismatch():

    with pytest.raises(
        ValueError,
        match="mlp configuration",
    ):

        CompactSpectralMLP(
            SpectralModelConfig(
                architecture="cnn1d",
            )
        )


def test_cnn_configuration_mismatch():

    with pytest.raises(
        ValueError,
        match="cnn1d configuration",
    ):

        CompactSpectralCNN1D(
            SpectralModelConfig(
                architecture="mlp",
            )
        )
