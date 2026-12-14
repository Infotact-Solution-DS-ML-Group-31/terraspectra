
import copy
import json

import numpy as np
import pytest

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    Normalizer,
    FunctionTransformer,
)

from src.ml.optimize_viniot_classical import (
    snv_transform,
)

from src.ml.classical_artifact_v2 import (
    PreprocessingError,
    serialize_preprocessing,
    validate_preprocessing,
    apply_preprocessing,
)


def make_fixture():

    rng = np.random.default_rng(42)

    X_train = rng.normal(
        loc=0.5,
        scale=0.2,
        size=(120, 16),
    )

    X_test = rng.normal(
        loc=0.5,
        scale=0.25,
        size=(30, 16),
    )

    y_train = np.repeat(
        ["non", "oui", "sain"],
        40,
    )

    return X_train, X_test, y_train


def build_pipeline(
    normalization="identity",
    use_pca=False,
):

    if normalization == "identity":

        spectral = "passthrough"

    elif normalization == "l2":

        spectral = Normalizer(
            norm="l2",
        )

    elif normalization == "snv":

        spectral = FunctionTransformer(
            snv_transform,
            validate=True,
        )

    else:
        raise ValueError(normalization)

    return Pipeline([
        ("spectral", spectral),

        ("scaler", StandardScaler()),

        (
            "pca",
            PCA(
                n_components=0.95,
                svd_solver="full",
            )
            if use_pca
            else "passthrough",
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=3000,
                random_state=42,
            ),
        ),
    ])


@pytest.mark.parametrize(
    "normalization",
    ["identity", "l2", "snv"],
)
@pytest.mark.parametrize(
    "use_pca",
    [False, True],
)
def test_logistic_preprocessing_parity(
    normalization,
    use_pca,
):

    X_train, X_test, y_train = make_fixture()

    pipeline = build_pipeline(
        normalization,
        use_pca,
    )

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    # Exercise actual JSON serialization.
    config = json.loads(
        json.dumps(
            config,
            allow_nan=False,
        )
    )

    expected = pipeline[:-1].transform(
        X_test
    )

    actual = np.asarray([
        apply_preprocessing(row, config)
        for row in X_test
    ])

    np.testing.assert_allclose(
        expected,
        actual,
        rtol=1e-9,
        atol=1e-10,
    )

    assert actual.shape[1] == (
        config["output_feature_count"]
    )

    assert config["input_feature_count"] == 16

    classifier = pipeline.named_steps[
        "classifier"
    ]

    np.testing.assert_array_equal(
        pipeline.predict(X_test),
        classifier.predict(actual),
    )


@pytest.mark.parametrize(
    "normalization",
    ["l2", "snv"],
)
def test_forest_preprocessing_parity(
    normalization,
):

    X_train, X_test, y_train = make_fixture()

    if normalization == "l2":

        spectral = Normalizer()

    else:

        spectral = FunctionTransformer(
            snv_transform,
            validate=True,
        )

    pipeline = Pipeline([
        ("spectral", spectral),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=20,
                random_state=42,
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    assert config["scaling"]["method"] == (
        "identity"
    )

    assert config["dimensionality"]["method"] == (
        "identity"
    )

    expected = pipeline[:-1].transform(
        X_test
    )

    actual = np.asarray([
        apply_preprocessing(row, config)
        for row in X_test
    ])

    np.testing.assert_allclose(
        expected,
        actual,
        rtol=1e-9,
        atol=1e-10,
    )

    np.testing.assert_array_equal(
        pipeline.predict(X_test),
        pipeline.named_steps[
            "classifier"
        ].predict(actual),
    )


def test_zero_and_constant_spectra():

    X_train, _, y_train = make_fixture()

    special_inputs = np.vstack([
        np.zeros(16),
        np.ones(16),
        np.full(16, 1e-16),
        np.full(16, -0.5),
    ])

    for method in ("l2", "snv"):

        pipeline = build_pipeline(
            normalization=method,
        )

        pipeline.fit(X_train, y_train)

        config = serialize_preprocessing(
            pipeline
        )

        expected = pipeline[:-1].transform(
            special_inputs
        )

        actual = np.asarray([
            apply_preprocessing(row, config)
            for row in special_inputs
        ])

        assert np.isfinite(actual).all()

        np.testing.assert_allclose(
            expected,
            actual,
            rtol=1e-9,
            atol=1e-10,
        )


def test_invalid_input_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    invalid_inputs = [
        np.ones(15),
        np.ones((1, 16)),
        np.full(16, np.nan),
        np.full(16, np.inf),
    ]

    for invalid in invalid_inputs:

        with pytest.raises(
            PreprocessingError
        ):
            apply_preprocessing(
                invalid,
                config,
            )


def test_invalid_scaler_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    invalid = copy.deepcopy(config)

    invalid["scaling"]["scale"][0] = 0.0

    with pytest.raises(PreprocessingError):

        validate_preprocessing(invalid)


def test_invalid_pca_dimensions_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline(
        use_pca=True
    )

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    invalid = copy.deepcopy(config)

    invalid["dimensionality"][
        "components"
    ][0].pop()

    with pytest.raises(PreprocessingError):

        validate_preprocessing(invalid)


def test_unsupported_normalization_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline()

    pipeline.set_params(
        spectral=Normalizer(norm="l1")
    )

    pipeline.fit(X_train, y_train)

    with pytest.raises(PreprocessingError):

        serialize_preprocessing(pipeline)


def test_arbitrary_function_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline()

    pipeline.set_params(
        spectral=FunctionTransformer(
            np.square,
            validate=True,
        )
    )

    pipeline.fit(X_train, y_train)

    with pytest.raises(PreprocessingError):

        serialize_preprocessing(pipeline)


def test_pca_whitening_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline(
        use_pca=True
    )

    pipeline.set_params(
        pca__whiten=True
    )

    pipeline.fit(X_train, y_train)

    with pytest.raises(PreprocessingError):

        serialize_preprocessing(pipeline)


def test_unexpected_fields_rejected():

    X_train, _, y_train = make_fixture()

    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)

    config = serialize_preprocessing(
        pipeline
    )

    config["normalization"]["unexpected"] = (
        "invalid"
    )

    with pytest.raises(PreprocessingError):

        validate_preprocessing(config)
