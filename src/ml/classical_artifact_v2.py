
"""Safe numerical preprocessing for classical model artifacts v2."""

from typing import Any

import numpy as np

from sklearn.decomposition import PCA
from sklearn.preprocessing import (
    StandardScaler,
    Normalizer,
    FunctionTransformer,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.ml.optimize_viniot_classical import snv_transform


FORMAT_V2 = "terraspectra.safe-classical-json-v2"

MAX_FEATURE_COUNT = 4096

SNV_EPSILON = 1e-12

L2_EPSILON = 10 * np.finfo(np.float64).eps


class PreprocessingError(ValueError):
    """Invalid or unsupported preprocessing configuration."""


def finite_array(
    value: Any,
    name: str,
    ndim: int,
) -> np.ndarray:

    try:
        array = np.asarray(
            value,
            dtype=np.float64,
        )

    except (TypeError, ValueError, OverflowError) as exc:
        raise PreprocessingError(
            f"{name} contains invalid numeric data."
        ) from exc

    if array.ndim != ndim:
        raise PreprocessingError(
            f"{name} has invalid dimensions."
        )

    if not np.isfinite(array).all():
        raise PreprocessingError(
            f"{name} contains nonfinite values."
        )

    return array


def validate_feature_count(count: int) -> int:

    if (
        type(count) is not int
        or not 1 <= count <= MAX_FEATURE_COUNT
    ):
        raise PreprocessingError(
            "Invalid preprocessing feature count."
        )

    return count


def is_identity(step: Any) -> bool:

    return (
        step is None
        or (
            isinstance(step, str)
            and step == "passthrough"
        )
    )


def serialize_normalization(step: Any) -> dict:

    if is_identity(step):
        return {"method": "identity"}

    if type(step) is Normalizer:

        if step.norm != "l2":
            raise PreprocessingError(
                "Only L2 normalization is supported."
            )

        check_is_fitted(step)

        return {"method": "l2"}

    if type(step) is FunctionTransformer:

        if (
            step.func is not snv_transform
            or step.kw_args not in (None, {})
        ):
            raise PreprocessingError(
                "Unsupported function transformation."
            )

        check_is_fitted(step)

        return {
            "method": "snv",
            "epsilon": SNV_EPSILON,
        }

    raise PreprocessingError(
        "Unsupported spectral normalization."
    )


def serialize_scaler(
    step: Any,
    feature_count: int,
) -> dict:

    if is_identity(step):

        return {
            "method": "identity",
        }

    if type(step) is not StandardScaler:
        raise PreprocessingError(
            "Unsupported feature scaler."
        )

    check_is_fitted(step)

    if step.n_features_in_ != feature_count:
        raise PreprocessingError(
            "Scaler feature count mismatch."
        )

    mean = (
        np.asarray(
            step.mean_,
            dtype=np.float64,
        )
        if step.with_mean
        else np.zeros(feature_count)
    )

    scale = (
        np.asarray(
            step.scale_,
            dtype=np.float64,
        )
        if step.with_std
        else np.ones(feature_count)
    )

    return {
        "method": "standard_scaler",
        "mean": mean.tolist(),
        "scale": scale.tolist(),
    }


def serialize_pca(
    step: Any,
    feature_count: int,
) -> dict:

    if is_identity(step):
        return {"method": "identity"}

    if type(step) is not PCA:
        raise PreprocessingError(
            "Unsupported dimensionality reduction."
        )

    check_is_fitted(step)

    if step.whiten:
        raise PreprocessingError(
            "PCA whitening is not supported."
        )

    if step.n_features_in_ != feature_count:
        raise PreprocessingError(
            "PCA input dimension mismatch."
        )

    return {
        "method": "pca",
        "mean": np.asarray(
            step.mean_,
            dtype=np.float64,
        ).tolist(),
        "components": np.asarray(
            step.components_,
            dtype=np.float64,
        ).tolist(),
    }



def serialize_preprocessing(
    pipeline: Pipeline,
) -> dict:

    if not isinstance(pipeline, Pipeline):
        raise PreprocessingError(
            "A fitted sklearn Pipeline is required."
        )

    check_is_fitted(pipeline)

    steps = list(pipeline.named_steps)

    supported_layouts = [
        ["spectral", "scaler", "pca", "classifier"],
        ["spectral", "classifier"],
        ["scaler", "model"],
    ]

    if steps not in supported_layouts:
        raise PreprocessingError(
            f"Unsupported pipeline layout: {steps}"
        )

    # Determine the input feature count from the
    # first fitted, non-identity pipeline step.
    feature_count = None

    for step_name, step in pipeline.steps:

        if is_identity(step):
            continue

        check_is_fitted(step)

        count = getattr(
            step,
            "n_features_in_",
            None,
        )

        if count is None:
            raise PreprocessingError(
                f"Cannot determine input feature count "
                f"from pipeline step: {step_name}"
            )

        feature_count = validate_feature_count(
            int(count)
        )

        break

    if feature_count is None:
        raise PreprocessingError(
            "No fitted pipeline step exposes "
            "the input feature count."
        )

    normalization = serialize_normalization(
        pipeline.named_steps.get(
            "spectral",
            "passthrough",
        )
    )

    scaling = serialize_scaler(
        pipeline.named_steps.get(
            "scaler",
            "passthrough",
        ),
        feature_count,
    )

    dimensionality = serialize_pca(
        pipeline.named_steps.get(
            "pca",
            "passthrough",
        ),
        feature_count,
    )

    output_count = feature_count

    if dimensionality["method"] == "pca":

        output_count = len(
            dimensionality["components"]
        )

    classifier = pipeline.steps[-1][1]

    check_is_fitted(classifier)

    if classifier.n_features_in_ != output_count:
        raise PreprocessingError(
            "Classifier input dimension mismatch."
        )

    preprocessing = {
        "input_feature_count": feature_count,
        "output_feature_count": output_count,
        "normalization": normalization,
        "scaling": scaling,
        "dimensionality": dimensionality,
    }

    validate_preprocessing(preprocessing)

    return preprocessing


def validate_preprocessing(config: Any) -> int:

    required = {
        "input_feature_count",
        "output_feature_count",
        "normalization",
        "scaling",
        "dimensionality",
    }

    if (
        not isinstance(config, dict)
        or set(config) != required
    ):
        raise PreprocessingError(
            "Invalid preprocessing structure."
        )

    input_count = validate_feature_count(
        config["input_feature_count"]
    )

    output_count = validate_feature_count(
        config["output_feature_count"]
    )

    normalization = config["normalization"]

    if not isinstance(normalization, dict):
        raise PreprocessingError(
            "Invalid normalization configuration."
        )

    method = normalization.get("method")

    if method in ("identity", "l2"):

        if set(normalization) != {"method"}:
            raise PreprocessingError(
                "Unexpected normalization fields."
            )

    elif method == "snv":

        if set(normalization) != {
            "method",
            "epsilon",
        }:
            raise PreprocessingError(
                "Invalid SNV configuration."
            )

        epsilon = normalization["epsilon"]

        if (
            type(epsilon) not in (int, float)
            or epsilon != SNV_EPSILON
        ):
            raise PreprocessingError(
                "Unsupported SNV epsilon."
            )

    else:
        raise PreprocessingError(
            "Unsupported normalization method."
        )

    scaling = config["scaling"]

    if not isinstance(scaling, dict):
        raise PreprocessingError(
            "Invalid scaling configuration."
        )

    if scaling.get("method") == "identity":

        if set(scaling) != {"method"}:
            raise PreprocessingError(
                "Unexpected identity scaler fields."
            )

    elif scaling.get("method") == "standard_scaler":

        if set(scaling) != {
            "method",
            "mean",
            "scale",
        }:
            raise PreprocessingError(
                "Invalid StandardScaler configuration."
            )

        mean = finite_array(
            scaling["mean"],
            "Scaler mean",
            1,
        )

        scale = finite_array(
            scaling["scale"],
            "Scaler scale",
            1,
        )

        if (
            mean.size != input_count
            or scale.size != input_count
            or np.any(scale <= 0)
        ):
            raise PreprocessingError(
                "Invalid scaler dimensions or scales."
            )

    else:
        raise PreprocessingError(
            "Unsupported scaling method."
        )

    dimensionality = config["dimensionality"]

    if not isinstance(dimensionality, dict):
        raise PreprocessingError(
            "Invalid dimensionality configuration."
        )

    if dimensionality.get("method") == "identity":

        if set(dimensionality) != {"method"}:
            raise PreprocessingError(
                "Unexpected identity PCA fields."
            )

        if input_count != output_count:
            raise PreprocessingError(
                "Identity dimension mismatch."
            )

    elif dimensionality.get("method") == "pca":

        if set(dimensionality) != {
            "method",
            "mean",
            "components",
        }:
            raise PreprocessingError(
                "Invalid PCA configuration."
            )

        mean = finite_array(
            dimensionality["mean"],
            "PCA mean",
            1,
        )

        components = finite_array(
            dimensionality["components"],
            "PCA components",
            2,
        )

        if (
            output_count > input_count
            or mean.size != input_count
            or components.shape != (
                output_count,
                input_count,
            )
        ):
            raise PreprocessingError(
                "Invalid PCA dimensions."
            )

    else:
        raise PreprocessingError(
            "Unsupported dimensionality method."
        )

    return output_count


def apply_preprocessing(
    spectrum: Any,
    config: dict,
) -> np.ndarray:

    output_count = validate_preprocessing(config)

    features = finite_array(
        spectrum,
        "Input spectrum",
        1,
    ).copy()

    if features.size != config["input_feature_count"]:
        raise PreprocessingError(
            "Input spectral dimension mismatch."
        )

    normalization = config["normalization"]

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):

        try:
            if normalization["method"] == "l2":

                norm = float(
                    np.sqrt(
                        np.sum(features * features)
                    )
                )

                if norm < L2_EPSILON:
                    norm = 1.0

                features = features / norm

            elif normalization["method"] == "snv":

                mean = features.mean()

                std = features.std()

                if std < SNV_EPSILON:
                    std = 1.0

                features = (
                    features - mean
                ) / std

            scaling = config["scaling"]

            if scaling["method"] == "standard_scaler":

                mean = np.asarray(
                    scaling["mean"],
                    dtype=np.float64,
                )

                scale = np.asarray(
                    scaling["scale"],
                    dtype=np.float64,
                )

                features = (
                    features - mean
                ) / scale

            dimensionality = config["dimensionality"]

            if dimensionality["method"] == "pca":

                mean = np.asarray(
                    dimensionality["mean"],
                    dtype=np.float64,
                )

                components = np.asarray(
                    dimensionality["components"],
                    dtype=np.float64,
                )

                # Match sklearn PCA transformation order.
                features = (
                    features @ components.T
                    - mean @ components.T
                )

        except FloatingPointError as exc:
            raise PreprocessingError(
                "Numerically invalid transformation."
            ) from exc

    if (
        features.shape != (output_count,)
        or not np.isfinite(features).all()
    ):
        raise PreprocessingError(
            "Invalid transformed feature vector."
        )

    return features