
import shutil
import re

import pytest

from backend.app.services.viniot_model_repository import (
    MODEL_PINS,
    MODEL_VERSION,
    VINIoTModelRepository,
    ExperimentalModelError,
)

from src.ml.model_artifacts import (
    MANIFEST_ROOT,
    ARTIFACT_ROOT,
)

from src.ml.inference_runtime import (
    PUBLIC_REAL_INFERENCE_ENABLED,
)


BASELINE_MODEL = (
    "viniot-logistic-regression-fitted"
)


@pytest.fixture
def repository():

    return VINIoTModelRepository()


@pytest.fixture
def isolated_repository(tmp_path):

    manifest_root = tmp_path / "manifests"

    artifact_root = tmp_path / "artifacts"

    manifest_root.mkdir()

    artifact_root.mkdir()

    pin = MODEL_PINS[BASELINE_MODEL]

    shutil.copyfile(
        MANIFEST_ROOT / pin.filename,
        manifest_root / pin.filename,
    )

    shutil.copyfile(
        ARTIFACT_ROOT / pin.filename,
        artifact_root / pin.filename,
    )

    repository = VINIoTModelRepository(
        manifest_root=manifest_root,
        artifact_root=artifact_root,
    )

    return (
        repository,
        manifest_root / pin.filename,
        artifact_root / pin.filename,
    )


def test_exactly_nine_allowed_models():

    assert len(MODEL_PINS) == 9

    assert MODEL_VERSION == "1.0.0"


def test_all_pins_have_valid_checksums():

    for pin in MODEL_PINS.values():

        assert re.fullmatch(
            r"[a-f0-9]{64}",
            pin.manifest_sha256,
        )

        assert re.fullmatch(
            r"[a-f0-9]{64}",
            pin.artifact_sha256,
        )


@pytest.mark.parametrize(
    "model_id",
    [k for k, p in MODEL_PINS.items() if p.family not in {"spectral_mlp", "spectral_cnn1d"}],
)
def test_load_verified_model(
    repository,
    model_id,
):

    model = repository.load_model(
        model_id
    )

    assert model.manifest.model_id == model_id

    assert model.manifest.model_version == "1.0.0"

    assert model.manifest.synthetic_data is False

    assert model.manifest.inference_eligible is False

    assert model.manifest.required_spectral_bands == 204

    assert model.manifest.training_sample_count == 204

    assert model.artifact["feature_count"] == 204

    assert model.artifact["estimator"]["classes"] == [
        "non",
        "oui",
        "sain",
    ]

    assert model.artifact_sha256 == (
        MODEL_PINS[model_id].artifact_sha256
    )


def test_list_all_verified_models(repository):

    models = repository.list_models()

    assert len(models) == 9

    assert all(
        model.artifact_verified
        for model in models
    )

    assert all(
        not model.public_inference_eligible
        for model in models
    )

    assert all(
        model.research_only
        for model in models
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "unknown-model",
        "viniot-logistic-regression-nested",
        "viniot-rbf-svm-baseline",
        "../untrusted-model",
        "synthetic-logistic",
    ],
)
def test_unapproved_model_rejected(
    repository,
    model_id,
):

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(model_id)

    assert error.value.code == (
        "experimental_model_not_allowed"
    )

    assert error.value.status_code == 404


def test_unsupported_version_rejected(
    repository,
):

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL,
            "2.0.0",
        )

    assert error.value.code == (
        "experimental_model_not_allowed"
    )


def test_modified_manifest_rejected(
    isolated_repository,
):

    repository, manifest_path, _ = (
        isolated_repository
    )

    with manifest_path.open("ab") as handle:

        handle.write(b"\n")

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL
        )

    assert error.value.code == (
        "manifest_checksum_mismatch"
    )


def test_modified_artifact_rejected(
    isolated_repository,
):

    repository, _, artifact_path = (
        isolated_repository
    )

    with artifact_path.open("ab") as handle:

        handle.write(b"\n")

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL
        )

    assert error.value.code == (
        "checksum_mismatch"
    )


def test_missing_manifest_rejected(
    isolated_repository,
):

    repository, manifest_path, _ = (
        isolated_repository
    )

    manifest_path.unlink()

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL
        )

    assert error.value.code == (
        "experimental_model_unavailable"
    )


def test_missing_artifact_rejected(
    isolated_repository,
):

    repository, _, artifact_path = (
        isolated_repository
    )

    artifact_path.unlink()

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL
        )

    assert error.value.code == (
        "experimental_model_unavailable"
    )


def test_framework_version_mismatch(
    isolated_repository,
    monkeypatch,
):

    repository, _, _ = (
        isolated_repository
    )

    monkeypatch.setattr(
        "sklearn.__version__",
        "999.999.0",
    )

    with pytest.raises(
        ExperimentalModelError
    ) as error:

        repository.load_model(
            BASELINE_MODEL
        )

    assert error.value.code == (
        "experimental_framework_incompatible"
    )


def test_public_inference_remains_disabled():

    assert PUBLIC_REAL_INFERENCE_ENABLED is False
