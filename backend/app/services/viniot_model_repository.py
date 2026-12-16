
"""Pinned model repository for restricted VINIoT experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import hashlib

import sklearn

from pydantic import ValidationError

from backend.app.schemas.experimental import (
    ExperimentalModelSummary,
)

from backend.app.services.viniot_specimen_repository import (
    EXPECTED_FEATURE_SHA256,
    SPECTRAL_COLUMNS,
)

from src.ml.model_artifacts import (
    ModelArtifactManifest,
    MANIFEST_ROOT,
    ARTIFACT_ROOT,
)

from src.ml.inference_runtime import (
    InferenceRuntimeError,
    _safe_json_load,
    _validate_safe_classical_model,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
)

from src.ml.classical_model_v2 import (
    validate_safe_classical_model_v2,
)


MODEL_VERSION = "1.0.0"

DATASET_ID = "viniot-grapevine-specimen-v1"

EXPECTED_CLASSES = {"non", "oui", "sain"}

MAX_MANIFEST_BYTES = 1024 * 1024


class ExperimentalModelError(ValueError):

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 503,
    ):

        super().__init__(message)

        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class ModelPin:

    model_id: str

    family: str

    configuration: str

    artifact_format: str

    manifest_sha256: str

    artifact_sha256: str

    @property
    def filename(self):

        return (
            f"{self.model_id}-{MODEL_VERSION}.json"
        )


MODEL_PINS = MappingProxyType({

    "viniot-dummy-classifier-fitted": ModelPin(
        model_id="viniot-dummy-classifier-fitted",
        family="dummy_classifier",
        configuration="baseline",
        artifact_format="safe-classical-json-v1",
        manifest_sha256=(
            "9dc34bfabdbc312f896988d24136bd4ab"
            "0a4a21c60c91ce6ed2fb5de4fa9c751"
        ),
        artifact_sha256=(
            "82eddee6d1d71efd9c9a5544370ed401"
            "951c6f36f7d04172818e7feeb945c436"
        ),
    ),

    "viniot-logistic-regression-fitted": ModelPin(
        model_id="viniot-logistic-regression-fitted",
        family="logistic_regression",
        configuration="baseline",
        artifact_format="safe-classical-json-v1",
        manifest_sha256=(
            "c6a9a613474331afeef70eb763958bd8"
            "12de7206deece575193225395ac0f66e"
        ),
        artifact_sha256=(
            "68d904cabdda121a1d274182377eec47"
            "a0e32c0a1d8005176553c2cd036cc7c6"
        ),
    ),

    "viniot-logistic-regression-optimized-fitted": ModelPin(
        model_id="viniot-logistic-regression-optimized-fitted",
        family="logistic_regression",
        configuration="optimized",
        artifact_format="safe-classical-json-v2",
        manifest_sha256=(
            "1c4ba9f4e9536dbef19108a1c448d6a3"
            "917e42c88bfd0ebd92c0801b0ffa85cd"
        ),
        artifact_sha256=(
            "29be3db8077675b5026da73ce2dab59d"
            "ad218c313d41c6e6288275ff6a042549"
        ),
    ),

    "viniot-random-forest-fitted": ModelPin(
        model_id="viniot-random-forest-fitted",
        family="random_forest",
        configuration="baseline",
        artifact_format="safe-classical-json-v1",
        manifest_sha256=(
            "eec79a3de97e7b40bb92e9f44961d47"
            "cf244144b8c4149dc5012cc8d31d19323"
        ),
        artifact_sha256=(
            "c742e43459188c45012b4443e93ab088"
            "d21a456132969c6c0772f0de41c79d29"
        ),
    ),

    "viniot-random-forest-optimized-fitted": ModelPin(
        model_id="viniot-random-forest-optimized-fitted",
        family="random_forest",
        configuration="optimized",
        artifact_format="safe-classical-json-v2",
        manifest_sha256=(
            "35b135e53f5469022b89a9decf2be184"
            "0029f2414fefa08f6a14248d790ade55"
        ),
        artifact_sha256=(
            "095d9ba6593768974f8e90ec57488165"
            "a441abe3fe87c06a3aee6abb7bafd9fc"
        ),
    ),

    "viniot-rbf-svm-fitted": ModelPin(
        model_id="viniot-rbf-svm-fitted",
        family="rbf_svm",
        configuration="baseline",
        artifact_format="safe-classical-json-v2",
        manifest_sha256=(
            "b6ac43d6defb23cf02f0e95c4e09e30"
            "db5dbb08b10b4ab2363a90c52c87ab561"
        ),
        artifact_sha256=(
            "336c8a0530ae001eb1dc0e41dd430453"
            "02823abb484406a72671ac12c27a10ae"
        ),
    ),

    "viniot-rbf-svm-optimized-fitted": ModelPin(
        model_id="viniot-rbf-svm-optimized-fitted",
        family="rbf_svm",
        configuration="optimized",
        artifact_format="safe-classical-json-v2",
        manifest_sha256=(
            "0164689f4d1b2f141eee933a8bd08ae"
            "049b240c913360dac89433412604f8c11"
        ),
        artifact_sha256=(
            "b38628e5e5397fac557f2b2796071b3"
            "f1d17cb26ffda3961f2034c9023cea3f5"
        ),
    ),

    "viniot-spectral-mlp-fitted": ModelPin(
        model_id="viniot-spectral-mlp-fitted",
        family="spectral_mlp",
        configuration="final_spectral",
        artifact_format="safe-spectral-neural-json-v1",
        manifest_sha256="bb398bf0afdfffeb0d0c22de6a0c5bf976be41a5cf32e69ab43c720dcb5a6eb9",
        artifact_sha256="f7d847c9f11a54f6be403bf22cf6886d22be026e6d91e439b2b7f6ae3ae3df77",
    ),
    "viniot-spectral-cnn1d-fitted": ModelPin(
        model_id="viniot-spectral-cnn1d-fitted",
        family="spectral_cnn1d",
        configuration="final_spectral",
        artifact_format="safe-spectral-neural-json-v1",
        manifest_sha256="5e13e24022176712c22653be8bc38159594ad2f5637175048d4338afb683783e",
        artifact_sha256="fe5e15a0ee1ff4265e23b322e468342f236534f1daaff5f5d9bed02d77bd8907",
    ),
})


@dataclass(frozen=True)
class VerifiedExperimentalModel:

    pin: ModelPin

    manifest: ModelArtifactManifest

    artifact: dict

    manifest_sha256: str

    artifact_sha256: str
    neural_loaded: tuple | None = None


class VINIoTModelRepository:

    def __init__(
        self,
        manifest_root: Path = MANIFEST_ROOT,
        artifact_root: Path = ARTIFACT_ROOT,
    ):

        self.manifest_root = Path(
            manifest_root
        ).resolve()

        self.artifact_root = Path(
            artifact_root
        ).resolve()

    def _get_pin(
        self,
        model_id: str,
        model_version: str,
    ) -> ModelPin:

        if (
            model_version != MODEL_VERSION
            or model_id not in MODEL_PINS
        ):

            raise ExperimentalModelError(
                "experimental_model_not_allowed",
                "The requested model version is not "
                "allowlisted for VINIoT experiments.",
                404,
            )

        return MODEL_PINS[model_id]

    @staticmethod
    def _safe_path(
        root: Path,
        filename: str,
    ) -> Path:

        candidate = root / filename

        if candidate.is_symlink():

            raise ExperimentalModelError(
                "unsafe_model_path",
                "Symbolic-link model files are not permitted.",
            )

        path = candidate.resolve()

        if not path.is_relative_to(root):

            raise ExperimentalModelError(
                "unsafe_model_path",
                "Model file is outside the controlled directory.",
            )

        if not path.is_file():

            raise ExperimentalModelError(
                "experimental_model_unavailable",
                "A required experimental model file is missing.",
            )

        return path

    def _load_manifest(
        self,
        pin: ModelPin,
    ) -> ModelArtifactManifest:

        path = self._safe_path(
            self.manifest_root,
            pin.filename,
        )

        try:

            with path.open("rb") as handle:

                raw = handle.read(
                    MAX_MANIFEST_BYTES + 1
                )

        except OSError as exc:

            raise ExperimentalModelError(
                "experimental_model_unavailable",
                "The model manifest could not be read.",
            ) from exc

        if (
            len(raw) == 0
            or len(raw) > MAX_MANIFEST_BYTES
        ):

            raise ExperimentalModelError(
                "invalid_manifest_size",
                "The model manifest is empty or too large.",
            )

        checksum = hashlib.sha256(
            raw
        ).hexdigest()

        if checksum != pin.manifest_sha256:

            raise ExperimentalModelError(
                "manifest_checksum_mismatch",
                "The model manifest differs from "
                "the pinned experimental version.",
            )

        try:

            manifest = (
                ModelArtifactManifest.model_validate_json(
                    raw
                )
            )

        except ValidationError as exc:

            raise ExperimentalModelError(
                "invalid_experimental_manifest",
                "The experimental model manifest is invalid.",
            ) from exc

        self._validate_manifest(
            manifest,
            pin,
        )

        return manifest

    @staticmethod
    def _validate_manifest(
        manifest: ModelArtifactManifest,
        pin: ModelPin,
    ):

        if (
            manifest.model_id != pin.model_id
            or manifest.model_version != MODEL_VERSION
            or manifest.model_family != pin.family
            or manifest.artifact_format != pin.artifact_format
            or manifest.artifact_path != pin.filename
            or manifest.artifact_checksum_sha256
            != pin.artifact_sha256
        ):

            raise ExperimentalModelError(
                "experimental_model_identity_mismatch",
                "Model identity does not match its pinned version.",
            )

        if (
            manifest.training_status
            != "trained_not_validated"
            or manifest.validation_status
            != "not_validated"
            or manifest.synthetic_data is not False
            or manifest.inference_eligible is not False
            or manifest.evaluation is not None
        ):

            raise ExperimentalModelError(
                "experimental_model_status_invalid",
                "The artifact does not have the required "
                "experimental-only model status.",
            )

        if (
            manifest.training_dataset_id != DATASET_ID
            or manifest.training_sample_count != 204
            or manifest.required_spectral_bands != 204
            or manifest.crop_species != "grapevine"
        ):

            raise ExperimentalModelError(
                "experimental_training_data_mismatch",
                "Model training provenance is incompatible "
                "with the VINIoT specimen repository.",
            )

        preprocessing = manifest.preprocessing_config

        if (
            preprocessing.get("feature_sha256")
            != EXPECTED_FEATURE_SHA256
            or preprocessing.get("feature_columns")
            != SPECTRAL_COLUMNS
        ):

            raise ExperimentalModelError(
                "experimental_feature_mismatch",
                "The model expects a different training "
                "feature dataset or spectral ordering.",
            )

        if (
            manifest.input_representation
            != "mean_spectrum_v1"
            or preprocessing.get("feature_extractor")
            != "mean_spectrum_v1"
            or manifest.roi_required
        ):

            raise ExperimentalModelError(
                "experimental_preprocessing_invalid",
                "The model input representation is unsupported.",
            )

        expected_scaler = (
            "fitted_standard_scaler"
            if pin.artifact_format
            == "safe-classical-json-v1"
            else "artifact_preprocessing_v2"
        )

        if pin.artifact_format == "safe-spectral-neural-json-v1":
            expected_scaler = "artifact_spectral_neural_v1"

        if preprocessing.get("scaler") != expected_scaler:

            raise ExperimentalModelError(
                "experimental_preprocessing_invalid",
                "The model preprocessing protocol is unsupported.",
            )

        if (
            manifest.architecture_config.get(
                "configuration"
            )
            != pin.configuration
        ):

            raise ExperimentalModelError(
                "experimental_configuration_mismatch",
                "The model configuration differs from its pin.",
            )

        if (
            set(manifest.disease_classes or [])
            != EXPECTED_CLASSES
            or manifest.class_mapping
            != {
                "non": "non",
                "oui": "oui",
                "sain": "sain",
            }
        ):

            raise ExperimentalModelError(
                "experimental_class_mapping_invalid",
                "The model must preserve all original VINIoT labels.",
            )

        if pin.artifact_format == "safe-spectral-neural-json-v1":
            if manifest.framework != "pytorch" or not manifest.framework_version:
                raise ExperimentalModelError(
                    "experimental_framework_incompatible", "PyTorch provenance is required."
                )
            return

        if (
            manifest.framework != "scikit-learn"
            or not manifest.framework_version
            or sklearn.__version__.split(".")[:2]
            != manifest.framework_version.split(".")[:2]
        ):

            raise ExperimentalModelError(
                "experimental_framework_incompatible",
                "The installed scikit-learn version is "
                "incompatible with this artifact.",
            )

    def load_model(
        self,
        model_id: str,
        model_version: str = MODEL_VERSION,
    ) -> VerifiedExperimentalModel:

        pin = self._get_pin(
            model_id,
            model_version,
        )

        manifest = self._load_manifest(
            pin
        )

        path = self._safe_path(
            self.artifact_root,
            pin.filename,
        )

        if pin.artifact_format == "safe-spectral-neural-json-v1":
            return self._load_neural(pin, manifest, path)

        try:

            payload = _safe_json_load(
                path,
                MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
                pin.artifact_sha256,
            )

            if pin.artifact_format == (
                "safe-classical-json-v1"
            ):

                artifact = (
                    _validate_safe_classical_model(
                        payload,
                        manifest,
                    )
                )

            else:

                artifact = (
                    validate_safe_classical_model_v2(
                        payload,
                        manifest,
                    )
                )

        except InferenceRuntimeError as exc:

            raise ExperimentalModelError(
                exc.code,
                str(exc),
            ) from exc

        except OSError as exc:

            raise ExperimentalModelError(
                "experimental_model_unavailable",
                "The model artifact could not be read.",
            ) from exc

        classes = artifact["estimator"].get(
            "classes",
            [],
        )

        if classes != ["non", "oui", "sain"]:

            raise ExperimentalModelError(
                "experimental_artifact_classes_invalid",
                "Artifact class ordering is incompatible.",
            )

        return VerifiedExperimentalModel(
            pin=pin,

            manifest=manifest,

            artifact=artifact,

            manifest_sha256=pin.manifest_sha256,

            artifact_sha256=pin.artifact_sha256,
        )

    @staticmethod
    def _load_neural(pin, manifest, path):
        # Keep torch optional for ordinary application startup and classical replay.
        try:
            from src.ml.deep_learning.neural_artifact import load_neural_artifact
            loaded = load_neural_artifact(path, pin.artifact_sha256)
        except ImportError as exc:
            raise ExperimentalModelError(
                "experimental_framework_incompatible", "PyTorch neural support is unavailable."
            ) from exc
        except (ValueError, OSError, RuntimeError, OverflowError) as exc:
            raise ExperimentalModelError(
                "invalid_neural_artifact", "Neural artifact verification failed."
            ) from exc

        payload, _, _, _, norm = loaded
        config = manifest.architecture_config
        pre = manifest.preprocessing_config
        if (
            pin.family != "spectral_" + payload["architecture"]
            or payload["architecture"] != config.get("architecture")
            or payload["architecture_version"] != config.get("architecture_version")
            or payload["model_version"] != manifest.model_version
            or payload["framework_version"] != manifest.framework_version
            or payload["seed"] != config.get("seed")
            or payload["dropout"] != config.get("dropout")
            or payload["selected_epochs"] != config.get("selected_epochs")
            or payload["provenance"] != config.get("fitting_provenance")
            or payload["feature_sha256"] != pre.get("feature_sha256")
            or payload["feature_columns"] != pre.get("feature_columns")
            or payload["class_order"] != manifest.disease_classes
            or norm != pre.get("normalization")
            or pre.get("scaling") != "standard_scaler"
            or pre.get("dimensionality") != "identity"
            or pre.get("classifier_input_features") != 204
            or sum(p.numel() for p in loaded[1].parameters()) != config.get("parameter_count")
        ):
            raise ExperimentalModelError(
                "experimental_neural_provenance_mismatch", "Neural artifact and manifest disagree."
            )
        return VerifiedExperimentalModel(
            pin=pin, manifest=manifest, artifact=payload,
            manifest_sha256=pin.manifest_sha256, artifact_sha256=pin.artifact_sha256,
            neural_loaded=loaded,
        )

    def list_models(
        self,
    ) -> list[ExperimentalModelSummary]:

        models = []

        for model_id in MODEL_PINS:

            verified = self.load_model(
                model_id,
                MODEL_VERSION,
            )

            models.append(
                ExperimentalModelSummary(
                    model_id=model_id,

                    model_version=MODEL_VERSION,

                    display_name=(
                        verified.manifest.display_name
                    ),

                    model_family=verified.pin.family,

                    configuration=(
                        verified.pin.configuration
                    ),

                    artifact_format=(
                        verified.pin.artifact_format
                    ),

                    artifact_checksum_sha256=(
                        verified.artifact_sha256
                    ),
                )
            )

        return models


viniot_model_repository = (
    VINIoTModelRepository()
)
