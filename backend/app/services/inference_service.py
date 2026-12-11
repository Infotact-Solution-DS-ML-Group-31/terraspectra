from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from pathlib import Path
import uuid
import zipfile

import numpy as np

from backend.app.config import (
    LOCAL_CUBE_IDS,
    RAW_DATA_DIR,
    SEGMENTATION_DIR,
    UPLOAD_DIR,
)
from backend.app.schemas.inference import PredictionResult, PredictRequest
from backend.app.services.prediction_result_store import PredictionResultStore, ResultStoreError
from backend.app.services.upload_service import UploadService, upload_service
from src.data.ingestion.adapters import registry
from src.data.ingestion.base import LoadedCube
from src.data.ingestion.exceptions import IngestionError
from src.ml.inference_runtime import (
    InferenceRuntime,
    InferenceRuntimeError,
)


_SAFE_ROI_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class InferenceServiceError(ValueError):
    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class InferenceExecutionService:
    def __init__(
        self,
        *,
        runtime: InferenceRuntime,
        result_store: PredictionResultStore,
        uploads: UploadService = upload_service,
        upload_root: Path = UPLOAD_DIR,
        catalog_root: Path = RAW_DATA_DIR,
        roi_root: Path = SEGMENTATION_DIR / "roi_masks",
    ) -> None:
        self.runtime = runtime
        self.result_store = result_store
        self.uploads = uploads
        self.upload_root = Path(upload_root).resolve()
        self.catalog_root = Path(catalog_root).resolve()
        self.roi_root = Path(roi_root).resolve()

    def _load_roi_mask(self, roi_mask_id: str | None, shape: tuple[int, int]) -> np.ndarray | None:
        if roi_mask_id is None:
            return None
        if not _SAFE_ROI_ID.fullmatch(roi_mask_id) or ".." in roi_mask_id:
            raise InferenceServiceError("invalid_roi_mask_id", "ROI mask identifier is invalid.", 422)
        candidate = self.roi_root / f"{roi_mask_id}.npz"
        if candidate.is_symlink():
            raise InferenceServiceError("invalid_roi_mask", "ROI mask path is not a trusted file.", 422)
        path = candidate.resolve()
        if not path.is_relative_to(self.roi_root) or not path.is_file():
            raise InferenceServiceError("roi_mask_not_found", "Validated ROI mask was not found.", 404)
        try:
            with zipfile.ZipFile(path, "r") as archive:
                members = archive.infolist()
                if (
                    len(members) != 1
                    or members[0].filename != "mask.npy"
                    or members[0].file_size > 32 * 1024 * 1024
                ):
                    raise ValueError("ROI mask archive structure is invalid.")
            with np.load(path, allow_pickle=False) as archive:
                if archive.files != ["mask"]:
                    raise ValueError("ROI mask archive must contain only mask.")
                mask = np.asarray(archive["mask"])
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise InferenceServiceError("invalid_roi_mask", "ROI mask could not be safely validated.", 422) from exc
        if mask.dtype != np.bool_ or mask.shape != shape or not mask.any():
            raise InferenceServiceError("invalid_roi_mask", "ROI mask must be a non-empty boolean image matching the input cube.", 422)
        return mask

    def _resolve_input(
        self,
        request: PredictRequest,
    ) -> tuple[LoadedCube, str, str | None, np.ndarray | None]:
        if request.upload_id:
            try:
                resolved = self.uploads.resolve_validated_upload(request.upload_id)
            except ValueError as exc:
                raise InferenceServiceError("upload_integrity_error", "Validated upload failed its integrity check.", 422) from exc
            if resolved is None:
                record = self.uploads.get(request.upload_id)
                if record is None:
                    raise InferenceServiceError("upload_not_found", "Upload was not found.", 404)
                raise InferenceServiceError("upload_not_validated", "Upload validation must complete first.", 422)
            record, path = resolved
            try:
                loaded = registry.load_file(
                    path,
                    dataset_id=f"upload:{request.upload_id}",
                    spectral_axis=(record.get("validation") or {}).get("spectral_axis"),
                    reject_non_finite=True,
                )
            except (IngestionError, OSError, ValueError, zipfile.BadZipFile) as exc:
                raise InferenceServiceError("input_invalid", "Validated upload could not be loaded for inference.", 422) from exc
            canonical_shape = np.moveaxis(loaded.data, loaded.spectral_axis, 2).shape
            mask = self._load_roi_mask(request.roi_mask_id, canonical_shape[:2])
            return loaded, f"upload:{request.upload_id}", record.get("sha256"), mask

        dataset_id = request.catalog_dataset_id
        if not dataset_id or dataset_id not in LOCAL_CUBE_IDS or ".." in dataset_id:
            raise InferenceServiceError("catalog_dataset_not_found", "Catalog dataset was not found.", 404)
        path = (self.catalog_root / f"{dataset_id}.npz").resolve()
        if not path.is_relative_to(self.catalog_root) or not path.is_file():
            raise InferenceServiceError("catalog_dataset_not_found", "Catalog dataset was not found.", 404)
        try:
            metadata = registry.inspect_file(path, dataset_id=dataset_id, check_values=True)
            if not metadata.is_valid or metadata.finite_check_passed is False:
                raise ValueError("Catalog cube did not pass input validation.")
            loaded = registry.load_file(
                path,
                dataset_id=dataset_id,
                spectral_axis=metadata.spectral_axis,
                array_key=metadata.array_key,
                reject_non_finite=True,
            )
        except (IngestionError, OSError, ValueError, zipfile.BadZipFile) as exc:
            raise InferenceServiceError("input_invalid", "Catalog dataset could not be validated for inference.", 422) from exc
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        canonical_shape = np.moveaxis(loaded.data, loaded.spectral_axis, 2).shape
        mask = self._load_roi_mask(request.roi_mask_id, canonical_shape[:2])
        return loaded, f"catalog:{dataset_id}", digest.hexdigest(), mask

    def execute_loaded_cube(
        self,
        *,
        model_id: str,
        model_version: str,
        cube: LoadedCube,
        input_reference: str,
        input_content_sha256: str | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> PredictionResult:
        try:
            prediction = self.runtime.predict(
                model_id=model_id,
                model_version=model_version,
                cube=cube,
                roi_mask=roi_mask,
            )
        except InferenceRuntimeError:
            raise
        canonical = np.moveaxis(cube.data, cube.spectral_axis, 2)
        metadata = cube.metadata
        warnings = []
        if prediction.score_type == "uncalibrated_class_probabilities":
            warnings.append("Model scores are uncalibrated and must not be interpreted as diagnostic certainty.")
        if prediction.synthetic_data:
            warnings.append("Synthetic software-test output only; not an agricultural disease prediction.")
        result = PredictionResult(
            result_id=uuid.uuid4().hex,
            model_id=model_id,
            model_version=model_version,
            artifact_checksum_sha256=prediction.artifact_checksum_sha256,
            manifest_sha256=prediction.manifest_sha256,
            promotion_review_id=prediction.promotion_review_id,
            training_dataset_id=prediction.training_dataset_id,
            evaluation_dataset_id=prediction.evaluation_dataset_id,
            evaluation_protocol=prediction.evaluation_protocol,
            input_reference=input_reference,
            input_content_sha256=input_content_sha256,
            input_shape=list(canonical.shape),
            spectral_bands=int(canonical.shape[2]),
            verified_wavelengths=bool(metadata.wavelength_available and cube.wavelengths is not None),
            wavelength_units=metadata.wavelength_units,
            measurement_units=metadata.measurement_units,
            calibration_status=metadata.calibration_status,
            sensor_id=metadata.sensor_id,
            roi_mask_used=roi_mask is not None,
            predicted_class=prediction.predicted_class,
            scores=prediction.scores,
            score_type=prediction.score_type,
            processed_sample_count=prediction.processed_sample_count,
            preprocessing_config=prediction.preprocessing_config,
            inference_duration_ms=prediction.duration_ms,
            synthetic_data=prediction.synthetic_data,
            validation_status=prediction.validation_status,
            created_at=datetime.now(timezone.utc),
            warnings=warnings,
        )
        try:
            return self.result_store.save(result)
        except ResultStoreError as exc:
            raise InferenceServiceError(
                "result_store_unavailable",
                "Prediction result storage is unavailable or full.",
                503,
            ) from exc

    def predict(self, request: PredictRequest) -> PredictionResult:
        cube, input_reference, content_hash, mask = self._resolve_input(request)
        if request.model_version is None:
            raise InferenceServiceError("model_version_required", "Model version must be explicitly selected.", 422)
        return self.execute_loaded_cube(
            model_id=request.model_id,
            model_version=request.model_version,
            cube=cube,
            input_reference=input_reference,
            input_content_sha256=content_hash,
            roi_mask=mask,
        )

    def get_public_result(self, result_id: str) -> PredictionResult | None:
        try:
            result = self.result_store.get(result_id)
        except ResultStoreError as exc:
            raise InferenceServiceError("result_record_invalid", "Prediction result record is corrupted or invalid.", 500) from exc
        if result is None or result.synthetic_data:
            return None
        return result


def create_inference_service() -> InferenceExecutionService:
    from backend.app.config import PROCESSED_DIR
    from src.ml.model_artifacts import ARTIFACT_ROOT, MANIFEST_ROOT, MODEL_ROOT

    runtime = InferenceRuntime(
        manifest_root=MANIFEST_ROOT,
        artifact_root=ARTIFACT_ROOT,
        trust_registry_path=MODEL_ROOT / "trust" / "registrations.json",
    )
    store = PredictionResultStore(PROCESSED_DIR / "inference_results")
    return InferenceExecutionService(runtime=runtime, result_store=store)


inference_service = create_inference_service()
