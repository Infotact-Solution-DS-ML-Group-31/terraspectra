from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import UploadFile

from backend.app.config import (
    MAX_STORED_UPLOAD_BYTES,
    MAX_UNCOMPRESSED_UPLOAD_BYTES,
    UPLOAD_DIR,
)
from src.data.ingestion.adapters import registry
from src.data.ingestion.exceptions import (
    AmbiguousSpectralAxisError,
    IngestionError,
    MalformedDatasetError,
)


MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_SPECTRAL_BANDS = 4096
MAX_ELEMENT_COUNT = 268_435_456
MAX_DIMENSION = 4096
MAX_CONCURRENT_VALIDATIONS = 2
UPLOAD_TTL_SECONDS = 24 * 60 * 60
SUPPORTED_EXTENSIONS = {".npz", ".mat", ".h5", ".hdf5", ".tif", ".tiff"}
SAFE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SIGNATURES = {
    b"\x89HDF\r\n\x1a\n",
}


class UploadService:
    def __init__(self) -> None:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._validation_semaphore = asyncio.Semaphore(MAX_CONCURRENT_VALIDATIONS)
        self._reserved_upload_bytes = 0

    def _new_id(self) -> str:
        return uuid.uuid4().hex

    def _safe_extension(self, filename: Optional[str]) -> Optional[str]:
        if not filename:
            return None
        extension = Path(filename).suffix.lower()
        return extension if extension in SUPPORTED_EXTENSIONS else None

    def _sanitize_filename(self, filename: Optional[str]) -> str:
        if not filename:
            return "unnamed"
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(filename).name)
        name = name[:128].strip("._")
        return name or "unnamed"

    def _verify_signature(self, path: Path, extension: str) -> bool:
        with path.open("rb") as handle:
            prefix = handle.read(16)
        if extension == ".npz":
            return prefix.startswith(b"PK\x03\x04")
        if extension in {".h5", ".hdf5"}:
            return prefix.startswith(b"\x89HDF\r\n\x1a\n")
        if extension == ".mat":
            return b"MATLAB" in prefix or prefix.startswith(b"\x84\x68")
        if extension in {".tif", ".tiff"}:
            return prefix.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"))
        return False

    async def upload(self, file: UploadFile) -> Dict[str, Any]:
        self.cleanup_expired()
        with self._lock:
            stored_bytes = sum(
                item.stat().st_size
                for item in UPLOAD_DIR.iterdir()
                if item.is_file()
            )
            available_bytes = (
                MAX_STORED_UPLOAD_BYTES
                - stored_bytes
                - self._reserved_upload_bytes
            )
            reservation = min(MAX_UPLOAD_BYTES, max(0, available_bytes))
            declared_size = getattr(file, "size", None)
            if reservation == 0 or (
                declared_size is not None and int(declared_size) > reservation
            ):
                return {
                    "status_code": 413,
                    "body": {
                        "error": "temporary_storage_full",
                        "message": f"Temporary upload quota is {MAX_STORED_UPLOAD_BYTES} bytes.",
                    },
                }
            self._reserved_upload_bytes += reservation
        try:
            return await self._store_upload(file, reservation)
        finally:
            with self._lock:
                self._reserved_upload_bytes -= reservation

    async def _store_upload(
        self,
        file: UploadFile,
        storage_allowance: int,
    ) -> Dict[str, Any]:
        declared_size = getattr(file, "size", None)
        if declared_size is not None and int(declared_size) > storage_allowance:
            return {
                "status_code": 413,
                "body": {
                    "error": "temporary_storage_full",
                    "message": f"Temporary upload quota is {MAX_STORED_UPLOAD_BYTES} bytes.",
                },
            }
        original_name = self._sanitize_filename(file.filename)
        extension = self._safe_extension(original_name)
        if extension is None:
            return {
                "status_code": 415,
                "body": {
                    "error": "unsupported_format",
                    "message": "Supported extensions are NPZ, MAT, H5, HDF5, TIF and TIFF.",
                },
            }

        upload_id = self._new_id()
        stored_path = UPLOAD_DIR / f"{upload_id}{extension}"
        digest = hashlib.sha256()
        size = 0
        try:
            with stored_path.open("wb") as destination:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES or size > storage_allowance:
                        destination.close()
                        stored_path.unlink(missing_ok=True)
                        if size > MAX_UPLOAD_BYTES:
                            message = f"Maximum upload size is {MAX_UPLOAD_BYTES} bytes."
                            error = "upload_too_large"
                        else:
                            message = f"Temporary upload quota is {MAX_STORED_UPLOAD_BYTES} bytes."
                            error = "temporary_storage_full"
                        return {
                            "status_code": 413,
                            "body": {
                                "error": error,
                                "message": message,
                            },
                        }
                    digest.update(chunk)
                    destination.write(chunk)
        except Exception:
            stored_path.unlink(missing_ok=True)
            return {
                "status_code": 500,
                "body": {"error": "upload_failed", "message": "The upload could not be stored."},
            }

        if not self._verify_signature(stored_path, extension):
            stored_path.unlink(missing_ok=True)
            return {
                "status_code": 415,
                "body": {
                    "error": "invalid_file_signature",
                    "message": "The file signature does not match the declared format.",
                },
            }

        record = {
            "upload_id": upload_id,
            "original_filename": original_name,
            "stored_filename": stored_path.name,
            "format": extension.lstrip("."),
            "size_bytes": size,
            "sha256": digest.hexdigest(),
            "status": "uploaded",
            "created_at": time.time(),
            "metadata": None,
            "validation": None,
        }
        with self._lock:
            self._records[upload_id] = record
        return {"status_code": 202, "body": record}

    def get(self, upload_id: str) -> Optional[Dict[str, Any]]:
        self.cleanup_expired()
        if not SAFE_ID_RE.match(upload_id):
            return None
        with self._lock:
            record = self._records.get(upload_id)
            return dict(record) if record is not None else None

    def resolve_validated_upload(self, upload_id: str) -> tuple[Dict[str, Any], Path] | None:
        """Resolve only a server-issued, validated upload ID to its contained file."""
        record = self.get(upload_id)
        if record is None or record.get("status") != "validated":
            return None
        filename = record.get("stored_filename")
        if not isinstance(filename, str) or not re.fullmatch(
            r"[0-9a-f]{32}\.(?:npz|mat|h5|hdf5|tif|tiff)", filename
        ) or not filename.startswith(f"{upload_id}."):
            raise ValueError("Validated upload record has an invalid stored filename.")
        candidate = UPLOAD_DIR / filename
        if candidate.is_symlink():
            raise ValueError("Validated upload file must not be a symbolic link.")
        path = candidate.resolve()
        try:
            path.relative_to(UPLOAD_DIR.resolve())
        except ValueError as exc:
            raise ValueError("Validated upload path escapes temporary storage.") from exc
        if not path.is_file() or path.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("Validated upload file is missing or exceeds its size limit.")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record.get("sha256"):
            raise ValueError("Validated upload checksum no longer matches its record.")
        return record, path

    def list_validated_geotiff_uploads(self) -> list[Dict[str, Any]]:
        self.cleanup_expired()
        with self._lock:
            return [
                dict(record)
                for record in self._records.values()
                if record["status"] == "validated"
                and Path(record["stored_filename"]).suffix.lower() in {".tif", ".tiff"}
            ]

    def cleanup_expired(self) -> None:
        cutoff = time.time() - UPLOAD_TTL_SECONDS
        with self._lock:
            expired = [
                upload_id
                for upload_id, record in self._records.items()
                if record["created_at"] < cutoff
            ]
            for upload_id in expired:
                record = self._records.pop(upload_id)
                (UPLOAD_DIR / record["stored_filename"]).unlink(missing_ok=True)

    async def validate(self, upload_id: str) -> Optional[Dict[str, Any]]:
        record = self.get(upload_id)
        if record is None:
            return None
        if record["status"] != "uploaded":
            return record
        with self._lock:
            self._records[upload_id]["status"] = "validating"
        path = UPLOAD_DIR / record["stored_filename"]
        async with self._validation_semaphore:
            try:
                resolved = path.resolve()
                resolved.relative_to(UPLOAD_DIR.resolve())
                if resolved.suffix.lower() == ".npz":
                    with zipfile.ZipFile(resolved, "r") as archive:
                        expanded_bytes = sum(
                            info.file_size for info in archive.infolist()
                        )
                        if expanded_bytes > MAX_UNCOMPRESSED_UPLOAD_BYTES:
                            raise MalformedDatasetError(
                                "NPZ decompressed size exceeds the server expansion limit."
                            )

                meta = registry.inspect_file(
                    resolved,
                    dataset_id=f"upload:{upload_id}",
                    check_values=False,
                    compute_hash=False,
                )
                shape = meta.array_dimensions or []
                elements = 1
                for dimension in shape:
                    elements *= int(dimension)
                if meta.dtype:
                    try:
                        item_size = np.dtype(meta.dtype).itemsize
                    except (TypeError, ValueError):
                        item_size = 0
                    estimated_bytes = elements * item_size
                    if estimated_bytes > MAX_UNCOMPRESSED_UPLOAD_BYTES:
                        raise MalformedDatasetError(
                            f"Estimated uncompressed array size {estimated_bytes} bytes exceeds "
                            f"the {MAX_UNCOMPRESSED_UPLOAD_BYTES} byte limit."
                        )
                if elements > MAX_ELEMENT_COUNT:
                    raise MalformedDatasetError(
                        f"Array element count exceeds the {MAX_ELEMENT_COUNT} element limit."
                    )
                if any(int(dimension) > MAX_DIMENSION for dimension in shape):
                    raise MalformedDatasetError(
                        f"An array dimension exceeds the {MAX_DIMENSION} limit."
                    )
                if meta.spectral_band_count and meta.spectral_band_count > MAX_SPECTRAL_BANDS:
                    raise MalformedDatasetError(
                        f"Spectral band count exceeds the {MAX_SPECTRAL_BANDS} limit."
                    )
                if meta.file_format != "geotiff":
                    meta = registry.inspect_file(
                        resolved,
                        dataset_id=f"upload:{upload_id}",
                        check_values=True,
                        compute_hash=True,
                    )
                result = {
                    "is_valid": meta.is_valid,
                    "file_format": meta.file_format,
                    "array_dimensions": shape,
                    "spectral_bands": meta.spectral_band_count,
                    "spectral_axis": meta.spectral_axis,
                    "wavelength_available": meta.wavelength_available,
                    "calibration_status": meta.calibration_status,
                    "georeferencing": meta.georeferencing,
                    "finite_check_passed": meta.finite_check_passed,
                    "nan_count": meta.nan_count,
                    "inf_count": meta.inf_count,
                    "warnings": meta.validation_warnings,
                    "errors": meta.validation_errors,
                    "sha256": meta.content_sha256 or record["sha256"],
                }
                if meta.file_format != "geotiff":
                    try:
                        loaded = registry.load_file(
                            resolved,
                            dataset_id=f"upload:{upload_id}",
                            spectral_axis=meta.spectral_axis,
                            array_key=meta.array_key,
                            reject_non_finite=False,
                        )
                        cube = loaded.data
                        spatial = cube.reshape(-1, cube.shape[-1])
                        finite = spatial[np.isfinite(spatial).all(axis=1)]
                        if finite.size:
                            mean_profile = np.asarray(finite.mean(axis=0), dtype=float).tolist()
                            median_profile = np.asarray(np.median(finite, axis=0), dtype=float).tolist()
                            result["spectral_statistics"] = {
                                "mean_profile": mean_profile,
                                "median_profile": median_profile,
                                "valid_pixel_count": int(finite.shape[0]),
                                "whole_cube_analysis": True,
                            }
                    except Exception as exc:
                        result["errors"].append(f"Spectral statistics unavailable: {exc}")
                status = "validated" if meta.is_valid else "rejected"
            except AmbiguousSpectralAxisError as exc:
                status = "rejected"
                result = {
                    "is_valid": False,
                    "warnings": [],
                    "errors": [str(exc)],
                }
            except (MalformedDatasetError, IngestionError, OSError, ValueError, zipfile.BadZipFile) as exc:
                status = "rejected"
                result = {
                    "is_valid": False,
                    "warnings": [],
                    "errors": [str(exc)],
                }
        with self._lock:
            record = self._records[upload_id]
            record["status"] = status
            record["metadata"] = result if status == "validated" else None
            record["validation"] = result
            return dict(record)

    def delete(self, upload_id: str) -> bool:
        if not SAFE_ID_RE.match(upload_id):
            return False
        with self._lock:
            record = self._records.pop(upload_id, None)
        if record is None:
            return False
        (UPLOAD_DIR / record["stored_filename"]).unlink(missing_ok=True)
        return True


upload_service = UploadService()
