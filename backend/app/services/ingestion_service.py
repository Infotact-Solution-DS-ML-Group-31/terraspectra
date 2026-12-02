"""
Service for exposing Phase F4.2 multi-format ingestion capabilities, inventory, and validation.
Strictly read-only; only serves cataloged dataset IDs (never arbitrary filesystem paths)
and sanitizes all returned paths to project-relative POSIX strings.
"""

import json
from pathlib import Path
import re
from typing import List, Optional

from fastapi import HTTPException
from pydantic import ValidationError

from backend.app.config import PROJECT_ROOT, REPORTS_DIR
from backend.app.schemas.ingestion import (
    DatasetValidationResponse,
    IngestionInventoryResponse,
)
from src.data.ingestion.adapters import registry
from src.data.ingestion.base import FormatCapabilities
from src.data.ingestion.inspector import inspect_local_datasets
from src.data.ingestion.metadata import StandardDatasetMetadata


INVENTORY_JSON_PATH = REPORTS_DIR / "phase_f4_2_dataset_inventory.json"
_SAFE_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _sanitize_relative_path(raw_path: str) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return p.name
    return p.as_posix()


class IngestionService:
    def get_supported_formats(self) -> List[FormatCapabilities]:
        return registry.list_capabilities()

    def get_inventory(self) -> IngestionInventoryResponse:
        if INVENTORY_JSON_PATH.is_file():
            try:
                with INVENTORY_JSON_PATH.open("r", encoding="utf-8") as handle:
                    raw = json.load(handle)
                inv = IngestionInventoryResponse(**raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Ingestion inventory report is malformed or unreadable.",
                ) from exc
        else:
            raw = inspect_local_datasets(root=PROJECT_ROOT, check_values=True, compute_hash=False)
            inv = IngestionInventoryResponse(**raw)

        for ds in inv.datasets:
            ds.original_file_path = _sanitize_relative_path(ds.original_file_path)
        return inv

    def _find_catalog_entry(self, dataset_id: str) -> Optional[StandardDatasetMetadata]:
        if not _SAFE_DATASET_ID_RE.match(dataset_id) or ".." in dataset_id:
            return None
        inventory = self.get_inventory()
        for item in inventory.datasets:
            if item.dataset_id == dataset_id:
                return item
        return None

    def get_dataset_metadata(self, dataset_id: str) -> Optional[StandardDatasetMetadata]:
        return self._find_catalog_entry(dataset_id)

    def validate_dataset(self, dataset_id: str) -> Optional[DatasetValidationResponse]:
        entry = self._find_catalog_entry(dataset_id)
        if entry is None:
            return None

        rel_path = _sanitize_relative_path(entry.original_file_path)
        approved_data_root = (PROJECT_ROOT / "data").resolve()
        file_path = (PROJECT_ROOT / rel_path).resolve()
        try:
            file_path.relative_to(approved_data_root)
        except ValueError:
            return DatasetValidationResponse(
                dataset_id=entry.dataset_id,
                file_format=entry.file_format,
                is_valid=False,
                wavelength_available=entry.wavelength_available,
                calibration_status=entry.calibration_status,
                measurement_units=entry.measurement_units,
                recommended_use=entry.recommended_use,
                validation_warnings=entry.validation_warnings,
                validation_errors=["Resolved path escapes approved dataset root (data/)."],
            )

        if not file_path.is_file():
            return DatasetValidationResponse(
                dataset_id=entry.dataset_id,
                file_format=entry.file_format,
                is_valid=False,
                wavelength_available=entry.wavelength_available,
                calibration_status=entry.calibration_status,
                measurement_units=entry.measurement_units,
                recommended_use=entry.recommended_use,
                validation_warnings=entry.validation_warnings,
                validation_errors=[f"Cataloged file is missing on disk: {rel_path}"],
            )

        live_meta = registry.inspect_file(
            file_path,
            dataset_id=entry.dataset_id,
            spectral_axis=entry.spectral_axis,
            array_key=entry.array_key,
            check_values=True,
            compute_hash=False,
        )
        return DatasetValidationResponse(
            dataset_id=entry.dataset_id,
            file_format=live_meta.file_format,
            is_valid=live_meta.is_valid,
            finite_check_passed=live_meta.finite_check_passed,
            nan_count=live_meta.nan_count,
            inf_count=live_meta.inf_count,
            values_exceeding_1_count=live_meta.values_exceeding_1_count,
            spectral_band_count=live_meta.spectral_band_count,
            spectral_axis=live_meta.spectral_axis,
            wavelength_available=entry.wavelength_available or live_meta.wavelength_available,
            calibration_status=entry.calibration_status,
            measurement_units=entry.measurement_units,
            recommended_use=entry.recommended_use,
            validation_warnings=list(dict.fromkeys(entry.validation_warnings + live_meta.validation_warnings)),
            validation_errors=live_meta.validation_errors,
        )


ingestion_service = IngestionService()
