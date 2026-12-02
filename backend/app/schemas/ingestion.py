"""
Pydantic schemas for Phase F4.2 read-only ingestion and validation endpoints.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.data.ingestion.base import FormatCapabilities
from src.data.ingestion.metadata import StandardDatasetMetadata


class DatasetValidationResponse(BaseModel):
    dataset_id: str
    file_format: str
    is_valid: bool
    finite_check_passed: Optional[bool] = None
    nan_count: Optional[int] = None
    inf_count: Optional[int] = None
    values_exceeding_1_count: Optional[int] = None
    spectral_band_count: Optional[int] = None
    spectral_axis: Optional[int] = None
    wavelength_available: bool
    calibration_status: str
    measurement_units: str
    recommended_use: str
    validation_warnings: List[str] = Field(default_factory=list)
    validation_errors: List[str] = Field(default_factory=list)


class IngestionInventoryResponse(BaseModel):
    schema_version: str
    generated_at_utc: str
    total_local_files_inspected: int
    supported_formats: List[FormatCapabilities]
    duplicate_content_warnings: List[Dict[str, Any]]
    missing_metadata_summary: Dict[str, int]
    healthy_control_readiness: Optional[Dict[str, Any]] = None
    per_dataset_grouping_audits: Optional[Dict[str, Any]] = None
    biological_grouping_audit: Dict[str, Any]
    external_unacquired_datasets: List[Dict[str, Any]]
    datasets: List[StandardDatasetMetadata]
