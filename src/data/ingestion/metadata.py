"""
Standardized metadata and validation schemas for TerraSpectra hyperspectral datasets.
Missing metadata fields remain explicitly None/unknown and are never fabricated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RecommendedUse = Literal[
    "exploratory",
    "classification",
    "segmentation",
    "forecasting",
    "pipeline_testing_only",
    "not_suitable",
]


class StandardDatasetMetadata(BaseModel):
    """Consistent metadata and validation schema across all supported hyperspectral formats."""

    dataset_id: str
    source: Optional[str] = None
    license: Optional[str] = None
    file_format: str
    original_file_path: str
    file_size_bytes: int = 0
    array_key: Optional[str] = None
    array_dimensions: Optional[List[int]] = None
    dtype: Optional[str] = None

    spectral_band_count: Optional[int] = None
    spectral_axis: Optional[int] = None
    spectral_axis_source: str = "unknown"

    wavelength_available: bool = False
    wavelength_units: Optional[str] = None
    wavelength_range: Optional[List[float]] = None
    band_index_base: int = 0

    sensor_id: Optional[str] = None
    calibration_status: str = "unknown"
    measurement_units: str = "unknown"

    sample_id: Optional[str] = None
    plant_id: Optional[str] = None
    biological_independence_verified: bool = False
    pathogen_label: Optional[str] = None
    control_status: Optional[str] = None
    label_verified: bool = False
    acquisition_date: Optional[str] = None

    spatial_resolution: Optional[str] = None
    georeferencing: Optional[Dict[str, Any]] = None

    finite_check_passed: Optional[bool] = None
    nan_count: Optional[int] = None
    inf_count: Optional[int] = None
    values_exceeding_1_count: Optional[int] = None
    min_finite: Optional[float] = None
    max_finite: Optional[float] = None
    content_sha256: Optional[str] = None

    recommended_use: RecommendedUse = "not_suitable"
    is_synthetic: bool = False
    validation_warnings: List[str] = Field(default_factory=list)
    validation_errors: List[str] = Field(default_factory=list)
    is_valid: bool = True
