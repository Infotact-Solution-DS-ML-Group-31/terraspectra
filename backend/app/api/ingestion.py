"""
Read-only endpoints for Phase F4.2 multi-format ingestion, inventory, and validation.
"""

from typing import List
from fastapi import APIRouter, HTTPException

from backend.app.schemas.ingestion import (
    DatasetValidationResponse,
    IngestionInventoryResponse,
)
from backend.app.services.ingestion_service import ingestion_service
from src.data.ingestion.base import FormatCapabilities
from src.data.ingestion.metadata import StandardDatasetMetadata

router = APIRouter(prefix="/ingestion", tags=["Ingestion & Validation"])


@router.get("/formats", response_model=List[FormatCapabilities])
def list_supported_formats():
    """List supported hyperspectral file formats and planned extension points."""
    return ingestion_service.get_supported_formats()


@router.get("/inventory", response_model=IngestionInventoryResponse)
def get_ingestion_inventory():
    """Retrieve standardized inventory and validation summary across local datasets."""
    return ingestion_service.get_inventory()


@router.get("/datasets/{dataset_id}/metadata", response_model=StandardDatasetMetadata)
def get_standardized_dataset_metadata(dataset_id: str):
    """Retrieve standardized metadata for a cataloged dataset ID."""
    meta = ingestion_service.get_dataset_metadata(dataset_id)
    if meta is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' was not found in the ingestion catalog.",
        )
    return meta


@router.get("/datasets/{dataset_id}/validate", response_model=DatasetValidationResponse)
def validate_cataloged_dataset(dataset_id: str):
    """Run read-only format and numeric validation on a cataloged dataset ID."""
    result = ingestion_service.validate_dataset(dataset_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' was not found in the ingestion catalog.",
        )
    return result
