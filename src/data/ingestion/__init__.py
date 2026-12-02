"""
TerraSpectra Multi-Format Hyperspectral Ingestion and Validation Package (Phase F4.2).
"""

from src.data.ingestion.adapters import (
    AdapterRegistry,
    GeoTiffAdapterStub,
    Hdf5Adapter,
    MatAdapter,
    NpzAdapter,
    registry,
)
from src.data.ingestion.base import (
    FormatCapabilities,
    HyperspectralAdapter,
    LoadedCube,
    canonical_array_sha256,
    compute_array_stats_from_chunks,
    resolve_spectral_axis,
    transpose_to_hwb,
)
from src.data.ingestion.exceptions import (
    AmbiguousSpectralAxisError,
    GroupingError,
    IngestionError,
    MalformedDatasetError,
    NonFiniteDataError,
    UnsafeDataError,
    UnsupportedFormatError,
)
from src.data.ingestion.grouping import (
    GroupingAuditResult,
    audit_biological_groups,
    create_plant_level_splits,
    verify_no_plant_leakage,
)
from src.data.ingestion.metadata import StandardDatasetMetadata

__all__ = [
    "AdapterRegistry",
    "AmbiguousSpectralAxisError",
    "FormatCapabilities",
    "GeoTiffAdapterStub",
    "GroupingAuditResult",
    "GroupingError",
    "Hdf5Adapter",
    "HyperspectralAdapter",
    "IngestionError",
    "LoadedCube",
    "MalformedDatasetError",
    "MatAdapter",
    "NonFiniteDataError",
    "NpzAdapter",
    "StandardDatasetMetadata",
    "UnsafeDataError",
    "UnsupportedFormatError",
    "audit_biological_groups",
    "canonical_array_sha256",
    "compute_array_stats_from_chunks",
    "create_plant_level_splits",
    "registry",
    "resolve_spectral_axis",
    "transpose_to_hwb",
    "verify_no_plant_leakage",
]
