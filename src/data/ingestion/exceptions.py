"""
Custom exceptions for TerraSpectra multi-format hyperspectral ingestion and validation.
"""


class IngestionError(Exception):
    """Base exception for hyperspectral ingestion and validation errors."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file extension or internal format is unsupported."""


class MalformedDatasetError(IngestionError):
    """Raised when a file is corrupt, missing required arrays, or has invalid shape/dtype."""


class AmbiguousSpectralAxisError(IngestionError):
    """Raised when spectral axis position cannot be determined unambiguously."""


class NonFiniteDataError(IngestionError):
    """Raised when non-finite values (NaN/Inf) are found and strict mode rejects them."""


class UnsafeDataError(IngestionError):
    """Raised when a file requires unsafe deserialization (e.g., Python pickle)."""


class GroupingError(IngestionError):
    """Raised when biological sample grouping or group-aware splitting cannot be performed safely."""
