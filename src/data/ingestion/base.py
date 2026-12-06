"""
Base adapter interface and shared validation helpers for hyperspectral ingestion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel

from src.data.ingestion.exceptions import (
    AmbiguousSpectralAxisError,
    MalformedDatasetError,
    NonFiniteDataError,
)
from src.data.ingestion.metadata import StandardDatasetMetadata


class FormatCapabilities(BaseModel):
    """Describes an ingestion adapter's supported capabilities."""

    format_id: str
    extensions: List[str]
    status: str  # "supported" | "planned_extension"
    supports_lazy_header_inspection: bool
    supports_windowed_read: bool
    supports_georeferencing: bool
    notes: str


@dataclass
class LoadedCube:
    """In-memory hyperspectral cube with explicit axis, wavelengths/indices, and metadata."""

    data: np.ndarray
    original_shape: Tuple[int, ...]
    spectral_axis: int
    band_indices: np.ndarray
    wavelengths: Optional[np.ndarray]
    metadata: StandardDatasetMetadata
    extra_arrays: Dict[str, Any] = field(default_factory=dict)


def validate_3d_numeric_dtype(dtype: np.dtype, shape: Tuple[int, ...], context: str) -> None:
    """Ensure array is 3D and numeric (no object/string/complex/void types)."""
    if len(shape) != 3:
        raise MalformedDatasetError(
            f"{context}: expected a 3D hyperspectral cube, got shape {shape}."
        )
    if any(dim <= 0 for dim in shape):
        raise MalformedDatasetError(
            f"{context}: array has zero-sized dimension in shape {shape}."
        )
    dt = np.dtype(dtype)
    if dt.kind not in ("b", "i", "u", "f") or dt.hasobject:
        raise MalformedDatasetError(
            f"{context}: unsupported non-numeric or object dtype '{dt}'."
        )


def resolve_spectral_axis(
    shape: Tuple[int, int, int],
    *,
    explicit_axis: Optional[int] = None,
    declared_dimensions: Optional[str] = None,
    wavelength_len: Optional[int] = None,
) -> Tuple[int, str]:
    """
    Identify spectral-axis position explicitly. Never silently guess when ambiguous.

    Validates consistency between explicit_axis, declared_dimensions, and wavelength_len.
    Raises AmbiguousSpectralAxisError or MalformedDatasetError on ambiguity/conflict.
    """
    declared_axis: Optional[int] = None
    if declared_dimensions:
        tokens = [t.strip().lower() for t in declared_dimensions.split(",")]
        if len(tokens) == 3:
            spectral_tokens = {
                "spectral_bands", "bands", "wavelength", "wavelengths",
                "spectral", "c", "channel", "channels",
            }
            matches = [i for i, tok in enumerate(tokens) if tok in spectral_tokens]
            if len(matches) == 1:
                declared_axis = matches[0]
            elif len(matches) > 1:
                raise AmbiguousSpectralAxisError(
                    f"Conflicting declared dimensions '{declared_dimensions}' for shape {shape}."
                )

    axis: Optional[int] = None
    source = "unknown"

    if explicit_axis is not None:
        norm_axis = explicit_axis + 3 if explicit_axis < 0 else explicit_axis
        if norm_axis not in (0, 1, 2):
            raise AmbiguousSpectralAxisError(
                f"explicit spectral_axis={explicit_axis} is out of range for 3D shape {shape}."
            )
        if declared_axis is not None and declared_axis != norm_axis:
            raise AmbiguousSpectralAxisError(
                f"Conflicting spectral axis: explicit_axis={norm_axis} conflicts with "
                f"declared dimensions '{declared_dimensions}' (axis {declared_axis})."
            )
        axis = norm_axis
        source = "explicit"
    elif declared_axis is not None:
        axis = declared_axis
        source = "declared_dimensions_attribute"
    elif wavelength_len is not None:
        matches = [i for i, dim in enumerate(shape) if dim == wavelength_len]
        if len(matches) == 1:
            axis = matches[0]
            source = "wavelength_length_match"
        elif len(matches) > 1:
            raise AmbiguousSpectralAxisError(
                f"Wavelength length {wavelength_len} matches multiple axes in shape {shape}; "
                "pass spectral_axis explicitly."
            )
        else:
            raise MalformedDatasetError(
                f"Wavelength length {wavelength_len} does not match any dimension in cube shape {shape}."
            )
    else:
        raise AmbiguousSpectralAxisError(
            f"Spectral axis position is ambiguous/unspecified for shape {shape}; "
            "pass spectral_axis explicitly or provide a matching wavelength vector."
        )

    if wavelength_len is not None and shape[axis] != wavelength_len:
        raise MalformedDatasetError(
            f"Wavelength count {wavelength_len} does not match spectral axis {axis} "
            f"length {shape[axis]} in shape {shape}."
        )

    return axis, source


def validate_window_slices(
    height: int,
    width: int,
    row_slice: slice,
    col_slice: slice,
) -> Tuple[slice, slice]:
    """Validate spatial window slices against (height, width) and reject empty/out-of-bounds windows."""
    r_start, r_stop, r_step = row_slice.indices(height)
    c_start, c_stop, c_step = col_slice.indices(width)
    r_len = len(range(r_start, r_stop, r_step))
    c_len = len(range(c_start, c_stop, c_step))
    if r_len <= 0 or c_len <= 0:
        raise MalformedDatasetError(
            f"Empty or out-of-bounds spatial window ({row_slice}, {col_slice}) for shape ({height}, {width})."
        )
    if row_slice.stop is not None and row_slice.stop > height:
        raise MalformedDatasetError(
            f"Row slice stop {row_slice.stop} exceeds cube height {height}."
        )
    if col_slice.stop is not None and col_slice.stop > width:
        raise MalformedDatasetError(
            f"Column slice stop {col_slice.stop} exceeds cube width {width}."
        )
    return slice(r_start, r_stop, r_step), slice(c_start, c_stop, c_step)


def transpose_to_hwb(data: np.ndarray, spectral_axis: int) -> np.ndarray:
    """Return a view/array in canonical (height, width, bands) order."""
    if spectral_axis == 2:
        return data
    if spectral_axis == 0:
        return np.moveaxis(data, 0, 2)
    if spectral_axis == 1:
        return np.moveaxis(data, 1, 2)
    raise AmbiguousSpectralAxisError(f"Invalid spectral_axis={spectral_axis}")


def compute_array_stats_from_chunks(chunks: Iterable[np.ndarray]) -> Dict[str, Any]:
    """
    Compute finite, NaN, Inf, >1.0 exceedance, and min/max statistics across chunks
    without requiring the entire array in memory at once. Never clips values > 1.0.
    """
    nan_count = 0
    inf_count = 0
    gt1_count = 0
    min_val: Optional[float] = None
    max_val: Optional[float] = None

    for chunk in chunks:
        masked = np.ma.isMaskedArray(chunk)
        arr = np.asarray(np.ma.getdata(chunk))
        valid_mask = ~np.ma.getmaskarray(chunk) if masked else None
        if arr.dtype.kind == "f":
            nans = int(np.isnan(arr).sum()) if valid_mask is None else int((np.isnan(arr) & valid_mask).sum())
            infs = int(np.isinf(arr).sum()) if valid_mask is None else int((np.isinf(arr) & valid_mask).sum())
            nan_count += nans
            inf_count += infs
            finite_mask = np.isfinite(arr) if valid_mask is None else np.isfinite(arr) & valid_mask
            finite_vals = arr[finite_mask]
        else:
            finite_vals = arr.ravel() if valid_mask is None else arr[valid_mask]

        if finite_vals.size > 0:
            gt1_count += int(np.count_nonzero(finite_vals > 1.0))
            cmin = float(np.min(finite_vals))
            cmax = float(np.max(finite_vals))
            min_val = cmin if min_val is None else min(min_val, cmin)
            max_val = cmax if max_val is None else max(max_val, cmax)

    return {
        "finite_check_passed": (nan_count == 0 and inf_count == 0),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "values_exceeding_1_count": gt1_count,
        "min_finite": min_val,
        "max_finite": max_val,
    }


def canonical_array_sha256(array: np.ndarray) -> str:
    """Compute SHA-256 of array shape, dtype, and C-contiguous bytes slice-by-slice to limit peak RAM."""
    arr = np.asarray(array)
    digest = hashlib.sha256()
    header = json.dumps(
        {"dtype": arr.dtype.str, "shape": list(arr.shape)},
        sort_keys=True,
    ).encode("ascii")
    digest.update(header)
    digest.update(b"\n")
    if arr.ndim == 0:
        digest.update(np.ascontiguousarray(arr).tobytes(order="C"))
    else:
        for i in range(arr.shape[0]):
            digest.update(np.ascontiguousarray(arr[i]).tobytes(order="C"))
    return digest.hexdigest()


class HyperspectralAdapter(ABC):
    """Common interface for format-specific hyperspectral data adapters."""

    format_id: str = ""
    extensions: Tuple[str, ...] = ()

    @classmethod
    @abstractmethod
    def capabilities(cls) -> FormatCapabilities:
        """Return format capability descriptor."""

    @classmethod
    def can_handle(cls, path: Path) -> bool:
        return path.suffix.lower() in cls.extensions

    @abstractmethod
    def inspect(
        self,
        path: Path,
        *,
        dataset_id: Optional[str] = None,
        spectral_axis: Optional[int] = None,
        array_key: Optional[str] = None,
        check_values: bool = True,
        compute_hash: bool = False,
    ) -> StandardDatasetMetadata:
        """Inspect file metadata and array structure without unnecessary memory overhead."""

    @abstractmethod
    def load(
        self,
        path: Path,
        *,
        dataset_id: Optional[str] = None,
        spectral_axis: Optional[int] = None,
        array_key: Optional[str] = None,
        canonical_hwb: bool = False,
        reject_non_finite: bool = False,
    ) -> LoadedCube:
        """Load hyperspectral cube and standardized metadata."""

    def read_window(
        self,
        path: Path,
        row_slice: slice,
        col_slice: slice,
        *,
        spectral_axis: Optional[int] = None,
        array_key: Optional[str] = None,
    ) -> np.ndarray:
        """Read a spatial sub-window (H_sub, W_sub, B). Subclasses may override for disk-backed slicing."""
        loaded = self.load(path, spectral_axis=spectral_axis, array_key=array_key, canonical_hwb=True)
        h, w, _ = loaded.data.shape
        r_sl, c_sl = validate_window_slices(h, w, row_slice, col_slice)
        return loaded.data[r_sl, c_sl, :]

    @staticmethod
    def _enforce_finite_if_requested(stats: Dict[str, Any], reject_non_finite: bool, path: Path) -> None:
        if reject_non_finite and not stats["finite_check_passed"]:
            raise NonFiniteDataError(
                f"{path.name}: contains {stats['nan_count']} NaN and {stats['inf_count']} Inf values."
            )
