"""
Format-specific hyperspectral data adapters (NPZ, MAT v5 / v7.3, HDF5) and registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import h5py
import numpy as np
from numpy.lib import format as np_format
from scipy.io import loadmat, whosmat

from src.data.ingestion.base import (
    FormatCapabilities,
    HyperspectralAdapter,
    LoadedCube,
    canonical_array_sha256,
    compute_array_stats_from_chunks,
    resolve_spectral_axis,
    transpose_to_hwb,
    validate_3d_numeric_dtype,
    validate_window_slices,
)
from src.data.ingestion.exceptions import (
    AmbiguousSpectralAxisError,
    MalformedDatasetError,
    UnsafeDataError,
    UnsupportedFormatError,
)
from src.data.ingestion.metadata import StandardDatasetMetadata


_WAVELENGTH_KEY_CANDIDATES = ("wavelengths_nm", "wavelengths", "wavelength", "wl")


def _extract_wavelength_vector(
    mapping: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Look for a 1D numeric wavelength vector in a dict/HDF5 mapping."""
    lower_map = {k.lower(): k for k in mapping.keys()}
    for cand in _WAVELENGTH_KEY_CANDIDATES:
        if cand in lower_map:
            orig_key = lower_map[cand]
            raw = np.asarray(mapping[orig_key])
            if raw.ndim == 2 and 1 in raw.shape:
                raw = raw.reshape(-1)
            if raw.ndim == 1 and raw.dtype.kind in ("i", "u", "f") and np.isfinite(raw).all():
                units = "nm" if "nm" in orig_key.lower() else None
                return raw.astype(np.float64), units
    return None, None


class NpzAdapter(HyperspectralAdapter):
    """Adapter for NumPy .npz archives with safe header inspection and allow_pickle=False."""

    format_id = "npz"
    extensions = (".npz",)

    @classmethod
    def capabilities(cls) -> FormatCapabilities:
        return FormatCapabilities(
            format_id=cls.format_id,
            extensions=list(cls.extensions),
            status="supported",
            supports_lazy_header_inspection=True,
            supports_windowed_read=False,
            supports_georeferencing=False,
            notes="Uses zipfile + npy header parsing for zero-decompression shape/dtype inspection; allow_pickle=False enforced.",
        )

    @staticmethod
    def _inspect_npz_headers(path: Path) -> Dict[str, Tuple[Tuple[int, ...], np.dtype]]:
        headers: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {}
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for name in zf.namelist():
                    if not name.endswith(".npy"):
                        continue
                    key = name[:-4]
                    with zf.open(name, "r") as member:
                        version = np_format.read_magic(member)
                        if version == (1, 0):
                            shape, _fortran, dtype = np_format.read_array_header_1_0(member)
                        else:
                            shape, _fortran, dtype = np_format.read_array_header_2_0(member)
                        headers[key] = (tuple(int(d) for d in shape), np.dtype(dtype))
        except zipfile.BadZipFile as exc:
            raise MalformedDatasetError(f"{path.name}: corrupt or invalid NPZ zip archive.") from exc
        except ValueError as exc:
            raise UnsafeDataError(f"{path.name}: unsafe or malformed NPY header ({exc}).") from exc
        return headers

    @staticmethod
    def _select_cube_key(
        headers: Dict[str, Tuple[Tuple[int, ...], np.dtype]],
        array_key: Optional[str],
        path: Path,
    ) -> str:
        if not headers:
            raise MalformedDatasetError(f"{path.name}: NPZ archive contains no .npy arrays.")
        if array_key is not None:
            if array_key not in headers:
                raise MalformedDatasetError(
                    f"{path.name}: requested array_key '{array_key}' not found (available: {list(headers)})."
                )
            return array_key
        if "arr_0" in headers and len(headers["arr_0"][0]) == 3:
            return "arr_0"
        candidates = [k for k, (shape, _) in headers.items() if len(shape) == 3]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise MalformedDatasetError(
                f"{path.name}: multiple 3D arrays found {candidates}; specify array_key explicitly."
            )
        raise MalformedDatasetError(f"{path.name}: no 3D array found in NPZ archive.")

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
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        headers = self._inspect_npz_headers(path)
        key = self._select_cube_key(headers, array_key, path)
        shape, dtype = headers[key]
        if dtype.hasobject or dtype.kind == "O":
            raise UnsafeDataError(f"{path.name}: object/pickled dtype '{dtype}' is forbidden.")
        validate_3d_numeric_dtype(dtype, shape, path.name)

        warnings: List[str] = []
        errors: List[str] = []

        # Check for any embedded 1D wavelength array without loading cube first
        wl_vec: Optional[np.ndarray] = None
        wl_units: Optional[str] = None
        wl_keys = [k for k in headers if k.lower() in _WAVELENGTH_KEY_CANDIDATES]

        arr: Optional[np.ndarray] = None
        if check_values or compute_hash or wl_keys:
            try:
                with np.load(path, allow_pickle=False) as data:
                    if wl_keys:
                        wl_vec, wl_units = _extract_wavelength_vector({k: data[k] for k in wl_keys})
                    if check_values or compute_hash:
                        arr = data[key]
            except ValueError as exc:
                raise UnsafeDataError(f"{path.name}: refused unsafe/pickled NPZ load ({exc}).") from exc

        axis: Optional[int] = None
        axis_source = "unknown"
        band_count: Optional[int] = None
        try:
            axis, axis_source = resolve_spectral_axis(
                shape,  # type: ignore[arg-type]
                explicit_axis=spectral_axis,
                wavelength_len=len(wl_vec) if wl_vec is not None else None,
            )
            band_count = int(shape[axis])
        except AmbiguousSpectralAxisError as exc:
            warnings.append(str(exc))

        stats: Dict[str, Any] = {}
        content_hash: Optional[str] = None
        if arr is not None:
            if check_values:
                stats = compute_array_stats_from_chunks([arr])
                if not stats["finite_check_passed"]:
                    warnings.append(
                        f"Contains {stats['nan_count']} NaN and {stats['inf_count']} Inf values."
                    )
                if stats["values_exceeding_1_count"] and stats["values_exceeding_1_count"] > 0:
                    warnings.append(
                        f"{stats['values_exceeding_1_count']} values exceed 1.0 (preserved unclipped)."
                    )
            if compute_hash:
                content_hash = canonical_array_sha256(arr)

        if wl_vec is None:
            warnings.append("No embedded wavelength vector; preserving zero-based band indices.")

        return StandardDatasetMetadata(
            dataset_id=dataset_id or path.stem,
            file_format="npz",
            original_file_path=str(path),
            file_size_bytes=path.stat().st_size,
            array_key=key,
            array_dimensions=list(shape),
            dtype=str(dtype),
            spectral_band_count=band_count,
            spectral_axis=axis,
            spectral_axis_source=axis_source,
            wavelength_available=wl_vec is not None,
            wavelength_units=wl_units,
            wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
            calibration_status="unknown",
            measurement_units="unknown",
            finite_check_passed=stats.get("finite_check_passed"),
            nan_count=stats.get("nan_count"),
            inf_count=stats.get("inf_count"),
            values_exceeding_1_count=stats.get("values_exceeding_1_count"),
            min_finite=stats.get("min_finite"),
            max_finite=stats.get("max_finite"),
            content_sha256=content_hash,
            validation_warnings=warnings,
            validation_errors=errors,
            is_valid=len(errors) == 0,
        )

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
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        headers = self._inspect_npz_headers(path)
        key = self._select_cube_key(headers, array_key, path)
        shape, dtype = headers[key]
        if dtype.hasobject or dtype.kind == "O":
            raise UnsafeDataError(f"{path.name}: object/pickled dtype '{dtype}' is forbidden.")
        validate_3d_numeric_dtype(dtype, shape, path.name)

        try:
            with np.load(path, allow_pickle=False) as data:
                cube = np.asarray(data[key])
                wl_vec, wl_units = _extract_wavelength_vector(
                    {k: data[k] for k in data.files if k != key}
                )
        except ValueError as exc:
            raise UnsafeDataError(f"{path.name}: refused unsafe/pickled NPZ load ({exc}).") from exc

        axis, axis_source = resolve_spectral_axis(
            cube.shape,  # type: ignore[arg-type]
            explicit_axis=spectral_axis,
            wavelength_len=len(wl_vec) if wl_vec is not None else None,
        )
        stats = compute_array_stats_from_chunks([cube])
        self._enforce_finite_if_requested(stats, reject_non_finite, path)

        band_count = int(cube.shape[axis])
        band_indices = np.arange(band_count, dtype=np.int32)
        out_data = transpose_to_hwb(cube, axis) if canonical_hwb else cube

        meta = StandardDatasetMetadata(
            dataset_id=dataset_id or path.stem,
            file_format="npz",
            original_file_path=str(path),
            file_size_bytes=path.stat().st_size,
            array_key=key,
            array_dimensions=list(cube.shape),
            dtype=str(cube.dtype),
            spectral_band_count=band_count,
            spectral_axis=axis,
            spectral_axis_source=axis_source,
            wavelength_available=wl_vec is not None,
            wavelength_units=wl_units,
            wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
            calibration_status="unknown",
            measurement_units="unknown",
            finite_check_passed=stats["finite_check_passed"],
            nan_count=stats["nan_count"],
            inf_count=stats["inf_count"],
            values_exceeding_1_count=stats["values_exceeding_1_count"],
            min_finite=stats["min_finite"],
            max_finite=stats["max_finite"],
        )
        return LoadedCube(
            data=out_data,
            original_shape=cube.shape,
            spectral_axis=2 if canonical_hwb else axis,
            band_indices=band_indices,
            wavelengths=wl_vec,
            metadata=meta,
        )


class Hdf5Adapter(HyperspectralAdapter):
    """Adapter for HDF5 (.h5, .hdf5) hyperspectral cubes with chunked/windowed I/O."""

    format_id = "hdf5"
    extensions = (".h5", ".hdf5")

    @classmethod
    def capabilities(cls) -> FormatCapabilities:
        return FormatCapabilities(
            format_id=cls.format_id,
            extensions=list(cls.extensions),
            status="supported",
            supports_lazy_header_inspection=True,
            supports_windowed_read=True,
            supports_georeferencing=False,
            notes="Supports chunked finite-value validation and disk-backed spatial window reads via h5py.",
        )

    @staticmethod
    def _collect_datasets(h5file: h5py.File) -> Dict[str, h5py.Dataset]:
        datasets: Dict[str, h5py.Dataset] = {}

        def _visitor(name: str, obj: Any) -> None:
            if name.startswith("#"):
                return
            if isinstance(obj, h5py.Dataset):
                datasets[name] = obj

        h5file.visititems(_visitor)
        return datasets

    @staticmethod
    def _select_cube_dataset(
        datasets: Dict[str, h5py.Dataset],
        array_key: Optional[str],
        path: Path,
    ) -> Tuple[str, h5py.Dataset]:
        if not datasets:
            raise MalformedDatasetError(f"{path.name}: HDF5 file contains no datasets.")
        if array_key is not None:
            key = array_key.lstrip("/")
            if key not in datasets:
                raise MalformedDatasetError(
                    f"{path.name}: dataset '{array_key}' not found (available: {list(datasets)})."
                )
            return key, datasets[key]
        if "hyperspectral_cube" in datasets:
            return "hyperspectral_cube", datasets["hyperspectral_cube"]
        candidates = [k for k, ds in datasets.items() if len(ds.shape) == 3]
        if len(candidates) == 1:
            return candidates[0], datasets[candidates[0]]
        if len(candidates) > 1:
            raise MalformedDatasetError(
                f"{path.name}: multiple 3D datasets found {candidates}; specify array_key explicitly."
            )
        raise MalformedDatasetError(f"{path.name}: no 3D dataset found in HDF5 file.")

    @staticmethod
    def _iter_h5_chunks(ds: h5py.Dataset, slice_size: int = 32):
        total_rows = ds.shape[0]
        for start in range(0, total_rows, slice_size):
            stop = min(start + slice_size, total_rows)
            yield ds[start:stop, :, :]

    def _inspect_h5_common(
        self,
        path: Path,
        *,
        file_format: str,
        dataset_id: Optional[str],
        spectral_axis: Optional[int],
        array_key: Optional[str],
        check_values: bool,
        compute_hash: bool,
    ) -> StandardDatasetMetadata:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if not h5py.is_hdf5(str(path)):
            raise MalformedDatasetError(f"{path.name}: file is not a valid HDF5 container.")

        warnings: List[str] = []
        errors: List[str] = []

        with h5py.File(path, "r") as f:
            datasets = self._collect_datasets(f)
            key, ds = self._select_cube_dataset(datasets, array_key, path)
            shape = tuple(int(d) for d in ds.shape)
            dtype = np.dtype(ds.dtype)
            validate_3d_numeric_dtype(dtype, shape, path.name)

            # Check wavelength datasets
            wl_mapping = {
                k: np.asarray(v[...])
                for k, v in datasets.items()
                if k != key and len(v.shape) in (1, 2) and k.split("/")[-1].lower() in _WAVELENGTH_KEY_CANDIDATES
            }
            wl_vec, wl_units = _extract_wavelength_vector(wl_mapping)

            declared_dims = ds.attrs.get("dimensions")
            if isinstance(declared_dims, bytes):
                declared_dims = declared_dims.decode("utf-8", errors="replace")

            axis: Optional[int] = None
            axis_source = "unknown"
            band_count: Optional[int] = None
            try:
                axis, axis_source = resolve_spectral_axis(
                    shape,  # type: ignore[arg-type]
                    explicit_axis=spectral_axis,
                    declared_dimensions=str(declared_dims) if declared_dims is not None else None,
                    wavelength_len=len(wl_vec) if wl_vec is not None else None,
                )
                band_count = int(shape[axis])
            except AmbiguousSpectralAxisError as exc:
                warnings.append(str(exc))

            stats: Dict[str, Any] = {}
            if check_values:
                stats = compute_array_stats_from_chunks(self._iter_h5_chunks(ds))
                if not stats["finite_check_passed"]:
                    warnings.append(
                        f"Contains {stats['nan_count']} NaN and {stats['inf_count']} Inf values."
                    )
                if stats["values_exceeding_1_count"] and stats["values_exceeding_1_count"] > 0:
                    warnings.append(
                        f"{stats['values_exceeding_1_count']} values exceed 1.0 (preserved unclipped)."
                    )

            content_hash: Optional[str] = None
            if compute_hash:
                content_hash = canonical_array_sha256(np.asarray(ds[...]))

            data_type_attr = f.attrs.get("data_type")
            if isinstance(data_type_attr, bytes):
                data_type_attr = data_type_attr.decode("utf-8", errors="replace")
            is_synthetic = str(data_type_attr).lower() == "synthetic"
            units_attr = ds.attrs.get("units")
            if isinstance(units_attr, bytes):
                units_attr = units_attr.decode("utf-8", errors="replace")

            cal_status = "synthetic_simulated" if is_synthetic else "unknown"
            meas_units = "simulated_reflectance" if is_synthetic else "unknown"
            if units_attr and not is_synthetic:
                warnings.append(f"Embedded units attribute '{units_attr}' present; calibration unverified.")
            if wl_vec is None:
                warnings.append("No embedded wavelength vector; preserving zero-based band indices.")

            return StandardDatasetMetadata(
                dataset_id=dataset_id or path.stem,
                source="synthetic_pipeline_fixture" if is_synthetic else None,
                file_format=file_format,
                original_file_path=str(path),
                file_size_bytes=path.stat().st_size,
                array_key=key,
                array_dimensions=list(shape),
                dtype=str(dtype),
                spectral_band_count=band_count,
                spectral_axis=axis,
                spectral_axis_source=axis_source,
                wavelength_available=wl_vec is not None,
                wavelength_units=wl_units,
                wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
                calibration_status=cal_status,
                measurement_units=meas_units,
                finite_check_passed=stats.get("finite_check_passed"),
                nan_count=stats.get("nan_count"),
                inf_count=stats.get("inf_count"),
                values_exceeding_1_count=stats.get("values_exceeding_1_count"),
                min_finite=stats.get("min_finite"),
                max_finite=stats.get("max_finite"),
                content_sha256=content_hash,
                recommended_use="pipeline_testing_only" if is_synthetic else "not_suitable",
                is_synthetic=is_synthetic,
                validation_warnings=warnings,
                validation_errors=errors,
                is_valid=len(errors) == 0,
            )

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
        return self._inspect_h5_common(
            path,
            file_format="hdf5",
            dataset_id=dataset_id,
            spectral_axis=spectral_axis,
            array_key=array_key,
            check_values=check_values,
            compute_hash=compute_hash,
        )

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
        return self._load_h5_common(
            path,
            file_format="hdf5",
            dataset_id=dataset_id,
            spectral_axis=spectral_axis,
            array_key=array_key,
            canonical_hwb=canonical_hwb,
            reject_non_finite=reject_non_finite,
        )

    def _load_h5_common(
        self,
        path: Path,
        *,
        file_format: str,
        dataset_id: Optional[str],
        spectral_axis: Optional[int],
        array_key: Optional[str],
        canonical_hwb: bool,
        reject_non_finite: bool,
    ) -> LoadedCube:
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if not h5py.is_hdf5(str(path)):
            raise MalformedDatasetError(f"{path.name}: file is not a valid HDF5 container.")

        with h5py.File(path, "r") as f:
            datasets = self._collect_datasets(f)
            key, ds = self._select_cube_dataset(datasets, array_key, path)
            shape = tuple(int(d) for d in ds.shape)
            dtype = np.dtype(ds.dtype)
            validate_3d_numeric_dtype(dtype, shape, path.name)

            wl_mapping = {
                k: np.asarray(v[...])
                for k, v in datasets.items()
                if k != key and len(v.shape) in (1, 2) and k.split("/")[-1].lower() in _WAVELENGTH_KEY_CANDIDATES
            }
            wl_vec, wl_units = _extract_wavelength_vector(wl_mapping)

            declared_dims = ds.attrs.get("dimensions")
            if isinstance(declared_dims, bytes):
                declared_dims = declared_dims.decode("utf-8", errors="replace")

            axis, axis_source = resolve_spectral_axis(
                shape,  # type: ignore[arg-type]
                explicit_axis=spectral_axis,
                declared_dimensions=str(declared_dims) if declared_dims is not None else None,
                wavelength_len=len(wl_vec) if wl_vec is not None else None,
            )

            cube = np.asarray(ds[...])
            stats = compute_array_stats_from_chunks([cube])
            self._enforce_finite_if_requested(stats, reject_non_finite, path)

            extra: Dict[str, Any] = {}
            if "labels" in datasets:
                extra["labels"] = np.asarray(datasets["labels"][...])

            data_type_attr = f.attrs.get("data_type")
            if isinstance(data_type_attr, bytes):
                data_type_attr = data_type_attr.decode("utf-8", errors="replace")
            is_synthetic = str(data_type_attr).lower() == "synthetic"

        band_count = int(cube.shape[axis])
        band_indices = np.arange(band_count, dtype=np.int32)
        out_data = transpose_to_hwb(cube, axis) if canonical_hwb else cube

        meta = StandardDatasetMetadata(
            dataset_id=dataset_id or path.stem,
            source="synthetic_pipeline_fixture" if is_synthetic else None,
            file_format=file_format,
            original_file_path=str(path),
            file_size_bytes=path.stat().st_size,
            array_key=key,
            array_dimensions=list(cube.shape),
            dtype=str(cube.dtype),
            spectral_band_count=band_count,
            spectral_axis=axis,
            spectral_axis_source=axis_source,
            wavelength_available=wl_vec is not None,
            wavelength_units=wl_units,
            wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
            calibration_status="synthetic_simulated" if is_synthetic else "unknown",
            measurement_units="simulated_reflectance" if is_synthetic else "unknown",
            finite_check_passed=stats["finite_check_passed"],
            nan_count=stats["nan_count"],
            inf_count=stats["inf_count"],
            values_exceeding_1_count=stats["values_exceeding_1_count"],
            min_finite=stats["min_finite"],
            max_finite=stats["max_finite"],
            recommended_use="pipeline_testing_only" if is_synthetic else "not_suitable",
            is_synthetic=is_synthetic,
        )
        return LoadedCube(
            data=out_data,
            original_shape=cube.shape,
            spectral_axis=2 if canonical_hwb else axis,
            band_indices=band_indices,
            wavelengths=wl_vec,
            metadata=meta,
            extra_arrays=extra,
        )

    def read_window(
        self,
        path: Path,
        row_slice: slice,
        col_slice: slice,
        *,
        spectral_axis: Optional[int] = None,
        array_key: Optional[str] = None,
    ) -> np.ndarray:
        """Disk-backed partial spatial read from HDF5 without loading the full cube."""
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if not h5py.is_hdf5(str(path)):
            raise MalformedDatasetError(f"{path.name}: file is not a valid HDF5 container.")

        with h5py.File(path, "r") as f:
            datasets = self._collect_datasets(f)
            key, ds = self._select_cube_dataset(datasets, array_key, path)
            shape = tuple(int(d) for d in ds.shape)
            validate_3d_numeric_dtype(np.dtype(ds.dtype), shape, path.name)

            wl_mapping = {
                k: np.asarray(v[...])
                for k, v in datasets.items()
                if k != key and len(v.shape) in (1, 2) and k.split("/")[-1].lower() in _WAVELENGTH_KEY_CANDIDATES
            }
            wl_vec, _ = _extract_wavelength_vector(wl_mapping)
            declared_dims = ds.attrs.get("dimensions")
            if isinstance(declared_dims, bytes):
                declared_dims = declared_dims.decode("utf-8", errors="replace")

            axis, _ = resolve_spectral_axis(
                shape,  # type: ignore[arg-type]
                explicit_axis=spectral_axis,
                declared_dimensions=str(declared_dims) if declared_dims is not None else None,
                wavelength_len=len(wl_vec) if wl_vec is not None else None,
            )

            if axis == 2:
                r_sl, c_sl = validate_window_slices(shape[0], shape[1], row_slice, col_slice)
                return np.asarray(ds[r_sl, c_sl, :])
            if axis == 0:
                r_sl, c_sl = validate_window_slices(shape[1], shape[2], row_slice, col_slice)
                sub = np.asarray(ds[:, r_sl, c_sl])
                return np.moveaxis(sub, 0, 2)
            r_sl, c_sl = validate_window_slices(shape[0], shape[2], row_slice, col_slice)
            sub = np.asarray(ds[r_sl, :, c_sl])
            return np.moveaxis(sub, 1, 2)


class MatAdapter(Hdf5Adapter):
    """
    Adapter for MATLAB .mat files.
    Distinguishes ordinary MAT (v4/v5/v6/v7 via SciPy whosmat/loadmat)
    from HDF5-based MATLAB v7.3 files (via h5py).
    """

    format_id = "mat"
    extensions = (".mat",)

    @classmethod
    def capabilities(cls) -> FormatCapabilities:
        return FormatCapabilities(
            format_id=cls.format_id,
            extensions=list(cls.extensions),
            status="supported",
            supports_lazy_header_inspection=True,
            supports_windowed_read=True,
            supports_georeferencing=False,
            notes="Supports MATLAB v4/v5/v6/v7 (SciPy whosmat/loadmat) and HDF5-based MATLAB v7.3 (h5py).",
        )

    @staticmethod
    def _is_v73_hdf5(path: Path) -> bool:
        return bool(h5py.is_hdf5(str(path)))

    @staticmethod
    def _select_v5_variable(
        variables: List[Tuple[str, Tuple[int, ...], str]],
        array_key: Optional[str],
        path: Path,
    ) -> Tuple[str, Tuple[int, ...]]:
        if not variables:
            raise MalformedDatasetError(f"{path.name}: MAT file contains no variables.")
        if array_key is not None:
            for name, shape, _ in variables:
                if name == array_key:
                    return name, tuple(int(d) for d in shape)
            raise MalformedDatasetError(
                f"{path.name}: variable '{array_key}' not found (available: {[v[0] for v in variables]})."
            )
        candidates = [(name, tuple(int(d) for d in shape)) for name, shape, _ in variables if len(shape) == 3]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise MalformedDatasetError(
                f"{path.name}: multiple 3D variables found {[c[0] for c in candidates]}; specify array_key explicitly."
            )
        raise MalformedDatasetError(f"{path.name}: no 3D array variable found in MAT file.")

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
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        if self._is_v73_hdf5(path):
            meta = self._inspect_h5_common(
                path,
                file_format="mat_v73_hdf5",
                dataset_id=dataset_id,
                spectral_axis=spectral_axis,
                array_key=array_key,
                check_values=check_values,
                compute_hash=compute_hash,
            )
            meta.validation_warnings.append(
                "MATLAB v7.3 (HDF5) stores arrays in column-major order; verify spectral_axis orientation."
            )
            return meta

        try:
            variables = whosmat(str(path))
        except Exception as exc:
            raise MalformedDatasetError(f"{path.name}: failed to inspect MAT file ({exc}).") from exc

        key, shape = self._select_v5_variable(variables, array_key, path)
        warnings: List[str] = []
        errors: List[str] = []

        # Map whosmat class string for lazy dtype when check_values=False
        var_class = next((c for n, _, c in variables if n == key), "unknown")
        if len(shape) != 3:
            raise MalformedDatasetError(f"{path.name}: expected 3D array, got shape {shape}.")

        arr: Optional[np.ndarray] = None
        wl_vec: Optional[np.ndarray] = None
        wl_units: Optional[str] = None
        wl_present = any(n.lower() in _WAVELENGTH_KEY_CANDIDATES for n, _, _ in variables)

        if check_values or compute_hash or wl_present:
            try:
                loaded = loadmat(str(path))
            except Exception as exc:
                raise MalformedDatasetError(f"{path.name}: failed to load MAT data ({exc}).") from exc
            arr = np.asarray(loaded[key])
            validate_3d_numeric_dtype(arr.dtype, arr.shape, path.name)
            wl_vec, wl_units = _extract_wavelength_vector(
                {k: v for k, v in loaded.items() if not k.startswith("__") and k != key}
            )
            dtype_str = str(arr.dtype)
        else:
            dtype_str = str(var_class)

        axis: Optional[int] = None
        axis_source = "unknown"
        band_count: Optional[int] = None
        try:
            axis, axis_source = resolve_spectral_axis(
                shape,  # type: ignore[arg-type]
                explicit_axis=spectral_axis,
                wavelength_len=len(wl_vec) if wl_vec is not None else None,
            )
            band_count = int(shape[axis])
        except AmbiguousSpectralAxisError as exc:
            warnings.append(str(exc))

        stats: Dict[str, Any] = {}
        content_hash: Optional[str] = None
        if arr is not None:
            if check_values:
                stats = compute_array_stats_from_chunks([arr])
                if not stats["finite_check_passed"]:
                    warnings.append(
                        f"Contains {stats['nan_count']} NaN and {stats['inf_count']} Inf values."
                    )
                if stats["values_exceeding_1_count"] and stats["values_exceeding_1_count"] > 0:
                    warnings.append(
                        f"{stats['values_exceeding_1_count']} values exceed 1.0 (preserved unclipped)."
                    )
            if compute_hash:
                content_hash = canonical_array_sha256(arr)

        if wl_vec is None:
            warnings.append("No embedded wavelength vector; preserving zero-based band indices.")

        return StandardDatasetMetadata(
            dataset_id=dataset_id or path.stem,
            file_format="mat_v5",
            original_file_path=str(path),
            file_size_bytes=path.stat().st_size,
            array_key=key,
            array_dimensions=list(shape),
            dtype=dtype_str,
            spectral_band_count=band_count,
            spectral_axis=axis,
            spectral_axis_source=axis_source,
            wavelength_available=wl_vec is not None,
            wavelength_units=wl_units,
            wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
            calibration_status="unknown",
            measurement_units="unknown",
            finite_check_passed=stats.get("finite_check_passed"),
            nan_count=stats.get("nan_count"),
            inf_count=stats.get("inf_count"),
            values_exceeding_1_count=stats.get("values_exceeding_1_count"),
            min_finite=stats.get("min_finite"),
            max_finite=stats.get("max_finite"),
            content_sha256=content_hash,
            validation_warnings=warnings,
            validation_errors=errors,
            is_valid=len(errors) == 0,
        )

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
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        if self._is_v73_hdf5(path):
            return self._load_h5_common(
                path,
                file_format="mat_v73_hdf5",
                dataset_id=dataset_id,
                spectral_axis=spectral_axis,
                array_key=array_key,
                canonical_hwb=canonical_hwb,
                reject_non_finite=reject_non_finite,
            )

        try:
            variables = whosmat(str(path))
            key, _ = self._select_v5_variable(variables, array_key, path)
            loaded = loadmat(str(path))
        except MalformedDatasetError:
            raise
        except Exception as exc:
            raise MalformedDatasetError(f"{path.name}: failed to load MAT file ({exc}).") from exc

        cube = np.asarray(loaded[key])
        validate_3d_numeric_dtype(cube.dtype, cube.shape, path.name)
        wl_vec, wl_units = _extract_wavelength_vector(
            {k: v for k, v in loaded.items() if not k.startswith("__") and k != key}
        )

        axis, axis_source = resolve_spectral_axis(
            cube.shape,  # type: ignore[arg-type]
            explicit_axis=spectral_axis,
            wavelength_len=len(wl_vec) if wl_vec is not None else None,
        )
        stats = compute_array_stats_from_chunks([cube])
        self._enforce_finite_if_requested(stats, reject_non_finite, path)

        band_count = int(cube.shape[axis])
        band_indices = np.arange(band_count, dtype=np.int32)
        out_data = transpose_to_hwb(cube, axis) if canonical_hwb else cube

        meta = StandardDatasetMetadata(
            dataset_id=dataset_id or path.stem,
            file_format="mat_v5",
            original_file_path=str(path),
            file_size_bytes=path.stat().st_size,
            array_key=key,
            array_dimensions=list(cube.shape),
            dtype=str(cube.dtype),
            spectral_band_count=band_count,
            spectral_axis=axis,
            spectral_axis_source=axis_source,
            wavelength_available=wl_vec is not None,
            wavelength_units=wl_units,
            wavelength_range=[float(wl_vec.min()), float(wl_vec.max())] if wl_vec is not None else None,
            calibration_status="unknown",
            measurement_units="unknown",
            finite_check_passed=stats["finite_check_passed"],
            nan_count=stats["nan_count"],
            inf_count=stats["inf_count"],
            values_exceeding_1_count=stats["values_exceeding_1_count"],
            min_finite=stats["min_finite"],
            max_finite=stats["max_finite"],
        )
        return LoadedCube(
            data=out_data,
            original_shape=cube.shape,
            spectral_axis=2 if canonical_hwb else axis,
            band_indices=band_indices,
            wavelengths=wl_vec,
            metadata=meta,
        )

    def read_window(
        self,
        path: Path,
        row_slice: slice,
        col_slice: slice,
        *,
        spectral_axis: Optional[int] = None,
        array_key: Optional[str] = None,
    ) -> np.ndarray:
        if self._is_v73_hdf5(path):
            return super().read_window(
                path, row_slice, col_slice, spectral_axis=spectral_axis, array_key=array_key
            )
        loaded = self.load(path, spectral_axis=spectral_axis, array_key=array_key, canonical_hwb=True)
        return loaded.data[row_slice, col_slice, :]


class GeoTiffAdapterStub(HyperspectralAdapter):
    """
    Extension-point stub for future GeoTIFF (.tif, .tiff) ingestion.
    Demonstrates how CRS/geotransform and windowed rasterio reads plug into the registry
    without altering existing analytics services.
    """

    format_id = "geotiff"
    extensions = (".tif", ".tiff")

    @classmethod
    def capabilities(cls) -> FormatCapabilities:
        return FormatCapabilities(
            format_id=cls.format_id,
            extensions=list(cls.extensions),
            status="planned_extension",
            supports_lazy_header_inspection=True,
            supports_windowed_read=True,
            supports_georeferencing=True,
            notes="Planned GeoTIFF adapter extension point (rasterio windowed I/O + CRS/transform metadata).",
        )

    def inspect(self, path: Path, **kwargs: Any) -> StandardDatasetMetadata:
        raise UnsupportedFormatError(
            "GeoTIFF ingestion is a planned extension point and is not active in Phase F4.2."
        )

    def load(self, path: Path, **kwargs: Any) -> LoadedCube:
        raise UnsupportedFormatError(
            "GeoTIFF ingestion is a planned extension point and is not active in Phase F4.2."
        )


class AdapterRegistry:
    """Central registry mapping file extensions / format IDs to HyperspectralAdapter instances."""

    def __init__(self) -> None:
        self._adapters: Dict[str, HyperspectralAdapter] = {
            "npz": NpzAdapter(),
            "mat": MatAdapter(),
            "hdf5": Hdf5Adapter(),
        }
        self._planned: Dict[str, HyperspectralAdapter] = {
            "geotiff": GeoTiffAdapterStub(),
        }

    def list_capabilities(self) -> List[FormatCapabilities]:
        caps = [a.capabilities() for a in self._adapters.values()]
        caps.extend(a.capabilities() for a in self._planned.values())
        return caps

    def get_adapter(self, path: Path, format_hint: Optional[str] = None) -> HyperspectralAdapter:
        if format_hint is not None:
            key = format_hint.lower()
            if key in self._adapters:
                return self._adapters[key]
            if key in self._planned:
                return self._planned[key]
            raise UnsupportedFormatError(f"Unsupported format hint '{format_hint}'.")

        for adapter in self._adapters.values():
            if adapter.can_handle(path):
                return adapter
        for adapter in self._planned.values():
            if adapter.can_handle(path):
                raise UnsupportedFormatError(
                    f"Format '{path.suffix}' ({adapter.format_id}) is a planned extension and not yet active."
                )
        raise UnsupportedFormatError(f"Unsupported hyperspectral file extension: '{path.suffix}'.")

    def inspect_file(self, path: Path, **kwargs: Any) -> StandardDatasetMetadata:
        adapter = self.get_adapter(path)
        return adapter.inspect(path, **kwargs)

    def load_file(self, path: Path, **kwargs: Any) -> LoadedCube:
        adapter = self.get_adapter(path)
        return adapter.load(path, **kwargs)


registry = AdapterRegistry()
