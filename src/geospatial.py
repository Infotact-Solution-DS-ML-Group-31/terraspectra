"""Operational GeoTIFF and GIS utilities for TerraSpectra."""

from __future__ import annotations

from pathlib import Path
from math import isfinite
from typing import Any, Dict, List, Optional
import base64
import io
import re

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely import get_coordinates
from shapely.geometry import Polygon, MultiPolygon, shape, mapping
from shapely.validation import explain_validity


MAX_TILE_COUNT = 100_000
MAX_TILE_MEMORY_BYTES = 64 * 1024 * 1024
MAX_STITCH_MEMORY_BYTES = 512 * 1024 * 1024
MAX_GEOMETRY_COORDINATES = 100_000


def open_local_geotiff(path: Path, **kwargs: Any):
    """Open only a local TIFF/BigTIFF through GDAL's GTiff driver."""
    raw_path = str(path)
    if (
        "://" in raw_path
        or re.match(r"(?i)^[/\\]vsi", raw_path)
        or re.match(r"^(?:\\\\|//)[^/\\]+", raw_path)
    ):
        raise ValueError("Remote URLs, network paths, and GDAL virtual filesystem paths are not supported.")
    local_path = Path(path).expanduser().resolve(strict=kwargs.get("mode", "r") != "w")
    if local_path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Only local .tif and .tiff files are supported.")
    if kwargs.pop("driver", "GTiff") != "GTiff":
        raise ValueError("Only the GTiff GDAL driver is allowed.")
    return rasterio.open(local_path, driver="GTiff", **kwargs)


def validate_raster(path: Path) -> Dict[str, Any]:
    with open_local_geotiff(path) as src:
        transform = src.transform
        finite_bounds = all(np.isfinite(src.bounds))
        try:
            invertible = transform.determinant != 0
        except Exception:
            invertible = False
        valid_crs = src.crs is not None
        georeferenced = valid_crs and invertible and finite_bounds
        bounds = [src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top]
        result = {
            "valid": georeferenced,
            "has_crs": valid_crs,
            "crs": src.crs.to_string() if src.crs else None,
            "is_projected": bool(src.crs.is_projected) if src.crs else None,
            "is_geographic": bool(src.crs.is_geographic) if src.crs else None,
            "linear_units": src.crs.linear_units if src.crs and src.crs.is_projected else None,
            "invertible_transform": invertible,
            "axis_aligned": transform.is_rectilinear,
            "finite_bounds": finite_bounds,
            "bounds": bounds,
            "resolution": list(src.res),
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "nodata": src.nodata,
            "warnings": [],
        }
        if not valid_crs:
            result["warnings"].append("Missing CRS: map placement and acreage are unavailable.")
        if not invertible:
            result["warnings"].append("Affine transform is singular or invalid.")
        if not transform.is_rectilinear:
            result["warnings"].append("Rotated or skewed raster: use raster-aware reprojection.")
        return result


def validate_geojson(value: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {"valid": False, "error": "GeoJSON must be an object."}
    kind = value.get("type")
    if kind == "Feature":
        geom = value.get("geometry")
    elif kind == "FeatureCollection":
        features = value.get("features")
        if not isinstance(features, list):
            return {"valid": False, "error": "FeatureCollection.features must be an array."}
        if not features or len(features) > 1000:
            return {"valid": False, "error": "FeatureCollection must contain 1 to 1000 features."}
        total_coordinates = 0
        for feature in features:
            check = validate_geojson(feature)
            if not check["valid"]:
                return check
            if feature.get("geometry"):
                total_coordinates += len(get_coordinates(shape(feature["geometry"])))
        if total_coordinates > MAX_GEOMETRY_COORDINATES:
            return {"valid": False, "error": f"FeatureCollection exceeds {MAX_GEOMETRY_COORDINATES} coordinates."}
        return {"valid": True, "type": "FeatureCollection", "feature_count": len(features)}
    else:
        geom = value
    if kind not in ("Polygon", "MultiPolygon", "Feature"):
        return {"valid": False, "error": f"Unsupported GeoJSON type: {kind}"}
    try:
        geometry = shape(geom)
    except Exception as exc:
        return {"valid": False, "error": f"Invalid coordinate structure: {exc}"}
    if geometry.is_empty:
        return {"valid": False, "error": "Geometry is empty."}
    if not geometry.is_valid:
        return {"valid": False, "error": explain_validity(geometry)}
    coordinates = get_coordinates(geometry)
    if len(coordinates) > MAX_GEOMETRY_COORDINATES:
        return {"valid": False, "error": f"Geometry exceeds {MAX_GEOMETRY_COORDINATES} coordinates."}
    if not np.isfinite(coordinates).all():
        return {"valid": False, "error": "Coordinates must contain finite longitude/latitude values."}
    if np.any(np.abs(coordinates[:, 0]) > 180) or np.any(np.abs(coordinates[:, 1]) > 90):
        return {"valid": False, "error": "Coordinates are outside the WGS84 longitude/latitude range."}
    return {"valid": True, "type": geometry.geom_type, "bounds": list(geometry.bounds)}


def geometry_to_raster_crs(geojson: Dict[str, Any], crs: CRS) -> Any:
    check = validate_geojson(geojson)
    if not check["valid"]:
        raise ValueError(check["error"])
    if geojson.get("type") == "Feature":
        geometry_value = geojson["geometry"]
    elif geojson.get("type") == "FeatureCollection":
        geoms = [feature["geometry"] for feature in geojson["features"] if feature.get("geometry")]
        geometry_value = {"type": "MultiPolygon", "coordinates": []}
        if geoms:
            polygons = []
            for geom in geoms:
                g = shape(geom)
                if g.geom_type == "Polygon":
                    polygons.append(g)
                elif g.geom_type == "MultiPolygon":
                    polygons.extend(g.geoms)
            geometry_value = mapping(MultiPolygon(polygons))
    else:
        geometry_value = geojson
    geometry = shape(geometry_value)
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    transformed = []
    for ring in (geometry.exterior,) if isinstance(geometry, Polygon) else []:
        transformed.append([transformer.transform(x, y) for x, y in ring.coords])
    if isinstance(geometry, Polygon):
        coordinates = [[p for p in transformed[0]], *[
            [transformer.transform(x, y) for x, y in hole.coords]
            for hole in geometry.interiors
        ]]
        return Polygon(*coordinates)
    polygons = []
    for poly in geometry.geoms:
        exterior = [transformer.transform(x, y) for x, y in poly.exterior.coords]
        holes = [[transformer.transform(x, y) for x, y in hole.coords] for hole in poly.interiors]
        polygons.append(Polygon(exterior, holes))
    return MultiPolygon(polygons)


def calculate_geometry_area(geojson: Dict[str, Any]) -> Dict[str, float]:
    check = validate_geojson(geojson)
    if not check["valid"]:
        raise ValueError(check["error"])
    if geojson.get("type") == "Feature":
        geom_value = geojson["geometry"]
    elif geojson.get("type") == "FeatureCollection":
        polygons = []
        for feature in geojson["features"]:
            geometry = shape(feature["geometry"])
            if geometry.geom_type == "Polygon":
                polygons.append(geometry)
            else:
                polygons.extend(geometry.geoms)
        geom_value = mapping(MultiPolygon(polygons))
    else:
        geom_value = geojson
    geom = shape(geom_value)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    # EPSG:6933 equal-area conversion through pyproj coordinate transformation.
    def transform_geometry(g):
        if g.geom_type == "Polygon":
            exterior = [transformer.transform(x, y) for x, y in g.exterior.coords]
            holes = [[transformer.transform(x, y) for x, y in h.coords] for h in g.interiors]
            return Polygon(exterior, holes)
        return MultiPolygon([transform_geometry(p) for p in g.geoms])
    projected = transform_geometry(geom)
    if not np.isfinite(get_coordinates(projected)).all():
        raise ValueError("Geometry is outside the supported equal-area projection domain.")
    return _area_units(float(abs(projected.area)))


def _area_units(square_metres: float) -> dict[str, float]:
    return {
        "square_metres": square_metres,
        "hectares": square_metres / 10_000.0,
        "acres": square_metres / 4_046.8564224,
    }


def generate_tiles(path: Path, tile_height: int = 256, tile_width: int = 256, overlap: int = 0) -> List[Dict[str, Any]]:
    if tile_height <= 0 or tile_width <= 0:
        raise ValueError("Tile height and width must be positive.")
    if overlap < 0 or overlap >= tile_height or overlap >= tile_width:
        raise ValueError("Overlap must be non-negative and smaller than tile dimensions.")
    tiles = []
    with open_local_geotiff(path) as src:
        tile_bytes = (
            min(tile_height, src.height)
            * min(tile_width, src.width)
            * src.count
            * np.dtype(src.dtypes[0]).itemsize
        )
        if tile_bytes > MAX_TILE_MEMORY_BYTES:
            raise ValueError("Tile exceeds the configured 64 MiB read limit.")
        count = src.count
        row_step = tile_height - overlap
        col_step = tile_width - overlap
        for row in range(0, src.height, row_step):
            for col in range(0, src.width, col_step):
                height = min(tile_height, src.height - row)
                width = min(tile_width, src.width - col)
                window = Window(col, row, width, height)
                bounds = src.window_bounds(window)
                tiles.append({
                    "row_off": row,
                    "col_off": col,
                    "height": height,
                    "width": width,
                    "bounds": [bounds[0], bounds[1], bounds[2], bounds[3]],
                    "crs": src.crs.to_string() if src.crs else None,
                    "transform": list(src.window_transform(window)),
                    "band_count": count,
                    "source": path.name,
                })
                if len(tiles) > MAX_TILE_COUNT:
                    raise ValueError(f"Tile count exceeds the {MAX_TILE_COUNT} tile limit.")
    return tiles


def read_tile(path: Path, tile: Dict[str, Any]) -> np.ndarray:
    with open_local_geotiff(path) as src:
        if (
            tile["row_off"] < 0
            or tile["col_off"] < 0
            or tile["height"] <= 0
            or tile["width"] <= 0
            or tile["row_off"] + tile["height"] > src.height
            or tile["col_off"] + tile["width"] > src.width
            or tile["height"] * tile["width"] * src.count * np.dtype(src.dtypes[0]).itemsize > MAX_TILE_MEMORY_BYTES
        ):
            raise ValueError("Tile window is invalid, out of bounds, or exceeds the element limit.")
        window = Window(tile["col_off"], tile["row_off"], tile["width"], tile["height"])
        data = src.read(window=window, masked=True)
    return np.moveaxis(data, 0, -1)


def stitch_tiles(path: Path, tiles: List[Dict[str, Any]], overlap: int = 0) -> np.ndarray:
    if len(tiles) > MAX_TILE_COUNT:
        raise ValueError(f"Tile count exceeds the {MAX_TILE_COUNT} tile limit.")
    if overlap < 0:
        raise ValueError("Overlap must be non-negative.")
    with open_local_geotiff(path) as src:
        height, width, bands = src.height, src.width, src.count
        elements = height * width * bands
        estimated_bytes = elements * 8 + elements * 4
        if estimated_bytes > MAX_STITCH_MEMORY_BYTES:
            raise ValueError(
                f"Stitch accumulators exceed the {MAX_STITCH_MEMORY_BYTES}-byte memory limit."
            )
        result = np.zeros((height, width, bands), dtype=np.float64)
        counts = np.zeros((height, width, bands), dtype=np.uint32)
        for tile in tiles:
            row, col = tile["row_off"], tile["col_off"]
            data = read_tile(path, tile)
            rh, rw = tile["height"], tile["width"]
            if rh != data.shape[0] or rw != data.shape[1]:
                raise ValueError("Tile dimensions do not match tile data.")
            if tile.get("band_count") != bands:
                raise ValueError("Tile band count does not match source raster.")
            target = result[row:row + rh, col:col + rw, :]
            target_counts = counts[row:row + rh, col:col + rw, :]
            valid = ~np.ma.getmaskarray(data) & np.isfinite(np.ma.getdata(data))
            target[valid] += np.ma.getdata(data)[valid]
            target_counts[valid] += 1
        for band in range(bands):
            valid_counts = counts[:, :, band]
            np.divide(
                result[:, :, band],
                np.maximum(valid_counts, 1),
                out=result[:, :, band],
                where=valid_counts > 0,
            )
        with open_local_geotiff(path) as src_mask:
            for row in range(0, height, 256):
                for col in range(0, width, 256):
                    window = Window(col, row, min(256, width - col), min(256, height - row))
                    source_chunk = src_mask.read(window=window, masked=True)
                    valid_source = np.moveaxis(
                        ~np.ma.getmaskarray(source_chunk) & np.isfinite(np.ma.getdata(source_chunk)),
                        0,
                        -1,
                    )
                    covered = counts[
                        row:row + int(window.height),
                        col:col + int(window.width),
                        :,
                    ] > 0
                    if np.any(valid_source & ~covered):
                        raise ValueError("Tile set is missing one or more valid source pixels.")
        if src.nodata is not None:
            missing = counts == 0
            result[missing] = src.nodata
        elif np.issubdtype(result.dtype, np.floating):
            result[counts == 0] = np.nan
        return result


def spectral_anomaly(
    path: Path, reference_region: Optional[Dict[str, int]] = None, *, allow_empty: bool = False,
) -> Dict[str, Any]:
    with open_local_geotiff(path) as src:
        estimated_bytes = src.width * src.height * (src.count * np.dtype(src.dtypes[0]).itemsize * 4 + 32)
        if estimated_bytes > MAX_STITCH_MEMORY_BYTES:
            raise ValueError("Raster exceeds the anomaly-processing memory limit.")
        data = src.read(masked=True)
        hwb = np.moveaxis(np.ma.getdata(data), 0, -1)
        nodata_mask = ~np.ma.getmaskarray(data).any(axis=0)
        valid = nodata_mask & np.isfinite(hwb).all(axis=-1)
        if reference_region:
            required = ("row0", "row1", "col0", "col1")
            if any(key not in reference_region for key in required):
                raise ValueError("Reference region requires row0, row1, col0, and col1.")
            row0, row1 = reference_region["row0"], reference_region["row1"]
            col0, col1 = reference_region["col0"], reference_region["col1"]
            if row0 < 0 or col0 < 0 or row1 > src.height or col1 > src.width or row1 <= row0 or col1 <= col0:
                raise ValueError("Reference region is empty or outside raster bounds.")
            region = hwb[row0:row1, col0:col1, :]
            mask = valid[row0:row1, col0:col1]
        else:
            region = hwb
            mask = valid
        flat = region[mask]
        if flat.size == 0 and (not allow_empty or reference_region):
            raise ValueError("Reference region contains no valid spectra.")
        if flat.size:
            reference = np.nanmedian(flat, axis=0)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                pixel_norms = np.linalg.norm(hwb, axis=-1)
                reference_norm = float(np.linalg.norm(reference))
                denom = pixel_norms * reference_norm
                numerator = np.abs(np.sum(hwb * reference, axis=-1))
                cosine = np.divide(numerator, denom, out=np.zeros_like(numerator, dtype=np.float64), where=denom > np.finfo(float).eps)
            scores = 1.0 - np.clip(cosine, 0.0, 1.0)
            scores[~(valid & np.isfinite(denom) & np.isfinite(numerator) & np.isfinite(cosine))] = np.nan
        else:
            scores = np.full(valid.shape, np.nan)
        return {
            "scores": scores,
            "transform": src.transform,
            "crs": src.crs,
            "nodata": np.nan,
            "method": "1 - |dot(pixel, median_reference)| / (||pixel|| * ||median_reference||); median valid-spectrum reference; zero-norm safe",
        }


def spectral_anomaly_area(path: Path, threshold: float) -> dict[str, Any]:
    """Summarize thresholded finite scores on the unreprojected raster grid."""
    if isinstance(threshold, bool) or not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Anomaly threshold must be a finite value from 0 to 1.")

    analysis = spectral_anomaly(path, allow_empty=True)
    crs, transform, scores = analysis["crs"], analysis["transform"], analysis["scores"]
    if crs is None or not crs.is_projected:
        raise ValueError("Anomaly area requires a projected CRS with metre-based axes.")
    projected = CRS.from_user_input(crs)
    axes = projected.axis_info
    if len(axes) != 2 or any(axis.unit_name not in ("metre", "meter") or axis.unit_conversion_factor != 1 for axis in axes):
        raise ValueError("Anomaly area requires two metre-based CRS axes.")
    operation = projected.coordinate_operation
    method = operation.method_name.lower() if operation else ""
    if not projected.utm_zone and not any(name in method for name in ("equal area", "equal earth")):
        raise ValueError("Anomaly area supports UTM and equal-area projected coordinate systems.")
    pixel_area = abs(transform.determinant)
    height, width = scores.shape
    if (transform.b != 0 or transform.d != 0 or not all(isfinite(value) for value in transform)
            or not isfinite(pixel_area) or pixel_area == 0
            or not isfinite(transform.a * width + transform.c) or not isfinite(transform.e * height + transform.f)
            or not isfinite(pixel_area * width * height)):
        raise ValueError("Anomaly area requires a finite, non-singular, axis-aligned affine transform.")

    finite = np.isfinite(scores)
    valid_count = int(np.count_nonzero(finite))
    anomaly_count = int(np.count_nonzero(finite & (scores >= threshold)))
    return {
        "threshold": threshold,
        "comparison": "greater_than_or_equal",
        "score_method": analysis["method"],
        "area_method": "projected_affine_pixel_area",
        "crs": crs.to_string(),
        "pixel_area_square_metres": pixel_area,
        "valid_pixel_count": valid_count,
        "anomalous_pixel_count": anomaly_count,
        "anomaly_coverage_fraction": anomaly_count / valid_count if valid_count else None,
        "anomalous_area": _area_units(anomaly_count * pixel_area),
        "valid_area": _area_units(valid_count * pixel_area),
    }


def preview_band(path: Path, band: int = 1, max_width: int = 512) -> Dict[str, Any]:
    with open_local_geotiff(path) as src:
        if src.crs is None or not src.transform.is_rectilinear:
            raise ValueError("A valid CRS and axis-aligned transform are required for map preview.")
        if band < 1 or band > src.count:
            raise ValueError(f"Band must be between 1 and {src.count}.")
        if max_width < 1 or max_width > 1024:
            raise ValueError("Preview max_width must be between 1 and 1024.")
        with WarpedVRT(src, crs="EPSG:4326", resampling=Resampling.bilinear) as warped:
            scale = min(1.0, max_width / max(warped.width, warped.height, 1))
            out_width = max(1, int(warped.width * scale))
            out_height = max(1, int(warped.height * scale))
            data = warped.read(band, out_shape=(out_height, out_width), masked=True)
            bounds = warped.bounds
        finite = np.ma.getdata(data).astype(np.float32)
        masked = np.ma.getmaskarray(data) | ~np.isfinite(finite)
        if np.any(~masked):
            values = finite[~masked]
            low, high = np.percentile(values, (2, 98))
            if high > low:
                scaled = np.clip((finite - low) / (high - low), 0, 1)
            else:
                scaled = np.zeros_like(finite)
        else:
            scaled = np.zeros_like(finite)
        rgba = np.zeros((out_height, out_width, 4), dtype=np.uint8)
        rgba[..., 0] = (scaled * 255).astype(np.uint8)
        rgba[..., 1] = (scaled * 255).astype(np.uint8)
        rgba[..., 2] = (scaled * 255).astype(np.uint8)
        rgba[..., 3] = np.where(masked, 0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
        return {
            "mime": "image/png",
            "png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "bounds": [bounds[0], bounds[1], bounds[2], bounds[3]],
            "band": band,
            "width": out_width,
            "height": out_height,
        }


def anomaly_preview(
    path: Path,
    max_width: int = 512,
    analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result = analysis or spectral_anomaly(path)
    if max_width < 1 or max_width > 1024:
        raise ValueError("Preview max_width must be between 1 and 1024.")
    if result["crs"] is None:
        raise ValueError("A valid CRS is required for anomaly map preview.")
    scores = result["scores"].astype(np.float32)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=scores.shape[0],
            width=scores.shape[1],
            count=1,
            dtype="float32",
            crs=result["crs"],
            transform=result["transform"],
            nodata=np.nan,
        ) as dataset:
            dataset.write(scores, 1)
        with memory_file.open() as source:
            with WarpedVRT(source, crs="EPSG:4326", resampling=Resampling.bilinear) as warped:
                scale = min(1.0, max_width / max(warped.width, warped.height, 1))
                width = max(1, int(warped.width * scale))
                height = max(1, int(warped.height * scale))
                data = warped.read(1, out_shape=(height, width), masked=True)
                bounds = warped.bounds
    score_values = np.ma.getdata(data).astype(np.float32)
    mask = np.ma.getmaskarray(data) | ~np.isfinite(score_values)
    normalized = np.where(mask, 0.0, np.clip(score_values, 0.0, 1.0))
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = (normalized * 255).astype(np.uint8)
    rgba[..., 1] = ((1.0 - np.abs(normalized - 0.5) * 2.0) * 180).astype(np.uint8)
    rgba[..., 2] = ((1.0 - normalized) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(mask, 0, 210).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    return {
        "mime": "image/png",
        "png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top],
        "width": width,
        "height": height,
        "legend": {"minimum": 0.0, "maximum": 1.0, "label": "Cosine dissimilarity"},
    }


def export_raster(path: Path, output_path: Path, band: Optional[int] = None) -> Dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open_local_geotiff(path) as src:
        indexes = [band] if band is not None else list(range(1, src.count + 1))
        if band is not None and (band < 1 or band > src.count):
            raise ValueError(f"Band must be between 1 and {src.count}.")
        profile = src.profile.copy()
        profile.update(count=len(indexes), compress="deflate")
        with open_local_geotiff(output_path, mode="w", **profile) as dst:
            column_step = min(256, src.width)
            max_samples = MAX_TILE_MEMORY_BYTES // np.dtype(src.dtypes[0]).itemsize
            row_step = max(1, min(256, max_samples // max(1, column_step * len(indexes))))
            for row in range(0, src.height, row_step):
                for col in range(0, src.width, column_step):
                    window = Window(
                        col,
                        row,
                        min(column_step, src.width - col),
                        min(row_step, src.height - row),
                    )
                    dst.write(src.read(indexes, window=window), window=window)
            dst.update_tags(1, source=path.name)
            dst.update_tags(provenance="Exported by TerraSpectra; scientific values preserved")
    return {"path": str(output_path), "band_count": len(indexes), "size_bytes": output_path.stat().st_size}


def export_anomaly_raster(path: Path, output_path: Path, reference_region: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    result = spectral_anomaly(path, reference_region)
    scores = result["scores"].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open_local_geotiff(
        output_path,
        mode="w",
        driver="GTiff",
        height=scores.shape[0],
        width=scores.shape[1],
        count=1,
        dtype="float32",
        crs=result["crs"],
        transform=result["transform"],
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(scores, 1)
        dst.update_tags(
            1,
            data_type="exploratory_anomaly_score",
            interpretation="Cosine dissimilarity complement; not disease detection",
            method=result["method"],
            provenance=f"TerraSpectra export derived from {path.name}",
        )
    return {
        "path": str(output_path),
        "band_count": 1,
        "size_bytes": output_path.stat().st_size,
    }
