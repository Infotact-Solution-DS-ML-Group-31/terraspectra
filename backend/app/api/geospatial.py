from contextlib import contextmanager
import json
from pathlib import Path
from typing import Annotated, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np
from rasterio.errors import RasterioError

from src.data.ingestion.adapters import registry
from src.data.ingestion.exceptions import IngestionError
from src.geospatial import (
    anomaly_preview,
    calculate_geometry_area,
    export_anomaly_raster,
    export_raster,
    generate_tiles,
    preview_band,
    spectral_anomaly,
    spectral_anomaly_area,
    validate_geojson,
    validate_raster,
)
from backend.app.config import PROJECT_ROOT
from backend.app.services.upload_service import UploadBusyError, upload_service


router = APIRouter(prefix="/geospatial", tags=["Geospatial"])
SYNTHETIC_RASTER = PROJECT_ROOT / "data" / "mock" / "synthetic_geotiff.tif"
SYNTHETIC_BOUNDARY = PROJECT_ROOT / "data" / "mock" / "synthetic_geotiff_boundary.geojson"


class TilesRequest(BaseModel):
    tile_height: int = Field(default=16, ge=1, le=1024)
    tile_width: int = Field(default=16, ge=1, le=1024)
    overlap: int = Field(default=0, ge=0, le=15)


class AnomalyRequest(BaseModel):
    reference_region: Optional[Dict[str, int]] = None


class AreaUnits(BaseModel):
    square_metres: float
    hectares: float
    acres: float


class AnomalyAreaResponse(BaseModel):
    raster_id: str
    provenance: Literal["synthetic", "uploaded"]
    threshold: float
    comparison: Literal["greater_than_or_equal"]
    score_method: str
    area_method: Literal["projected_affine_pixel_area"]
    crs: str
    pixel_area_square_metres: float
    valid_pixel_count: int
    anomalous_pixel_count: int
    anomaly_coverage_fraction: float | None
    anomalous_area: AreaUnits
    valid_area: AreaUnits


@contextmanager
def use_raster(raster_id: str):
    if raster_id == "synthetic-geotiff":
        if not SYNTHETIC_RASTER.is_file():
            raise HTTPException(status_code=404, detail={"error": "raster_missing", "message": "The raster fixture is unavailable."})
        yield SYNTHETIC_RASTER
        return
    not_found = {"error": "not_found", "message": "Raster was not found."}
    try:
        with upload_service.use_upload(raster_id) as record:
            if record is None or record["status"] != "validated":
                raise HTTPException(status_code=404, detail=not_found)
            try:
                path = upload_service.stored_upload_path(record)
                exists = path.is_file()
            except (OSError, ValueError):
                raise HTTPException(status_code=404, detail=not_found) from None
            if not exists:
                raise HTTPException(status_code=404, detail=not_found)
            if path.suffix not in (".tif", ".tiff"):
                raise HTTPException(status_code=415, detail={"error": "unsupported_format", "message": "The upload is not a GeoTIFF."})
            yield path
    except UploadBusyError:
        raise HTTPException(status_code=409, detail={
            "error": "upload_busy", "message": "Retry after the current upload operation finishes.",
        }) from None


def raster_path(raster_id: str):
    with use_raster(raster_id) as path:
        yield path


RasterPath = Annotated[Path, Depends(raster_path, scope="function")]


@router.get("/status")
def status():
    return {
        "operational": True,
        "disease_risk_mapping": "unavailable",
        "temporal_forecasting": "unavailable",
        "synthetic_fixture_available": SYNTHETIC_RASTER.is_file(),
    }


@router.get("/rasters")
def rasters():
    items = []
    if SYNTHETIC_RASTER.is_file():
        meta = registry.inspect_file(SYNTHETIC_RASTER)
        items.append({
            "raster_id": "synthetic-geotiff",
            "name": "Synthetic GIS demonstration",
            "provenance": "synthetic",
            "width": meta.georeferencing["width"],
            "height": meta.georeferencing["height"],
            "band_count": meta.spectral_band_count,
            "crs": meta.georeferencing["crs"],
        })
    for record in upload_service.list_validated_geotiff_uploads():
        try:
            with use_raster(record["upload_id"]) as path:
                validation = validate_raster(path)
        except (HTTPException, OSError, RasterioError):
            continue
        items.append({
            "raster_id": record["upload_id"],
            "name": record["original_filename"],
            "provenance": "uploaded",
            "width": validation["width"],
            "height": validation["height"],
            "band_count": validation["band_count"],
            "crs": validation["crs"],
        })
    return {"rasters": items}


@router.get("/rasters/{raster_id}/metadata")
def metadata(path: RasterPath):
    try:
        meta = registry.inspect_file(path)
    except (IngestionError, OSError, RasterioError):
        raise HTTPException(status_code=422, detail={
            "error": "metadata_failed", "message": "The raster metadata could not be read.",
        }) from None
    return meta.model_dump(exclude={"original_file_path"})


@router.get("/rasters/{raster_id}/preview")
def preview(path: RasterPath, band: int = 1, max_width: int = 512):
    try:
        validation = validate_raster(path)
        if not validation["valid"]:
            raise ValueError("Missing or invalid CRS/transform: geographic raster placement is unavailable.")
        if not validation["axis_aligned"]:
            raise ValueError("Rotated or skewed rasters are unsupported for rectangular map overlays.")
        return preview_band(path, band=band, max_width=max_width)
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={"error": "preview_failed", "message": "The raster could not be read."}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "preview_failed", "message": str(exc)})


@router.post("/rasters/{raster_id}/tiles")
def tiles(raster_id: str, request: TilesRequest, path: RasterPath):
    try:
        tiles_list = generate_tiles(path, request.tile_height, request.tile_width, request.overlap)
        return {"raster_id": raster_id, "tile_count": len(tiles_list), "tiles": tiles_list}
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={"error": "invalid_tiles", "message": "The raster could not be read."}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "invalid_tiles", "message": str(exc)})


@router.post("/rasters/{raster_id}/anomaly")
def anomaly(raster_id: str, request: AnomalyRequest, path: RasterPath):
    try:
        result = spectral_anomaly(path, request.reference_region)
        scores = result["scores"]
        finite = scores[np.isfinite(scores)]
        image = anomaly_preview(path, analysis=result)
        return {
            "raster_id": raster_id,
            "method": result["method"],
            "disclaimer": "Exploratory spectral differences only; not disease detections or risk probabilities.",
            "shape": list(scores.shape),
            "minimum": float(finite.min()) if finite.size else None,
            "maximum": float(finite.max()) if finite.size else None,
            "preview": image,
        }
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={"error": "anomaly_failed", "message": "The raster could not be read."}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "anomaly_failed", "message": str(exc)})


@router.get("/rasters/{raster_id}/anomaly-area", response_model=AnomalyAreaResponse)
def anomaly_area(raster_id: str, threshold: Annotated[float, Query(ge=0, le=1, allow_inf_nan=False)], path: RasterPath):
    try:
        result = spectral_anomaly_area(path, threshold)
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={
            "error": "anomaly_area_unavailable", "message": "The raster could not be read for anomaly-area calculation.",
        }) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "anomaly_area_unavailable", "message": str(exc)}) from None
    return {
        "raster_id": raster_id,
        "provenance": "synthetic" if raster_id == "synthetic-geotiff" else "uploaded",
        **result,
    }


@router.post("/geometry/validate")
def geometry_validate(geojson: Dict):
    return validate_geojson(geojson)


@router.get("/geometry/demo")
def demo_geometry():
    if not SYNTHETIC_BOUNDARY.is_file():
        raise HTTPException(status_code=404, detail={"error": "fixture_missing", "message": "Synthetic boundary fixture is unavailable."})
    return json.loads(SYNTHETIC_BOUNDARY.read_text(encoding="utf-8"))


@router.post("/geometry/area")
def geometry_area(geojson: Dict):
    try:
        return calculate_geometry_area(geojson)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "invalid_geometry", "message": str(exc)})


@router.post("/rasters/{raster_id}/export")
def export(raster_id: str, path: RasterPath, band: Optional[int] = None):
    output_dir = PROJECT_ROOT / "data" / "geospatial" / "generated"
    output_path = output_dir / f"{raster_id}_band_{band or 'all'}_{raster_id}.tif"
    try:
        result = export_raster(path, output_path, band)
        return {
            "raster_id": raster_id,
            "download_url": f"/api/geospatial/exports/{output_path.name}",
            "band_count": result["band_count"],
            "size_bytes": result["size_bytes"],
        }
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={"error": "export_failed", "message": "The raster export could not be completed."}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "export_failed", "message": str(exc)})


@router.post("/rasters/{raster_id}/export/anomaly")
def export_anomaly(raster_id: str, request: AnomalyRequest, path: RasterPath):
    output_dir = PROJECT_ROOT / "data" / "geospatial" / "generated"
    output_path = output_dir / f"{raster_id}_anomaly.tif"
    try:
        result = export_anomaly_raster(path, output_path, request.reference_region)
        return {
            "raster_id": raster_id,
            "download_url": f"/api/geospatial/exports/{output_path.name}",
            "band_count": result["band_count"],
            "size_bytes": result["size_bytes"],
        }
    except (OSError, RasterioError):
        raise HTTPException(status_code=422, detail={"error": "anomaly_export_failed", "message": "The anomaly export could not be completed."}) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "anomaly_export_failed", "message": str(exc)})


@router.get("/exports/{filename}")
def download_export(filename: str):
    if not filename or Path(filename).name != filename or not filename.endswith(".tif"):
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Export was not found."})
    export_dir = (PROJECT_ROOT / "data" / "geospatial" / "generated").resolve()
    path = (export_dir / filename).resolve()
    try:
        path.relative_to(export_dir)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Export was not found."}) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Export was not found."})
    return FileResponse(path, media_type="image/tiff", filename=filename)
