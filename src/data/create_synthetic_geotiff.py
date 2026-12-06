"""Create a clearly labelled deterministic GeoTIFF GIS demonstration fixture."""

from pathlib import Path
import json

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin


def create_synthetic_geotiff(
    output_path: str = "data/mock/synthetic_geotiff.tif",
    geometry_path: str = "data/mock/synthetic_geotiff_boundary.geojson",
) -> None:
    height, width, bands = 64, 64, 8
    rng = np.random.default_rng(42)
    y, x = np.indices((height, width))
    data = np.zeros((bands, height, width), dtype=np.float32)
    for band in range(bands):
        phase = band / max(bands - 1, 1)
        data[band] = (
            0.35
            + 0.20 * np.sin((x + 1.5 * band) / 8.0)
            + 0.10 * np.cos((y + band) / 11.0)
            + 0.05 * phase
            + rng.normal(0, 0.015, (height, width))
        )
    data[:, 0:2, 0:2] = -9999

    transform = from_origin(500000.0, 2000000.0, 10.0, 10.0)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype="float32",
        crs="EPSG:32643",
        transform=transform,
        nodata=-9999.0,
        compress="deflate",
    ) as dst:
        dst.write(data)
        dst.update_tags(
            data_type="synthetic",
            description="Deterministic GIS mechanics demonstration; not real agricultural observations",
            provenance="TerraSpectra synthetic fixture",
            calibration_status="not_hyperspectral; no wavelength calibration",
        )
        for band in range(1, bands + 1):
            dst.set_band_description(band, f"Synthetic spectral band {band}")

    to_lonlat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    boundary_corners = [
        to_lonlat.transform(500050.0, 1999950.0),
        to_lonlat.transform(500590.0, 1999950.0),
        to_lonlat.transform(500590.0, 1999410.0),
        to_lonlat.transform(500050.0, 1999410.0),
    ]
    boundary = {
        "type": "Feature",
        "properties": {
            "id": "synthetic-demo-field",
            "name": "Synthetic demonstration boundary",
            "provenance": "synthetic",
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                list(boundary_corners[0]),
                list(boundary_corners[1]),
                list(boundary_corners[2]),
                list(boundary_corners[3]),
                list(boundary_corners[0]),
            ]],
        },
    }
    geometry_output = Path(geometry_path)
    geometry_output.parent.mkdir(parents=True, exist_ok=True)
    geometry_output.write_text(json.dumps(boundary, indent=2), encoding="utf-8")
    print(f"Created synthetic GeoTIFF: {output.resolve()} (64x64, 8 bands, EPSG:32643)")
    print(f"Created synthetic GeoJSON: {geometry_output.resolve()}")


if __name__ == "__main__":
    create_synthetic_geotiff()
