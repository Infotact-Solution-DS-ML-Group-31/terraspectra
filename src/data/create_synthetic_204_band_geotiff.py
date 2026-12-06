"""Create a small 204-band synthetic GeoTIFF for software verification."""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin


def create_synthetic_204_band_geotiff(
    output_path: str = "data/mock/synthetic_204_band_geotiff.tif",
) -> Path:
    height, width, bands = 32, 32, 204
    rng = np.random.default_rng(204)
    y, x = np.indices((height, width))
    data = np.empty((bands, height, width), dtype=np.float32)
    band_axis = np.linspace(400.0, 1000.0, bands, dtype=np.float32)
    for band in range(bands):
        position = (band_axis[band] - 400.0) / 600.0
        data[band] = (
            0.25
            + 0.18 * np.exp(-((position - 0.25) / 0.12) ** 2)
            + 0.08 * np.sin(x / 5.0 + band / 19.0)
            + 0.04 * np.cos(y / 7.0)
            + rng.normal(0.0, 0.008, (height, width))
        )
    data[:, 0, 0] = -9999.0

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
        transform=from_origin(500000.0, 2000000.0, 10.0, 10.0),
        nodata=-9999.0,
        compress="deflate",
    ) as dst:
        dst.write(data)
        dst.update_tags(
            data_type="synthetic",
            description="Synthetic 204-band software verification fixture; wavelengths not calibrated",
            provenance="TerraSpectra deterministic fixture",
        )
        for band in range(1, bands + 1):
            dst.set_band_description(band, f"Synthetic band index {band}")
    return output


if __name__ == "__main__":
    print(create_synthetic_204_band_geotiff().resolve())
