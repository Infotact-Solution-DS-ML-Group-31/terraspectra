# Phase F4.6 Raster Processing

## Supported Inputs

GeoTIFF `.tif` and `.tiff` files with 1 or more bands are supported. Rasterio arrays remain band-first internally. Public loaded cubes are converted to `(height, width, bands)`.

The adapter full-load limit is 256 MiB. Oversized rasters require windowed operations. Tiling is row-major and deterministic, with configurable overlap and bounded reads/accumulators.

## Tiling and Stitching

Tiles use source-pixel windows and retain their source row/column offsets, affine transform, CRS, bounds, dimensions, and band count. Stitching averages overlapping accumulated values. Edges are included in the final bounds.

## Export

Exports preserve CRS, transform, dimensions, nodata, dtype, and deflate compression. Provenance tags identify TerraSpectra export and the source raster name.

## Exploratory anomaly

For each valid pixel spectrum `x` and the component-wise median `r` of valid reference spectra:

`score = 1 - abs(dot(x, r) / (norm(x) * norm(r)))`

Scores are clipped to `[0, 1]`; nodata and non-finite spectra are masked. Zero-norm cases use a zero cosine similarity, so their score is 1. By default, the reference set includes all valid raster pixels; a bounded row/column reference region may be provided. Thus, it can include background and is not necessarily a healthy reference.

The absolute cosine makes the score invariant to spectrum sign: antiparallel signed spectra score as similar. Use is therefore limited to appropriately nonnegative measurements, or cases where sign invariance is scientifically intended. This is not spectral angle, a disease probability, a disease label, or infected acreage.

Anomaly exports retain the source CRS and affine transform, use NaN as the floating-point nodata value, and mark excluded pixels as nodata.
