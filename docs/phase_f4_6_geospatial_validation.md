# Phase F4.6 Geospatial Validation

GeoTIFF validation verifies the CRS, affine transform, finite bounds, dimensions, resolution, nodata value, and transform orientation. Processing opens local `.tif`/`.tiff` paths with the GTiff driver only; URL and GDAL `/vsi` paths are rejected. Missing CRS or singular transforms prevent map placement and acreage calculations. Rotated rasters are rejected by the current map preview.

GeoJSON validation accepts Polygon, MultiPolygon, Feature, and FeatureCollection interchange structures. Coordinates follow longitude/latitude order, must be finite and within WGS84 ranges, geometrically valid, and under the configured coordinate/feature limits.

Geometry area calculations use an equal-area projected CRS after validating the geometry. Pixel acreage is only valid for an axis-aligned projected CRS with verified linear units. A nodata-only or unreferenced region is not reported as disease acreage.
