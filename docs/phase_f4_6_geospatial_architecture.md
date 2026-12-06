# Phase F4.6 Geospatial Architecture

TerraSpectra uses Rasterio for disk-backed GeoTIFF I/O, PyProj for coordinate transformation, and Shapely for GeoJSON geometry validation and area operations. Raster metadata is exposed through the existing standardized ingestion registry.

## Components

- `src/data/ingestion/adapters.py`: functional GeoTIFF adapter.
- `src/geospatial.py`: validation, tiling, stitching, anomaly, preview, and export utilities.
- `backend/app/api/geospatial.py`: bounded geospatial FastAPI routes.
- `frontend/src/views/GisDashboardView.tsx`: Deck.gl GIS dashboard view.

## Provenance

The only repository raster fixture is `data/mock/synthetic_geotiff.tif`. It is deterministic and synthetic. It is labelled as demonstration data and has no relationship to a farm or outbreak. Existing greenhouse Botrytis, Alternaria, and Zenodo cubes remain image-space scientific data and are never assigned geographic coordinates.
