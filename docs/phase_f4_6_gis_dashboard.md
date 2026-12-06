# Phase F4.6 GIS Dashboard

The GIS Dashboard uses Deck.gl with BitmapLayer and GeoJsonLayer for raster previews and polygon boundaries. It provides raster upload/selection, metadata, band selection, raster opacity, a boundary upload or deterministic synthetic boundary, geometry area values, exploratory anomaly overlay, and selected-band export.

The preview is a bounded PNG reprojected to EPSG:4326 through Rasterio's WarpedVRT, with percentile scaling and nodata transparency. For an unreferenced or rotated raster, the dashboard rejects geographic placement. The interface identifies anomalies as exploratory and repeats disease-classification and temporal-forecast limitations.

The map uses Deck.gl's interactive controller without requiring a paid basemap service. Coordinate readout and map styling are raster-only if no basemap is configured.

Map providers require no embedded credentials. External basemap availability is optional; raster preview rendering can operate locally.
