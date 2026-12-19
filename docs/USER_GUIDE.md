# TerraSpectra User Guide

## Before using the dashboard

Start both local services as described in the [Installation Guide](INSTALLATION_GUIDE.md). The dashboard is at `http://127.0.0.1:5173`; the API health indicator should show **Backend healthy**. Views that read real cubes or saved analysis artifacts need those ignored files restored locally. A fresh clone provides no raw datasets.

This dashboard presents exploratory analysis, not validated disease predictions. Do not interpret spectra, PCA components, clusters, ROI contrasts, or anomaly scores as diagnoses or probabilities.

## Dashboard views

### Overview

Summarizes the project, local dataset availability, metadata, research phase status, and data-readiness limitations. Catalog counts describe metadata records. On a narrow screen, focus the Dataset Composition table region and use the arrow keys or scroll horizontally to reach every column.

### Dataset Explorer

Select a catalog image to inspect acquisition metadata and a false-color preview. The corresponding local cube, preview and metadata are prerequisites. The 2436, 2973 and 3079 images are separate *B. pseudocinerea* observations. Image 2436 has a verified wavelength axis. Images 2973 and 3079 use band indices. Changing cubes supersedes the prior request for acquisition metadata, spectral profiles or quality measurements.

### Spectral Analytics

Select a cube to inspect whole-cube mean/median band profiles and available distribution summaries. The horizontal axis is wavelength only where verified; otherwise it is a zero-based band index. These summaries are descriptive and depend on source calibration and masking.

### ROI Comparison

Shows three manually annotated image-3079 stem regions. Use the pairing buttons to compare the visible necrotic lesion, visually unaffected adjacent stem and preserved comparison stem. Each pairing shows its own divergence metrics and ranked bands. The regions are visual annotations with no laboratory-confirmed labels or validated segmentation ground truth.

### PCA Analysis

Displays saved, independent per-cube PCA results, explained variance, component loadings, and downsampled spatial scores. Select 2436 or 3079 where artifacts are available. 2973 is unavailable because there is no appropriate saved ROI mask. PCA is unsupervised; components are not disease classes, and independently fitted components are not directly comparable between cubes.

### Exploratory Clustering

Shows saved standardized K-Means profiles and spatial cluster maps for available cubes, with supported `k` values from 2 through 5. Cluster IDs are mathematical group labels, not pathogen or health classes. Spatial autocorrelation and within-cube structure do not demonstrate generalization to other plants.

### Quality & Reports

Select a local cube to view counts of NaN/Inf values, values above 1, affected bands, and warnings. Values are not silently clipped; a value above 1 is not automatically treated as an error or calibrated reflectance. The reports panel opens available analysis reports.

### Dataset Upload

Use Dataset Upload for `.npz`, `.mat`, `.h5` or `.hdf5` files and GIS Dashboard for `.tif` or `.tiff` rasters. Uploads receive a server-generated ID. Metadata access triggers validation. Temporary uploads have size and quota limits and a 24-hour retention policy. The workflow reports file metadata and leaves dataset cataloging and label assignment to separate processes.

### Model Explorer

Lists the registry entries, exploratory VINIoT mean-spectrum evaluations, and artifact and eligibility status. The registry contains zero publicly eligible models.

### Disease Prediction

Public disease inference is disabled. With restricted VINIoT replay explicitly enabled on the backend, choose a verified fitted model and a saved training specimen, acknowledge the research-only scope, and run the replay. [Restricted replay setup](INSTALLATION_GUIDE.md#f611-experimental-replay-and-verification)

### Spatial Intelligence

Open **Spatial Intelligence** or `/#spatial-intelligence` to compare the three synthetic spatial models and the majority baseline. Select a model for its confusion matrix and training history. Switch the 4 × 4 patch map between classes and stress scores, and inspect a patch with focus or selection. The map uses scene-relative coordinates. [Spatial view record](phase_f7_6_spatial_frontend_integration.md)

### Temporal Intelligence

Open **Temporal Intelligence** or `/#temporal-intelligence`. Use the timeline slider, arrow keys or previous and next buttons to select a historical simulation day. The view shows the generated mask, pixel counts, scene coverage and 204-band spectra. Scroll to the day-28 projection and evaluate the 7-, 14- and 21-day horizons against persistence and the held-out observations. The projected value represents a simulated stress fraction. [Temporal and GIS guide](phase_f7_9_temporal_frontend_gis_integration.md)

### GIS Dashboard

Open GIS Dashboard or `/#gis-dashboard` for GeoTIFF preview and metadata, an optional GeoJSON boundary and the exploratory anomaly overlay. The **Spectral anomaly area** panel reports counts and planar area on the selected supported projected grid. If a raster is busy when you delete it, wait for the current operation to finish and retry. The upload remains selected and available after the conflict.

## Synthetic GIS demonstration workflow

1. From the repository root, run:
   ```powershell
   & .\.venv\Scripts\python.exe src\data\create_synthetic_geotiff.py
   ```
2. Start the backend and frontend using the [Installation Guide](INSTALLATION_GUIDE.md).
3. Open **GIS Dashboard**. The generated synthetic raster appears as **Synthetic GIS demonstration**.
4. Inspect the declared CRS (EPSG:32643), 64×64 dimensions, eight bands, and nodata value (-9999).
5. Change **Band** and observe the preview update.
6. Adjust **Raster opacity**.
7. Choose **Load synthetic boundary**; toggle boundary visibility and inspect the polygon area panel. Area is the synthetic polygon's geometric area, not diseased acreage.
8. Choose **Run exploratory anomaly** to calculate `1 - abs(cosine_similarity)` against the component-wise median valid reference. Scores are not disease evidence or probabilities.
9. **Export selected band** and, after anomaly analysis, **Export anomaly score GeoTIFF**. The application requests a backend-generated file and download.

F8.5 exercised upload, sliders, synthetic boundary placement, anomaly and threshold controls, and both browser downloads. Rasterio reopened the downloaded files and verified their pixels, CRS, transform and nodata. [Browser verification](phase_f8_5_end_to_end_browser_verification.md)
