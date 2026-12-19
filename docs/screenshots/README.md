# TerraSpectra Application Screenshot Inventory

These screenshots are actual browser captures of the running application. Most were captured at 843x474; `02_dataset_explorer.png` and `14_api_documentation.png` were recaptured at 1400x900, and `07_quality_reports.png` at 1920x1080 during F5.4.1. The Dataset Explorer image is intentionally scrolled to show cube dimensions and the beginning of its acquisition metadata table. The Swagger image shows several endpoint groups in a scrolled viewport rather than the complete API catalog.

| Filename | Application view | Input | Demonstrated functionality | Interpretation and limitations |
|---|---|---|---|---|
| `01_overview.png` | Overview | Local metadata and three real cubes | Branding, navigation, statistics, project status | Real metadata; platform limitations remain visible |
| `02_dataset_explorer.png` | Dataset Explorer (scrolled) | Local tomato hyperspectral cube 2436 | 512x512 pixels, 204 bands, float16, and acquisition metadata (pathogen, replicate, sample, and plant part) | Metadata table continues below the captured viewport; no laboratory disease ground truth added |
| `03_spectral_analytics.png` | Spectral Analytics | Real cube 2436 | Mean/median spectral profile with verified 397–1004 nm labels | Cube 2436 values are not laboratory-calibrated reflectance |
| `04_roi_comparison.png` | ROI Comparison | Real cube 3079 | Three lesion-region profiles and pairwise divergence | Visually annotated regions only; not healthy or infected ground truth |
| `05_pca_analysis.png` | PCA Analysis | Real cube 2436 | PCA variance and spatial scores | Exploratory analysis for cube 2436; no disease classification |
| `06_exploratory_clustering.png` | Exploratory Clustering | Real hyperspectral cube | Clustering metrics and summary | Metrics shown, but not the complete spatial cluster visualization; clusters are not disease classes |
| `07_quality_reports.png` | Quality & Reports (scrolled) | Local quality findings | Exceedance warning, scientific caveat, and populated analytical report cards | Recaptured during F5.4.1; reproduces existing validation evidence |
| `08_dataset_upload.png` | Dataset Upload | `data/mock/synthetic_hyperspectral.h5` | HDF5 upload, dimensions 128x128x64, validation | Clearly marked synthetic; 64 simulated bands |
| `09_model_explorer.png` | Model Explorer | Registered implementations | Classical model cards | Shows classical model cards; deep-learning model cards are not visible in this capture; no eligible real disease model |
| `10_prediction_availability.png` | Disease Prediction | Model registry | Explicit unavailable prediction state | Eligibility protection, not a functioning predictor |
| `11_gis_raster.png` | GIS Raster | `data/mock/synthetic_geotiff.tif` | CRS, dimensions, 8 bands, nodata and opacity | Synthetic geospatial fixture |
| `12_gis_boundary_area.png` | GIS Boundary and Area | Synthetic GeoJSON boundary | Boundary and area results | 291,833.42 m²; 29.183342 ha; 72.113608 acres |
| `13_gis_anomaly.png` | GIS Anomaly | Synthetic raster | Numerical anomaly scores and 0.0001–0.1288 range | Shows numerical scores, not a fully visible anomaly map; cosine dissimilarity only, not disease probability |
| `14_api_documentation.png` | API Documentation (scrolled) | FastAPI running at port 8000 | Spectral Analytics, ROI Analysis, Scientific Reports, and PCA Analytics endpoint groups | Viewport shows several groups, not the complete API catalog; live API, not an external network service |

## Captured dimensions

| Filename | Width | Height | Size |
|---|---:|---:|---:|
| `01_overview.png` | 843 | 474 | 50,701 bytes |
| `02_dataset_explorer.png` | 1400 | 900 | 74,654 bytes |
| `03_spectral_analytics.png` | 843 | 474 | 52,066 bytes |
| `04_roi_comparison.png` | 843 | 474 | 56,439 bytes |
| `05_pca_analysis.png` | 843 | 474 | 38,528 bytes |
| `06_exploratory_clustering.png` | 843 | 474 | 57,209 bytes |
| `07_quality_reports.png` | 1920 | 1080 | 67,278 bytes |
| `08_dataset_upload.png` | 843 | 474 | 41,373 bytes |
| `09_model_explorer.png` | 843 | 474 | 50,179 bytes |
| `10_prediction_availability.png` | 843 | 474 | 36,162 bytes |
| `11_gis_raster.png` | 843 | 474 | 35,613 bytes |
| `12_gis_boundary_area.png` | 843 | 474 | 34,561 bytes |
| `13_gis_anomaly.png` | 843 | 474 | 36,504 bytes |
| `14_api_documentation.png` | 1400 | 900 | 25,053 bytes |

No screenshot contains fabricated disease predictions or edited analytical results.


## F6.11 evidence inventory

Local `outputs/` contains `verification_spectral_mlp_evaluation.png`, `verification_spectral_mlp_seed123.png`, `verification_spectral_cnn1d_evaluation.png`, `verification_spectral_cnn1d_seed2026.png`, `verification_neural_classical_compatibility.png`, `verification_neural_mlp_prediction.png`, `verification_neural_cnn1d_prediction.png`, `verification_neural_compatibility_lr.png`, `verification_neural_compatibility_svm.png`, `verification_neural_compatibility_dummy.png`, `verification_neural_prediction_provenance.png`, and `verification_neural_prediction_disabled.png`. Presence and nonzero sizes were reported; visual content has not been independently reviewed. These are proposed evidence, not proof of every interaction. Historical screenshots above remain historical.

## Reviewed F7 captures

F7.10 visually inspected and decoded the six spatial, six temporal and one GIS anomaly-area capture in `outputs/`. All measure 1440 × 1040. The spatial and temporal captures display their synthetic experiment limitations. The GIS capture labels the synthetic raster-derived area and states that it describes spectral anomalies. The images show no visible credentials, secrets, or personal information. [Exact filenames, sizes and review results](../phase_f7_10_integrated_verification.md#artifact-and-screenshot-inventory)

## Reviewed F8 captures

The F8 inventory comprises two Overview table checks from F8.3 and eight production browser captures from F8.5. The spatial/temporal shots show synthetic notices. The GIS shot shows the disposable test raster and exploratory overlay. The VINIoT shot identifies a saved research specimen and displays the uncalibrated-probability and training-specimen notices.

| Capture | Resolution | Scope |
| --- | --- | --- |
| [Overview 320](../../outputs/verification_overview_responsive_320.png) | 320 × 820 | Focused table scrolled right |
| [Overview 390](../../outputs/verification_overview_responsive_390.png) | 390 × 820 | Focused table at left |
| [Overview](../../outputs/verification_final_overview.png) | 1440 × 900 | Data summary and all table columns |
| [Model Explorer](../../outputs/verification_final_model_explorer.png) | 1440 × 900 | Nested evaluation record and public eligibility |
| [VINIoT replay](../../outputs/verification_final_experimental_prediction.png) | 1440 × 900 | Restricted MLP saved-specimen replay |
| [GIS Dashboard](../../outputs/verification_final_gis_dashboard.png) | 1440 × 900 | Raster, boundary, overlay and anomaly controls |
| [Spatial Intelligence](../../outputs/verification_final_spatial_intelligence.png) | 1440 × 900 | Generated experiment, partition counts and model comparison |
| [Temporal Intelligence](../../outputs/verification_final_temporal_intelligence.png) | 1440 × 900 | Day-28 origin, scalar projection and held-out errors |
| [Mobile Overview](../../outputs/verification_final_mobile_overview.png) | 320 × 820 | Scrollable right columns |
| [Mobile Temporal Intelligence](../../outputs/verification_final_mobile_temporal.png) | 390 × 820 | Sticky notice, timeline and historical mask |

[F8.5 browser verification](../phase_f8_5_end_to_end_browser_verification.md#screenshot-inventory) · [F8.6 release review](../phase_f8_6_final_release_verification.md)
