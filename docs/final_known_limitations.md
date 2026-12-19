# Final Known Limitations

- VINIoT original labels and exploratory grouped evaluation are available; verified diagnostic labels and publicly eligible models remain unavailable. The registry reports zero publicly eligible models and the prediction route returns HTTP 503.
- Public eligibility remains disabled. The separate VINIoT workflow replayed saved training specimens with opt-in. The final fitted artifacts lack independent validation on new specimens.
- Real spatial disease classification, validated disease segmentation, and verified three-week forecasting accuracy remain unavailable. F7 spatial classifiers predict synthetic patch classes. The timeline visualizes procedural stress masks, and the temporal model projects a single synthetic scene fraction per horizon.
- The synthetic 8-band and 204-band GeoTIFFs are software verification fixtures only; they are demonstration data, not real agricultural observations.
- F8.5 verified synthetic raster/boundary placement at demonstration scope, responsive priority views, and Chrome download completion. Rasterio verified the downloaded band and anomaly files. Hardware-specific rendering and screen-reader narration were outside that browser audit. [Browser verification](phase_f8_5_end_to_end_browser_verification.md)
- The supported deployment is a loopback backend with one worker. Upload records and read/delete coordination are process-local. Per-user authorization, durable storage ownership, production hosting, and current dependency vulnerability coverage remain open. [Security and dependency audit](phase_f8_4_security_reproducibility_audit.md)
- The GIS route retains a Vite size advisory. Deck.gl loads on demand when the GIS view is opened.
- Missing-CRS and rotated/skewed rasters are rejected for geographic overlay placement rather than mapped with an incorrect rectangular overlay.
- Anomaly score is `1 - abs(cosine_similarity)` against the component-wise median valid reference spectrum. Scores are in `[0,1]`; nodata/non-finite pixels are excluded; zero-norm spectra score 1; absolute-value scoring is sign-invariant and has limitations for signed measurements. It is not spectral angle, disease probability, or disease evidence.
- Thresholded anomaly area describes spectral differences in the source raster's supported projected grid. The result has no projection-distortion correction and provides no real disease-risk acreage estimate. The unreferenced synthetic spatial and temporal scenes support scene-relative coverage only.
- Tiling and stitching use bounded in-memory accumulators (512 MiB) and tile reads (64 MiB); larger operations are rejected.


## F6.11 update

F6.11 introduced nine fitted models for restricted training-specimen replay. Independent final-weight validation, biological identity, wavelength mapping, calibration and units remain unverified. Public inference stays disabled. [VINIoT integration](phase_f6_11_neural_inference_integration.md) · [Final release verification](phase_f8_6_final_release_verification.md)
