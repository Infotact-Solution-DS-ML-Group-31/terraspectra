# Final Known Limitations

- VINIoT original labels and exploratory grouped evaluation are available; verified diagnostic labels and publicly eligible models remain unavailable. The registry reports zero publicly eligible models and the prediction route returns HTTP 503.
- The deep-learning inference helper computed logits/probabilities in an isolated test using a trusted-checksum synthetic checkpoint marked `trained_not_validated`; that test artifact is not registered or publicly eligible. The classical offline prediction pipeline has no registry-to-public-route integration. No end-to-end real disease inference or public result serialization is implemented.
- Disease segmentation is not implemented. Temporal forecasting is not implemented. Five-acre disease-risk assessment is unsupported without real spatial disease labels and an eligible validated model.
- The synthetic 8-band and 204-band GeoTIFFs are software verification fixtures only; they are demonstration data, not real agricultural observations.
- Automated browser checks covered the primary analytics views, prediction-unavailable state, GIS raster file selection/upload, band/opacity controls, synthetic boundary/area panel, and anomaly overlay. Console errors were not observed. Pan/zoom gestures were sent, but visual raster/boundary placement was not conclusively verified.
- The browser harness did not expose a Download object or confirm a client-saved file, although the backend logged HTTP 200 for the download request. Rasterio verified the exports: selected-band export was EPSG:32643, 64x64, one band, transform `(10, 0, 500000, 0, -10, 2000000)`, and nodata `-9999`; anomaly export retained the same CRS/transform/dimensions, had one band and NaN nodata, and preserved four masked pixels.
- The integrated browser did not honor a reduced viewport size; responsive layout at a smaller viewport remains a manual check. Browser download completion also remains a manual check.
- Missing-CRS and rotated/skewed rasters are rejected for geographic overlay placement rather than mapped with an incorrect rectangular overlay.
- Anomaly score is `1 - abs(cosine_similarity)` against the component-wise median valid reference spectrum. Scores are in `[0,1]`; nodata/non-finite pixels are excluded; zero-norm spectra score 1; absolute-value scoring is sign-invariant and has limitations for signed measurements. It is not spectral angle, disease probability, or disease evidence.
- Real raster uploads are not disease-labelled merely by possessing geographic coordinates.
- Tiling and stitching use bounded in-memory accumulators (512 MiB) and tile reads (64 MiB); larger operations are rejected.


## F6.11 update

Nine fitted models execute restricted training-specimen replay. Independent final-weight validation, biological identity, wavelength mapping, calibration and units remain unverified. No spatial segmentation, three-week forecast or five-acre disease-risk estimate. See [integration](phase_f6_11_neural_inference_integration.md). Symbolic-link test skipped on Windows; final isolated snapshot pending.
