# TerraSpectra Final 5-7 Minute Demonstration

## Startup

Terminal 1:
```powershell
Set-Location "<repo-root>"
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:
```powershell
Set-Location "<repo-root>/frontend"
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173` and `http://127.0.0.1:8000/docs`.

## Demonstration sequence

1. **Overview (30 seconds):** show branding, 904 metadata records, 49 plants, 3 local cubes and 204 bands.
2. **Dataset Explorer (30 seconds):** show cubes 2436, 2973 and 3079 and the limitation that cube 2436 alone has verified wavelengths.
3. **Spectral Analytics (45 seconds):** show cube 2436's calibrated wavelength axis; explicitly say values are not laboratory-calibrated reflectance.
4. **ROI Comparison (45 seconds):** show cube 3079 with 4,137 lesion pixels, 18,661 adjacent stem pixels and 30,532 comparison stem pixels. Explain that these are visual annotations, not confirmed healthy or diseased ground truth.
5. **PCA and Clustering (45 seconds):** describe the plots as exploratory unsupervised evidence, not disease classes or accuracy.
6. **Model Explorer and Prediction (30 seconds):** show available architectures and the intentionally unavailable prediction state.
7. **Dataset Upload (30 seconds):** upload `data/mock/synthetic_hyperspectral.h5`; show 128x128x64 dimensions and synthetic calibration status.
8. **GIS and Anomaly (60 seconds):** load the synthetic raster and boundary; show EPSG:32643, 291,833.42 m² / 29.183342 ha / 72.113608 acres, then run the anomaly. State that the 0.0001–0.1288 range is cosine dissimilarity, not disease probability.
9. **API and Reproducibility (30 seconds):** show Swagger and testing evidence. Do not claim a three-week forecasting workflow.

## Backup plan

If live services fail, use `docs/screenshots/01_overview.png` through `14_api_documentation.png` and explain actual limitations from `docs/screenshots/README.md`.

## Expected technical questions

- **Why no prediction?** No eligible real disease model, incomplete public inference integration and insufficient class-diverse biological data.
- **Are the GIS values real?** No. The GeoTIFF and boundary are synthetic software-demonstration fixtures.
- **Are clustering labels disease classes?** No. They are exploratory unsupervised groups.
- **Can the system forecast disease?** No. Historical progression timelines, disease segmentation and three-week forecasting are not implemented.
- **Does the system estimate field disease risk?** No. Five-acre disease-risk assessment is unsupported.
- **Has supervised disease classification been validated?** No. No real supervised disease-classification evaluation or eligible real model is available.
- **Is PCA a validated result?** It is a saved descriptive analysis, not a predictive or clinical validation.

## Stop

Stop the frontend and backend with Ctrl+C after the demonstration.
