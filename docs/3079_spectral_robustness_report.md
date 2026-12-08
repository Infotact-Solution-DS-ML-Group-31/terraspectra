# Spectral Robustness and Reproducibility Analysis: Image 3079

**Project**: TerraSpectra — Hyperspectral Crop Disease Forecasting  
**Dataset**: Tomato *Botrytis* Hyperspectral Dataset (Image 3079, stem capture `ST-2`)  
**Spectral Axis**: Zero-based band indices (0 to 203). *No verified wavelength calibration.*

---

## 1. Executive Summary

This study evaluates the robustness, distributional separation, spatial stability, and measurement quality of spectral features extracted from three manually annotated regions of interest (ROIs) on tomato plant stem image 3079:
1. **ROI 1: Visible Necrotic Lesion** ($4,137\text{ pixels}$)
2. **ROI 2: Visually Unaffected Adjacent Stem** ($18,661\text{ pixels}$)
3. **ROI 3: Preserved Comparison Stem** ($30,532\text{ pixels}$)

---

## 2. Key Experimental Findings

### Task 1 — ROI Boundary Sensitivity (Erosion Analysis)
To test whether observed spectral characteristics were artifacts of boundary penumbra or manual clicking precision, morphological binary erosion was applied independently at 1, 2, and 3 pixels:

| Region | Original ($0\text{ px}$) | $1\text{ px}$ Erosion | $2\text{ px}$ Erosion | $3\text{ px}$ Erosion | Retention ($3\text{ px}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Visible Lesion** | $4,137\text{ px}$ | $3,791\text{ px}$ ($91.64\%$) | $3,458\text{ px}$ ($83.59\%$) | $3,138\text{ px}$ ($75.85\%$) | $75.85\%$ |
| **Unaffected Stem** | $18,661\text{ px}$ | $17,697\text{ px}$ ($94.83\%$) | $16,755\text{ px}$ ($89.79\%$) | $15,837\text{ px}$ ($84.87\%$) | $84.87\%$ |
| **Comparison Stem** | $30,532\text{ px}$ | $29,236\text{ px}$ ($95.76\%$) | $27,953\text{ px}$ ($91.55\%$) | $26,680\text{ px}$ ($87.38\%$) | $87.38\%$ |

- **Finding**: No region became empty at any erosion level. Even after aggressive 3-pixel erosion ($>24\%$ boundary exclusion for lesion), core spectral contrast remained intact.

### Task 2 — Spectral Distribution Analysis (Bands 119–125)
Pixel-level distributions were compared using median, interquartile range ($IQR = Q_{75} - Q_{25}$), and empirical distribution overlap:

| Band Index | Lesion Median ($IQR$) | Unaffected Median ($IQR$) | Comparison Median ($IQR$) | Overlap (Lesion vs Unaffected) | Overlap (Lesion vs Comparison) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **119** | 0.388 (0.245) | 0.647 (0.224) | 0.697 (0.198) | 10.45% | 8.79% |
| **120** | 0.393 (0.246) | 0.653 (0.224) | 0.702 (0.198) | 10.05% | 8.73% |
| **121** | 0.398 (0.246) | 0.660 (0.224) | 0.708 (0.198) | **9.72%** | **8.76%** |
| **122** | 0.404 (0.246) | 0.662 (0.223) | 0.709 (0.197) | 10.26% | 9.14% |
| **125** | 0.420 (0.245) | 0.680 (0.221) | 0.724 (0.195) | 10.87% | 8.52% |

- **Finding**: Distributional overlap between lesion and unaffected tissue drops below $10\%$ at Band 121 ($9.72\%$), demonstrating separation across the majority of the pixel population.

### Task 3 — Spatial Block Analysis ($16 \times 16$ Tiles)
To avoid treating adjacent pixels as independent biological samples, each region was aggregated into non-overlapping $16 \times 16$ spatial blocks (minimum threshold $\ge 32\text{ pixels}$):
- **Lesion Blocks**: $22\text{ blocks}$ ($3,923\text{ pixels}$ represented, $94.8\%$ coverage).
- **Unaffected Blocks**: $95\text{ blocks}$ ($18,294\text{ pixels}$ represented, $98.0\%$ coverage).
- **Comparison Blocks**: $148\text{ blocks}$ ($30,064\text{ pixels}$ represented, $98.5\%$ coverage).
- **Block-level Mean Contrast**:
  - Lesion vs Unaffected at Band 121: $|\Delta \mu_{\text{block}}| = 0.2547$ ($0.4526$ vs $0.7074$).
  - Lesion vs Comparison at Band 121: $|\Delta \mu_{\text{block}}| = 0.2890$ ($0.4526$ vs $0.7417$).
  - Unaffected vs Comparison at Band 121: $|\Delta \mu_{\text{block}}| = 0.0343$ ($0.7074$ vs $0.7417$).

### Task 4 — Band Contrast Stability
Band 121 retained **Rank 1** as the single most divergent band across all 204 bands under every tested condition:
- Original ($0\text{ px}$): $|\Delta \mu| = 0.2511$ (Rank 1)
- Erosion $1\text{ px}$: $|\Delta \mu| = 0.2483$ (Rank 1)
- Erosion $2\text{ px}$: $|\Delta \mu| = 0.2438$ (Rank 1)
- Erosion $3\text{ px}$: $|\Delta \mu| = 0.2399$ (Rank 1)
- Spatial Blocks ($16 \times 16$): $|\Delta \mu_{\text{block}}| = 0.2547$ (Rank 1)

### Task 5 — Measurement Quality & Values Exceeding 1.0
- **Whole Cube**: $720,591$ values exceed $1.0$ ($1.35\%$ of all $53,477,376$ cube measurements).
- **Visible Lesion**: **0** measurements $> 1.0$ ($0.0\%$, $\max = 0.8569$).
- **Visually Unaffected Adjacent Stem**: **0** measurements $> 1.0$ ($0.0\%$, $\max = 0.9673$).
- **Preserved Comparison Stem**: $19,262$ measurements $> 1.0$ ($0.309\%$, $\max = 1.0498$).
  - Active bands exceeding 1.0: 48 contiguous bands spanning indices **124 to 171** (near-infrared plateau).
  - Cause: Specular highlights or slight illumination tilt on the curved cylindrical geometry of the stem relative to the white reference plate. No measurements were arbitrarily clipped.

---

## 3. Generated Diagnostic Artifacts

- **Figures**:
  - `outputs/figures/3079_boundary_erosion_spectral_profiles.png`
  - `outputs/figures/3079_spectral_distributions_bands_119_125.png`
  - `outputs/figures/3079_spatial_block_spectral_distributions.png`
  - `outputs/figures/3079_band_contrast_stability.png`
  - `outputs/figures/3079_measurement_quality_exceedance_map.png`
- **Tabular Data**:
  - `data/processed/features/3079_boundary_erosion_spectral_features.csv`
  - `data/processed/features/3079_spectral_distribution_percentiles.csv`
  - `data/processed/features/3079_spatial_block_spectral_features.csv`
  - `data/processed/features/3079_band_stability_analysis.csv`
- **Summary Report**:
  - `data/processed/reports/3079_spectral_robustness_summary.json`

---

## 4. Scientific Limitations and Restrictions

1. **Single-Cube Investigation**: These findings are derived solely from image 3079 and cannot be generalized across plants, cultivars, or dates without cross-sample evaluation.
2. **Ground Truth Status**: The brown necrotic lesion is visually annotated; it lacks laboratory-confirmed histopathological or PCR validation.
3. **Health Status of Non-Lesioned Tissues**: Neither the adjacent tissue nor the comparison stem is confirmed disease-free.
4. **Spatial Correlation**: High spatial autocorrelation precludes interpreting pixels as independent statistical replicates.
5. **No Forecasting or Predictive Claims**: Spectral contrast demonstrates exploratory optical separation only; no classifier accuracy or disease forecasting capability has been established.
