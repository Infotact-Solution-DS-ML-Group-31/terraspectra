# Dataset Suitability and Machine Learning Feasibility Assessment

- **Project**: TerraSpectra: Hyperspectral Crop Disease Forecasting
- **Dataset Analyzed**: Tomato *Botrytis* Hyperspectral Dataset (Specim IQ)
- **Document Type**: Scientific Architecture & Feasibility Report (Phase C)
- **Status**: Completed Assessment — No Models Trained

---

## 1. Executive Summary

This assessment provides a rigorous audit of the experimental dataset associated with the TerraSpectra project. While the metadata catalog contains **904 hyperspectral image records**, exactly **3 hyperspectral cubes (only 2436 has verified wavelength metadata)** (`2436.npz`, `2973.npz`, `3079.npz`) are present in the local workspace, and **100% of the available cubes belong to a single pathogen class** (*Botrytis pseudocinerea*).

Crucially, the 904 image observations in the experiment are derived from only **49 unique biological plants** tracked across repeated dates (averaging 18.4 images per plant). A naive image-level random train/test split suffers from **100.0% data leakage**, where virtually all test plants are already represented in the training set. Furthermore, longitudinal trials lasted between 12 and 27 days total, rendering proposed claims of "three-week epidemic forecasting" scientifically unsupported.

---

## 2. Dataset Inventory

- **Total Metadata Records**: 904
- **Unique Image IDs**: 904 (No duplicate IDs; sequential indexing 2325 to 3228)
- **Duplicate Metadata Records**: 0
- **Locally Available Hyperspectral Cubes**: 3
- **Missing Hyperspectral Cubes**: 901 (full capture files reside on remote repository)
- **Spectral Bands**: 204 bands per cube (array shape: $512 \times 512 \times 204$, `float16` storage)
- **Missing / Invalid Values in Metadata**: 1 record missing `imaging_distance` (image 2482); 0 null values in `image_id`, `replicate`, `pathogen`, `sample`, `part`, `date`, `integration_time`, or `weather`.

### Locally Available Cubes Inventory
| Image ID | File Name | Size | Spatial Shape | Bands | Pathogen Label | Calibration Classification |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **2436** | `2436.npz` | 59.7 MB | $512 \times 512$ | 204 | *B. pseudocinerea* | Wavelength-calibrated (ENVI header: 397.32–1003.58 nm) |
| **2973** | `2973.npz` | 64.6 MB | $512 \times 512$ | 204 | *B. pseudocinerea* | Spectral-band indexed only (no wavelength metadata) |
| **3079** | `3079.npz` | 71.8 MB | $512 \times 512$ | 204 | *B. pseudocinerea* | Spectral-band indexed only (no wavelength metadata) |

---

## 3. Biological Sample and Observation Structure

The metadata establishes three distinct levels of observation:
1. **Biological Plant Identity**: `replicate` + `pathogen` + `sample`. There are exactly **49 independent biological plants** across 5 experimental replicates.
2. **Plant Organ / Anatomical Unit**: `plant_id` + `part` (e.g., leaflet number, stem height). There are **193 distinct plant organs** monitored.
3. **Observation Record**: Individual `image_id` capturing an organ on a given date.

### Repeated Observations Distribution
- **Total Plants**: 49
- **Plants with $\ge 1$ observation**: 49 (100.0%)
- **Plants with $\ge 2$ observations**: 49 (100.0%)
- **Plants with $\ge 3$ observations**: 49 (100.0%)
- **Plants with $\ge 5$ observations**: 48 (98.0%)
- **Observations per Plant**: Min = 4, Median = 20, Mean = 18.4, Max = 39
- **Observation Dates per Plant**: Range = 1 to 8 dates (median = 5 dates)
- **Longitudinal Duration**: Range = 0 to 27 days (mean = 16.4 days)

---

## 4. Disease and Pathogen Distribution

| Pathogen Class | Image Records (%) | Biological Plants (%) | Local Cubes Available |
| :--- | :---: | :---: | :---: |
| **Botrytis cinerea** (`B. cin.`) | 403 (44.6%) | 20 (40.8%) | **0** |
| **Botrytis pseudocinerea** (`B. pseudo`) | 411 (45.5%) | 20 (40.8%) | **3** (100% of local cubes) |
| **Control** (`K`) | 90 (10.0%) | 9 (18.4%) | **0** |
| **Total** | **904** | **49** | **3** |

### Confounding Factors
1. **Replicate Imbalance**: Replicate 5 contains 0 control plants. Replicate 1 has only 2 control plants (12 images) compared to 101 *B. cinerea* and 95 *B. pseudocinerea* images.
2. **Illumination & Weather**: Only 4.4% of Control images were acquired under 100% sunny conditions, compared to 23.3% for *B. cinerea* and 23.4% for *B. pseudocinerea*.
3. **Organ Distribution**: 31.1% of Control images are stems, compared to only 16.3–16.9% of pathogen-inoculated images.
4. **Seasonal Drift**: Replicates span from December 2025 to June 2026, introducing seasonal greenhouse temperature and solar angle variations.

---

## 5. Spectral Calibration and Acquisition Consistency

1. **Wavelength Traceability**: Only Image 2436 contains raw Specim IQ ENVI headers with verified wavelengths (397.32 to 1003.58 nm). Images 2973 and 3079 lack ENVI headers and must strictly use zero-based band indices (0 to 203).
2. **Calibration Uncertainty**: Previous investigation (`docs/calibration_investigation.md`) revealed that computing a standard reflectance candidate from raw captures yielded low pixel-wise correlation ($r \approx 0.02$) with the author-provided NPZ cubes. The exact normalization software applied by the authors remains undocumented.
3. **Uncalibrated Exceedance**: Image 3079 contains 19,262 pixel measurements in the comparison stem exceeding 1.0 (peaking at 1.0498 across bands 124–171), confirming that raw NPZ values cannot be treated as laboratory-grade reflectance factors.

---

## 6. Machine Learning Feasibility by Proposed Task

| Proposed Task | Local Data Feasibility | Full Dataset Feasibility | Major Statistical / Methodological Blockers |
| :--- | :--- | :--- | :--- |
| **1. Binary Disease Classification** | **Infeasible** | **Constrained** | 0 Control cubes locally. In full dataset: only 9 control plants (18.4% plant prevalence), severe weather/part confounding. |
| **2. Multiclass Pathogen Discrimination** | **Infeasible** | **High Confounding** | 100% of local cubes are *B. pseudo*. In full dataset: inter-pathogen spectral signatures are confounded with seasonal trial dates. |
| **3. Plant-Level Classification** | **Infeasible** | **Underpowered** | N=49 independent plants. Parameter counts of deep networks (ViT / 3D-CNN) vastly exceed biological sample size. |
| **4. Disease Progression Modelling** | **Infeasible** | **Conditional** | Local cubes are distinct plants (not a time series). Full dataset has longitudinal tracking, but lacks numerical severity ground truth. |
| **5. Three-Week Disease Risk Forecasting** | **Scientifically Invalid** | **Scientifically Invalid** | Experimental runs lasted only 12–27 days total with 5–8 discrete observation dates. A 3-week forecast is unsupported. |

---

## 7. Data Leakage and Validation Strategy

### The Pseudoreplication Pitfall
In hyperspectral plant analysis, individual pixels from the same image may share correlated illumination, leaf geometry, and sensor effects. Furthermore, multiple images of the same plant share plant-specific genetics and pot background.

When a standard 5-fold random cross-validation was simulated on the 904 image records:
- **100% of test plants appeared in the training set in every fold.**
- A classifier evaluated on random splits may achieve spuriously high accuracy by identifying individual plant idiosyncrasies rather than pathogen spectral responses.

### Mandatory Validation Protocol
1. **GroupKFold by Plant Identity**: Splits must group by `plant_id` (`replicate_pathogen_sample`). No plant may appear in both train and test partitions.
2. **Leave-One-Replicate-Out (LORO)**: For macro-generalizability, models must be trained on 4 replicates and tested on the 5th unseen replicate.
3. **Macro-Scale Evaluation**: Metrics must be reported at the plant level (e.g., majority vote across plant organs), not aggregated over pooled correlated pixels.

---

## 8. Dataset Limitations

1. **Severe Local Cube Scarcity**: 3 cubes available locally out of 904 records (99.67% missing local data).
2. **Complete Class Confounding Locally**: All 3 available cubes belong to a single pathogen class (*B. pseudocinerea*).
3. **Small Biological Sample Size**: Even across all 904 records, there are only 49 independent biological plants.
4. **Wavelength Metadata Gap**: 2 of the 3 local cubes have no wavelength metadata.
5. **No Long-Term Epidemiological Data**: Observations represent close-up greenhouse inoculations, not geospatial field spread.

---

## 9. Recommended Next Project Phase

### Primary Recommendation:
**Do NOT attempt to train deep learning classifiers (3D-CNN or Vision Transformers) or claim disease forecasting on this local Botrytis subset.**

Instead:
1. **Option A (If external data download is possible)**: Acquire the remaining NPZ cubes and independently verify their calibration metadata from the Dataverse repository to obtain the 9 Control and 20 *B. cinerea* plants before attempting classical baseline ML.
2. **Option B (Recommended for immediate engineering focus)**: Continue TerraSpectra as a rigorous **exploratory hyperspectral processing, feature engineering, and robust software architecture platform**:
   - Build the complete data ingestion and spectral index extraction library.
   - Implement the GroupKFold cross-validation infrastructure.
   - Build the FastAPI inference backend and React/TypeScript dashboard using verified exploratory cubes and documented demonstration pipelines.
