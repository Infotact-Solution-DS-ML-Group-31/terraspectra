# TerraSpectra — Phase F4.1 Dataset Readiness Assessment

**Audit date:** 2026-11-30
**Basis:** Existing audit documents (F2.1 – F2.4, F3.1, ml_feasibility_summary.json, dataset_suitability_assessment.md)
**No new raw data downloaded during this phase.**

---

## Decision Key

| Symbol | Meaning |
|---|---|
| **GO** | Suitable for the stated task |
| **CONDITIONAL GO** | Suitable only under stated restrictions |
| **NO-GO** | Insufficient evidence or unsuitable |
| **UNKNOWN** | Insufficient information to decide |

---

## Dataset 1: TerraSpectra Botrytis (DataverseLV MPCTZC)

**DOI:** 10.71782/DATA/MPCTZC
**Local files:** 3 NPZ cubes (2436, 2973, 3079) + metadata.tsv (904 records)

### Factual Summary

| Item | Value |
|---|---|
| Total metadata records | 904 image observations |
| Independent biological plants | 49 (plant_id = replicate + pathogen + sample) |
| Locally available cubes | 3 (image IDs 2436, 2973, 3079) |
| Local cube classes | B. pseudocinerea only (0 controls, 0 B. cinerea) |
| Spectral shape | 512 × 512 × 204 bands, dtype float16 |
| Wavelength range (verified) | 397.32 – 1003.58 nm for 2436 only |
| Wavelength calibration | Verified ENVI header for 2436; band index only for 2973/3079 |
| Reference data (white/dark) | Available in `data/raw/tomato_botrytis/raw_2436/` for 2436 only |
| Independent biological samples available locally | 3 (one per cube; each from a different plant) |
| Label reliability | Pathogen class from metadata TSV; no per-image diagnostic confirmation |
| Disease progression data | Present in full dataset (5–8 dates per plant, 12–27 days) |
| Healthy controls | Present in full dataset (9 control plants); **none locally** |
| Plant-level train/test split possible locally | **No** (3 plants, all same class) |
| Plant-level train/test split possible in full dataset | **Yes** using GroupKFold on plant_id |

### Confounding Factors

1. Replicates were conducted sequentially Dec 2025 – Jun 2026 (seasonal greenhouse drift).
2. Integration time varied 15–325 ms with natural greenhouse lighting.
3. Control images have 31% stems vs. 16–17% stems for pathogen images.
4. Only 4.4% of control images acquired under sunny conditions vs. 23% for pathogen.

### Readiness Decisions

| Task | Decision | Basis |
|---|---|---|
| Exploratory spectral analytics | **GO** | 3 cubes, verified wavelengths for 2436, ROI annotations, PCA and clustering complete |
| Supervised disease classification | **NO-GO** (locally) / **CONDITIONAL GO** (full dataset) | 0 controls locally; full dataset N=49 plants with severe confounders |
| Disease segmentation | **NO-GO** | No pixel-level ground-truth masks of lesion boundaries; ROI annotations are manual contrast regions, not segmentation masks |
| Temporal disease forecasting | **NO-GO** | Local cubes are distinct plants, not a time series; full dataset has 12–27-day runs with 5–8 dates — insufficient for generalised forecasting |
| Cross-dataset generalisation | **NO-GO** | Requires at minimum another dataset with verified, comparable calibration and independent biological samples |

---

## Dataset 2: Zenodo Botrytis/Healthy Subset (10.5281/zenodo.15800414)

**Local files:** 16 MAT files acquired and checksummed in `data/raw/external/zenodo_15800414/`

### Factual Summary

| Item | Value |
|---|---|
| Files inspected | 16 MAT (Botrytis: 8, Healthy: 8) |
| Unique arrays | 12 (4 exact byte-identical duplicates among Healthy files) |
| Spectral shape | 140 × 280 × 550 bands, float64 |
| Wavelength vector | Not embedded; paper reports 400–950 nm |
| Wavelength calibration | Not in MAT variables; procedure undocumented |
| Biological plant ID per file | Unknown — not embedded, not in Zenodo record |
| Label source | Filename only (Botrytis_cinerea_N.mat, Healthy_N.mat) |
| Healthy duplicates | 4 exact pairs (Healthy_1=Healthy_6, Healthy_2=Healthy_5, Healthy_3=Healthy_7, Healthy_4=Healthy_8) |
| Class scale difference | Botrytis values 0–4095 (raw DN); Healthy values 0–0.79 (different units) |
| Reference / calibration arrays | Not present in MAT files |

### Readiness Decisions

| Task | Decision | Basis |
|---|---|---|
| Exploratory spectral analytics | **CONDITIONAL GO** | Separated from Botrytis Zenodo dataset; source-specific descriptive analysis only; class-scale difference must be noted |
| Supervised disease classification | **NO-GO** | No verified biological mapping; exact healthy duplicates; no wavelength vector; class-scale difference prevents direct comparability |
| Disease segmentation | **NO-GO** | No pixel-level labels |
| Temporal disease forecasting | **NO-GO** | No acquisition dates or longitudinal structure established |
| Cross-dataset generalisation | **NO-GO** | Measurement units incompatible with other datasets |

---

## Dataset 3: Alternaria NPZ (DataverseLV MODVMZ)

**Local files:** 3 NPZ cubes (1797, 1827, 1855) in `data/raw/external/alternaria/`

### Factual Summary

| Item | Value |
|---|---|
| Local cubes | 3 (1797, 1827, 1855) |
| Spectral shape | 512 × 512 × 204 bands, float16 |
| Distinct biological plants | 3 (all inoculated; isolates 028 and 065) |
| Healthy control cubes locally | 0 |
| Wavelength vector | Not embedded; range/order unverified |
| Calibration status | README claims calibrated; method, units, and reference association unverified |
| Phase F2.3 decision | CONDITIONAL GO for exploratory; NO-GO for supervised ML |

### Readiness Decisions

| Task | Decision | Basis |
|---|---|---|
| Exploratory spectral analytics | **CONDITIONAL GO** | Source-separated from Botrytis; descriptive analysis of inoculated tissue only; wavelength axis must be treated as unverified |
| Supervised disease classification | **NO-GO** | 3 inoculated plants, no control cube; unresolved wavelength/calibration |
| Disease segmentation | **NO-GO** | No pixel-level ground truth |
| Temporal disease forecasting | **NO-GO** | 3 cubes are distinct plants, no time-series structure |
| Cross-dataset generalisation | **NO-GO** | Phase F2.4 decision; different pathogen, unresolved calibration |

---

## Dataset 4: USDA Bacterial Leaf Spot (10.15482/USDA.ADC/26046328)

**Local files:** None. Archive (~15.4 GB ZIP) not downloaded.

### Factual Summary from Published Metadata and Paper

| Item | Value |
|---|---|
| Pathogen | Xanthomonas perforans (bacterial leaf spot) |
| Host | Tomato |
| Archive contents (paper-reported) | 36 images, 228 leaves over 7 days; two sensor types (PIKA-L and PIKA-NIR320) |
| PIKA-L spectral range | 300 bands, 385.63–1027.18 nm |
| PIKA-NIR320 spectral range | 168 bands, 890.68–1719.81 nm |
| Calibration (paper-reported) | Dark/response correction and reference tile used |
| Healthy controls | Reported present |
| Independent plant count | Not established from public metadata alone |
| File-to-plant mapping | Not established from public metadata alone |
| Label reliability | Paper reports in-planta pathogen population validation |
| Archive downloaded? | **No** |
| Archive inspected? | **No** |
| Internal cube count verified? | **No** |

### Readiness Decisions

| Task | Decision | Basis |
|---|---|---|
| Exploratory spectral analytics | **UNKNOWN** | Archive not downloaded; internal structure not verified |
| Supervised disease classification | **UNKNOWN** | Same; also different pathogen from project primary scope |
| Disease segmentation | **UNKNOWN** | No local pixel-level annotation information |
| Temporal disease forecasting | **UNKNOWN** | 7-day window reported; insufficient for generalised forecasting |
| Cross-dataset generalisation | **NO-GO** | Different pathogen (bacterial vs. fungal), different sensors, different calibration protocol; cross-dataset comparability not established |

**Recommendation:** If the 15.4 GB archive is downloaded (requires deliberate user approval), the USDA dataset could provide additional hyperspectral cubes with healthy controls and potentially a larger independent plant count. However, the pathogen mismatch means it cannot be directly combined with the Botrytis training objective. At minimum it could support a cross-pathogen generalisation experiment — but this is research-level scope and not feasible within the December 10 deadline.

---

## Dataset Readiness Matrix Summary

| Dataset | Exploratory analytics | Supervised classification | Segmentation | Temporal forecasting | Cross-dataset generalisation |
|---|---|---|---|---|---|
| Botrytis Zenodo (3 local cubes) | GO | NO-GO | NO-GO | NO-GO | NO-GO |
| Botrytis Zenodo (full 904) | GO | CONDITIONAL GO | NO-GO | CONDITIONAL GO | NO-GO |
| Zenodo MAT Botrytis/Healthy | CONDITIONAL GO | NO-GO | NO-GO | NO-GO | NO-GO |
| Alternaria NPZ | CONDITIONAL GO | NO-GO | NO-GO | NO-GO | NO-GO |
| USDA Leaf Spot | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | NO-GO |

---

## Conclusion: Supervised ML Feasibility

**The current local data (3 cubes, 1 pathogen class, no controls) does not support any form of supervised disease classification, segmentation, or temporal forecasting. These tasks remain blocked by data, not by implementation effort alone.**

Demonstrable ML work within the deadline requires either:
1. Access to the full 901-cube Botrytis dataset (requires author download coordination), or
2. A well-scoped, honest simulation/feasibility study using the synthetic dataset with explicit caveats.

The exploratory unsupervised pipeline (Phases F3 and F3.2) is the scientifically defensible ML contribution available from the current local data.
