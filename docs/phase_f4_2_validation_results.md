# TerraSpectra — Phase F4.2 Dataset Validation Results

**Generated:** 2026-12-02 (Reconciled in Phase F4.2.1)
**Inventory Artifact:** `data/processed/reports/phase_f4_2_dataset_inventory.json`
**Inspector Runtime:** 62.48 seconds (23 local files, including full array finite checks and slice-streamed canonical SHA-256 duplicate hashing)

---

## 1. Local Dataset Inventory Summary

| Dataset Group | Files Inspected | Format | Shape | Dtype | Wavelengths | Verified Biological Plants | Recommended Use |
|---|---|---|---|---|---|---|---|
| Tomato Botrytis (`2436`, `2973`, `3079`) | 3 | `npz` | `512 × 512 × 204` | `float16` | Verified for `2436` only (397.32–1003.58 nm); zero-based indices for `2973`, `3079` | 3 (`botrytis:1_B. pseudo_S1`, `3_B. pseudo_S4`, `4_B. pseudo_S10`) | `exploratory` |
| Alternaria (`1797`, `1827`, `1855`) | 3 | `npz` | `512 × 512 × 204` | `float16` | Missing (zero-based indices `0..203`) | 3 via external source TSV (`alternaria:trial4_065/I`, `trial4_028/IV`, `trial4_028/II`) | `exploratory` (source-separated) |
| Zenodo Botrytis / Healthy | 16 | `mat_v5` | `140 × 280 × 550` | `float64` | Missing (zero-based indices `0..549`) | 0 (12 unique arrays; plant mapping unknown) | `not_suitable` |
| Synthetic Fixture (`synthetic_hyperspectral`) | 1 | `hdf5` | `128 × 128 × 64` | `float32` | Simulated `400.0–1000.0 nm` | N/A (synthetic) | `pipeline_testing_only` |
| **Total** | **23** | — | — | — | — | **6 (3 Botrytis + 3 Alternaria; never pooled)** | — |

External unacquired archive recorded without downloading:
- `usda_bacterial_leaf_spot_26046328` (`10.15482/USDA.ADC/26046328`, ~15.4 GB): `download_status="not_downloaded"`, `recommended_use="not_suitable"`.

---

## 2. Healthy Control Readiness

| Metric | Count | Status |
|---|---|---|
| Provisionally labelled healthy files (Zenodo filename-derived) | 8 | Unverified filename grouping only |
| Unique healthy array contents | 4 | 4 exact duplicate pairs |
| Verified biological control samples | 0 | No local control cubes in Botrytis or Alternaria |
| Controls eligible for supervised learning | 0 | **Not promoted to verified controls** |

---

## 3. Numeric & Calibration Findings

- **Finite-value validation:** All 23 inspected arrays passed (`finite_check_passed=True`, 0 NaNs, 0 Infs).
- **Values exceeding 1.0 (preserved unclipped):**
  - `botrytis_2436`: `1,100,361`; `botrytis_2973`: `2,097,642`; `botrytis_3079`: `720,591`
  - `alternaria_1797`: `465,637`; `1827`: `198,748`; `1855`: `444,163`
  - `zenodo_Botrytis_cinerea_1..8`: ~`21.56M` per cube (raw DN scale 0–4095) vs `0` in `zenodo_Healthy_1..8` (0–0.79)
- **Missing metadata summary (across 23 local files):**
  - Missing `plant_id` (real datasets): `16` (Zenodo MAT files only; Botrytis `3` + Alternaria `3` have verified/external TSV mappings)
  - Missing wavelength vector: `21` (all except `botrytis_2436` and `synthetic_hyperspectral`)
  - Unverified calibration: `21`
  - Unverified per-cube assay label (real datasets): `19` (3 Alternaria source-grouped + 16 Zenodo)

---

## 4. Duplicate Content Warnings

Canonical array SHA-256 hashing detected **4 exact duplicate array pairs** among the Zenodo Healthy MAT files:
1. `zenodo_Healthy_1` == `zenodo_Healthy_6`
2. `zenodo_Healthy_2` == `zenodo_Healthy_5`
3. `zenodo_Healthy_3` == `zenodo_Healthy_7`
4. `zenodo_Healthy_4` == `zenodo_Healthy_8`

---

## 5. Biological Grouping & Split Readiness

Per-dataset `audit_biological_groups()` confirms `can_perform_grouped_split = False` for every dataset:
- `botrytis_local`: `3` unique plants, single class (`B. pseudo`), `0` controls.
- `alternaria_local`: `3` unique plants (external TSV), single species (`Alternaria protenta`), `0` controls.
- `zenodo_mat`: `0` verified `plant_id`s across `16` files (`12` unique arrays).

Cross-study pooling of Botrytis, Alternaria, and Zenodo is scientifically invalid due to distinct pathogens, protocols, and unresolved calibration.
