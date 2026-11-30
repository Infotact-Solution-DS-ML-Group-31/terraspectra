# TerraSpectra Phase F3.2 — Spectral Normalization Sensitivity Analysis

**Experiment date:** 2026-11-30
**Runtime:** 237.487 s | **Peak RSS:** 1365.35 MiB

## 1. Objective & Scientific Boundaries

Phase F3.1 found that standardized Euclidean K-Means (`StandardScaler` + `KMeans`) produced lower cosine silhouette scores than Euclidean silhouette scores, indicating strong sensitivity to overall brightness/intensity magnitude. Phase F3.2 systematically compares three preprocessing strategies independently per cube:

1. **Baseline (`baseline_standard_scaler`):** Feature-wise `StandardScaler` fit on the 20,000-pixel spatial fit sample, followed by Euclidean `KMeans`.
2. **Per-pixel L2 normalization (`l2_normalized`):** $\mathbf{x}_{\text{L2}} = \mathbf{x} / \|\mathbf{x}\|_2$ across the 204 bands (zero-norm $\le 10^{-8}$ and non-finite pixels excluded; no feature-wise `StandardScaler`).
3. **Standard Normal Variate (`snv`):** $\mathbf{x}_{\text{SNV}} = (\mathbf{x} - \mu(\mathbf{x})) / \sigma(\mathbf{x})$ across the 204 bands (zero-SD $\le 10^{-8}$ and non-finite pixels excluded; no feature-wise `StandardScaler`).

- **Image 2436:** Verified ENVI wavelengths (`397.32–1003.58 nm`).
- **Image 3079:** Zero-based band indices (`0–203`), no verified wavelength calibration.
- **Image 2973:** Skipped (no validated ROI mask exists).
- None of these normalizations represent reflectance calibration. Clusters are exploratory spectral groupings, not disease classes.

## 2. Quantitative Comparison (K = 3)

| Cube | Method | Sil (Euc) | Sil (Cos) | Seed ARI | ARI vs Baseline | N-S Buf ARI (full / indep) | W-E Buf ARI (full / indep) |
|---|---|---:|---:|---:|---:|---:|---:|
| 2436 | Baseline (StandardScaler) | 0.3428 | 0.1859 | 0.9950 | 1.0000 (ref) | 0.2066 / 0.2091 | 0.6512 / 0.2371 |
| 2436 | Per-pixel L2 | 0.3926 | 0.6165 | 0.9990 | 0.2628 | 0.2516 / 0.1151 | 0.8549 / 0.2451 |
| 2436 | Per-pixel SNV | 0.1582 | 0.2509 | 1.0000 | -0.0017 | 0.0170 / 0.0257 | -0.0187 / 0.1473 |
| 3079 | Baseline (StandardScaler) | 0.4457 | 0.1821 | 0.9997 | 1.0000 (ref) | 0.8571 / 0.1366 | 0.2673 / 0.2142 |
| 3079 | Per-pixel L2 | 0.3503 | 0.5250 | 0.9991 | 0.4561 | 0.7651 / 0.5316 | 0.2686 / 0.2545 |
| 3079 | Per-pixel SNV | 0.7201 | 0.8943 | 0.9998 | 0.4484 | 0.2055 / 0.2216 | 0.2962 / 0.7681 |

## 3. Image 3079 Post-hoc Exploratory Comparison vs Visual ROIs (K = 3)

> Post-hoc exploratory comparison only. Visual ROI annotations are not laboratory-confirmed labels and were never used during fitting.

| Method | Post-hoc ARI vs Visual ROIs | Post-hoc NMI vs Visual ROIs |
|---|---:|---:|
| Baseline (StandardScaler) | 0.2206 | 0.2246 |
| Per-pixel L2 | 0.1697 | 0.2618 |
| Per-pixel SNV | 0.2233 | 0.3760 |

## 4. Scientific Interpretation & Robustness Assessment

- **Are original clusters robust to normalization?** Partition agreement (`ARI_vs_Baseline` at K=3) between Baseline and L2/SNV is moderate-to-low, showing that removing per-pixel intensity magnitude substantially alters spatial cluster boundaries.
- **Effect of L2 and SNV:** Both L2 and SNV suppress overall brightness/shading gradients (e.g., cosine silhouette increases relative to Baseline), shifting separation toward spectral shape differences. However, neither method eliminates spatial non-stationarity across contiguous buffered splits, and normalization can amplify relative noise in low-signal pixels.
- **Limitations:** Pixels remain spatially autocorrelated within single specimens (*B. pseudocinerea* only, zero control cubes), and image 3079 lacks verified wavelength calibration.
