# Phase F6.4 — VINIoT Classical Machine Learning Training

## Objective

Develop and evaluate supervised classical machine learning models using real grapevine hyperspectral spectral measurements.

## Dataset

- Dataset: VINIoT Grapevine Spectral Dataset
- DOI: 10.17632/b33r2dzng8.1
- Original spectral observations: 425,847
- Spectral features: 204
- Unique acquisition identifiers: 205
- Candidate specimen identifiers: 204
- Vineyard plots: 5
- Grapevine varieties: 7
- Original classes: non, oui and sain
- Source encoding: Windows-1252
- Source SHA-256: 86908a7353423d96e770de2edd260439dd0bf103633db7a7ec0270946bb99b79

## Dataset preparation

- Completed memory-efficient, chunk-based dataset analysis.
- Verified that all spectral observations contain finite numerical values.
- Identified one specimen associated with two images.
- Aggregated spectral observations into one mean spectral feature vector per candidate specimen.
- Generated a feature matrix containing 204 specimens and 204 spectral features.
- Verified that no exact duplicate spectral observations or aggregated feature vectors were detected.
- Preserved original class labels pending official label definition verification.

## Evaluation methodology

The initial experiment used five-fold Leave-One-Vineyard-Out cross-validation.

All preprocessing and model fitting were performed exclusively on the training partition of each fold.

The optimization experiment used nested cross-validation, consisting of five outer vineyard folds and four inner vineyard folds.

The optimization search investigated StandardScaler, L2 normalization, Standard Normal Variate normalization, PCA and classifier hyperparameters.

## Baseline evaluation results

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Dummy Classifier | 38.24% | 32.50% | 26.33% |
| Logistic Regression | 67.16% | 70.04% | 68.51% |
| RBF SVM | 66.18% | 68.86% | 65.81% |
| Random Forest | 67.65% | 70.11% | 68.88% |

## Nested optimization results

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 68.14% | 71.55% | 69.26% |
| RBF SVM | 62.75% | 65.27% | 63.11% |
| Random Forest | 67.65% | 69.77% | 68.84% |

## Experimental findings

Optimized Logistic Regression achieved the highest observed pooled macro F1 score.

Random Forest remained competitive, while optimized RBF SVM performed worse than its baseline configuration.

Substantial performance differences between held-out vineyard plots indicate limited generalization.

The best observed model correctly classified 139 of 204 candidate specimens.

## Scientific limitations

- Biological plant independence remains unverified.
- Exact spectral wavelength mapping remains unverified.
- Calibration and measurement units require verification.
- Official class definitions require confirmation.
- Near-duplicate analysis remains incomplete.
- No independent external validation has been performed.
- Model selection results remain exploratory.
- No final deployable model artifact has been exported.
- Public scientific inference remains disabled.

## Next development phase

Extend safe model artifact export and runtime preprocessing compatibility, fit final experimental models, verify inference parity and integrate real evaluation results into Model Explorer.

## Dataset Attribution and Licensing

Ryckewaert, Maxime (2022). Spectral dataset of grapevine
diseases. Mendeley Data, Version 1.

DOI: https://doi.org/10.17632/b33r2dzng8.1

Licence: Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/

TerraSpectra modifications:
- CSV encoding handling.
- Spectral quality and duplicate analysis.
- Specimen-level mean spectral aggregation.
- Vineyard-based cross-validation.
- Classical machine learning and nested optimization.
- Derived evaluation reports and model manifests.

The original dataset is excluded from the Git repository.
All reported machine learning results are exploratory
and do not imply endorsement by the dataset author.