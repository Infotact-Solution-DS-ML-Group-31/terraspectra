# F6.11 — Exploratory evaluation results

## Comparison

| Model | Configuration | Seeds | Accuracy (%) | Balanced accuracy (%) | Macro F1 (%) |
|---|---|---:|---:|---:|---:|
| logistic_regression | optimized | 1 | 68.14 | 71.55 | 69.26 |
| random_forest | baseline | 1 | 67.65 | 70.11 | 68.88 |
| random_forest | optimized | 1 | 67.65 | 69.77 | 68.84 |
| logistic_regression | baseline | 1 | 67.16 | 70.04 | 68.51 |
| mlp | nested_spectral | 3 | 67.16 | 69.81 | 66.52 |
| rbf_svm | baseline | 1 | 66.18 | 68.86 | 65.81 |
| rbf_svm | optimized | 1 | 62.75 | 65.27 | 63.11 |
| cnn1d | nested_spectral | 3 | 45.92 | 50.96 | 47.02 |
| dummy_classifier | baseline | 1 | 38.24 | 32.50 | 26.33 |

Classical baseline and optimized configurations use different protocols from repeated-seed nested neural evaluation. Ranking is descriptive; no significance test or independent external validation establishes superiority.

## Per-seed pooled out-of-fold results

| Architecture | Seed | Accuracy (%) | Macro F1 (%) |
|---|---:|---:|---:|
| mlp | 42 | 65.69 | 64.82 |
| mlp | 123 | 70.10 | 69.48 |
| mlp | 2026 | 65.69 | 65.25 |
| cnn1d | 42 | 45.59 | 46.84 |
| cnn1d | 123 | 46.57 | 48.02 |
| cnn1d | 2026 | 45.59 | 46.20 |

Each seed predicts 204 specimens once per architecture. Aggregate metrics average the three seed-level pooled metrics, not a pooled 612-independent-sample estimate. Sample SD of macro F1: MLP 0.0257287521; CNN 0.0092476746. There are 1,224 predictions across both architectures but only 204 unique specimens.

## Confusion matrices

Actual rows and predicted columns in order non, oui, sain.

- cnn1d, seed 42: `[[30, 25, 25], [45, 25, 10], [3, 3, 38]]`
- cnn1d, seed 123: `[[34, 22, 24], [45, 31, 4], [7, 7, 30]]`
- cnn1d, seed 2026: `[[32, 20, 28], [43, 24, 13], [1, 6, 37]]`
- mlp, seed 42: `[[33, 28, 19], [8, 64, 8], [5, 2, 37]]`
- mlp, seed 123: `[[41, 22, 17], [7, 65, 8], [3, 4, 37]]`
- mlp, seed 2026: `[[35, 26, 19], [11, 61, 8], [3, 3, 38]]`

## Interpretation

MLP outperformed CNN in all three seeds; optimized logistic regression has highest observed macro F1. Five vineyard groups and unverified biological independence limit generalization. Repeated seeds measure initialization/training variability, not independent populations. No independent final-weight evaluation, calibrated probabilities, spatial segmentation or temporal forecasting.

Source: frozen `model_comparison.csv`, `classical_comparison.csv`, `seed_metrics.csv` and `evaluation_summary.json` in `data/processed/reports/viniot_spectral/`. Do not confuse final selection scores or training replay with these results.
