# F6.11 — Spectral neural models

Checkpoint: 16 December 2026. Research-only classification of original VINIoT labels, not spatial disease detection or forecasting.

## Dataset and input

[VINIoT attribution](../data/processed/features/VINIOT_DATASET_NOTICE.md): Maxime Ryckewaert, Spectral dataset of grapevine diseases, Mendeley Data V1 (2022), DOI 10.17632/b33r2dzng8.1. The derived CSV aggregates 425,847 observations into 204 candidate specimens across five vineyards. The input is the ordered 204-column mean spectrum Var9–Var212. Labels are non (80), oui (80), sain (44); their biological meanings are unverified. No spatial layout, verified wavelength mapping, measurement units, calibration or independent biological identities are established. Do not pool with tomato data.

## Architecture and training

- MLP: 204→32→16→3, ReLU, dropout; 7,139 trainable parameters.
- 1D-CNN: one spectral channel, convolution 1→8 and 8→16 (kernel 5, padding 2), ReLU, max pooling after first convolution, adaptive average pooling, dropout and 16→3 classifier; 755 parameters.
- Candidate normalization: identity, L2, SNV; standardization fitted on training data only. Balanced training class weights; AdamW; learning rate 0.001, weight decay 0.0001, batch 16, dropout 0.25, gradient clipping 1, maximum 100 epochs, patience 15.
- Nested leave-one-vineyard-out: five outer folds, four inner folds, three normalizations, seeds 42/123/2026. Select mean inner best macro F1, ties by configured normalization order; outer refit epochs from median best epoch (round half up). Never tune on outer test fold.
- 360 inner fits and 30 outer fits; 12,953 total epochs; accumulated fold runtime 925.201 s on CPU with four threads. Resume session runtime 1.239 s is not the training duration.

## Final fitting (separate from evaluation)

Five-fold leave-one-vineyard-out selection on all available candidate specimens, seed 42, three normalizations per architecture, 30 candidate fits and two full-data refits. Select mean best validation macro F1 and median best epoch. Both refits use all 204 specimens; selection scores are not unbiased test results.

| Architecture | Normalization | Epochs | Selection macro F1 | Final training loss |
|---|---|---:|---:|---:|
| MLP | identity | 23 | 0.765675 | 0.506942 |
| CNN | SNV | 20 | 0.489698 | 1.013018 |

Final fitting runtime 74.324 s. Standardization remains enabled. No external validation. The earlier spatial 3D-CNN, ViT and hybrid remain synthetic software demonstrations; a separate spectral transformer was deferred.

## Evidence and reproduction

Frozen evaluation: `data/processed/reports/viniot_spectral/` (nine aggregate reports and 30 fold results). Final fitting: `data/processed/reports/viniot_spectral_final_candidates/` (eight JSON files). Preserve exact source and report bytes; do not edit historical status flags. The fitting snapshot predates export.

Environment recorded in configuration: Windows 10, Python 3.14.6, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, PyTorch 2.15.0+cpu. See `experiment_config.json` and `fitting_config.json` for full configuration and source fingerprints. Inspect CLI help before rerunning training; existing frozen outputs must not be overwritten. Read-only verification commands from repository root:

```powershell
python -m src.ml.register_viniot_spectral_evaluations
python -m src.ml.export_viniot_spectral_artifacts
```

See [evaluation results](phase_f6_11_neural_evaluation_results.md) and [inference integration](phase_f6_11_neural_inference_integration.md).
