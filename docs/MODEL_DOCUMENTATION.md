# TerraSpectra Model Documentation

## Status at a glance

The current registry contains 25 entries in nine families, including nine real-data evaluated configurations and nine fitted experimental artifacts. Zero publicly eligible models. See the F6.11 section below; the original architecture inventory is historical.

## Historical F4.7 model families

| Model | Input and output | Software/preprocessing | Training/evaluation and availability |
|---|---|---|---|
| DummyClassifier | Tabular spectral-feature matrix → class prediction when fitted | scikit-learn `DummyClassifier(strategy="most_frequent")` in a `Pipeline` | Baseline infrastructure only; no real labeled evaluation or eligible artifact |
| Logistic Regression | Tabular feature vector → class prediction when fitted | `StandardScaler` then class-balanced Logistic Regression (`max_iter=1000`, seeded) | Pipeline is fitted within folds in the training utility; unavailable in registry because no eligible real dataset/model |
| RBF SVM | Tabular feature vector → class prediction when fitted | `StandardScaler` then class-balanced RBF `SVC` | Same real-data gate; no real supervised metrics |
| Random Forest | Tabular feature vector → class prediction when fitted | 200-tree class-balanced `RandomForestClassifier`, seeded, parallel jobs | Same real-data gate; no real supervised metrics |
| Compact 3D-CNN | `[batch, 1, spectral_bands, height, width]` → class logits | 3D convolutions, batch normalization/GELU, adaptive pooling, projection and classifier head | Forward/backward and checkpoint tests use synthetic fixtures; registry status `synthetic_smoke_test_only`. Default registry parameter count: 32,706 |
| Compact Vision Transformer | Same tensor convention → class logits | 3D volumetric patch projection, class token, learned positional embedding, multi-head attention/MLP blocks and classifier | Synthetic software tests only; registry status `synthetic_smoke_test_only`. Default registry parameter count: 149,314 |
| Hybrid 3D-CNN + ViT | Same tensor convention → class logits | CNN and ViT embeddings concatenated then projected through fusion head | Synthetic software tests only; registry status `synthetic_smoke_test_only`. Default registry parameter count: 190,534 |

Deep model parameter counts above are the values recorded by the current default registry/configuration. They are configuration-specific, not statements about trained performance. This statement applies to the historical architecture-only entries, not the fitted VINIoT records.

## Features, preprocessing, and splits

The classical feature utilities support finite numeric cube checks, validated ROI masks, summary spectral features (mean, median, standard deviation, percentiles) and optional derivative features. Wavelength-dependent features require verified wavelength metadata. The offline baseline runner builds sklearn pipelines and fits scaling within each fold.

Split safeguards are designed around biological units:

- Plant identities are namespaced by dataset; incomplete or conflicting IDs/labels are rejected.
- Grouped folds keep one biological plant on only one side of a split.
- Duplicate content fingerprints are checked across train and test partitions.
- Training utilities require sufficient class/plant representation; the grouping audit defaults to five plants per class and requires all classes in evaluation folds.
- Pixels, patches from a plant, metadata rows, or repeated organs are not independent biological samples.

These safeguards do not make an invalid dataset suitable: the current local cubes do not provide the required class diversity, independent sample volume, label validation, and calibration.

## Deep-learning input and training

`HyperspectralPatchDataset` expects finite 3D cubes with explicit band-axis configuration and plant/label provenance. It indexes spatial patches, applies optional masks, and returns a tensor with an added single channel. The trainer supports explicit training loops, optimizer steps, and validation-loader measurements. The current tests establish shape, finite logits/loss, backward gradients, parameter updates, and checkpoint behavior on synthetic data. They do not measure real disease discrimination.

## Checkpoint trust and inference helper

The checkpoint utility verifies a SHA-256 digest supplied by a trusted caller before loading weights with PyTorch `weights_only=True`. It checks expected spectral-band count, class count, payload shape, and strict model state-dict compatibility. `InferenceInterface` additionally rejects synthetic/untrained checkpoints and exposes logits/probabilities for a compatible injected module.

This helper exercises controlled checkpoint loading. Public prediction remains gated for the current registry and returns 503 for recognized unavailable models. The `trained_not_validated` fitted VINIoT artifacts support restricted replay. Synthetic test checkpoints remain local test artifacts.

## Eligibility and evaluation requirements

The state `evaluated_on_real_data` alone does not establish public eligibility. Nine current configurations have exploratory real-data evaluation but no public eligibility. Before a model could be eligible, the project would need source-verified labels, calibration and biological identity; plant-level/duplicate-aware splits; preprocessing fit only on training data; a pinned compatible artifact and trusted checksum; independent real-data evaluation and metrics; an explicit class mapping; and complete public inference serialization with operational safeguards.

Synthetic metrics describe the generated evidence. Independently validated real spatial disease classification, segmentation and three-week forecasting remain unavailable.


## Current VINIoT model families and evidence

VINIoT grouped exploratory evaluation uses mean spectra from 204 candidate specimens. Seven fitted classical configurations (dummy, baseline/optimized LR, RF, RBF SVM) and two fitted spectral neural models (MLP with 7,139 parameters and CNN with 755) support replay of saved training specimens. The fitted artifacts are `trained_not_validated`. Evaluation records have their own scope, and independent final-artifact validation remains unavailable. Public inference stays disabled. [Methodology](phase_f6_11_spectral_neural_models.md) · [Comparison](phase_f6_11_neural_evaluation_results.md) · [Replay](phase_f6_11_neural_inference_integration.md)

## F7 synthetic demonstrations

The 204-band spatial experiment partitioned 20 generated scenes into 12 training, four validation and four test scenes. The 64 held-out test patches yielded 95.31% accuracy for both the 3D-CNN and hybrid. Macro F1 was 94.10% for the 3D-CNN and 93.88% for the hybrid. The ViT matched the majority baseline at 42.86% macro F1. The separate visualization scene displays 16 non-overlapping patch predictions. The API serves pinned metrics and PNG evidence without executing checkpoints. [Spatial experiment](phase_f7_4_synthetic_spatial_experiment.md)

The temporal trend fits five generated observations through day 28. It evaluates 7-, 14- and 21-day scalar projections against three later observations from the same sequence. Fraction MAE was 0.018555 for the linear trend and 0.079102 for day-28 persistence. Historical masks describe the simulated scene. Real three-week forecast accuracy remains unverified. [Synthetic sequence](phase_f7_7_synthetic_temporal_sequence.md) · [Temporal evaluation](phase_f7_8_temporal_projection_experiment.md)
