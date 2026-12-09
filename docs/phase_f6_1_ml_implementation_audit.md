# Phase F6.1 — ML Implementation Audit

**Audit date:** 2026-12-09
**Scope:** Existing machine-learning infrastructure and public eligibility behavior.

## Existing ML architecture

- Classical training infrastructure exists in [src/ml/train_baseline.py](../src/ml/train_baseline.py): dummy, logistic regression, RBF SVM and random-forest pipelines, grouped-split support and evaluation helpers.
- Spectral feature extraction and preprocessing helpers exist in [src/ml/feature_extraction.py](../src/ml/feature_extraction.py), [src/ml/preprocessing.py](../src/ml/preprocessing.py), [src/ml/dataset_builder.py](../src/ml/dataset_builder.py) and [src/ml/splitting.py](../src/ml/splitting.py).
- Deep-learning architectures exist for a compact 3D-CNN, compact Vision Transformer and hybrid model under [src/ml/deep_learning/](../src/ml/deep_learning).
- Patch extraction and provenance handling exist in [src/ml/deep_learning/patch_dataset.py](../src/ml/deep_learning/patch_dataset.py).
- Training, checkpoint and inference support exists for the deep-learning package, including checksum-validated loading and a software-only inference interface.

## Model registry

[src/ml/model_registry.py](../src/ml/model_registry.py) defines seven model families:

- Dummy classifier
- Logistic regression
- RBF support vector machine
- Random forest
- Compact 3D-CNN
- Compact Vision Transformer
- Hybrid 3D-CNN + ViT

The classical entries are marked unavailable/untrained. The three deep-learning entries are explicitly marked `synthetic_smoke_test_only`. Only `evaluated_on_real_data` is eligible for public inference.

[backend/app/services/model_service.py](../backend/app/services/model_service.py) exposes the registry, and [backend/app/api/models.py](../backend/app/api/models.py) provides list, status and evaluation endpoints.

## Model Explorer gaps

[frontend/src/views/ModelExplorerView.tsx](../frontend/src/views/ModelExplorerView.tsx) is operational for registry display. It loads `/api/models` and distinguishes availability. Remaining gaps are real-artifact-backed metrics, registry/evaluation refresh semantics and typed API responses.

## Disease Prediction gaps

[frontend/src/views/DiseasePredictionView.tsx](../frontend/src/views/DiseasePredictionView.tsx) intentionally remains disabled.

The backend upload service validates supported hyperspectral formats, but the prediction endpoint [backend/app/api/inference.py](../backend/app/api/inference.py) has no real trained-model execution path. It rejects unknown models, unapproved availability states and every normal prediction request.

Missing components are:

- Real, labelled, biological training data
- A real-artifact training entry point
- A checked-in or securely registered production model
- Fitted preprocessing objects and class mappings
- Uploaded-cube loading, patch extraction and aggregation
- Persistent prediction-result support
- An operational frontend prediction workflow

## Eligibility safeguards

[src/ml/deep_learning/checkpoints.py](../src/ml/deep_learning/checkpoints.py) validates checkpoint structure, spectral bands, class count and SHA256. [src/ml/deep_learning/inference.py](../src/ml/deep_learning/inference.py) rejects synthetic checkpoints. The public API checks `evaluated_on_real_data` before upload or result handling.

These safeguards are intentional and must not be weakened.

## Verification

The targeted ML/API suite was executed at 2026-12-09:

```text
30 passed, 1 warning
```

The result covered `tests/test_f4_5_integration.py`, `tests/test_deep_learning.py` and `tests/test_ml_baseline.py`. It verifies no public disease prediction is exposed while real model evidence is unavailable.
