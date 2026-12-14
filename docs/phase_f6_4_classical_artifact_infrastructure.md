# F6.4 — Classical Model Artifact Infrastructure

## Implementation Summary

TerraSpectra now supports versioned, numerical JSON serialization of fitted classical machine learning models without pickle-based model deserialization.

## Supported Artifact Formats

### Safe Classical JSON v1

- Dummy Classifier
- Multiclass Logistic Regression
- Random Forest
- Binary RBF SVM
- StandardScaler and identity scaling

### Safe Classical JSON v2

- Identity spectral preprocessing
- L2 normalization
- Standard Normal Variate (SNV)
- Fitted StandardScaler
- Non-whitened PCA
- Multiclass Logistic Regression
- Random Forest
- Dummy Classifier

The existing v1 artifacts remain backward compatible.

## Dataset Provenance

Source: Maxime Ryckewaert (2022), Spectral dataset of grapevine diseases, Mendeley Data, Version 1.

DOI: https://doi.org/10.17632/b33r2dzng8.1

Licence: CC BY 4.0.

The original dataset contains 425,847 spectral observations. Processing produced 204 specimen-level feature vectors containing 204 spectral features each.

The original dataset and aggregated feature CSV remain excluded from the Git repository.

## Final Fitted Models

Five experimental artifacts have been successfully exported:

1. Baseline Dummy Classifier
2. Baseline Logistic Regression
3. Baseline Random Forest
4. Optimized Logistic Regression
5. Optimized Random Forest

The optimized models were selected using LeaveOneGroupOut cross-validation across five vineyards, followed by refitting on all 204 specimens.

Final selection involved 300 cross-validation fits and two final refits, completed in 51.48 seconds.

### Optimized Logistic Regression

- Spectral preprocessing: Identity
- StandardScaler: Enabled
- PCA explained variance target: 95%
- Final classifier input dimensions: 4
- Regularization C: 1.0
- Selection CV Macro F1: 0.7106940054

### Optimized Random Forest

- Spectral preprocessing: SNV
- Estimators: 200
- Maximum depth: None
- Minimum samples per leaf: 3
- Maximum features: 0.3
- Selection CV Macro F1: 0.7177013407

## Numerical Verification

The three baseline artifacts reproduced scikit-learn predictions on all 204 training feature vectors per model.

Both optimized artifacts reproduced scikit-learn predictions on 204 training vectors and 100 deterministic interpolated vectors per model.

Across the five exported artifacts, all 1,220 tested predictions matched their corresponding scikit-learn predictions.

Probability parity passed for all applicable models.

## Security and Runtime Verification

Implemented safeguards include:

- SHA-256 artifact integrity verification.
- Manifest format and dimensionality validation.
- Explicitly allowlisted preprocessing operations.
- Malformed classifier parameter rejection.
- Model version overwrite protection.
- Trusted registration requirements.
- Framework version compatibility checks.
- ROI preprocessing compatibility checks.
- Random Forest float32 decision input handling.
- Synthetic-only trusted internal runtime tests.
- Public scientific inference restrictions.

## Testing

The full regression suite passed 212 tests before final optimized artifact export.

Eight dedicated end-to-end v2 runtime tests passed, covering prediction parity, ROI handling, checksum tampering, framework incompatibility, untrusted artifacts and public fixture rejection.

## Registry Status

As of 14 December 2026:

- Total registry entries: 19
- Real-data evaluated configurations: 7
- Verified fitted artifacts: 5
- Discovery errors: 0
- Public inference eligible models: 0

## Scientific Limitations

Numerical prediction parity establishes software agreement with scikit-learn, not disease classification accuracy.

The final fitted models have not undergone independent predictive validation. Biological plant identity, official class definitions, spectral wavelengths, measurement units and calibration require further verification.

Final selection cross-validation scores must not be reported as independent test accuracy.

## Remaining Work

- Multiclass RBF SVM serialization and inference.
- Restricted experimental VINIoT prediction workflow.
- Suitable spatial hyperspectral training data acquisition.
- Real deep learning model training.
- Disease segmentation and temporal forecasting.
- Final documentation and presentation updates.

---

## F6.4.3D — Multiclass RBF SVM Extension

### Implementation Summary

The safe classical JSON v2 format has been extended to support multiclass RBF Support Vector Machines.

The implementation preserves backward compatibility with existing binary SVM artifacts and other classical classifier families.

### Supported Numerical Operations

- Multiclass support vector serialization.
- Per-class support vector counts.
- Dual coefficient and intercept serialization.
- Fitted RBF kernel gamma.
- One-vs-one decision calculations.
- One-vs-rest decision-score aggregation.
- LIBSVM-compatible class voting and tie handling.
- Manifest-based class label mapping.
- Identity, L2 and SNV spectral preprocessing.
- StandardScaler and non-whitened PCA.
- Artifact dimension and finite-value validation.

SVM decision scores are explicitly identified as decision scores rather than probabilities.

### Baseline SVM Artifact

- Model ID: viniot-rbf-svm-fitted
- Version: 1.0.0
- Artifact format: Safe Classical JSON v2
- Kernel: RBF
- Regularization C: 1.0
- Gamma: scale
- Fitted gamma: 0.004901960784313725
- Training specimens: 204
- Spectral features: 204
- Support vectors: 166
- Support vectors per class: 75, 63, 28
- Artifact size: 676,552 bytes
- Prediction parity: 304/304
- Decision-score parity: Passed

### Optimized SVM Artifact

- Model ID: viniot-rbf-svm-optimized-fitted
- Version: 1.0.0
- Artifact format: Safe Classical JSON v2
- Kernel: RBF
- Regularization C: 10.0
- Gamma: scale
- Fitted gamma: 0.004901960784313725
- Spectral preprocessing: Identity
- StandardScaler: Enabled
- PCA: Disabled
- Training specimens: 204
- Spectral features: 204
- Support vectors: 132
- Support vectors per class: 63, 49, 20
- Artifact size: 540,553 bytes
- Selection CV Macro F1: 0.6892727659910322
- Prediction parity: 304/304
- Decision-score parity: Passed

The optimized configuration was selected using 54 parameter combinations across five vineyard-based folds. The process involved 270 cross-validation fits and two final model fits, with a total export runtime of 9.51 seconds.

### Automated Testing

- Multiclass SVM numerical tests: 27 passed.
- Safe JSON v2 SVM integration tests: 13 passed.
- Trusted SVM runtime tests: 7 passed.
- Full regression suite before final SVM export: 259 passed.

The trusted runtime tests cover whole-cube and ROI prediction parity, unsupported ROI rejection, artifact tampering, missing trust registration, framework incompatibility and public execution restrictions.

### Updated Registry Status

As of 14 December 2026:

- Total model registry entries: 21.
- Real-data evaluated configurations: 7.
- Verified fitted artifacts: 7.
- Discovery errors: 0.
- Public inference eligible models: 0.
- Total fitted artifact storage: approximately 2.36 MiB.
- Total successful numerical prediction comparisons across fitted artifacts: 1,828.

### Scientific Restrictions

The fitted VINIoT models remain experimental. Their numerical agreement with scikit-learn does not establish independent disease classification accuracy.

The original class definitions, biological plant identity, exact wavelengths, measurement units and calibration require further verification.

No fitted artifact has been approved for public scientific inference.