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