# Phase F4.3 — Classical ML Methodology

The implementation reuses the existing F4.2 ingestion adapters and biological grouping utilities.

## Readiness gate

Real training is blocked when a task lacks two documented classes, verified biological plant IDs, comparable spectral calibration or at least five independent plants per class. No pixel-level or image-level random split is used to bypass these gates.

## Feature extraction

The software module supports finite numeric cube validation, validated ROI masking and reproducible mean, median, standard-deviation and percentile spectral summaries. Optional derivative features are available. Wavelength-dependent operations require a verified wavelength vector.

## Splitting

Identifiers are namespaced by dataset and plant. The split helper uses the repository's `StratifiedGroupKFold`/`GroupKFold` implementation and rejects missing identifiers, conflicting labels or test folds missing a required class.

## Models

The baseline registry includes DummyClassifier, balanced Logistic Regression, balanced RBF SVM and balanced Random Forest pipelines. StandardScaler is fitted inside each training fold only. Synthetic fixtures are used only to test deterministic software behavior.
