
# Phase F6.10 — Experimental VINIoT Prediction Integration

## 1. Objective

Implement a functional experimental prediction workflow
for verified VINIoT training specimens using previously
fitted classical machine learning artifacts.

The workflow demonstrates actual numerical model execution
without enabling public scientific disease inference.

## 2. Dataset

- Dataset: VINIoT Grapevine Spectral Dataset
- Source: Maxime Ryckewaert, Mendeley Data V1, 2022
- DOI: 10.17632/b33r2dzng8.1
- License: CC BY 4.0
- Original spectral observations: 425,847
- Aggregated specimens: 204
- Spectral features per specimen: 204
- Original labels: non, oui and sain

Class distribution:

| Label | Specimens |
|---|---:|
| non | 80 |
| oui | 80 |
| sain | 44 |

The original labels are preserved without assigning
unverified biological or diagnostic meanings.

All available specimens were included in final model
training. Their predictions are training-specimen replay,
not independent evaluation.

## 3. Implemented Models

| Model | Configuration | Artifact format |
|---|---|---|
| Dummy Classifier | Baseline | JSON v1 |
| Logistic Regression | Baseline | JSON v1 |
| Logistic Regression | Optimized | JSON v2 |
| Random Forest | Baseline | JSON v1 |
| Random Forest | Optimized | JSON v2 |
| RBF SVM | Baseline | JSON v2 |
| RBF SVM | Optimized | JSON v2 |

All seven fitted models use version 1.0.0.

Each fitted artifact remains independently unvalidated
and ineligible for public scientific inference.

## 4. Architecture

```mermaid
flowchart TD
    A[React Disease Prediction Interface]
    B[Restricted FastAPI Router]
    C[Experimental Prediction Service]
    D[Verified Specimen Repository]
    E[Pinned Model Repository]
    F[Safe Numerical Runtime]
    G[Structured Experimental Result]

    A --> B
    B --> C
    C --> D
    C --> E
    D --> F
    E --> F
    F --> G
    G --> A
```

The experimental workflow is separate from the existing
public inference service.

## 5. Backend Components

- backend/app/schemas/experimental.py
- backend/app/services/viniot_specimen_repository.py
- backend/app/services/viniot_model_repository.py
- backend/app/services/experimental_prediction_service.py
- backend/app/api/experimental.py

The specimen repository verifies the exact training feature
dataset fingerprint before returning numerical inputs.

The model repository accepts only explicitly allowlisted
model versions with pinned manifest and artifact checksums.

The numerical execution service uses the original fitted
preprocessing and classifier parameters without retraining.

Experimental results are returned directly and are not
registered in the public inference result store.

## 6. API Endpoints

| Method | Endpoint |
|---|---|
| GET | /api/experimental/viniot/status |
| GET | /api/experimental/viniot/models |
| GET | /api/experimental/viniot/specimens |
| POST | /api/experimental/viniot/predict |

Experimental execution is disabled by default.

To enable local experimental execution in PowerShell:

```powershell
$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS = "true"

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The environment flag is not an authentication mechanism.
Internet-facing deployment requires additional access
controls and resource protection.

## 7. Frontend Implementation

The Disease Prediction interface provides:

- Dataset availability and integrity information.
- Verified fitted model selection.
- Searchable specimen selection.
- Original label, vineyard and grape variety filters.
- Research-only acknowledgement.
- API-driven experimental predictions.
- Predicted and recorded class comparison.
- Uncalibrated class probability visualization.
- Signed SVM decision-score visualization.
- Dummy Classifier no-score handling.
- Fitted preprocessing information.
- Numerical inference duration.
- Reproducibility fingerprints.
- Scientific limitations.

## 8. Observed Numerical Results

Specimen: Noga11

Recorded label: non

| Model | Predicted label | Agreement |
|---|---|---|
| Dummy Classifier | non | Match |
| Baseline Logistic Regression | sain | Mismatch |
| Optimized Logistic Regression | sain | Mismatch |
| Baseline Random Forest | non | Match |
| Optimized Random Forest | non | Match |
| Baseline RBF SVM | non | Match |
| Optimized RBF SVM | non | Match |

All seven models executed successfully through the
experimental service and HTTP API.

The two Logistic Regression mismatches are intentionally
preserved to accurately represent the model outputs.

For optimized Logistic Regression, the observed class
probabilities were approximately:

- non: 11.42%
- oui: 4.23%
- sain: 84.35%

These are uncalibrated model probabilities.

For optimized RBF SVM, the observed decision scores were:

- non: 2.222248
- oui: 0.919391
- sain: -0.209036

Decision scores are not probabilities.

## 9. Integrity and Reproducibility

The application verifies seven fitted model manifests,
seven model artifacts and the VINIoT training feature
dataset using SHA-256 fingerprints.

Git attributes prevent automatic line-ending conversion
of the relevant checksummed model files and evaluation
reports.

A staged-byte verification confirmed the integrity of
seven manifests, seven artifacts and two evaluation
reports without changing the existing checksum pins.

The staged JSON changes were limited to line endings.

Fresh-checkout verification remains a separate requirement.


## 10. Verification Evidence

### Automated Testing

Final verified regression results:

| Test Category | Passed |
|---|---:|
| Experimental schemas | 39 |
| Specimen repository | 26 |
| Model repository | 22 |
| Experimental prediction service | 30 |
| Experimental API | 58 |
| Total experimental tests | 175 |
| Previous infrastructure tests | 259 |
| Full regression suite | 434 |

- Failed tests: 0
- Skipped tests in the verified local run: 0
- Full regression duration: 53.79 seconds
- Existing warnings: 2

The experimental request schema accepts only an actual
boolean true as research acknowledgement.

Nine additional API regression cases verify rejection
of numeric, string, null and collection values supplied
as research acknowledgement.

### Frontend Verification

- TypeScript compilation: passed
- Vite production build: passed
- Vite version: 6.4.6
- Modules transformed: 3,000
- Production build duration: 15.70 seconds
- Main JavaScript bundle: 644.69 kB
- GIS Dashboard JavaScript bundle: 941.37 kB

The production build retains the existing large-chunk
performance warning. No compilation failure occurred.

### Browser Verification

Successful browser prediction rendering was verified
for the following models using specimen Noga11:

- Optimized Logistic Regression
- Baseline Random Forest
- Optimized RBF SVM
- Dummy Classifier

Both recorded-label matches and mismatches are preserved.

Complete manual interaction verification and fresh-checkout
verification are tracked separately.

### Screenshot Evidence

| Screenshot | Description |
|---|---|
| 20_experimental_prediction_overview.png | Experimental prediction overview |
| 21_experimental_logistic_regression.png | Logistic Regression result |
| 22_experimental_random_forest.png | Random Forest result |
| 23_experimental_svm.png | Signed SVM decision scores |
| 24_experimental_dummy_classifier.png | Dummy baseline result |
| 25_experimental_api_disabled.png | Intended disabled API state evidence |
| 26_experimental_prediction_provenance.png | Intended reproducibility evidence |

All seven screenshot files were confirmed present and nonempty.

The four model-result screenshots were visually reviewed.
Other screenshot contents require separate visual confirmation.


## 11. Scientific Limitations

The implemented workflow does not establish:

- Independent biological validation.
- Generalization to unseen specimens or vineyards.
- Verified spectral wavelengths.
- Verified measurement units or calibration.
- Validated crop disease diagnosis.
- Spatial disease segmentation.
- Temporal disease progression forecasting.
- Three-week early disease warning.
- Validated field-scale acreage risk estimation.

The existing public disease inference restriction remains
enabled.

This phase demonstrates real fitted model execution on
verified local training data, not validated agricultural
deployment.

## 12. Conclusion

Phase F6.10 integrates verified classical machine learning
artifacts with a restricted numerical execution service,
FastAPI endpoints and a functional React interface.

The implementation provides transparent experimental
predictions while retaining the distinction between
software functionality and scientific model validity.

## 13. Final Manual Browser Acceptance

The following ten manual browser acceptance checks were listed in the historical record. The retained evidence establishes four reviewed model-result screenshots, but does not independently substantiate every interaction below:

- Prediction disabled without specimen selection.
- Prediction disabled without research acknowledgement.
- Model and specimen changes clear previous results.
- Original label, vineyard and variety filters function.
- Empty search results prevent prediction execution.
- Disabled experimental API state renders correctly.
- Functionality returns after re-enabling the API.
- Reproducibility fingerprints display correctly.
- No unexpected browser console errors.
- Interface remains usable at 100% browser zoom.

Treat the individual checks as requiring explicit local confirmation where evidence is missing; they are not automated browser test results.


## 14. Isolated Git Index Snapshot Verification

Date: 14 December 2026

The complete Git index was exported into a separate
temporary directory using git checkout-index.

Only tracked and staged project files were exported.
Unrelated untracked files and original raw datasets
were not included.

Verification results:

| Verification | Result |
|---|---|
| Verified fitted model manifests | 7/7 |
| Verified fitted model artifacts | 7/7 |
| Processed feature dataset | Verified |
| Evaluation report fingerprints | 2/2 |
| Total checksummed files | 17/17 |
| Isolated application source import | Passed |
| Experimental regression tests | 175 passed |
| Failed tests | 0 |
| Skipped tests | 0 |
| Regression duration | 13.83 seconds |
| Test exit code | 0 |
| Public scientific inference | Disabled |

The isolated snapshot successfully loaded all seven
approved fitted experimental models and the processed
VINIoT feature dataset.

The experimental regression suite passed using the
source files and datasets exported from the Git index.

The original project working directory remained intact,
with 41 intended implementation files staged.

The existing Python virtual environment was reused.
Therefore, this verification establishes staged source
and data reproducibility, but does not independently
verify dependency installation or cross-platform
compatibility.

Independent scientific validation remains outstanding.


## Later F6.11 checkpoint

The seven-model count above is historical. See [neural integration](phase_f6_11_neural_inference_integration.md) for the current nine-model workflow.
