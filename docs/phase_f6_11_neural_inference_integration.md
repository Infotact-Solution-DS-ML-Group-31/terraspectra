# F6.11 — Restricted neural inference integration

## Artifact export

Both version 1.0.0 fitted models use `safe-spectral-neural-json-v1` with fixed architecture, float32 tensors and fitted preprocessing statistics. Strict bounded JSON parsing, expected tensor names/shapes and checksum verification precede CPU execution. No executable pickle is needed. Each model passed 204 training-vector and seven synthetic-probe comparisons: zero observed differences in preprocessing, logits and probabilities, and zero class mismatches (422 comparisons total). Parity is not disease accuracy.

| Model | Bytes | Artifact SHA-256 | Manifest SHA-256 |
|---|---:|---|---|
| viniot-spectral-mlp-fitted | 228791 | `f7d847c9f11a54f6be403bf22cf6886d22be026e6d91e439b2b7f6ae3ae3df77` | `bb398bf0afdfffeb0d0c22de6a0c5bf976be41a5cf32e69ab43c720dcb5a6eb9` |
| viniot-spectral-cnn1d-fitted | 37816 | `fe5e15a0ee1ff4265e23b322e468342f236534f1daaff5f5d9bed02d77bd8907` | `5e13e24022176712c22653be8bc38159594ad2f5637175048d4338afb683783e` |

## API and UI

The existing experimental repository, specimen repository and prediction service support seven classical and two spectral neural models. Registry contains 25 entries, nine families, nine evaluated configurations, nine verified fitted artifacts, three synthetic demonstrations and four untrained entries. Evaluated configurations and fitted artifacts are distinct. Zero public eligible models. PyTorch is optional for core startup and required for neural execution.

```powershell
$env:TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS="true"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Use GET `/api/experimental/viniot/status`, `/models`, `/specimens` (same prefix), and POST `/api/experimental/viniot/predict` with:

```json
{"model_id":"viniot-spectral-mlp-fitted","model_version":"1.0.0","specimen_id":"Noga11","acknowledge_research_only":true}
```

Only allowlisted fitted models and verified training specimens are supported. Flag disabled by default; not authentication. Missing/false acknowledgment and arbitrary features: 422; unknown specimen or evaluation-only model: 404; disabled endpoints: 503. Model Explorer separates repeated-seed evaluation evidence from fitted weights and checks model identity/version; Disease Prediction groups models, preserves optimized LR default, resets acknowledgment on selection changes and guards stale responses. Probabilities are uncalibrated; SVM scores signed; dummy no scores.

## Local verification

All nine model requests returned HTTP 200 for Noga11 (recorded non). Dummy, both RF and both SVM predicted non; both LR and both neural models predicted sain. MLP probabilities non/oui/sain = 15.18/4.72/80.10%; CNN = 33.15/27.65/39.20%. This is one training specimen, not an accuracy test. Ten invalid-request and five disabled-flag checks passed. Four neural artifact/manifest hashes, eight fitting report hashes and nine evaluation report hashes verified.

Latest recorded full suite before final Model Explorer corrections: 785 passed, one skipped, two warnings, 73.15 s. Symbolic-link creation unavailable on Windows; rejection test not executed. TypeScript and Vite build passed before final corrections (16.27 s, 3,000 modules; main/GIS 652.05/941.37 kB). Final corrections reported completed by developer; final build log not supplied. Screenshot filenames and sizes recorded; image contents not independently reviewed. Isolated Git snapshot verification pending. Public inference remains disabled; no diagnostic deployment, segmentation or forecasting.

Source: `data/processed/reports/viniot_spectral_artifact_export.json` and local F6.11.8F integration audit. See [model methodology](phase_f6_11_spectral_neural_models.md).
