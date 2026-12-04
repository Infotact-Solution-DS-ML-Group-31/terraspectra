# Phase F4.5 — Model and Inference API

## Registry endpoints

- `GET /api/models`
- `GET /api/models/status`
- `GET /api/models/{model_id}`
- `GET /api/models/{model_id}/evaluation`

The registry lists classical and deep-learning architectures with explicit availability. Real prediction remains unavailable.

## Inference endpoints

- `POST /api/inference/predict`
- `GET /api/inference/results/{result_id}`

Prediction returns HTTP 503 for every model without an eligible real trained artifact. Unknown model IDs return 404. Synthetic checkpoints are never accepted.

The future eligible-model execution path is **not implemented**: the API does not connect an eligible registry entry to the checkpoint helper, dataset/model compatibility execution, or a real inference result store. The standalone checkpoint helper does require a trusted SHA-256 checksum and restricted `weights_only` deserialization, but it is not wired into the public prediction route. The registry reports all current models as unavailable or synthetic-smoke-test-only, so prediction requests return HTTP 503 and no probabilities are generated. The presence of a checkpoint file alone does not make a model eligible.

## Future activation

Future activation requires an evaluated-on-real-data model with locally approved artifact integrity, compatible feature schema, dataset fingerprint, evaluation evidence and class mapping. `trained_not_validated` is not eligible for public prediction.
