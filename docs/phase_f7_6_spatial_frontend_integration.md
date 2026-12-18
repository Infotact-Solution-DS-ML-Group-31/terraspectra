# F7.6 Spatial Intelligence frontend

## Route and evidence

Open **Spatial Intelligence** from the TerraSpectra sidebar or load `/#spatial-intelligence`. The application lazy-loads `SpatialIntelligenceView`, which renders the experiment overview, model comparison, model evaluation, and patch visualization. The comparison and evaluation share a component module, and `SpatialPatchMap` owns the patch inspector and supporting PNG.

The central TypeScript client uses `VITE_API_BASE_URL` and the existing FastAPI routes under `/api/spatial-demo`. It checks `/status`, requests `/evaluation` and `/prediction-map` in parallel when evidence is verified, and fetches `/prediction-map/image` for the independent image panel. The frontend checks the provenance, displayed metrics, and grid consistency before rendering results. Evidence errors and PNG failures have separate retry controls. Requests are canceled when their view unmounts, and the view releases the PNG object URL on unmount.

The comparison table shows the training-majority baseline and the three trained architectures. The grouped chart uses API accuracy, balanced accuracy, and macro F1. The architecture selector updates the test metrics, confusion matrix, per-class metrics and predicted counts, and epoch history. The training curves mark the selected checkpoint and have a corresponding data table. The ViT matched the majority baseline (75.00% accuracy, 42.86% macro F1, 0.00% stress recall). The 3D-CNN and hybrid both achieved 95.31% accuracy, with macro F1 of 94.10% and 93.88%, respectively.

## Spatial interpretation and scientific scope

In `full-visualization-01`, each grid cell represents one non-overlapping 8 × 8 patch in a 32 × 32 synthetic scene. Row and column zero are at the top and left. The grid preserves API row order and displays indices 0–3 on both axes. The hybrid scored all 16 patches and predicted 10 simulated-normal and six simulated-stress patches. Score mode reads the simulated-stress entry from the API’s ordered score pair. The inspector displays both scores, coverage, and the patch footprint in scene pixels.

The approved PNG shows the synthetic input, procedural pixel mask, stress scores, and predicted classes. The API’s structured ground-truth patch grid is null, so the inspector displays predictions and scores only. The scene has no georeferencing. The persistent limitation notice states that these synthetic results establish neither real crop disease accuracy nor validated segmentation or a 21-day forecast. The view describes VINIoT mean-spectrum evaluation and restricted specimen replay separately. Public disease inference stays disabled.

## Verification

| Check | Result |
| --- | --- |
| `npx tsc --noEmit` | Passed. |
| `npm run build` | Passed. Vite emitted a separate Spatial Intelligence chunk and warned about the size of the main and GIS chunks. `package.json` has no lint script. |
| `python -m pytest tests/test_spatial_demo_api.py tests/test_spatial_demo_service.py -o addopts="" -q` | 30 passed, two Windows symlink skips and one Starlette deprecation warning. The successful run used an isolated `--basetemp` and `-p no:cacheprovider` after permission errors with the default Windows test directories. |
| `python -m src.ml.register_viniot_spectral_evaluations` | Dry run verified all nine frozen VINIoT report fingerprints. |
| Frozen evidence | All seven pinned spatial API artifacts matched their digests. Before-and-after hashes matched for the synthetic reports and checkpoints. All 18 tracked model manifests matched their Git blobs byte for byte. |
| Git checks | `git diff --check` passed. F7.6 remains unstaged on `wip/f6-inference-infrastructure` at `83f66df1cd8774a39930c35c123146ff96d1f498` alongside the existing local work. |

Headless Chrome used the live FastAPI app at 1440 × 1040, with narrow layout checks at 390 px and 320 px. All four spatial endpoints returned HTTP 200, including the verified PNG. The browser matched all comparison metrics, confusion matrices, training history lengths and selected checkpoint markers to the live evidence. It checked 16 classes and 16 stress scores in row-major order, used Tab and Space to inspect a patch, and confirmed internal table scrolling without horizontal page overflow.

Intercepted browser responses exercised initial loading, missing evidence, invalid evidence, HTTP 503, a network failure, independent image failure and retry, and navigation during a pending request. Model Explorer loaded the registry and GIS Dashboard rendered the synthetic raster preview. Disease Prediction completed restricted specimen replay with the existing `TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS=true` flag set for the local test process. A separate request to the public inference endpoint returned HTTP 503 `model_unavailable`.

## Screenshot evidence

| View | Screenshot |
| --- | --- |
| Model comparison | [verification_spatial_model_comparison.png](../outputs/verification_spatial_model_comparison.png) |
| 3D-CNN evaluation | [verification_spatial_cnn3d_evaluation.png](../outputs/verification_spatial_cnn3d_evaluation.png) |
| ViT evaluation | [verification_spatial_vit_evaluation.png](../outputs/verification_spatial_vit_evaluation.png) |
| Hybrid evaluation | [verification_spatial_hybrid_evaluation.png](../outputs/verification_spatial_hybrid_evaluation.png) |
| Patch classes | [verification_spatial_patch_classification.png](../outputs/verification_spatial_patch_classification.png) |
| Stress scores | [verification_spatial_stress_scores.png](../outputs/verification_spatial_stress_scores.png) |
