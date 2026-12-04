# Phase F4.4 — Cloud GPU Training

## Requirements

Use a supported Python and PyTorch environment, for example a Colab runtime with Python 3.11/3.12 and a current CUDA-enabled PyTorch build. Do not install the CPU-only local wheel for GPU training.

## Procedure

1. Upload the official dataset through secure repository-supported access.
2. Verify license, checksums and biological plant IDs.
3. Run the F4.3 readiness gate and require at least five independent plants per class.
4. Split by namespaced biological plant before constructing patches.
5. Install `requirements-deeplearning.txt` and run only after GPU compatibility checks pass.
6. Fit preprocessing on training plants only.
7. Train CNN, ViT and hybrid variants under identical folds.
8. Evaluate fold and plant-level metrics.
9. Export only explicitly verified checkpoints and model registries.

Never embed credentials or access tokens in notebooks, scripts or Git files. Transfer approved weights locally and verify artifact checksums.
