# TerraSpectra F7.4 synthetic spatial experiment

The full CPU run used seed 42, four intra-op threads, one inter-op thread, batch size 8, and 10 epochs per model. AdamW used a learning rate of 0.001, weight decay of 0.0001, cross-entropy loss and gradient clipping at norm 1. The earliest epoch with the highest validation macro F1 supplied the test checkpoint. The run took **38.91 seconds** and used a **528.11 MiB peak process working set** (553,762,816 bytes).

Each generated scene was 32 × 32 × 204 in HWC order. The simulation used an elliptical stress field with broad spectral perturbations and observation noise with standard deviation 0.015. The experiment extracted non-overlapping 8 × 8 patches at stride 8. A strict majority of simulated-stress pixels labeled a patch as stress. Ties were retained as normal.

| Partition | Scenes | Patches | Normal | Stress |
| --- | ---: | ---: | ---: | ---: |
| Training | 12 | 192 | 132 | 60 |
| Validation | 4 | 64 | 45 | 19 |
| Test | 4 | 64 | 48 | 16 |
| Separate visualization | 1 | 16 | 10 | 6 |

Scene IDs, seeds, and cube and patch content were disjoint across the partitions. No patches were excluded. The compact CNN used 4 base channels and an embedding width of 16. The ViT used width 16, one layer, two attention heads and MLP width 32. Its `12 × 4 × 4` projection covered all 204 bands. The hybrid fused the branch embeddings at width 16. Each architecture ran 240 optimizer steps before its selected checkpoint was evaluated on test patches.

## Held-out patch metrics

| Model | Parameters | Selected epoch | Training (s) | Accuracy (%) | Balanced accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) | Stress recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training-majority baseline | — | — | — | 75.00 | 50.00 | 37.50 | 50.00 | 42.86 | 0.00 |
| Compact3DCNN | 2,322 | 4 | 11.67 | 95.31 | 96.88 | 92.11 | 96.88 | 94.10 | 100.00 |
| CompactVisionTransformer | 21,794 | 1 | 4.86 | 75.00 | 50.00 | 37.50 | 50.00 | 42.86 | 0.00 |
| Hybrid3DCNNViT | 24,710 | 4 | 16.86 | 95.31 | 94.79 | 93.05 | 94.79 | 93.88 | 93.75 |

The ViT matched the training-majority baseline by predicting normal for every test patch. The hybrid tied the standalone CNN on accuracy and had lower balanced accuracy, macro F1, and stress recall. With normal/stress row and column order, the CNN matrix was `[[45, 3], [0, 16]]`, the ViT and baseline matrix was `[[48, 0], [16, 0]]`, and the hybrid matrix was `[[46, 2], [1, 15]]`. The hybrid used 24,642 parameters in the backward pass. Its two standalone branch classifiers account for the other 68 parameters.

| Selected checkpoint | SHA-256 |
| --- | --- |
| `cnn3d.pt` | `dd3df1d4a24a1bc5cd53f0e4a99a6d6b68a9c9f670e13e1912310e25e9ef8436` |
| `vit.pt` | `c8b1155e1937b0648147b1a9cf4262b63b9e52239728c0cfd306f171813464b4` |
| `hybrid.pt` | `8a40e78bd9df1ba6f9fa2a8a62793373119c4c88758e9d10d1943e200ab6a4fc` |

## Map and scientific scope

The hybrid scored all 16 patches in the separate `full-visualization-01` scene, predicting 10 normal and 6 stress patches. The 4 × 4 prediction grid is displayed over the 32 × 32 source pixel grid. Each classification describes an entire patch. The procedural ground-truth mask is present in the PNG. The saved structured map has class and probability grids and coverage, with no saved ground-truth patch label grid. [Prediction map](../data/processed/reports/synthetic_spatial/synthetic_spatial_prediction.png)

The experiment used generated data. The 64 test patches are correlated observations from four held-out scenes. The study provides no real disease accuracy, validated disease segmentation, or validated 21-day forecast. The provenance is `synthetic_only`, and scientific validation, independent real validation, and public inference eligibility are false. [Approved experiment configuration](../data/processed/reports/synthetic_spatial/experiment_config.json) · [Evaluation summary](../data/processed/reports/synthetic_spatial/evaluation_summary.json) · [Training histories](../data/processed/reports/synthetic_spatial/training_histories.json)
