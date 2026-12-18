# TerraSpectra F7.1–F7.3 spatial and temporal feasibility audit

## 1. Executive summary

**Baseline** `83f66df1cd8774a39930c35c123146ff96d1f498` on `wip/f6-inference-infrastructure`. This audit covers the original project requirements, the documented dataset inventory, and the spatial model implementation. The brief permits mock hyperspectral training data, so a bounded synthetic training and mapping exercise is feasible in F7.4. Its evidence applies to the software and the chosen synthetic generator.

The existing 3D-CNN, ViT and hybrid produce patch-level logits. At 204 bands, the default ViT projects the first 192 bands and drops the final 12 from its tokens. A spectral patch size of 12 covers all bands with the current implementation. The proposed compact hybrid was checked in memory through batch collation, forward execution and backward gradient computation. No optimizer step, fitted artifact, or evaluation metric was produced in this audit.

VINIoT supports exploratory classification of mean spectra under source labels. Real spatial classification, disease segmentation and field forecasting require additional evidence. Public disease inference remains disabled.

## 2. Original requirements traceability matrix

Statuses apply to the requirement as scoped in each row. Verification refers to repository tests, recorded demonstrations, or the in-memory architecture check described below.

| Original requirement | Status | Evidence and scope |
| --- | --- | --- |
| Hyperspectral ingestion with 200+ bands | Implemented and verified | NPZ, MAT, HDF5 and GeoTIFF ingestion is covered in the repository. The 204-band GeoTIFF test verifies ingestion at assignment scale. A band count alone establishes neither wavelength calibration nor cross-source compatibility. |
| PCA dimensionality reduction | Implemented and verified | Existing PCA processing and API evidence cover component outputs and masked spatial scores. The spatial models in this audit consume 204 bands directly. |
| 3D-CNN spatial-spectral processing | Synthetic demonstration only | Volumetric convolution, backward propagation and checkpoint round-trip have 204-band synthetic software coverage. |
| Vision Transformer attention | Partially implemented | Volumetric patch projection and attention execute on synthetic inputs. The default projection drops bands 193–204, using one-based numbering. Full-band operation with spectral patch size 12 was checked. |
| Hybrid 3D-CNN + ViT classification | Synthetic demonstration only | Existing tests exercise classification logits, optimization and checkpoint round-trip with synthetic patches. A scene-held-out synthetic experiment and tiled prediction are proposed for F7.4. |
| FastAPI inference | Partially implemented | `POST /api/inference/predict` checks the model and returns HTTP 503 for recognized models when public eligibility fails. F6.11 supports opt-in VINIoT training-specimen replay through a separate experimental endpoint. Public model execution remains unavailable. |
| Raster tiling and reconstruction | Implemented and verified | `generate_tiles`, `read_tile` and `stitch_tiles` cover bounded reads, positions, averaging valid overlapping raster samples and reconstruction. Existing tests verify a round trip. Model-output placement is a separate proposed workflow. |
| GIS heatmap rendering | Synthetic demonstration only | The GIS view renders an anomaly bitmap over a georeferenced raster. The recorded browser smoke exercise used a synthetic fixture, and visual alignment during navigation remains unconfirmed. |
| Acreage calculation | Implemented and verified | Polygon area is computed in EPSG:6933 and converted using 4,046.8564224 m² per acre. Known-area tests cover the geometry calculation. No infected-acreage estimate is available. |
| Spectral anomaly analytics | Implemented and verified | `spectral_anomaly` computes `1 - abs(cosine_similarity)` relative to the component-wise median valid spectrum. API and export evidence covers this exploratory score and georeferencing. Zero-norm inputs score 1, and masked or non-finite spectra are excluded. |
| Historical timeline slider | Not implemented | The GIS slider controls raster opacity. The application has no dated disease-layer selector or historical progression workflow. |
| Three-week crop disease forecasting | Blocked by scientific data limitations | No 21-day forecast implementation, longitudinal field ground truth, or independent forecast validation is available. |

Evidence: [README](../README.md), [prior traceability](final_requirements_traceability.md), [known limitations](final_known_limitations.md), [system architecture](SYSTEM_ARCHITECTURE.md), [GIS tests](../tests/test_f4_6_geospatial.py), [PCA tests](../tests/test_real_cube_pca.py), [deep-learning tests](../tests/test_deep_learning.py), [GIS view](../frontend/src/views/GisDashboardView.tsx), [public inference route](../backend/app/api/inference.py), and [F6.11 integration](phase_f6_11_neural_inference_integration.md).

## 3. Dataset feasibility matrix

Availability and metadata below follow the repository inventory. Spectral classification assigns classes from spectral features. Spatial patch classification assigns one class to a window. Segmentation requires independently validated per-pixel targets. Forecasting predicts a future observed outcome. Geospatial anomaly visualization requires spatially registered raster inputs and can be exploratory.

| Dataset and evidence unit | Real spectral classification | Spatial patch classification | Pixel-level segmentation | Temporal forecasting | Geospatial anomaly visualization |
| --- | --- | --- | --- | --- | --- |
| Tomato *Botrytis*. Three local 512 × 512 × 204 cubes from distinct plants, all assigned *B. pseudocinerea*. Catalog has 904 observations across 49 plants and five replicates. Only cube 2436 has verified wavelengths. | Local subset lacks controls and the other pathogen class. Catalog class diversity alone cannot resolve acquisition confounding or the calibration gap. | Descriptive ROI and spatial feature analysis are feasible. No defensible local supervised class comparison. | No validated pixel targets. The 3079 ROI comparison records visible contrast. | Local cubes do not track the same plant. Catalog follow-up reaches 27 days with sparse visits and lacks quantitative severity targets. | Image-coordinate visualization is feasible. Field georeferencing is unavailable. |
| Tomato *Alternaria protenta*. Three local 512 × 512 × 204 cubes from distinct inoculated plants in trial 4. Catalog has 1,000 repeated observations across 13 plants. | No control cube in the public subset. Wavelength and calibration semantics remain unresolved. | Source-specific inspection only with the available cubes. | No verified pixel targets in the inspected inventory. | Local data do not establish comparable plant trajectories or 21-day outcomes. | Image-coordinate exploration only. Field georeferencing is unverified. |
| Zenodo tomato subset. Sixteen 140 × 280 × 550 arrays, eight per filename group before deduplication. Four exact healthy duplicate pairs leave 12 unique arrays, with biological IDs unresolved. | Provisional labels, class-correlated value scales and unverified wavelengths prevent defensible supervised evaluation. | Arrays have spatial structure, but safe plant-grouped splits and source comparability are unverified. | No verified pixel targets in the local subset. | File-to-plant and file-to-date mappings are unresolved. | Image-coordinate exploration only. Field georeferencing is unverified. |
| VINIoT grapevine. 204 candidate specimens with 204 mean spectral features, five vineyard groups and labels `non`/`oui`/`sain` at 80/80/44. | Grouped exploratory evaluation on original source labels and restricted fitted training-specimen replay exist. Biological identities, mapping to wavelengths, units, calibration and independent final-weight validation remain unverified. | Mean spectra contain no spatial grid. Reshaping vectors cannot recover a biological scene. | Spatial pixels and pixel targets are absent. | No suitable longitudinal series. | Spatial imagery and pixel georeferencing are absent. |
| USDA tomato bacterial leaf spot candidate. The repository records a discontinued partial acquisition and no usable complete archive. | Unassessed locally. File schema, labels, calibration and group identity require verification. | Spatial task suitability unverified locally. | Pixel label availability unverified. | Longitudinal observations are reported in the repository, but local identity, cadence and 21-day outcome coverage remain unverified. | CRS and georeferencing unverified. |
| Synthetic hyperspectral fixtures. The HDF5 cube is 128 × 128 × 64. GIS fixtures include 64 × 64 × 8 and 32 × 32 × 204 GeoTIFFs. | Synthetic feature and loader checks only. | Synthetic patch software checks now, with a scene-held-out experiment proposed below. | A procedural mask could verify segmentation plumbing in a separate experiment. Current outputs assign one value per patch. | No observed disease progression. | Supports georeferenced raster and anomaly visualization demonstrations with synthetic coordinates. |

Dataset findings are based on [dataset documentation](DATASET_DOCUMENTATION.md), the [Botrytis suitability audit](dataset_suitability_assessment.md), and [F6.11 evaluation results](phase_f6_11_neural_evaluation_results.md). Keep the sources separate. Sensor, pathogen, calibration, label definition and collection protocol can all confound a pooled class comparison.

## 4. Existing architecture audit

The default inputs for all three families are floating-point `[B, 1, 204, H, W]`. F7.4 uses `float32` and `H = W = 8`. All three `forward()` methods return raw `[B, 2]` logits at the proposed class count. Embeddings use `[B, D]`. The defaults and F7.4 parameter counts below were verified by summing `p.numel()` over instantiated parameters.

| Model | Tensor path | Default embedding / parameters | F7.4 embedding / parameters |
| --- | --- | --- | --- |
| `Compact3DCNN` | Padded `7 × 3 × 3` convolution, then padded `5 × 3 × 3` convolution with stride 2. Both use BatchNorm3d and GELU. Adaptive pooling to `1 × 2 × 2` precedes flattening, linear projection, LayerNorm, GELU and dropout. A linear head emits logits. | 64 / 32,706 | 16 / 2,322 |
| `CompactVisionTransformer` | Unpadded strided Conv3d projects volumes to tokens. A learned class token and learned positional embeddings feed pre-normalized attention and MLP blocks with residual connections. LayerNorm of the class token produces the embedding. A linear head emits logits. | 64 / 149,314 | 16 / 21,794 |
| `Hybrid3DCNNViT` | Both branches receive the same input. Concatenated embeddings are projected `128 → 64` by default or `32 → 16` in F7.4, followed by LayerNorm, GELU, dropout and a linear classifier. The two branch heads remain in the state dict and receive no gradients from hybrid classification. | 64 fused / 190,534 | 16 fused / 24,710 |

**Input validation and training.** CNN `forward()` checks rank, channel count and band count. ViT `forward()` checks rank, bands and the capacity of 1,025 positional slots including the class token. Its projection expects one channel and a volume at least as large as its kernel. The hybrid calls the branch `embed()` methods directly, bypassing those explicit standalone forward checks. Validate single-channel, 204-band, finite 8 × 8 inputs before either training or inference. `HyperspectralPatchDataset` takes HWC cubes here, returns `[1, 204, 8, 8]` tensors and can map string labels to integer IDs. It assigns the supplied scene label to every indexed patch. `Trainer` uses cross-entropy with integer targets, AdamW, gradient clipping, a validation-loss scheduler and best-weight restoration with early stopping. It seeds inside the trainer, so seed before model construction as well and set Torch thread limits explicitly. Existing tests cover 204-band updates and checkpoint round trips using synthetic inputs.

**CPU cost.** The first CNN convolution produces `[B, base_channels, 204, 8, 8]`, making its volumetric activations and workspaces relevant even with small parameter counts. The second convolution produces `[B, 2 × base_channels, 102, 4, 4]`. Attention work grows quadratically with sequence length, while the positional table caps sequence size. The F7.4 grid uses 69 tokens and two heads. Keep patches at a fixed size and bound batch memory even when the source scene has more pixels.

**Checkpoint and inference contracts.** `save_checkpoint()` stores weights and metadata plus a JSON sidecar with a digest. The spatial loader limits files to 256 MiB, hashes the exact bytes against a caller-supplied trusted SHA-256 before deserialization, loads onto CPU with `weights_only=True`, checks payload structure, band and class counts, and requires a recognized training status. It loads the supplied model strictly by default. Shape checks cannot establish semantic compatibility, so pin architecture configuration, class order, band order and preprocessing separately. `InferenceInterface` switches to eval mode and returns logits or class softmax under `no_grad()`. The loader accepts `synthetic_smoke_test_only`, while the interface rejects that status and admits `trained_not_validated` or `evaluated_on_real_data` for internal use. Neither status grants public eligibility. F6.11's VINIoT replay uses separate fitted artifacts and provides no spatial inference path.

Source evidence: [spatial modules](../src/ml/deep_learning/), [model documentation](MODEL_DOCUMENTATION.md), and [public inference gate](../backend/app/api/inference.py).

## 5. Spectral-band coverage findings

The ViT uses kernel and stride `(patch_spectral, patch_height, patch_width)` with zero padding and unit dilation. Each axis of length `L` contributes `floor(L / K)` complete windows for patch length `K` when `L ≥ K`. Remainders along any axis fall outside projection. On an 8 × 8 patch the two spatial axes divide exactly by four.

| Configuration | Projection grid | Data tokens / total with class token | Spectral coverage |
| --- | --- | --- | --- |
| Default spectral size 16 | `12 × 2 × 2` | 48 / 49 | Zero-based indices 0–191 covered. Indices 192–203 (bands 193–204) are omitted. |
| Proposed spectral size 12 | `17 × 2 × 2` | 68 / 69 | All 204 indices covered because `17 × 12 = 204`. |

An eval-mode probe changed only the last 12 input bands. It left the default projection unchanged and changed the proposed projection. The result also applies to the ViT branch of the hybrid. The hybrid's separate CNN branch receives all 204 bands. Changing spectral patch size changes the ViT projection weight shape, so a default checkpoint cannot serve as the strict-load checkpoint for the proposed configuration.

## 6. Proposed F7.4 synthetic experiment configuration

| Setting | Proposed value |
| --- | --- |
| Full scene and label design | 32 × 32 × 204 HWC `float32` per scene. Two balanced scene classes, `synthetic_class_a` = 0 and `synthetic_class_b` = 1. Each complete patch inherits its scene class. |
| Scene allocation | 12 training, 4 validation and 4 test scenes, with 6, 2 and 2 scenes per class respectively. |
| Patch extraction | 8 × 8 with stride 8, no overlap and fixed row-major extraction. Use `spectral_axis=2`, 204 bands and finite data. Each scene yields 16 patches, giving 192 / 64 / 64 patches by split. |
| Batch and runtime setup | Batch size 8 for train, validation, test and prediction. `num_workers=0`, `drop_last=False`, shuffle training only with a seeded generator. CPU, four intra-op threads, one inter-op thread, float32, no mixed precision. |
| CNN | One input channel, 204 bands, base channels 4, embedding 16, classes 2, dropout 0.25. |
| ViT | 204 bands, embedding 16, depth 1, heads 2, MLP 32, spectral patch 12, spatial patch 4 × 4, classes 2, dropout 0.1. Each head has width 8. |
| Hybrid | Fusion width 16, classes 2, dropout 0.25. Train the hybrid as the initial experiment. |
| Optimization | Seed 42, 10 epochs maximum, AdamW learning rate `1e-3`, weight decay `1e-4`, gradient clip norm 1 and early-stopping patience 2. Pass the validation loader for best-weight selection. |
| End-to-end smoke run | Six separate 16 × 16 × 204 scenes, two per split and one per class per split. Four patches per scene, eight per split. Batch 4 for two train, two validation and two test batches. One CPU epoch at four threads. Use dedicated scene IDs and random streams, then verify checkpoint reload and map assembly on a smoke test scene. |

Generate class information through spatial and spectral structure with independent per-scene nuisance variation. One starting design uses low-amplitude horizontal or vertical period-four modulation applied over a fixed multi-band response, with balanced random phase, per-scene baseline and gain sampled from shared distributions, and independent per-pixel noise. Both directions produce complete periods within each patch. Avoid class-specific brightness, georeferencing, file order or noise distributions. Fit directly on 204 bands with no PCA. Use a training-only baseline from mean spectra or a spatial-shuffle control if checking whether the designed spatial cue matters. All scores would describe generator performance.

**Measured in this audit.** With Python 3.14.6, PyTorch 2.15.0+cpu, CUDA unavailable and four intra-op threads, an in-memory proposed-hybrid batch collated to `[8, 1, 204, 8, 8]` with `int64` targets. Forward and backward produced finite logits, loss and gradients for the used parameters. Median model forward/backward time was about 0.049 s across six post-warm-up batches already in memory. The probe excluded the optimizer, I/O, validation, export and process startup. It did not measure peak memory or a full epoch.

**Estimates for F7.4.** All 20 float32 cubes occupy about 15.94 MiB. An input batch uses 0.40 MiB, the first and second CNN convolution outputs about 1.59 and 0.40 MiB respectively, and a dense two-head attention score tensor about 0.29 MiB. Hybrid float32 parameters occupy about 0.094 MiB. These sizes exclude saved intermediates, optimizer state, CPU library workspaces, allocator overhead and Python/PyTorch/Rasterio. Reserve 1 GiB of free RAM initially and record peak process memory during the smoke run. The full cap is 240 training batches, up to 80 validation batches, and eight final test batches. The measured model-only rate extrapolates to about 12 seconds for 240 forward/backward passes. Budget under one minute for the smoke workflow and 1–3 minutes for a full hybrid workflow, allowing for startup, data generation, optimization, validation, checkpointing and maps. These are planning allowances to verify locally.

## 7. Leakage prevention strategy

1. Allocate balanced split membership by scene before creating patches. Derive deterministic, distinct NumPy random streams from seed 42 with separate streams for smoke, train, validation and test scenes. Record scene identifiers, generator settings, seeds, labels and cube content hashes. Reject matching scene IDs or content hashes across splits. Use the scene ID in the dataset's required `plant_id` provenance field solely as a grouping key for synthetic input.
2. Construct loaders from separate scene inventories. Apply augmentation only within training scenes and fit any later normalization or feature transforms on training data. Keep thresholds, preprocessing and checkpoints fixed before evaluating test scenes.
3. Report per-scene summaries, an aggregate from per-scene predictions, and patch diagnostics with their denominators and shared provenance. For example, average the two class scores across each scene's patches and take the highest mean. Four test scenes supply four scene-level observations. The 64 patches help locate prediction errors within those scenes.
4. For any later biological work, group by verified plant or plot identity across organs, tiles and dates. Check duplicate content and acquisition confounders. Reserve independent trials, sites or seasons as appropriate to the intended evaluation. Report biological sample counts at the validation unit and treat repeated observations as dependent.

## 8. Tiled spatial prediction design

1. Use a fitted hybrid from the synthetic run and pin the exact configuration, class map, source provenance, preprocessing and checksum in a local run manifest. Load with `load_checkpoint()` in strict mode using `synthetic_smoke_test_only`, then execute the model locally in eval mode under `torch.inference_mode()`. This path keeps the artifact's synthetic status and avoids the `InferenceInterface` status restriction. Never register it for disease inference.
2. Predict one local synthetic 32 × 32 × 204 float32 scene at a time. Use an axis-aligned GeoTIFF with a synthetic CRS/affine for the GIS exercise, for example EPSG:32643 and 1 m source pixels. Validate the declared band order, shape, transform and masks. Use 16 × 16 raster windows aligned at source origin `(0, 0)`, with overlap zero. `generate_tiles()` and `read_tile()` supply offsets and masked HWC values. Each full window is about 0.20 MiB before masks and supplies four 8 × 8 model patches. Queue at most eight patches per invocation.
3. Convert valid patches to `[B, 1, 204, 8, 8]` and apply the same preprocessing as training. Skip a patch if any required value is nodata or non-finite. For a non-multiple edge, score complete patches only and leave the remainder transparent in a full-extent preview. Map each patch's source offset to `(row // 8, col // 8)`. Reject duplicate writes and distinguish invalid patches from missing work.
4. Store the authoritative output on the patch grid. The aligned 32 × 32 fixture yields a 4 × 4 grid and the source affine multiplied by `Affine.scale(8, 8)`. Use `uint8` class IDs with nodata 255 and optional float32 softmax scores with NaN nodata. For uneven sizes the coarse grid spans the complete-patch extent. When needed for display, repeat each grid value over its source footprint with nearest-neighbor rendering and leave incomplete edges as nodata. Preserve source CRS and record class mapping and artifact digest. `stitch_tiles()` reconstructs source reflectance-band values, so use a separate placement operation for model outputs.
5. Label the map **Synthetic patch classification**. Each coarse cell summarizes an 8 × 8 input region. Repeating that value for display supplies no per-pixel labels or lesion boundaries. Softmax scores describe synthetic class assignments, and colored area supplies no infected-acreage estimate.

## 9. Temporal forecasting prerequisites

- Define the target at forecast issue time `t` and verify it at `t + 21 days`, with a prespecified observation tolerance. Examples are confirmed onset among disease-free plots or a measured change in severity on a fixed scale. Establish eligibility, missing-follow-up and censoring rules.
- Collect repeated, registered hyperspectral observations and independently verified outcomes on the same identified plants or plots. Cover enough time for input history and 21-day follow-up at many forecast origins. Include appropriate controls, acquisition calibration, recorded weather and management history, and replication across fields and seasons.
- Limit inputs to information available at `t`, including any forward weather forecast as issued at that date. Use chronological evaluation that keeps related biological groups together and prevents overlapping training windows or their target periods from leaking into holdouts. Reserve independent sites or seasons for final validation where the intended use calls for that transfer.
- Predefine persistence and prevalence baselines as applicable, horizon-specific metrics, probability calibration, and uncertainty at the biological grouping level. A historical slider can display time-stamped observations once available. A dated retrospective visualization alone does not establish predictive validity.

## 10. F7.4 implementation acceptance criteria

| Area | Evidence required before calling F7.4 complete |
| --- | --- |
| Reproducible workload | Seed, complete model settings, split manifest and content hashes reproduce the expected scene and patch counts. Every scene appears in just one split. Smoke and full evaluation use distinct scenes. |
| Model compatibility | Confirm the 17 × 2 × 2 ViT grid and sensitivity to the final spectral window. Verify `[B, 2]` finite logits and loss, finite gradients in both branches, and an optimizer update in a parameter used by the hybrid forward path. Verify finite validation and test outputs. |
| Training and reporting | Complete the one-epoch smoke workflow first. Run the bounded full experiment with validation-only model selection and one held-out evaluation after freezing the configuration. Report scene-level results, patch diagnostics, runtime, thread count and measured peak memory. Any observed scores describe synthetic performance. |
| Checkpoint identity | A trusted digest and pinned manifest allow a strict reload with matching predictions on fixed probes. Wrong checksum or incompatible settings fail. Synthetic checkpoint metadata and local execution are explicit. |
| Mapping and reconstruction | Tiled and untiled execution on the same valid patch grid agree within documented numerical tolerance, with exact class placements for stable decisions. Verify each valid patch is written once. Reopen the export and check grid shape, CRS, transform and nodata. Check a masked patch and uneven raster edges. |
| Scientific scope | No public eligibility, biological validity, disease segmentation, forecast accuracy or infected-acreage claims arise from the synthetic run. |

## 11. Scientific limitations

The local tomato cubes lack verified class-diverse spatial training and independent spatial labels. A plant-level inoculation label or a manually selected ROI cannot serve as a validated lesion mask. Repeated observations, labels copied to patches and multiple pixels all share a biological source. VINIoT provides evidence of exploratory mean-spectrum discrimination under its source labels, with limited vineyard coverage and unverified independent biological identity. A common band count offers no evidence that two data sources share wavelengths or units. GIS coordinate placement and acreage are geometry operations. Connecting either to disease burden requires verified spatial labels, calibrated acquisition, independent evaluation and uncertainty reporting.

The synthetic experiment can reveal pipeline errors and test sensitivity to generated patterns. Any apparent generalization is limited to held-out scenes from that generator. Scientific forecasting requires longitudinal outcome data and horizon-specific validation.

## 12. Recommended F7.4 implementation sequence

1. Specify the synthetic scene generator, label map, split manifest and fixed patch grid. Check scene balance and duplicate isolation before constructing loaders.
2. Instantiate the compact hybrid and verify band coverage and input/output contracts. Run the six-scene smoke workflow, including strict checkpoint reload and timed prediction.
3. Verify tile placement, georeferencing and nodata against untiled prediction on smoke scenes. Measure elapsed time and peak memory before starting the larger workload.
4. Run the 20-scene experiment with validation-only selection and evaluate the frozen checkpoint on held-out scenes. Produce synthetic patch maps and report scene and patch counts alongside observed results.
5. Review artifact metadata, map labels and eligibility boundaries. Keep the real spatial classification, segmentation and three-week forecasting milestones conditional on their scientific prerequisites.
