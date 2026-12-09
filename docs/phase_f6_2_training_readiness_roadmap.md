# Phase F6.2 — F6.3 Training Readiness Roadmap

## Ingestion

- Add a USDA-specific inspection and ingestion adapter after archive contents are verified.
- Preserve source DOI, version, filename, sensor, experiment, plant, leaf, day and annotation provenance.
- Keep VIS-NIR and SWIR as separate sensors until official wavelength/calibration metadata is resolved.
- Implement only safe ZIP entry extraction with size, path and executable-content checks.

## Dataset preparation

- Build a standardized sample inventory without inferring unknown IDs.
- Verify wavelength vectors, band counts, measurement units and radiometric calibration.
- Detect exact duplicates, near-duplicates and repeated plant/leaf observations.
- Maintain source-separated preprocessing and labels.

## Splitting

- Prefer plant-level leave-experiment-out or grouped cross-validation.
- If individual plants are unavailable, group by the strongest documented experiment/replicate key.
- Keep all days and patches from a plant or experiment in the same fold.
- Verify class completeness and sufficient independent support before training.

## Classical baseline

- Use only after a standardized spectral feature table is produced.
- Fit StandardScaler, SNV or source-specific transformations inside each training fold.
- Train dummy, logistic regression, RBF SVM and random forest.
- Record metrics only after leakage-safe grouped evaluation.

## Deep learning

- Extract patches only after calibration, mask/ROI and patch-stride rules are verified.
- Preserve patch provenance in a manifest.
- Use CPU for an initial 16-band or subset smoke-test only; local 3D-CNN/ViT training may require Colab or cloud GPU because the current environment is CPU-only and the GT 740M is unsuitable.
- Store state dict plus metadata, checksum and class mapping.

## Artifact and registry integration

- Use a versioned model artifact format.
- Include architecture, spectral bands, wavelength/sensor provenance, preprocessing, class mapping, training groups, metrics and checksum.
- Promote only `evaluated_on_real_data` entries to public inference.

## Memory and infrastructure

- Actual environment: 15.93 GB RAM, CPU-only PyTorch 2.15.0, no CUDA, 84.59 GB free C drive.
- Classical and small prototype jobs are feasible locally.
- Large deep-learning experiments need external GPU capacity or careful streaming/batched preprocessing.
