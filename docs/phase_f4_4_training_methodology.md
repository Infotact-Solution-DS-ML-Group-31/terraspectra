# Phase F4.4 — Training Methodology

## Dataset splitting

The deep-learning patch dataset does not choose labels or splits. Biological plants must be split by the existing F4.3/F4.2 grouping utilities before patches are generated. Patches from one plant must remain in one fold.

## Preprocessing and weak labels

Learned preprocessing must be fit only on training observations. The patch indexer does not infer lesion masks or disease labels. A whole-cube plant label copied to patches is a documented weak-label assumption and may require plant-level aggregation.

## Training

The trainer uses deterministic seeds, AdamW, cross-entropy, gradient clipping, plateau scheduling and early stopping. Mixed precision is disabled unless explicitly supported. Real training remains blocked until a valid dataset passes the readiness gate.
