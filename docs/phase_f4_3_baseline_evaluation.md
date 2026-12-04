# Phase F4.3 — Baseline Evaluation

## Status

**NO-GO for real supervised evaluation.**

No real model was trained or registered as validated. The generated registry status is `unavailable`, and no accuracy, precision, recall, F1 or ROC-AUC values are reported as real performance.

## Scientific blockers

- Only three cubes are available locally.
- All available cubes belong to one pathogen class.
- The full metadata describes 49 plants, but 901 of 904 observation cubes are unavailable.
- Control and *B. cinerea* spectral cubes are absent locally.
- Wavelength metadata and calibration are not comparable across all available cubes.
- The metadata is confounded by replicate, weather, integration time and organ distribution.

## Task decisions

| Task | Decision |
|---|---|
| Binary disease classification | NO-GO |
| Multiclass classification | NO-GO |
| Disease severity estimation | NO-GO |
| Segmentation | CONDITIONAL-GO |
| Early disease detection | CONDITIONAL-GO |
| Temporal forecasting | NO-GO |

The classical training code and tests remain available for a future acquisition that passes the documented readiness gate.
