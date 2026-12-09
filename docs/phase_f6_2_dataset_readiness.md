# Phase F6.2 — Dataset Readiness

## Readiness matrix

| Candidate | Binary classification | Multiclass | Spectral-spatial DL | Segmentation | Temporal | 21-day forecast | GIS |
|---|---|---|---|---|---|---|---|
| USDA bacterial leaf spot | CONDITIONAL GO | CONDITIONAL GO only if classes and joins resolve | CONDITIONAL GO | CONDITIONAL GO with spatial annotations | CONDITIONAL GO | UNKNOWN | NO-GO |
| Original Botrytis | NO-GO | NO-GO | NO-GO | CONDITIONAL GO | CONDITIONAL GO at descriptive level | UNKNOWN | NO-GO |
| Zenodo tomato HSI | NO-GO | NO-GO | NO-GO | UNKNOWN | NO-GO | NO-GO | NO-GO |
| Alternaria public subset | NO-GO | NO-GO | NO-GO | UNKNOWN | NO-GO | NO-GO | NO-GO |
| Apple fire blight | CONDITIONAL GO | CONDITIONAL GO | CONDITIONAL GO | CONDITIONAL GO | CONDITIONAL GO | CONDITIONAL GO in 15-day horizon | NO-GO |
| Apple scab | NO-GO | NO-GO | NO-GO | CONDITIONAL GO | CONDITIONAL GO | UNKNOWN | NO-GO |
| ToBRFV multispectral | NO-GO for hyperspectral pooling | NO-GO | NO-GO | NO-GO | CONDITIONAL GO for separate modality | CONDITIONAL GO for separate modality | NO-GO |

## Selected primary dataset

**USDA bacterial leaf spot** is the strongest candidate because it provides healthy/infected longitudinal measurements and official pathogen population validation. It will remain `CONDITIONAL GO` until archive integrity, archive structure, plant/leaf identifiers and sensor joins are verified.

## Scientific blockers

- Exact unique plant counts are unknown until official files are inspected.
- It is not valid to assume 228 leaves means 228 independent plants.
- The two sensor ranges must not be concatenated or wavelength-aligned without calibration documentation.
- Repeated leaves and time points must remain within one biological group.
- Patches from a single plant or image must not become independent evaluation rows.

## Preliminary split decision

No final split is proposed without the official file inventory. For plant-level cross-validation, a strong holdout must contain complete sensor, class, replicate and acquisition-day coverage. If plant identifiers are unavailable, experiment-level grouping is the next acceptable unit; otherwise the result must remain exploratory.
