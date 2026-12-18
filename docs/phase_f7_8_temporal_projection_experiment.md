# F7.8 Synthetic temporal projection and evaluation

The seed-42 experiment fits an ordinary least-squares line to the procedural stress fractions on simulation days 0, 7, 14, 21, and 28. The line has an intercept of `0.123632812500` at day zero and a slope of `0.004380580357` fraction units per day. Persistence repeats the last observed fraction, `0.2470703125`. The projection origin is day 28. The runner computes the fit and all projections before generating the three holdout observations. The fit uses the historical stress fractions and elapsed simulation days, with no holdout-based preprocessing or model selection. Outputs are clipped to [0, 1] if needed. The evidence retains the raw predictions and a clipping flag for each horizon. None of the three approved predictions needed clipping. [Simulation details](phase_f7_7_synthetic_temporal_sequence.md) · [Projection report](../data/processed/reports/synthetic_temporal/projection_results.json)

## Held-out observations and errors

The target is the fraction of scene pixels inside the simulator’s stress mask. Fractions and errors in the tables are rounded to six decimals. Signed error is predicted fraction minus observed fraction. Multiplying an error by 100 gives percentage points.

| Horizon | Simulation day | Valid / normal / stress pixels | Observed fraction | Trend fraction | Persistence fraction | Trend signed / absolute error | Persistence signed / absolute error |
| ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| 7 days | 35 | 1,024 / 733 / 291 | 0.284180 | 0.276953 | 0.247070 | −0.007227 / 0.007227 | −0.037109 / 0.037109 |
| 14 days | 42 | 1,024 / 690 / 334 | 0.326172 | 0.307617 | 0.247070 | −0.018555 / 0.018555 | −0.079102 / 0.079102 |
| 21 days | 49 | 1,024 / 647 / 377 | 0.368164 | 0.338281 | 0.247070 | −0.029883 / 0.029883 | −0.121094 / 0.121094 |

| Model | MAE (fraction) | RMSE (fraction) | Mean signed error (fraction) |
| --- | ---: | ---: | ---: |
| Linear trend | 0.018555 | 0.020732 | −0.018555 |
| Persistence | 0.079102 | 0.086213 | −0.079102 |

The linear trend had lower absolute error at all three horizons in this run. Both models underestimated the procedural fraction. The same scene produced both the historical and held-out observations, so the comparison describes one simulator trajectory. It provides no independently validated disease accuracy, date of fungal infection, or real three-week lead time. The projection has no uncertainty interval or future pixel-level output and provides no basis for agricultural treatment decisions. [Evaluation report](../data/processed/reports/synthetic_temporal/evaluation_summary.json) · [Horizon CSV](../data/processed/reports/synthetic_temporal/temporal_predictions.csv) · [Projection figure](../data/processed/reports/synthetic_temporal/temporal_projection.png)

## Reproduction and API

```powershell
.\.venv\Scripts\python.exe -m src.ml.run_synthetic_temporal --seed 42 --output-dir data/processed/reports/synthetic_temporal_reproduction
```

The offline runner produced five JSON reports, one CSV, and two PNGs. The read-only API validates the pinned files before serving timeline, observation, projection, or evaluation data. Those responses carry synthetic provenance, with scientific validation, independent real validation, and public inference eligibility set to `false`. [Evidence directory](../data/processed/reports/synthetic_temporal/) · [API reference](API_REFERENCE.md#synthetic-temporal-demonstration-f77f78)

## Verification

| Check | Result |
| --- | --- |
| Python syntax checks | Passed for the offline runner, backend modules and new tests. |
| Temporal tests | 48 passed, one Windows symlink skip, and one Starlette `TestClient` deprecation warning. |
| Existing spatial API and service tests | 30 passed, two Windows symlink skips, and the same Starlette warning. |
| FastAPI `TestClient` | All five GET routes returned HTTP 200 on approved evidence, including all five historical days. Held-out and unscheduled observation days returned HTTP 404. Malformed day paths returned HTTP 422. Missing, invalid, altered, and oversized reports produced the expected availability and HTTP 503 responses. |
| Existing inference | Public inference returned HTTP 503 `model_unavailable`. The existing spatial regression verified the restricted VINIoT replay gate. |
| Evidence integrity | All eight temporal artifact pins and seven existing spatial API pins matched. The VINIoT registration dry run verified nine frozen report fingerprints. |

The browser and frontend were outside this phase. The timeline metadata, row-major masks, scalar projection points, and separate held-out metrics are available for the F7.9 frontend. The synthetic projected raster fixtures support a separate GIS area demonstration. [GIS scope](phase_f7_7_synthetic_temporal_sequence.md#reproduction-and-gis-scope)
