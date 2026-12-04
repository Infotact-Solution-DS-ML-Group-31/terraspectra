# Phase F4.3 — Dataset Acquisition

## Selected source

The existing official tomato *Botrytis* dataset (Dataverse DOI `10.71782/DATA/MPCTZC`; CC BY 4.0) was selected for initial metadata and calibration inspection. It provides 904 documented image records, 49 biological plants, pathogen/control labels, acquisition dates and Specim IQ identifiers.

Only 3 of 904 calibrated cubes are present locally: IDs `2436`, `2973`, and `3079`. All three are *B. pseudocinerea*. Therefore a balanced real-disease experiment is not locally available.

## Acquisition findings

- USDA tomato bacterial leaf spot: `10.15482/USDA.ADC/26046328` was investigated as a possible official alternative. The 15.4 GB archive was not downloaded because the page did not provide a verified local file manifest and no safe selective extraction path was established.
- Dataverse tomato *Botrytis*: official metadata and license are available. The full dataset repository limits locally uploaded captures/cubes and the full cubes require a separate acquisition request.
- Apple fire blight: `10.57745/R6AMN3` was investigated as a separate crop-specific dataset. Access was bot-protected and no verified crop-specific archive manifest was obtained. It was not merged with tomato data.

## Local evidence

| Item | Result |
|---|---|
| Metadata observations | 904 |
| Independent plants | 49 |
| Local cubes | 3 |
| Local classes | *B. pseudocinerea* only |
| Wavelength-calibrated cube | 2436 (397.32–1003.58 nm) |
| Band-indexed cubes | 2973, 3079 |

The same 904 metadata records contain 20 *B. cinerea* plants, 20 *B. pseudocinerea* plants and 9 control plants. The local cube scarcity and class mismatch prevent real supervised classification.
