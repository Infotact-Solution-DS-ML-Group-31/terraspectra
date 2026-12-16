
# VINIoT Derived Specimen Features

## Original Dataset

- Title: Spectral dataset of grapevine diseases
- Author: Maxime Ryckewaert
- Repository: Mendeley Data
- Version: 1
- Year: 2022
- DOI: 10.17632/b33r2dzng8.1
- Source: https://data.mendeley.com/datasets/b33r2dzng8/1
- License: Creative Commons Attribution 4.0 International
- License URL: https://creativecommons.org/licenses/by/4.0/

## Derived Dataset

File: viniot_specimen_features.csv

The TerraSpectra project derived this feature dataset
from the original VINIoT spectral observations.

Processing includes:

- Aggregation of 425,847 spectral observations into
  204 candidate specimens.
- Calculation of specimen-level mean spectral features.
- Preservation of the original 204 spectral columns.
- Preservation of original labels non, oui and sain.
- Inclusion of specimen metadata and feature fingerprints.

The derived dataset is provided under CC BY 4.0 with
attribution to the original dataset author.

## Integrity

SHA-256:

77dd1a08fff84ba42c96349d9db24cae7fde673fbbe38b1ab43d3abfdd336611

Git line-ending conversion must remain disabled for
this CSV to preserve its byte-level fingerprint.

## Usage Restrictions and Scientific Limitations

The TerraSpectra experimental prediction service uses
these specimens exclusively for training-specimen replay.

All 204 specimens were included in final model training.

The derived features do not establish independent
biological validation, calibrated spectral measurements
or validated crop disease forecasting.

Original class meanings and exact wavelength mappings
remain unverified.

No endorsement by the original dataset author is implied.


## F6.11 derived evidence attribution

The same source credit and license reference apply to source-derived spectral data in `data/processed/reports/viniot_spectral/` and `data/processed/reports/viniot_spectral_final_candidates/`. TerraSpectra changes include grouping, training-only normalization/standardization, model fitting, out-of-fold predictions, metrics and numerical parity references (including transformed specimen spectra). Fitted artifacts and manifests are under `data/processed/models/`; export evidence is `data/processed/reports/viniot_spectral_artifact_export.json`. No raw source archive is included. Preserve attribution and indicate modifications when redistributing source-derived data. The recorded source license does not declare a software license for TerraSpectra or imply endorsement. Research-only execution restrictions describe application behavior, not additional restrictions on the source CC BY license. Confirm publication authorization and source license before redistribution.
