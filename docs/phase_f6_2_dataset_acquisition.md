# Phase F6.2 — Real Dataset Acquisition

**Audit date:** 2026-12-09
**Scope:** Official-source investigation and acquisition readiness.

## USDA bacterial leaf spot

- **DOI:** `10.15482/USDA.ADC/26046328`
- **Repository:** Ag Data Commons / Figshare
- **Dataset version:** 2
- **Publication:** 2024-11-18
- **License:** CC BY 4.0
- **Archive:** `tomato_leaf.zip`
- **Figshare size:** 16,531,945,854 bytes (15.395 GiB)
- **Official MD5:** `77bbf35ab67b8893e66fd68c660905ea`
- **Download URL:** `https://ndownloader.figshare.com/files/47085031`
- **Acquisition status:** Partial; a partial transfer is present but the complete archive was not acquired.
- **Integrity verification:** Pending; the official MD5 is not claimed to have been matched.
- **Extraction status:** Not performed.
- **Supervised training readiness:** Conditional, not established.

The Figshare API exposes one public file and range-request support was verified with a 1,024-byte probe. Download status and integrity must be confirmed against the archive bytes before file extraction or inspection.

The research article describes two hyperspectral sensors: PIKA-L VIS-NIR, approximately 300 bands from 385.63 to 1027.18 nm, and PIKA-NIR320 SWIR, 168 bands from 890.68 to 1719.81 nm. It reports tomato leaf measurements validated against pathogen populations over seven consecutive days. The archive's plant, leaf and experiment identifiers, exact file structure and sample joins remain unverified until content is inspected.

## Original Botrytis dataset

- **DOI:** `10.71782/DATA/MPCTZC`
- **Current official release:** version 1, released 2026-09-08
- **License:** CC BY 4.0
- **Local metadata:** 904 observations
- **Metadata plant model:** replicate plus sample; 49 distinct combined plant identifiers
- **Classes in metadata:** B. cinerea, B. pseudocinerea and control observations
- **Bands:** 204
- **Local cubes:** 2436, 2973 and 3079

The public Dataverse API currently lists only three NPZ examples and three raw ZIP examples. The local cubes all correspond to B. pseudocinerea. No healthy or B. cinerea cube is locally available. Metadata rows, leaves and repeated observations must not be counted as independent plants.

## Existing Zenodo dataset

Zenodo record `15800414`, version 1, license CC BY 4.0, was previously acquired and checksum-verified. It contains 16 MAT files with 550 final-axis positions and no embedded wavelength vector. Array ranges differ substantially between the BOTRYTIS and healthy files. Four exact healthy duplicate pairs were found. Biological plant IDs and experimental grouping are unknown. Decision: **NO-GO** for pooling or training.

## Alternaria dataset

DataverseLV record `MODVMZ`, version 1, released 2026-02-16, license CC BY 4.0, reports 13 plants across five trials and 204-band Specim IQ NPZ examples. Only three public example cubes are listed. The available cubes do not provide a healthy/control class for a balanced split. Wavelength vectors and exact calibration remain unresolved. Decision: **NO-GO** for supervised evaluation in its public subset.

## Alternative datasets

- **Apple fire blight:** DOI `10.57745/R6AMN3`; Specim IQ 400-1000 nm, 512x512, 15-day longitudinal acquisitions and symptomatic-pixel CSV annotations. Official access was bot-protected in the available fetch environment; no verified manifest or local acquisition.
- **Apple scab:** 960-2490 nm SWIR, two seedlings only, 256 bands, 6 nm sampling. Separate species and extremely limited independent biological support; NO-GO for the primary tomato objective.
- **Longitudinal ToBRFV:** 167 tomato and 180 pepper plants, 29-day multispectral/RGB longitudinal study, RT-qPCR confirmation, CC BY 4.0. It is a separate modality and was published for ToBRFV; not a substitute for hyperspectral tomato bacterial leaf spot training.
