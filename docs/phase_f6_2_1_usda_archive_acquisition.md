# TerraSpectra - Phase F6.2.1 USDA Archive Acquisition

## Status

NO-GO for F6.2.2. The USDA archive download resumed successfully but was stopped by the operator after the transfer showed very low sustained throughput. The existing partial archive was preserved and was not overwritten.

## Repository and integrity

- Branch: `main`
- HEAD: `b71174efc010487886328c198afa589e34130a4e`
- Previous partial size: `2874097664` bytes
- Final partial size at stop: `2886455296` bytes
- Expected size: `16531945854` bytes
- Remaining: `13655490558` bytes
- Progress: `17.46%`
- Archive remains ignored by Git because `data/raw/` is ignored.
- No staging or commit was performed.

## Official metadata

The Figshare article metadata at article `26046328`, version `2`, matches the previously recorded archive:

- Filename: `tomato_leaf.zip`
- File identifier: `47085031`
- Size: `16531945854` bytes
- Supplied and computed MD5: `77bbf35ab67b8893e66fd68c660905ea`
- License: CC BY 4.0
- Download URL: `https://ndownloader.figshare.com/files/47085031`

## Range and download

A 1 MiB range probe at byte `2874097664` returned `206 Partial Content`, with:

- `Content-Range: bytes 2874097664-2875146239/16531945854`
- Probe size: `1048576` bytes
- Temporary probe files removed

The resume command used `curl.exe --continue-at -` on the existing archive and explicitly printed that it resumed at byte `2874097664`. It did not run concurrently with another transfer and did not delete or overwrite the archive. It was stopped because the endpoint provided only approximately 100 KiB/s in the session, making sustained completion impractical.

The official MD5 and SHA-256 have not been calculated for the partial file. The ZIP structure has not been inspected and extraction has not started.

## Storage

- Free storage: `84288606208` bytes (`78.49 GiB`)
- Remaining download size: approximately `12.72 GiB`
- Required additional margin after download: at least `10 GiB`
- Estimated free space after completion: `65.77 GiB`

The 10 GiB operational margin is currently satisfied. Additional uncompressed extraction storage will require a separate plan.

## Deliverables

Created:

- `src/data/inspect_usda_archive.py`
- `tests/test_usda_archive_inspection.py`
- `data/processed/reports/phase_f6_2_1_usda_archive_manifest.json`
- `data/processed/reports/phase_f6_2_1_usda_archive_inventory.csv`
- `docs/phase_f6_2_1_usda_archive_acquisition.md`

The inventory CSV intentionally has no member rows because the ZIP is incomplete and must not be described as inspectable.

## Resume command

Run this exact command from the repository root in a separate PowerShell terminal:

```powershell
curl.exe --location --fail --retry 20 --retry-delay 5 --retry-all-errors --connect-timeout 30 --continue-at - --output "data/raw/external/usda_tomato_bacterial_leaf_spot/tomato_leaf.zip" "https://ndownloader.figshare.com/files/47085031"
```

After completion, size and checksum verification must pass before running:

```powershell
& .\.venv\Scripts\python.exe src\data\inspect_usda_archive.py
& .\.venv\Scripts\python.exe -m pytest -q tests/test_usda_archive_inspection.py
```

## Limitations

No biological organization, labels, calibration files, ZIP safety findings, or selective extraction strategy can be verified until the official archive is complete and checksum-verified. No full extraction or model training was performed.
