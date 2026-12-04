# Phase F4.5 — Upload and Security

## Limits

- Maximum upload size: 256 MiB.
- Maximum HTTP request body for uploads: 256 MiB (multipart framing is included).
- Maximum estimated uncompressed array: 512 MiB.
- Maximum temporary stored upload quota: 1 GiB.
- Maximum spectral bands: 4096.
- Maximum array dimension: 4096.
- Maximum element count: 268,435,456.
- Maximum concurrent validations: 2.
- Upload retention: 24 hours.

## Supported formats

NPZ, MAT, H5 and HDF5. GeoTIFF is unsupported.

## Security behavior

Uploads receive server-generated identifiers and sanitized filenames. Files remain under `data/uploads/`, signatures and internal structures are verified, and unsafe/object arrays are rejected through the F4.2 adapters. Resolved paths are contained beneath the upload directory.

Validated uploads expose dimensions, band axis, wavelength availability, calibration status, finite-value counts and whole-cube mean/median spectral profiles. The upload workflow does not generate image previews or infer tissue/ROI masks; calibration remains `unknown` unless the format itself supplies relevant wavelength metadata.
