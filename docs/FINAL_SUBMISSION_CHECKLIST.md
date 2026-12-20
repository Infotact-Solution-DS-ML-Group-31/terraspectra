# TerraSpectra final submission checklist

**Project** · TerraSpectra: Hyperspectral Crop Disease Forecasting
**Organization** · Infotact Solutions
**Contributor** · Kuldeep Katre
**Assignment** · ITS/DSML/1571
**Engineering checkpoint** · `ffd4793cffe51a76240d2885a4c65182fc786e06`

Package preparation is complete. External handoff and publication of the proposed F9 changes await authorization.

| Item | Status | Repository location or package entry |
|---|---|---|
| Engineering source | Remote branch verified at `ffd4793` | `Source_Code_Link.txt` in the package, with branch and immutable commit URLs |
| Final report | Approved | `docs/reports/TerraSpectra_Final_Report.docx` and `.pdf` |
| Final presentation | Approved | `docs/reports/TerraSpectra_Final_Presentation.pptx` and `.pdf` |
| Demonstration guide and narration | Rehearsed on production preview | `docs/FINAL_DEMO_GUIDE.md` and `docs/FINAL_DEMO_SCRIPT.md` |
| Installation guide | Included | `docs/INSTALLATION_GUIDE.md` |
| API, dataset, model and architecture documentation | Available in the source repository | `docs/API_REFERENCE.md`, `docs/DATASET_DOCUMENTATION.md`, `docs/MODEL_DOCUMENTATION.md`, `docs/SYSTEM_ARCHITECTURE.md` |
| Release verification and metrics | Recorded | `docs/phase_f8_6_final_release_verification.md`, `docs/TESTING_REPORT.md`, frozen reports under `data/processed/reports/` |
| Deliverable manifest | Included | `docs/FINAL_DELIVERABLE_MANIFEST.json` |
| Manual demonstration video | **Intentionally deferred** | Future filename `TerraSpectra_Final_Demonstration.mp4` |

The original assignment lists source code where applicable and does not prescribe a separate source archive. The verified development-branch URL supplies access to the code and evidence. The engineering checkpoint on GitHub predates the approved local F9 deliverables, which are included in this package. Follow `Source_Code_Link.txt` for repository-relative references from packaged Markdown guides.

## Approved fingerprints

| Package file | Bytes | SHA-256 |
|---|---:|---|
| TerraSpectra_Final_Report.docx | 1,306,118 | `ef4d2143912ede9a31147128f93ce5f3d49a9f00c97065704a8c646d1ff498a7` |
| TerraSpectra_Final_Report.pdf | 1,452,968 | `e9969686554edb80343289ca56288051583b07621a77dd3334bae307a93e0e37` |
| TerraSpectra_Final_Presentation.pptx | 979,688 | `8e0f1b74452ddff27087f7045d09e754bc1dfabedf7d6f637c09c9ec583d545e` |
| TerraSpectra_Final_Presentation.pdf | 1,247,012 | `c282158c1a5c8133caeafc96a63b53ce727c02b5cf75d4842a7e3c8a71c8c283` |

See `FINAL_DELIVERABLE_MANIFEST.json` for the byte sizes, hashes and source locations of the remaining payload files. The F9 checkpoint record gives the manifest and ZIP fingerprints.

## Run the demonstration

1. Follow `INSTALLATION_GUIDE.md` to install requirements and generate the local synthetic GeoTIFF if absent. Restore original Botrytis inputs and saved analytics separately for the original-data views.
2. Use `FINAL_DEMO_GUIDE.md` for the exact loopback commands. Start one Uvicorn worker on `127.0.0.1:8000` and production Vite preview on `127.0.0.1:5173`.
3. Opt in to VINIoT saved-specimen replay with `TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS=true` only for the rehearsal or recording. Keep public inference disabled and clear the flag after shutting down the demo. The 7:30 narration and screenshot fallback are in `FINAL_DEMO_SCRIPT.md`.

## Scientific and deployment scope

VINIoT classification is exploratory. Spatial classification uses synthetic scenes and temporal projection uses one procedural sequence. Independent real-world disease segmentation and three-week disease forecasting remain unverified. Projected-grid spectral anomaly area cannot be interpreted as infected acreage. Public disease inference remains disabled. External deployment requires authorization and additional security controls, and dependency vulnerability advisory coverage is incomplete.

## Add the video later

When manual recording resumes, follow the 1920 × 1080, 30 fps instructions in the demo guide and save the finished MP4 as `TerraSpectra_Final_Demonstration.mp4`. Review playback, including audio and the synthetic/research notices. If the video is requested for handoff, add the verified file to a new package revision, record its byte size and SHA-256 in the manifest, and recalculate that revision’s ZIP fingerprint. Keep the approved document binaries intact. The current package is complete under the video deferral.
