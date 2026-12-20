# TerraSpectra final demonstration script

**Target runtime · 7 minutes 30 seconds.** Read the narration aloud and use the remaining time in each segment for the indicated clicks, chart loading and a brief pause on results. The screen actions and expected results are presenter cues. Complete the [preflight and recording setup](FINAL_DEMO_GUIDE.md) before starting.

## 0:00–0:34 · Introduction and assigned objective

**Screen** — Begin on the approved presentation title. At “local application,” switch to the browser already open on **Overview**.

**Expected** — The title shows TerraSpectra, Infotact Solutions and assignment `ITS/DSML/1571`. The browser opens on the project dashboard.

**Say** — “I’m Kuldeep Katre, and this is TerraSpectra, my data science and machine learning internship project at Infotact Solutions. The assignment asked whether hyperspectral imaging could help warn of a fungal outbreak three weeks before visible symptoms. I’ll show the local application and the evidence behind it, starting with real spectral analysis and then moving to controlled spatial, temporal and GIS experiments.”

## 0:34–0:57 · Overview

**Screen** — Point to **Backend healthy** and scroll just enough to show **Dataset Composition**.

**Expected** — The dashboard displays local data availability, project status and the dataset table.

**Say** — “The overview shows which data and workflows are available in this workspace. The backend is healthy, and the catalog distinguishes source records from cubes we can actually inspect. That distinction matters because many observations can come from the same plant.”

## 0:57–1:27 · Dataset Explorer

**Screen** — Click **Dataset Explorer**, select cube **2436** in the catalog, and pause on the preview and acquisition metadata.

**Expected** — The false-color preview and metadata correspond to the same 512 × 512 cube with 204 bands.

**Say** — “Here is tomato cube 2436. Each spatial pixel has a spectrum with 204 measurements. The false-color preview gives us a way to orient ourselves in the image. The metadata provides acquisition context, which we need before comparing samples or interpreting differences in the spectra.”

## 1:27–1:56 · Spectral Analytics

**Screen** — Click **Spectral Analytics**, select **2436**, and point to the wavelength axis and the mean and median traces.

**Expected** — The plot shows a descriptive whole-cube profile and wavelength labels for the selected cube.

**Say** — “This view summarizes the cube across its bands. Cube 2436 has a verified wavelength axis, so the horizontal scale is in nanometres. The vertical values are descriptive spectral measurements. Illumination, tissue and sensor response can affect this curve, and laboratory reflectance calibration hasn’t been independently established.”

## 1:56–2:35 · PCA and exploratory clustering

**Screen** — Click **PCA Analysis**, select **2436**, and show the variance chart. Switch to **Exploratory Clustering**, select **2436** and set **K** to **4**. Pause on the map or profiles.

**Expected** — PCA shows the saved explained-variance result. The clustering view shows the four-group result and exploratory notice.

**Say** — “PCA compresses correlated bands. For this cube, the first three components account for about eighty-five percent of the spectral variance. Now I’ll switch to clustering, where similar pixel spectra are grouped without using disease labels. The colors organize patterns inside this cube. They don’t identify which plants are infected or tell us how well a model would work on new plants.”

## 2:35–3:20 · Model Explorer

**Screen** — Click **Model Explorer**, choose **VINIoT Spectral MLP (nested CV only)**, and show **Repeated-seed evaluation evidence**. Briefly switch to approved presentation slide 12 for the model comparison, then return to the browser.

**Expected** — The model view shows repeated vineyard-held-out evidence for 204 unique specimens. Slide 12 shows optimized logistic regression **69.26%**, MLP **66.52%** and spectral 1D-CNN **47.02%** macro F1.

**Say** — “VINIoT gives us real mean spectra from 204 candidate grapevine specimens across five vineyard groups. Each outer fold holds back a vineyard. The neural models repeat evaluation across three seeds. That gives 612 predictions per model from the same 204 specimens. Optimized logistic regression reached 69.26 percent macro F1. The spectral MLP reached 66.52, and the one-dimensional CNN reached 47.02. This is exploratory classification using the source labels.”

## 3:20–4:02 · Restricted VINIoT replay

**Screen** — Click **Disease Prediction**. Under **Fitted experimental model**, choose **VINIoT Spectral MLP (fitted experimental)**. Search for and select **Noga11**. Tick the research-only acknowledgement and click **Run experimental prediction**.

**Expected** — The result identifies a saved training specimen. For the fitted MLP, the recorded label is `non`, and the replay returns `sain`. The screen displays experimental provenance and uncalibrated probabilities.

**Say** — “This screen is explicitly enabled for local research replay. I’m choosing a fitted model and one specimen that was already used in training. Here, the fitted MLP returns a different class from the recorded source label. The result shows what this artifact does with a saved input. The probabilities are uncalibrated, and public disease inference remains disabled.”

## 4:02–4:47 · Spatial Intelligence

**Screen** — Click **Spatial Intelligence**. Pause on the model comparison, then scroll to the 4 × 4 patch grid. Click **Simulated-stress score** and select a patch.

**Expected** — Macro F1 reads **94.10%** for 3D-CNN, **93.88%** for the hybrid, and **42.86%** for ViT. Patch selection shows a scene-relative footprint and score.

**Say** — “This experiment uses generated scenes. We held out four scenes, which supplied 64 test patches. The standalone three-dimensional CNN led at 94.10 percent macro F1. The hybrid reached 93.88 percent, and the transformer matched the majority baseline at 42.86 percent. The map assigns one result to each patch. Its colored footprint shows the patch boundary, rather than a verified disease boundary.”

## 4:47–5:31 · Temporal Intelligence

**Screen** — Click **Temporal Intelligence**, start on **Day 0**, then use the timeline slider or **Next observation** to reach **Day 28**. Scroll to the projection and held-out evaluation.

**Expected** — Five historical observations, a **Day 28** origin, 7-, 14- and 21-day projections, and three held-out comparisons. The MAEs are **0.018555** and **0.079102**, with **76.54%** lower MAE for the trend.

**Say** — “Here we track the same generated scene over five weekly observations. Day 28 is the point where we stop fitting and project forward. The trend estimates a fraction of the scene under simulated stress. It reduces mean absolute error from 0.079102 for persistence to 0.018555, about a 76.54 percent reduction. That comparison covers three held-out observations from one procedural sequence. It leaves real three-week forecast accuracy untested.”

## 5:31–6:19 · GIS Dashboard

**Screen** — Click **GIS Dashboard** and select **Synthetic GIS demonstration**. With band 1 visible, click **Run exploratory anomaly**. Scroll to **Spectral anomaly area** and let the panel settle at **0.010**.

**Expected** — The simulated raster and anomaly overlay render. **Valid pixels** reads **4,092**, **Thresholded pixels** reads **2,048**, coverage is approximately **50.05%**, and **Hectares** reads **20.48**.

**Say** — “This is a synthetic georeferenced raster. The overlay highlights where spectra differ from a reference spectrum. At a threshold of 0.010, 2,048 of 4,092 valid pixels qualify. Their area is calculated on the raster’s projected grid, giving 20.48 hectares. The measurement describes thresholded spectral anomalies. It has no interpretation as confirmed infection or farmland at disease risk.”

## 6:19–6:57 · Software verification

**Screen** — Switch to approved presentation slide 19 for verification, then slide 20 for performance. Keep each slide visible while giving its figures.

**Expected** — Maintained and isolated counts appear separately. Slide 20 shows the initial emitted minified JavaScript comparison and GIS size advisory.

**Say** — “At the engineering checkpoint, 913 Python tests passed in the maintained workspace and 900 passed in the isolated snapshot, with zero failures in either. The browser and API verification covered 13 views and 45 successful scenarios. Production build changes reduced initial minified JavaScript by 70.72 percent. The GIS chunk still carries a size advisory. These checks establish how the software behaves.”

## 6:57–7:30 · Conclusion and limitations

**Screen** — Finish on approved presentation slide 22. Hold the slide for a beat after the conclusion.

**Expected** — The slide summarizes real spectral evidence, controlled demonstrations and verified local software.

**Say** — “TerraSpectra brings spectral analysis, model evidence and geospatial workflows together in a reproducible local research application. The VINIoT comparison remains exploratory. The spatial and temporal experiments use generated data. Independent real disease segmentation, a validated three-week forecast and disease-risk acreage remain open. Those next steps require confirmed field outcomes, independent cohorts and calibrated measurements. Thank you.”

## Missing-data substitutions

Keep the timestamps and replace the live clicks in the affected segment. At **0:57–2:35**, use the historical 2436 Dataset Explorer, Spectral Analytics, PCA and clustering captures listed in the guide. Say, “These are earlier browser captures of the same workflow. This checkout needs the original local cube and saved analytics to reproduce these panels live.” Continue with live **Model Explorer** at **2:35**. If replay or GIS is unavailable, use the approved screenshot or slide for that segment and say that it is previously verified evidence. Keep the same scientific qualifications.
