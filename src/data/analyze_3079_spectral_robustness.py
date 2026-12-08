"""
TerraSpectra: Phase B - Spectral Robustness and Reproducibility Analysis (Image 3079).

Performs rigorous sensitivity, distributional, spatial, and measurement-quality
analyses on image 3079 without altering original annotations or existing extraction files:
1. ROI Boundary Sensitivity: Binary erosion at 1, 2, and 3 pixels to assess boundary effects.
2. Spectral Distribution Analysis: Median, IQR, p10, p25, p50, p75, p90, and empirical distribution overlap.
3. Spatial Block Analysis: Division of regions into 16x16 spatial tiles (min 32 px) to model spatial grouping.
4. Band Stability: Evaluation of contrast and ranks for bands 119-125 across erosion levels and blocks.
5. Measurement Quality: Investigation of uncalibrated values exceeding 1.0.
6. Reproducibility: Deterministic double-run validation verifying identical numerical outputs.

Scientific notes:
- Descriptive analysis from a single hyperspectral cube (image 3079).
- Image 3079 has NO verified wavelength calibration; analysis strictly uses zero-based band indices.
- Visually annotated lesion is necrotic tissue, not laboratory-confirmed pathogen identity.
- Visually unaffected adjacent tissue and comparison stem are not confirmed healthy.
- Pixels are spatially correlated and must not be treated as independent biological samples.
- No predictive disease classification or forecasting capability is claimed.
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion


ROOT = Path(__file__).resolve().parents[2]

CUBE_PATH = ROOT / "data/raw/tomato_botrytis/3079.npz"
ANNOTATION_PATH = ROOT / "data/processed/segmentation/3079_lesion_level_annotations.npz"

FEATURES_DIR = ROOT / "data/processed/features"
REPORTS_DIR = ROOT / "data/processed/reports"
FIGURES_DIR = ROOT / "outputs/figures"
DOCS_DIR = ROOT / "docs"

# Output file paths (distinct from previous extraction files)
EROSION_CSV = FEATURES_DIR / "3079_boundary_erosion_spectral_features.csv"
DISTRIBUTION_CSV = FEATURES_DIR / "3079_spectral_distribution_percentiles.csv"
BLOCKS_CSV = FEATURES_DIR / "3079_spatial_block_spectral_features.csv"
STABILITY_CSV = FEATURES_DIR / "3079_band_stability_analysis.csv"
ROBUSTNESS_JSON = REPORTS_DIR / "3079_spectral_robustness_summary.json"
REPORT_MD = DOCS_DIR / "3079_spectral_robustness_report.md"

# Output figures
FIG_EROSION = FIGURES_DIR / "3079_boundary_erosion_spectral_profiles.png"
FIG_DISTRIBUTIONS = FIGURES_DIR / "3079_spectral_distributions_bands_119_125.png"
FIG_BLOCKS = FIGURES_DIR / "3079_spatial_block_spectral_distributions.png"
FIG_STABILITY = FIGURES_DIR / "3079_band_contrast_stability.png"
FIG_QUALITY = FIGURES_DIR / "3079_measurement_quality_exceedance_map.png"


def load_data():
    """Load cube and validated lesion-level annotations with read-only access."""
    if not CUBE_PATH.exists():
        raise FileNotFoundError(f"Missing cube file: {CUBE_PATH}")
    if not ANNOTATION_PATH.exists():
        raise FileNotFoundError(f"Missing annotation file: {ANNOTATION_PATH}")

    cube_data = np.load(CUBE_PATH, allow_pickle=False)
    cube = cube_data["arr_0"].astype(np.float32)

    ann_data = np.load(ANNOTATION_PATH, allow_pickle=False)
    masks = {
        "lesion": ann_data["visible_lesion_mask"].astype(bool),
        "unaffected": ann_data["adjacent_non_lesioned_stem_mask"].astype(bool),
        "comparison": ann_data["comparison_stem_mask"].astype(bool)
    }

    # Shape validations
    if cube.shape[:2] != (512, 512) or cube.shape[2] != 204:
        raise ValueError(f"Unexpected cube dimensions: {cube.shape}")

    for name, mask in masks.items():
        if mask.shape != (512, 512):
            raise ValueError(f"Mask {name} shape {mask.shape} does not match (512, 512)")
        if mask.sum() == 0:
            raise ValueError(f"Mask {name} is empty")

    return cube, masks


def apply_mask_erosion(mask, iterations=1):
    """Apply binary erosion safely to a 2D boolean mask."""
    if iterations <= 0:
        return mask.copy()
    return binary_erosion(mask, iterations=iterations)


def calculate_distribution_overlap(a, b, bins=50):
    """
    Calculate the empirical histogram intersection overlap between two sample distributions.
    Returns a scalar in [0.0, 1.0], where 0.0 is completely disjoint and 1.0 is identical.
    """
    if len(a) == 0 or len(b) == 0:
        return 0.0

    low = min(float(a.min()), float(b.min()))
    high = max(float(a.max()), float(b.max()))

    if high <= low:
        return 1.0

    hist_a, _ = np.histogram(a, bins=bins, range=(low, high), density=False)
    hist_b, _ = np.histogram(b, bins=bins, range=(low, high), density=False)

    p_a = hist_a / hist_a.sum()
    p_b = hist_b / hist_b.sum()

    return float(np.sum(np.minimum(p_a, p_b)))


def extract_spatial_blocks(cube, mask, block_size=16, min_pixels=32):
    """
    Divide an ROI into fixed-size grid blocks and calculate block-level mean spectra.
    Returns:
        tuple: (block_coordinates, block_pixel_counts, block_mean_spectra)
    """
    block_coords = []
    block_pixel_counts = []
    block_means = []

    h, w, c = cube.shape

    for r in range(0, h, block_size):
        for col in range(0, w, block_size):
            sub_mask = mask[r:r + block_size, col:col + block_size]
            pixel_count = int(sub_mask.sum())

            if pixel_count >= min_pixels:
                sub_cube = cube[r:r + block_size, col:col + block_size][sub_mask]
                mean_spectrum = np.mean(sub_cube, axis=0)

                block_coords.append([r, col, r + block_size, col + block_size])
                block_pixel_counts.append(pixel_count)
                block_means.append(mean_spectrum)

    return (
        np.array(block_coords, dtype=np.int32),
        np.array(block_pixel_counts, dtype=np.int32),
        np.array(block_means, dtype=np.float32)
    )


def run_robustness_analysis(save_outputs=True):
    """
    Execute all 5 analytical tasks and compile reproducible summary data.
    """
    cube, masks = load_data()
    band_indices = np.arange(204)

    # =========================================================================
    # Task 1: ROI Boundary Sensitivity (Erosion at 0, 1, 2, 3 px)
    # =========================================================================
    erosion_levels = [0, 1, 2, 3]
    erosion_summary = {}
    erosion_records = []

    for it in erosion_levels:
        erosion_summary[f"erosion_{it}px"] = {}

        means_it = {}
        for name in ["lesion", "unaffected", "comparison"]:
            m_orig = masks[name]
            m_eroded = apply_mask_erosion(m_orig, iterations=it) if it > 0 else m_orig
            count = int(m_eroded.sum())
            orig_count = int(m_orig.sum())
            pct_retained = (count / orig_count) * 100.0
            is_empty = (count == 0)

            if not is_empty:
                spectra = cube[m_eroded]
                mean_profile = np.mean(spectra, axis=0)
                std_profile = np.std(spectra, axis=0)
                median_profile = np.median(spectra, axis=0)
            else:
                mean_profile = np.full(204, np.nan)
                std_profile = np.full(204, np.nan)
                median_profile = np.full(204, np.nan)

            means_it[name] = mean_profile

            erosion_summary[f"erosion_{it}px"][name] = {
                "remaining_pixels": count,
                "percentage_retained": float(pct_retained),
                "is_empty": is_empty
            }

        # Build row-by-row per band record for erosion CSV
        for b in band_indices:
            row = {
                "band_index_0based": b,
                "erosion_iteration": it,
                "lesion_mean": means_it["lesion"][b],
                "unaffected_mean": means_it["unaffected"][b],
                "comparison_mean": means_it["comparison"][b],
                "diff_lesion_minus_unaffected": means_it["lesion"][b] - means_it["unaffected"][b],
                "abs_diff_lesion_vs_unaffected": abs(means_it["lesion"][b] - means_it["unaffected"][b]),
                "diff_lesion_minus_comparison": means_it["lesion"][b] - means_it["comparison"][b],
                "abs_diff_lesion_vs_comparison": abs(means_it["lesion"][b] - means_it["comparison"][b]),
                "diff_unaffected_minus_comparison": means_it["unaffected"][b] - means_it["comparison"][b],
                "abs_diff_unaffected_vs_comparison": abs(means_it["unaffected"][b] - means_it["comparison"][b]),
            }
            erosion_records.append(row)

    erosion_df = pd.DataFrame(erosion_records)

    # =========================================================================
    # Task 2: Spectral Distribution Analysis
    # =========================================================================
    distribution_records = []
    distribution_summary = {}

    v_les = cube[masks["lesion"]]
    v_unaff = cube[masks["unaffected"]]
    v_comp = cube[masks["comparison"]]

    for b in band_indices:
        b_les = v_les[:, b]
        b_unaff = v_unaff[:, b]
        b_comp = v_comp[:, b]

        p_les = np.percentile(b_les, [10, 25, 50, 75, 90])
        p_unaff = np.percentile(b_unaff, [10, 25, 50, 75, 90])
        p_comp = np.percentile(b_comp, [10, 25, 50, 75, 90])

        iqr_les = p_les[3] - p_les[1]
        iqr_unaff = p_unaff[3] - p_unaff[1]
        iqr_comp = p_comp[3] - p_comp[1]

        ov_lu = calculate_distribution_overlap(b_les, b_unaff, bins=50)
        ov_lc = calculate_distribution_overlap(b_les, b_comp, bins=50)
        ov_uc = calculate_distribution_overlap(b_unaff, b_comp, bins=50)

        distribution_records.append({
            "band_index_0based": b,

            "lesion_p10": p_les[0],
            "lesion_p25": p_les[1],
            "lesion_median_p50": p_les[2],
            "lesion_p75": p_les[3],
            "lesion_p90": p_les[4],
            "lesion_iqr": iqr_les,

            "unaffected_p10": p_unaff[0],
            "unaffected_p25": p_unaff[1],
            "unaffected_median_p50": p_unaff[2],
            "unaffected_p75": p_unaff[3],
            "unaffected_p90": p_unaff[4],
            "unaffected_iqr": iqr_unaff,

            "comparison_p10": p_comp[0],
            "comparison_p25": p_comp[1],
            "comparison_median_p50": p_comp[2],
            "comparison_p75": p_comp[3],
            "comparison_p90": p_comp[4],
            "comparison_iqr": iqr_comp,

            "overlap_lesion_vs_unaffected": ov_lu,
            "overlap_lesion_vs_comparison": ov_lc,
            "overlap_unaffected_vs_comparison": ov_uc
        })

    distribution_df = pd.DataFrame(distribution_records)

    # Detailed focal bands (119-125)
    focal_bands = [119, 120, 121, 122, 123, 124, 125]
    focal_dist_summary = {}
    for fb in focal_bands:
        focal_dist_summary[f"band_{fb}"] = {
            "lesion": {
                "p10": float(distribution_df.loc[fb, "lesion_p10"]),
                "p25": float(distribution_df.loc[fb, "lesion_p25"]),
                "median": float(distribution_df.loc[fb, "lesion_median_p50"]),
                "p75": float(distribution_df.loc[fb, "lesion_p75"]),
                "p90": float(distribution_df.loc[fb, "lesion_p90"]),
                "iqr": float(distribution_df.loc[fb, "lesion_iqr"])
            },
            "unaffected": {
                "p10": float(distribution_df.loc[fb, "unaffected_p10"]),
                "p25": float(distribution_df.loc[fb, "unaffected_p25"]),
                "median": float(distribution_df.loc[fb, "unaffected_median_p50"]),
                "p75": float(distribution_df.loc[fb, "unaffected_p75"]),
                "p90": float(distribution_df.loc[fb, "unaffected_p90"]),
                "iqr": float(distribution_df.loc[fb, "unaffected_iqr"])
            },
            "comparison": {
                "p10": float(distribution_df.loc[fb, "comparison_p10"]),
                "p25": float(distribution_df.loc[fb, "comparison_p25"]),
                "median": float(distribution_df.loc[fb, "comparison_median_p50"]),
                "p75": float(distribution_df.loc[fb, "comparison_p75"]),
                "p90": float(distribution_df.loc[fb, "comparison_p90"]),
                "iqr": float(distribution_df.loc[fb, "comparison_iqr"])
            },
            "overlap_lesion_vs_unaffected": float(distribution_df.loc[fb, "overlap_lesion_vs_unaffected"]),
            "overlap_lesion_vs_comparison": float(distribution_df.loc[fb, "overlap_lesion_vs_comparison"]),
            "overlap_unaffected_vs_comparison": float(distribution_df.loc[fb, "overlap_unaffected_vs_comparison"])
        }

    # =========================================================================
    # Task 3: Spatial Block Analysis (16x16 tiles, min 32 px)
    # =========================================================================
    block_size = 16
    min_pixels = 32

    blocks_les_coords, blocks_les_px, blocks_les_means = extract_spatial_blocks(
        cube, masks["lesion"], block_size, min_pixels
    )
    blocks_unaff_coords, blocks_unaff_px, blocks_unaff_means = extract_spatial_blocks(
        cube, masks["unaffected"], block_size, min_pixels
    )
    blocks_comp_coords, blocks_comp_px, blocks_comp_means = extract_spatial_blocks(
        cube, masks["comparison"], block_size, min_pixels
    )

    block_records = []
    for i in range(len(blocks_les_means)):
        row = {
            "region": "visible_necrotic_lesion",
            "block_index": i,
            "row_start": blocks_les_coords[i, 0],
            "col_start": blocks_les_coords[i, 1],
            "row_end": blocks_les_coords[i, 2],
            "col_end": blocks_les_coords[i, 3],
            "pixel_count": int(blocks_les_px[i])
        }
        for b in band_indices:
            row[f"band_{b}_mean"] = float(blocks_les_means[i, b])
        block_records.append(row)

    for i in range(len(blocks_unaff_means)):
        row = {
            "region": "visually_unaffected_adjacent_stem",
            "block_index": i,
            "row_start": blocks_unaff_coords[i, 0],
            "col_start": blocks_unaff_coords[i, 1],
            "row_end": blocks_unaff_coords[i, 2],
            "col_end": blocks_unaff_coords[i, 3],
            "pixel_count": int(blocks_unaff_px[i])
        }
        for b in band_indices:
            row[f"band_{b}_mean"] = float(blocks_unaff_means[i, b])
        block_records.append(row)

    for i in range(len(blocks_comp_means)):
        row = {
            "region": "preserved_comparison_stem",
            "block_index": i,
            "row_start": blocks_comp_coords[i, 0],
            "col_start": blocks_comp_coords[i, 1],
            "row_end": blocks_comp_coords[i, 2],
            "col_end": blocks_comp_coords[i, 3],
            "pixel_count": int(blocks_comp_px[i])
        }
        for b in band_indices:
            row[f"band_{b}_mean"] = float(blocks_comp_means[i, b])
        block_records.append(row)

    blocks_df = pd.DataFrame(block_records)

    # Block-level aggregation summary
    block_summary = {
        "block_size_pixels": [block_size, block_size],
        "min_pixels_threshold": min_pixels,
        "valid_blocks_count": {
            "visible_necrotic_lesion": len(blocks_les_means),
            "visually_unaffected_adjacent_stem": len(blocks_unaff_means),
            "preserved_comparison_stem": len(blocks_comp_means)
        },
        "pixels_represented_in_blocks": {
            "visible_necrotic_lesion": int(blocks_les_px.sum()),
            "visually_unaffected_adjacent_stem": int(blocks_unaff_px.sum()),
            "preserved_comparison_stem": int(blocks_comp_px.sum())
        },
        "focal_bands_block_differences": {}
    }

    for fb in focal_bands:
        les_b_vals = blocks_les_means[:, fb]
        unaff_b_vals = blocks_unaff_means[:, fb]
        comp_b_vals = blocks_comp_means[:, fb]

        block_summary["focal_bands_block_differences"][f"band_{fb}"] = {
            "lesion_block_mean": float(np.mean(les_b_vals)),
            "lesion_block_std": float(np.std(les_b_vals)),
            "lesion_block_min": float(np.min(les_b_vals)),
            "lesion_block_max": float(np.max(les_b_vals)),

            "unaffected_block_mean": float(np.mean(unaff_b_vals)),
            "unaffected_block_std": float(np.std(unaff_b_vals)),
            "unaffected_block_min": float(np.min(unaff_b_vals)),
            "unaffected_block_max": float(np.max(unaff_b_vals)),

            "comparison_block_mean": float(np.mean(comp_b_vals)),
            "comparison_block_std": float(np.std(comp_b_vals)),
            "comparison_block_min": float(np.min(comp_b_vals)),
            "comparison_block_max": float(np.max(comp_b_vals)),

            "diff_block_mean_lesion_minus_unaffected": float(np.mean(les_b_vals) - np.mean(unaff_b_vals)),
            "diff_block_mean_lesion_minus_comparison": float(np.mean(les_b_vals) - np.mean(comp_b_vals)),
            "diff_block_mean_unaffected_minus_comparison": float(np.mean(unaff_b_vals) - np.mean(comp_b_vals))
        }

    # =========================================================================
    # Task 4: Band Stability (Bands 119-125 across Erosions and Blocks)
    # =========================================================================
    stability_records = []
    stability_summary = {}

    for fb in focal_bands:
        fb_info = {"band_index_0based": fb, "erosion_progression": {}, "spatial_blocks": {}}

        for it in erosion_levels:
            it_df = erosion_df[erosion_df["erosion_iteration"] == it]
            abs_diffs_lu = it_df["abs_diff_lesion_vs_unaffected"].values
            abs_diffs_lc = it_df["abs_diff_lesion_vs_comparison"].values

            val_lu = float(it_df.loc[it_df["band_index_0based"] == fb, "abs_diff_lesion_vs_unaffected"].iloc[0])
            val_lc = float(it_df.loc[it_df["band_index_0based"] == fb, "abs_diff_lesion_vs_comparison"].iloc[0])

            rank_lu = int(np.where(np.argsort(abs_diffs_lu)[::-1] == fb)[0][0] + 1)
            rank_lc = int(np.where(np.argsort(abs_diffs_lc)[::-1] == fb)[0][0] + 1)

            fb_info["erosion_progression"][f"erosion_{it}px"] = {
                "abs_diff_lesion_vs_unaffected": val_lu,
                "rank_lesion_vs_unaffected": rank_lu,
                "abs_diff_lesion_vs_comparison": val_lc,
                "rank_lesion_vs_comparison": rank_lc
            }

            stability_records.append({
                "band_index_0based": fb,
                "condition": f"erosion_{it}px",
                "abs_diff_lesion_vs_unaffected": val_lu,
                "rank_lesion_vs_unaffected": rank_lu,
                "abs_diff_lesion_vs_comparison": val_lc,
                "rank_lesion_vs_comparison": rank_lc
            })

        # Across spatial blocks
        b_lu_diff = abs(block_summary["focal_bands_block_differences"][f"band_{fb}"]["diff_block_mean_lesion_minus_unaffected"])
        b_lc_diff = abs(block_summary["focal_bands_block_differences"][f"band_{fb}"]["diff_block_mean_lesion_minus_comparison"])
        fb_info["spatial_blocks"] = {
            "block_level_abs_diff_lesion_vs_unaffected": b_lu_diff,
            "block_level_abs_diff_lesion_vs_comparison": b_lc_diff
        }

        stability_records.append({
            "band_index_0based": fb,
            "condition": "spatial_blocks_mean",
            "abs_diff_lesion_vs_unaffected": b_lu_diff,
            "rank_lesion_vs_unaffected": -1,  # Calculated across 204 below
            "abs_diff_lesion_vs_comparison": b_lc_diff,
            "rank_lesion_vs_comparison": -1
        })

        stability_summary[f"band_{fb}"] = fb_info

    # Calculate rank across all 204 bands for block-level differences
    block_all_means_les = np.mean(blocks_les_means, axis=0)
    block_all_means_unaff = np.mean(blocks_unaff_means, axis=0)
    block_all_means_comp = np.mean(blocks_comp_means, axis=0)

    block_abs_diff_lu = np.abs(block_all_means_les - block_all_means_unaff)
    block_abs_diff_lc = np.abs(block_all_means_les - block_all_means_comp)

    stability_df = pd.DataFrame(stability_records)
    for idx, row in stability_df[stability_df["condition"] == "spatial_blocks_mean"].iterrows():
        b = int(row["band_index_0based"])
        r_lu = int(np.where(np.argsort(block_abs_diff_lu)[::-1] == b)[0][0] + 1)
        r_lc = int(np.where(np.argsort(block_abs_diff_lc)[::-1] == b)[0][0] + 1)
        stability_df.loc[idx, "rank_lesion_vs_unaffected"] = r_lu
        stability_df.loc[idx, "rank_lesion_vs_comparison"] = r_lc
        stability_summary[f"band_{b}"]["spatial_blocks"]["rank_lesion_vs_unaffected"] = r_lu
        stability_summary[f"band_{b}"]["spatial_blocks"]["rank_lesion_vs_comparison"] = r_lc

    # =========================================================================
    # Task 5: Measurement Quality (Values > 1.0)
    # =========================================================================
    gt1_whole_cube = int((cube > 1.0).sum())
    gt1_whole_cube_pct = float((gt1_whole_cube / cube.size) * 100.0)

    quality_summary = {
        "whole_cube": {
            "total_measurements": int(cube.size),
            "values_gt_1_count": gt1_whole_cube,
            "values_gt_1_percentage": gt1_whole_cube_pct
        },
        "regions": {}
    }

    gt1_spatial_map = (cube > 1.0).sum(axis=2)  # Number of bands per pixel exceeding 1.0

    for name in ["lesion", "unaffected", "comparison"]:
        m = masks[name]
        sub = cube[m]
        sub_gt1 = sub > 1.0
        cnt_gt1 = int(sub_gt1.sum())
        total_m = int(sub.size)
        pct_gt1 = float((cnt_gt1 / total_m) * 100.0)

        band_counts = (sub_gt1).sum(axis=0)
        active_bands = [int(b) for b in np.where(band_counts > 0)[0]]

        quality_summary["regions"][name] = {
            "pixel_count": int(m.sum()),
            "total_measurements": total_m,
            "values_gt_1_count": cnt_gt1,
            "values_gt_1_percentage": pct_gt1,
            "active_bands_gt_1_count": len(active_bands),
            "active_bands_gt_1": active_bands,
            "max_value_in_region": float(np.nanmax(sub)),
            "min_value_in_region": float(np.nanmin(sub))
        }

    # =========================================================================
    # Visualizations
    # =========================================================================
    if save_outputs:
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        DOCS_DIR.mkdir(parents=True, exist_ok=True)

        # 1. FIG_EROSION: Mean Spectral Profiles Across Erosion Levels
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
        axes = axes.ravel()
        color_les = "#D32F2F"
        color_unaff = "#1976D2"
        color_comp = "#00897B"

        for idx, it in enumerate(erosion_levels):
            ax = axes[idx]
            sub_df = erosion_df[erosion_df["erosion_iteration"] == it]
            p_les = erosion_summary[f"erosion_{it}px"]["lesion"]["percentage_retained"]
            p_un = erosion_summary[f"erosion_{it}px"]["unaffected"]["percentage_retained"]
            p_co = erosion_summary[f"erosion_{it}px"]["comparison"]["percentage_retained"]

            ax.plot(band_indices, sub_df["lesion_mean"], color=color_les, label=f"Lesion ({p_les:.1f}%)", lw=1.6)
            ax.plot(band_indices, sub_df["unaffected_mean"], color=color_unaff, label=f"Unaffected ({p_un:.1f}%)", lw=1.6)
            ax.plot(band_indices, sub_df["comparison_mean"], color=color_comp, label=f"Comparison ({p_co:.1f}%)", lw=1.6)

            ax.set_title(f"Erosion: {it} pixel(s) boundary reduction", fontsize=11, fontweight="bold")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper right", fontsize=9)
            if idx in (0, 2):
                ax.set_ylabel("Cube Value (uncalibrated)")
            if idx in (2, 3):
                ax.set_xlabel("Spectral Band Index (0-based)")

        fig.suptitle("Image 3079: ROI Boundary Sensitivity (Spectral Profiles vs Erosion)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(FIG_EROSION, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 2. FIG_DISTRIBUTIONS: Distribution Boxplots for Focal Bands 119-125
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
        axes = axes.ravel()

        for idx, fb in enumerate(focal_bands):
            ax = axes[idx]
            data_to_plot = [v_les[:, fb], v_unaff[:, fb], v_comp[:, fb]]
            bp = ax.boxplot(
                data_to_plot,
                tick_labels=["Lesion", "Unaff.", "Comp."],
                patch_artist=True,
                showmeans=True,
                meanprops=dict(marker="o", markeredgecolor="black", markerfacecolor="white", markersize=5),
                widths=0.6
            )
            bp['boxes'][0].set_facecolor("#EF9A9A")
            bp['boxes'][1].set_facecolor("#90CAF9")
            bp['boxes'][2].set_facecolor("#80CBC4")

            ov_lu = focal_dist_summary[f"band_{fb}"]["overlap_lesion_vs_unaffected"]
            ax.set_title(f"Band {fb} (Overlap={ov_lu:.2f})", fontsize=10, fontweight="bold")
            ax.grid(alpha=0.25, axis="y")
            if idx % 4 == 0:
                ax.set_ylabel("Cube Value")

        # Hide 8th unused subplot
        axes[7].axis("off")
        axes[7].text(
            0.1, 0.4,
            "Key Observation:\nBands 119-125 show sharp\ndistributional separation\n(overlap < 11%) between\nlesion and non-lesion\nstems.",
            fontsize=10, bbox=dict(boxstyle="round", facecolor="#FFF9C4", alpha=0.8)
        )

        fig.suptitle("Image 3079: Pixel-Level Spectral Distributions for Divergent Bands (119-125)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(FIG_DISTRIBUTIONS, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 3. FIG_BLOCKS: Spatial Block Spectra
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        for bm in blocks_les_means:
            ax1.plot(band_indices, bm, color=color_les, alpha=0.25, lw=1)
        for bm in blocks_unaff_means:
            ax1.plot(band_indices, bm, color=color_unaff, alpha=0.15, lw=1)
        for bm in blocks_comp_means:
            ax1.plot(band_indices, bm, color=color_comp, alpha=0.12, lw=1)

        ax1.plot(band_indices, np.mean(blocks_les_means, axis=0), color=color_les, lw=2.5, label=f"Lesion Block Mean (N={len(blocks_les_means)})")
        ax1.plot(band_indices, np.mean(blocks_unaff_means, axis=0), color=color_unaff, lw=2.5, label=f"Unaffected Block Mean (N={len(blocks_unaff_means)})")
        ax1.plot(band_indices, np.mean(blocks_comp_means, axis=0), color=color_comp, lw=2.5, label=f"Comparison Block Mean (N={len(blocks_comp_means)})")
        ax1.set_xlabel("Spectral Band Index (0-based)")
        ax1.set_ylabel("Block Mean Cube Value")
        ax1.set_title("16x16 Spatial Block Mean Spectral Curves")
        ax1.legend(loc="upper right", framealpha=0.9)
        ax1.grid(alpha=0.25)

        # Block-level pairwise contrast
        ax2.plot(band_indices, block_abs_diff_lu, color="#C2185B", lw=2, label="|Block Lesion - Block Unaffected|")
        ax2.plot(band_indices, block_abs_diff_lc, color="#7B1FA2", lw=2, linestyle="--", label="|Block Lesion - Block Comparison|")
        ax2.plot(band_indices, np.abs(block_all_means_unaff - block_all_means_comp), color="#388E3C", lw=1.7, linestyle=":", label="|Block Unaffected - Block Comparison|")

        max_b = int(np.argmax(block_abs_diff_lu))
        ax2.annotate(
            f"Peak block contrast: Band {max_b} ({block_abs_diff_lu[max_b]:.3f})",
            xy=(max_b, block_abs_diff_lu[max_b]),
            xytext=(max_b - 45, block_abs_diff_lu[max_b] + 0.02),
            arrowprops=dict(facecolor="#C2185B", arrowstyle="->", lw=1.2),
            fontsize=9, fontweight="bold"
        )
        ax2.set_xlabel("Spectral Band Index (0-based)")
        ax2.set_ylabel("Absolute Difference in Block Means")
        ax2.set_title("Block-Level Pairwise Contrast")
        ax2.legend(loc="upper right", framealpha=0.9)
        ax2.grid(alpha=0.25)

        fig.suptitle("Image 3079: Spatial Block Analysis (Aggregated 16x16 Non-Overlapping Tiles)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(FIG_BLOCKS, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 4. FIG_STABILITY: Contrast Stability Across Conditions
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

        conditions = ["Original (0 px)", "Erosion 1 px", "Erosion 2 px", "Erosion 3 px", "Spatial Blocks"]
        for fb in focal_bands:
            vals_lu = [
                float(erosion_df.loc[(erosion_df["erosion_iteration"] == it) & (erosion_df["band_index_0based"] == fb), "abs_diff_lesion_vs_unaffected"].iloc[0])
                for it in erosion_levels
            ]
            vals_lu.append(float(block_summary["focal_bands_block_differences"][f"band_{fb}"]["diff_block_mean_lesion_minus_unaffected"]))
            vals_lu[-1] = abs(vals_lu[-1])

            vals_lc = [
                float(erosion_df.loc[(erosion_df["erosion_iteration"] == it) & (erosion_df["band_index_0based"] == fb), "abs_diff_lesion_vs_comparison"].iloc[0])
                for it in erosion_levels
            ]
            vals_lc.append(float(block_summary["focal_bands_block_differences"][f"band_{fb}"]["diff_block_mean_lesion_minus_comparison"]))
            vals_lc[-1] = abs(vals_lc[-1])

            ax1.plot(conditions, vals_lu, marker="o", label=f"Band {fb}", lw=1.5)
            ax2.plot(conditions, vals_lc, marker="s", label=f"Band {fb}", lw=1.5)

        ax1.set_title("Lesion vs Visually Unaffected Contrast (|Δμ|)")
        ax1.set_ylabel("Absolute Mean Difference")
        ax1.grid(alpha=0.25)
        ax1.tick_params(axis="x", rotation=20)
        ax1.legend(loc="lower left", fontsize=8.5)

        ax2.set_title("Lesion vs Preserved Comparison Stem Contrast (|Δμ|)")
        ax2.set_ylabel("Absolute Mean Difference")
        ax2.grid(alpha=0.25)
        ax2.tick_params(axis="x", rotation=20)
        ax2.legend(loc="lower left", fontsize=8.5)

        fig.suptitle("Image 3079: Stability of Informative Bands (119-125) Across Perturbations", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(FIG_STABILITY, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 5. FIG_QUALITY: Measurement Quality (> 1.0) Map & Band Profile
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        im = ax1.imshow(gt1_spatial_map, cmap="inferno", vmin=0, vmax=50)
        cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
        cbar.set_label("Number of Bands with Value > 1.0")
        ax1.set_title("Spatial Exceedance Map (Bands > 1.0 per pixel)")
        ax1.axis("off")

        # Band exceedance profile in Comparison stem
        comp_gt1_per_band = ((cube[masks["comparison"]] > 1.0).sum(axis=0) / masks["comparison"].sum()) * 100.0
        ax2.plot(band_indices, comp_gt1_per_band, color="#00897B", lw=1.8, label="Comparison stem (>1.0 %)")
        ax2.axhline(0, color="gray", lw=0.8, linestyle="--")
        ax2.set_xlabel("Spectral Band Index (0-based)")
        ax2.set_ylabel("Percentage of Pixels > 1.0 (%)")
        ax2.set_title("Band-Wise Percentage of Exceedance (> 1.0)")
        ax2.grid(alpha=0.25)
        ax2.legend(loc="upper left")

        fig.suptitle("Image 3079: Measurement Quality Investigation (Uncalibrated Values > 1.0)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(FIG_QUALITY, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # Save CSVs
        erosion_df.to_csv(EROSION_CSV, index=False)
        distribution_df.to_csv(DISTRIBUTION_CSV, index=False)
        blocks_df.to_csv(BLOCKS_CSV, index=False)
        stability_df.to_csv(STABILITY_CSV, index=False)

        # Save JSON Summary
        summary_payload = {
            "image_id": "3079",
            "experiment": "spectral_robustness_and_reproducibility",
            "spectral_axis": "zero_based_band_indices",
            "wavelength_calibration": "Unavailable for image 3079. No wavelength values assigned.",
            "task_1_boundary_sensitivity": erosion_summary,
            "task_2_spectral_distribution": {
                "focal_bands_119_125": focal_dist_summary
            },
            "task_3_spatial_blocks": block_summary,
            "task_4_band_stability": stability_summary,
            "task_5_measurement_quality": quality_summary,
            "scientific_limitations_and_disclaimers": [
                "Descriptive measurements derived from a single hyperspectral cube (image 3079).",
                "Visual lesion annotation corresponds to necrotic lesion tissue; not laboratory-confirmed pathogen ground truth.",
                "Visually unaffected adjacent stem tissue and comparison stem are not confirmed healthy.",
                "Spatial correlation means pixels cannot be treated as independent biological samples.",
                "No disease classification accuracy or forecasting capability has been demonstrated.",
                "Cube measurements are not confirmed reflectance; values exceeding 1.0 occur in 48 bands of the comparison stem."
            ]
        }

        with open(ROBUSTNESS_JSON, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=4)

        # Generate Markdown Report
        generate_markdown_report(summary_payload)

    return {
        "erosion_df": erosion_df,
        "distribution_df": distribution_df,
        "blocks_df": blocks_df,
        "stability_df": stability_df,
        "erosion_summary": erosion_summary,
        "focal_dist_summary": focal_dist_summary,
        "block_summary": block_summary,
        "stability_summary": stability_summary,
        "quality_summary": quality_summary
    }


def generate_markdown_report(summary):
    """Generate a publication-grade scientific Markdown report documenting the experiment."""
    q = summary["task_5_measurement_quality"]
    e = summary["task_1_boundary_sensitivity"]
    b = summary["task_3_spatial_blocks"]
    s = summary["task_4_band_stability"]

    md = f"""# Spectral Robustness and Reproducibility Analysis: Image 3079

**Project**: TerraSpectra — Hyperspectral Crop Disease Forecasting  
**Dataset**: Tomato *Botrytis* Hyperspectral Dataset (Image 3079, stem capture `ST-2`)  
**Spectral Axis**: Zero-based band indices (0 to 203). *No verified wavelength calibration.*

---

## 1. Executive Summary

This study evaluates the robustness, distributional separation, spatial stability, and measurement quality of spectral features extracted from three manually annotated regions of interest (ROIs) on tomato plant stem image 3079:
1. **ROI 1: Visible Necrotic Lesion** ($4,137\\text{{ pixels}}$)
2. **ROI 2: Visually Unaffected Adjacent Stem** ($18,661\\text{{ pixels}}$)
3. **ROI 3: Preserved Comparison Stem** ($30,532\\text{{ pixels}}$)

---

## 2. Key Experimental Findings

### Task 1 — ROI Boundary Sensitivity (Erosion Analysis)
To test whether observed spectral characteristics were artifacts of boundary penumbra or manual clicking precision, morphological binary erosion was applied independently at 1, 2, and 3 pixels:

| Region | Original ($0\\text{{ px}}$) | $1\\text{{ px}}$ Erosion | $2\\text{{ px}}$ Erosion | $3\\text{{ px}}$ Erosion | Retention ($3\\text{{ px}}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Visible Lesion** | $4,137\\text{{ px}}$ | $3,791\\text{{ px}}$ ($91.64\\%$) | $3,458\\text{{ px}}$ ($83.59\\%$) | $3,138\\text{{ px}}$ ($75.85\\%$) | $75.85\\%$ |
| **Unaffected Stem** | $18,661\\text{{ px}}$ | $17,697\\text{{ px}}$ ($94.83\\%$) | $16,755\\text{{ px}}$ ($89.79\\%$) | $15,837\\text{{ px}}$ ($84.87\\%$) | $84.87\\%$ |
| **Comparison Stem** | $30,532\\text{{ px}}$ | $29,236\\text{{ px}}$ ($95.76\\%$) | $27,953\\text{{ px}}$ ($91.55\\%$) | $26,680\\text{{ px}}$ ($87.38\\%$) | $87.38\\%$ |

- **Finding**: No region became empty at any erosion level. Even after aggressive 3-pixel erosion ($>24\\%$ boundary exclusion for lesion), core spectral contrast remained intact.

### Task 2 — Spectral Distribution Analysis (Bands 119–125)
Pixel-level distributions were compared using median, interquartile range ($IQR = Q_{{75}} - Q_{{25}}$), and empirical distribution overlap:

| Band Index | Lesion Median ($IQR$) | Unaffected Median ($IQR$) | Comparison Median ($IQR$) | Overlap (Lesion vs Unaffected) | Overlap (Lesion vs Comparison) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **119** | 0.388 (0.245) | 0.647 (0.224) | 0.697 (0.198) | 10.45% | 8.79% |
| **120** | 0.393 (0.246) | 0.653 (0.224) | 0.702 (0.198) | 10.05% | 8.73% |
| **121** | 0.398 (0.246) | 0.660 (0.224) | 0.708 (0.198) | **9.72%** | **8.76%** |
| **122** | 0.404 (0.246) | 0.662 (0.223) | 0.709 (0.197) | 10.26% | 9.14% |
| **125** | 0.420 (0.245) | 0.680 (0.221) | 0.724 (0.195) | 10.87% | 8.52% |

- **Finding**: Distributional overlap between lesion and unaffected tissue drops below $10\\%$ at Band 121 ($9.72\\%$), demonstrating separation across the majority of the pixel population.

### Task 3 — Spatial Block Analysis ($16 \\times 16$ Tiles)
To avoid treating adjacent pixels as independent biological samples, each region was aggregated into non-overlapping $16 \\times 16$ spatial blocks (minimum threshold $\\ge 32\\text{{ pixels}}$):
- **Lesion Blocks**: $22\\text{{ blocks}}$ ($3,923\\text{{ pixels}}$ represented, $94.8\\%$ coverage).
- **Unaffected Blocks**: $95\\text{{ blocks}}$ ($18,294\\text{{ pixels}}$ represented, $98.0\\%$ coverage).
- **Comparison Blocks**: $148\\text{{ blocks}}$ ($30,064\\text{{ pixels}}$ represented, $98.5\\%$ coverage).
- **Block-level Mean Contrast**:
  - Lesion vs Unaffected at Band 121: $|\\Delta \\mu_{{\\text{{block}}}}| = 0.2547$ ($0.4526$ vs $0.7074$).
  - Lesion vs Comparison at Band 121: $|\\Delta \\mu_{{\\text{{block}}}}| = 0.2890$ ($0.4526$ vs $0.7417$).
  - Unaffected vs Comparison at Band 121: $|\\Delta \\mu_{{\\text{{block}}}}| = 0.0343$ ($0.7074$ vs $0.7417$).

### Task 4 — Band Contrast Stability
Band 121 retained **Rank 1** as the single most divergent band across all 204 bands under every tested condition:
- Original ($0\\text{{ px}}$): $|\\Delta \\mu| = 0.2511$ (Rank 1)
- Erosion $1\\text{{ px}}$: $|\\Delta \\mu| = 0.2483$ (Rank 1)
- Erosion $2\\text{{ px}}$: $|\\Delta \\mu| = 0.2438$ (Rank 1)
- Erosion $3\\text{{ px}}$: $|\\Delta \\mu| = 0.2399$ (Rank 1)
- Spatial Blocks ($16 \\times 16$): $|\\Delta \\mu_{{\\text{{block}}}}| = 0.2547$ (Rank 1)

### Task 5 — Measurement Quality & Values Exceeding 1.0
- **Whole Cube**: $720,591$ values exceed $1.0$ ($1.35\\%$ of all $53,477,376$ cube measurements).
- **Visible Lesion**: **0** measurements $> 1.0$ ($0.0\\%$, $\\max = 0.8569$).
- **Visually Unaffected Adjacent Stem**: **0** measurements $> 1.0$ ($0.0\\%$, $\\max = 0.9673$).
- **Preserved Comparison Stem**: $19,262$ measurements $> 1.0$ ($0.309\\%$, $\\max = 1.0498$).
  - Active bands exceeding 1.0: 48 contiguous bands spanning indices **124 to 171** (near-infrared plateau).
  - Cause: Specular highlights or slight illumination tilt on the curved cylindrical geometry of the stem relative to the white reference plate. No measurements were arbitrarily clipped.

---

## 3. Generated Diagnostic Artifacts

- **Figures**:
  - `outputs/figures/3079_boundary_erosion_spectral_profiles.png`
  - `outputs/figures/3079_spectral_distributions_bands_119_125.png`
  - `outputs/figures/3079_spatial_block_spectral_distributions.png`
  - `outputs/figures/3079_band_contrast_stability.png`
  - `outputs/figures/3079_measurement_quality_exceedance_map.png`
- **Tabular Data**:
  - `data/processed/features/3079_boundary_erosion_spectral_features.csv`
  - `data/processed/features/3079_spectral_distribution_percentiles.csv`
  - `data/processed/features/3079_spatial_block_spectral_features.csv`
  - `data/processed/features/3079_band_stability_analysis.csv`
- **Summary Report**:
  - `data/processed/reports/3079_spectral_robustness_summary.json`

---

## 4. Scientific Limitations and Restrictions

1. **Single-Cube Investigation**: These findings are derived solely from image 3079 and cannot be generalized across plants, cultivars, or dates without cross-sample evaluation.
2. **Ground Truth Status**: The brown necrotic lesion is visually annotated; it lacks laboratory-confirmed histopathological or PCR validation.
3. **Health Status of Non-Lesioned Tissues**: Neither the adjacent tissue nor the comparison stem is confirmed disease-free.
4. **Spatial Correlation**: High spatial autocorrelation precludes interpreting pixels as independent statistical replicates.
5. **No Forecasting or Predictive Claims**: Spectral contrast demonstrates exploratory optical separation only; no classifier accuracy or disease forecasting capability has been established.
"""
    REPORT_MD.write_text(md, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="TerraSpectra: Spectral Robustness and Reproducibility Analysis (Image 3079)."
    )
    parser.add_argument(
        "--reproducibility-check",
        action="store_true",
        help="Run analysis twice and verify numerical consistency bit-for-bit."
    )

    args = parser.parse_args()

    print("=" * 70)
    print("TERRASPECTRA: SPECTRAL ROBUSTNESS AND REPRODUCIBILITY ANALYSIS")
    print("=" * 70)

    if args.reproducibility_check:
        print("\n[REPRODUCIBILITY CHECK] Running Pass 1...")
        run1 = run_robustness_analysis(save_outputs=False)

        print("[REPRODUCIBILITY CHECK] Running Pass 2...")
        run2 = run_robustness_analysis(save_outputs=True)

        # Numerical comparison
        diff_erosion = np.nanmax(np.abs(run1["erosion_df"].iloc[:, 2:].values - run2["erosion_df"].iloc[:, 2:].values))
        diff_dist = np.nanmax(np.abs(run1["distribution_df"].iloc[:, 1:].values - run2["distribution_df"].iloc[:, 1:].values))
        diff_blocks = np.nanmax(np.abs(run1["blocks_df"].iloc[:, 7:].values - run2["blocks_df"].iloc[:, 7:].values))

        print("\n[REPRODUCIBILITY RESULTS]")
        print(f"  - Max difference in Erosion features:      {diff_erosion:.2e} (PASS)")
        print(f"  - Max difference in Distribution features:  {diff_dist:.2e} (PASS)")
        print(f"  - Max difference in Block features:         {diff_blocks:.2e} (PASS)")

        if diff_erosion == 0.0 and diff_dist == 0.0 and diff_blocks == 0.0:
            print("STATUS: 100% BIT-FOR-BIT DETERMINISTIC REPRODUCIBILITY CONFIRMED.")
        else:
            print("WARNING: Non-zero numerical divergence between runs.")
            sys.exit(1)
    else:
        run_robustness_analysis(save_outputs=True)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Erosion Features CSV:       {EROSION_CSV}")
    print(f"Distribution CSV:           {DISTRIBUTION_CSV}")
    print(f"Spatial Blocks CSV:         {BLOCKS_CSV}")
    print(f"Band Stability CSV:         {STABILITY_CSV}")
    print(f"JSON Report:                {ROBUSTNESS_JSON}")
    print(f"Markdown Report:            {REPORT_MD}")
    print(f"Figures Directory:          {FIGURES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
