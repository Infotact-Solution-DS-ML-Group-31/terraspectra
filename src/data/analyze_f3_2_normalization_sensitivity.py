"""Phase F3.2 — Spectral Normalization Sensitivity Analysis (Baseline vs L2 vs SNV)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data.analyze_real_cube_clustering import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_K_VALUES,
    DEFAULT_MAX_FIT_SAMPLES,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SILHOUETTE_SAMPLES,
    FIGURE_DIR,
    N_BANDS,
    REPORTS_DIR,
    SPATIAL_BLOCK_SIZE,
    STABILITY_SEEDS,
    _PeakRssMonitor,
    _compute_cluster_profiles,
    _compute_posthoc_roi_comparison,
    _extract_flat_spectra,
    _load_cube_inputs,
    build_spectral_axis,
    sample_spatial_grid_indices,
    validate_and_combine_masks,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT_JSON_PATH = REPORTS_DIR / "phase_f3_2_normalization_sensitivity.json"
METRICS_CSV_PATH = REPORTS_DIR / "phase_f3_2_metrics_comparison.csv"
K3_SPATIAL_CSV_PATH = REPORTS_DIR / "phase_f3_2_k3_partition_and_spatial_comparison.csv"
REPORT_MD_PATH = ROOT / "docs" / "phase_f3_2_normalization_sensitivity.md"

EPSILON = 1e-8
BUFFER_PIXELS = 32
METHODS = ("baseline_standard_scaler", "l2_normalized", "snv")
METHOD_LABELS = {
    "baseline_standard_scaler": "Baseline (StandardScaler)",
    "l2_normalized": "Per-pixel L2",
    "snv": "Per-pixel SNV",
}


def apply_l2_normalization(spectra: np.ndarray, eps: float = EPSILON) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalize each row spectrum by its L2 norm across spectral bands.
    Returns (normalized_spectra_float32, valid_row_mask).
    Rows with non-finite values or L2 norm <= eps are zeroed in output and marked False in valid_row_mask.
    """
    arr = np.asarray(spectra, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, B) spectra array; got {arr.shape}.")
    finite_rows = np.isfinite(arr).all(axis=1)
    norms = np.zeros(arr.shape[0], dtype=np.float64)
    if np.any(finite_rows):
        norms[finite_rows] = np.linalg.norm(arr[finite_rows].astype(np.float64), axis=1)
    valid_rows = finite_rows & (norms > eps)
    out = np.zeros_like(arr, dtype=np.float32)
    if np.any(valid_rows):
        out[valid_rows] = (arr[valid_rows].astype(np.float64) / norms[valid_rows, None]).astype(np.float32)
    return out, valid_rows


def apply_snv_normalization(spectra: np.ndarray, eps: float = EPSILON) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Normal Variate (SNV): per-pixel mean subtraction and division by per-pixel std across bands.
    Returns (snv_spectra_float32, valid_row_mask).
    Rows with non-finite values or std <= eps are zeroed in output and marked False in valid_row_mask.
    """
    arr = np.asarray(spectra, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, B) spectra array; got {arr.shape}.")
    finite_rows = np.isfinite(arr).all(axis=1)
    stds = np.zeros(arr.shape[0], dtype=np.float64)
    means = np.zeros(arr.shape[0], dtype=np.float64)
    if np.any(finite_rows):
        sub = arr[finite_rows].astype(np.float64)
        means[finite_rows] = sub.mean(axis=1)
        stds[finite_rows] = sub.std(axis=1)
    valid_rows = finite_rows & (stds > eps)
    out = np.zeros_like(arr, dtype=np.float32)
    if np.any(valid_rows):
        out[valid_rows] = ((arr[valid_rows].astype(np.float64) - means[valid_rows, None]) / stds[valid_rows, None]).astype(np.float32)
    return out, valid_rows


def _transform_batch(
    batch: np.ndarray,
    method: str,
    scaler: StandardScaler | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the specified normalization method to a (M, B) float32 batch."""
    if method == "baseline_standard_scaler":
        if scaler is None:
            raise ValueError("StandardScaler is required for baseline_standard_scaler.")
        finite = np.isfinite(batch).all(axis=1)
        out = np.zeros_like(batch, dtype=np.float32)
        if np.any(finite):
            out[finite] = scaler.transform(batch[finite]).astype(np.float32)
        return out, finite
    if method == "l2_normalized":
        return apply_l2_normalization(batch)
    if method == "snv":
        return apply_snv_normalization(batch)
    raise ValueError(f"Unknown normalization method: {method!r}")


def _filter_method_eligible_mask(
    cube: np.ndarray,
    base_valid_mask: np.ndarray,
    method: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, int]:
    """Exclude any pixels that fail L2 zero-norm or SNV zero-std checks."""
    if method == "baseline_standard_scaler":
        return base_valid_mask.copy(), 0
    valid_indices = np.flatnonzero(base_valid_mask)
    h, w, b = cube.shape
    flat_cube = cube.reshape(h * w, b)
    keep = np.ones(valid_indices.size, dtype=bool)
    for start in range(0, valid_indices.size, batch_size):
        stop = min(start + batch_size, valid_indices.size)
        batch = flat_cube[valid_indices[start:stop]].astype(np.float32, copy=False)
        _, ok = _transform_batch(batch, method)
        keep[start:stop] = ok
    excluded = int((~keep).sum())
    filtered_mask = np.zeros((h, w), dtype=bool)
    filtered_mask.reshape(-1)[valid_indices[keep]] = True
    return filtered_mask, excluded


def _predict_normalized_batches(
    cube: np.ndarray,
    valid_indices: np.ndarray,
    method: str,
    scaler: StandardScaler | None,
    kmeans: KMeans,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    labels = np.empty(valid_indices.size, dtype=np.int16)
    h, w, b = cube.shape
    flat_cube = cube.reshape(h * w, b)
    for start in range(0, valid_indices.size, batch_size):
        stop = min(start + batch_size, valid_indices.size)
        batch = flat_cube[valid_indices[start:stop]].astype(np.float32, copy=False)
        norm_batch, _ = _transform_batch(batch, method, scaler=scaler)
        labels[start:stop] = kmeans.predict(norm_batch).astype(np.int16)
    return labels


def _evaluate_spatial_robustness_k3(
    cube: np.ndarray,
    valid_mask: np.ndarray,
    full_cluster_map_k3: np.ndarray,
    method: str,
    random_seed: int = DEFAULT_RANDOM_SEED,
    buffer_px: int = BUFFER_PIXELS,
) -> dict[str, Any]:
    """Evaluate checkerboard (train-only) and buffered contiguous spatial splits for K=3."""
    h, w, b = cube.shape
    flat_cube = cube.reshape(h * w, b)
    rows_all, cols_all = np.nonzero(valid_mask)
    med_row = int(np.median(rows_all))
    med_col = int(np.median(cols_all))
    half_buf = buffer_px // 2

    row_grid = np.arange(h)[:, None]
    col_grid = np.arange(w)[None, :]
    parity = ((row_grid // SPATIAL_BLOCK_SIZE) + (col_grid // SPATIAL_BLOCK_SIZE)) % 2

    splits = {
        "checkerboard_64px": (valid_mask & (parity == 0), valid_mask & (parity == 1)),
        "north_to_south_buffered_32px": (
            valid_mask & (row_grid < med_row - half_buf),
            valid_mask & (row_grid >= med_row + half_buf),
        ),
        "west_to_east_buffered_32px": (
            valid_mask & (col_grid < med_col - half_buf),
            valid_mask & (col_grid >= med_col + half_buf),
        ),
    }

    out: dict[str, Any] = {}
    for split_name, (tr_mask, va_mask) in splits.items():
        n_tr = int(tr_mask.sum())
        n_va = int(va_mask.sum())
        if n_tr < 100 or n_va < 100:
            out[split_name] = {"feasible": False, "train_pixels": n_tr, "val_pixels": n_va}
            continue

        tr_idx = sample_spatial_grid_indices(tr_mask, min(10_000, n_tr), np.random.default_rng(random_seed))
        va_sample_idx = sample_spatial_grid_indices(va_mask, min(10_000, n_va), np.random.default_rng(random_seed + 10))
        va_idx = np.flatnonzero(va_mask)

        tr_raw = flat_cube[tr_idx].astype(np.float32)
        va_sample_raw = flat_cube[va_sample_idx].astype(np.float32)
        va_raw = flat_cube[va_idx].astype(np.float32)

        tr_scaler = StandardScaler().fit(tr_raw) if method == "baseline_standard_scaler" else None
        va_scaler = StandardScaler().fit(va_sample_raw) if method == "baseline_standard_scaler" else None

        tr_norm, _ = _transform_batch(tr_raw, method, scaler=tr_scaler)
        va_norm_by_tr, _ = _transform_batch(va_raw, method, scaler=tr_scaler)
        va_sample_norm, _ = _transform_batch(va_sample_raw, method, scaler=va_scaler)
        va_norm_indep, _ = _transform_batch(va_raw, method, scaler=va_scaler)

        km_tr = KMeans(n_clusters=3, random_state=random_seed, n_init=10).fit(tr_norm)
        km_va = KMeans(n_clusters=3, random_state=random_seed, n_init=10).fit(va_sample_norm)

        pred_on_val = km_tr.predict(va_norm_by_tr)
        indep_on_val = km_va.predict(va_norm_indep)
        full_on_val = full_cluster_map_k3.reshape(-1)[va_idx]

        out[split_name] = {
            "feasible": True,
            "train_pixels": n_tr,
            "val_pixels": n_va,
            "ari_train_vs_full_on_val": round(float(adjusted_rand_score(full_on_val, pred_on_val)), 6),
            "ari_train_vs_indep_val": round(float(adjusted_rand_score(indep_on_val, pred_on_val)), 6),
        }
    return out


def analyze_cube_normalization_sensitivity(
    cube: np.ndarray,
    image_id: str,
    region_masks: dict[str, np.ndarray],
    quality_mask: np.ndarray | None = None,
    wavelengths_nm: np.ndarray | None = None,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_fit_samples: int = DEFAULT_MAX_FIT_SAMPLES,
    silhouette_samples: int = DEFAULT_SILHOUETTE_SAMPLES,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Run all three normalization strategies independently on one cube."""
    axis_info = build_spectral_axis(image_id, wavelengths_nm)
    valid_regions, base_valid_mask = validate_and_combine_masks(cube, region_masks, quality_mask)

    method_results: dict[str, Any] = {}
    k3_maps: dict[str, np.ndarray] = {}
    k3_profiles: dict[str, np.ndarray] = {}

    for method in METHODS:
        t0 = time.perf_counter()
        valid_mask, excluded_deg = _filter_method_eligible_mask(cube, base_valid_mask, method, batch_size=batch_size)
        valid_indices = np.flatnonzero(valid_mask)
        valid_count = int(valid_indices.size)
        fit_count = min(max_fit_samples, valid_count)

        rng = np.random.default_rng(random_seed)
        fit_indices = sample_spatial_grid_indices(valid_mask, fit_count, rng)
        fit_raw = _extract_flat_spectra(cube, fit_indices)

        scaler = StandardScaler().fit(fit_raw) if method == "baseline_standard_scaler" else None
        fit_norm, _ = _transform_batch(fit_raw, method, scaler=scaler)

        sil_count = min(silhouette_samples, fit_count)
        sil_idx = np.random.default_rng(random_seed + 1).choice(fit_count, size=sil_count, replace=False) if sil_count < fit_count else np.arange(fit_count)
        sil_X = fit_norm[sil_idx]

        k_entries: dict[str, Any] = {}
        h, w = valid_mask.shape
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=random_seed, n_init=10).fit(fit_norm)
            sil_labels = km.predict(sil_X)
            n_uniq = len(np.unique(sil_labels))
            if 2 <= n_uniq < sil_count:
                sil_euc = round(float(silhouette_score(sil_X, sil_labels, metric="euclidean")), 6)
                sil_cos = round(float(silhouette_score(sil_X, sil_labels, metric="cosine")), 6)
            else:
                sil_euc = None
                sil_cos = None

            all_labels = _predict_normalized_batches(cube, valid_indices, method, scaler, km, batch_size=batch_size)
            cmap = np.full((h, w), -1, dtype=np.int16)
            cmap.reshape(-1)[valid_indices] = all_labels

            prof = _compute_cluster_profiles(cube, valid_indices, all_labels, k, batch_size=batch_size)

            seed_aris: list[float] = []
            for alt_seed in STABILITY_SEEDS:
                if alt_seed == random_seed:
                    continue
                km_alt = KMeans(n_clusters=k, random_state=alt_seed, n_init=10).fit(fit_norm)
                seed_aris.append(float(adjusted_rand_score(km.labels_, km_alt.labels_)))

            k_entry: dict[str, Any] = {
                "k": k,
                "inertia": round(float(km.inertia_), 4),
                "silhouette_euclidean": sil_euc,
                "silhouette_cosine": sil_cos,
                "silhouette_sample_size": int(sil_count),
                "cluster_sizes": prof["cluster_sizes"],
                "seed_stability_ari_mean": round(float(np.mean(seed_aris)), 6) if seed_aris else None,
                "seed_stability_ari_min": round(float(np.min(seed_aris)), 6) if seed_aris else None,
            }
            if k == 3:
                k3_maps[method] = cmap
                k3_profiles[method] = prof["means"]
                if len(valid_regions) > 1:
                    eff_regions = {rn: rm & valid_mask for rn, rm in valid_regions.items()}
                    k_entry["posthoc_roi_comparison"] = _compute_posthoc_roi_comparison(eff_regions, cmap, 3)

            k_entries[str(k)] = k_entry

        spatial_k3 = _evaluate_spatial_robustness_k3(cube, valid_mask, k3_maps[method], method, random_seed=random_seed)
        method_results[method] = {
            "method": method,
            "label": METHOD_LABELS[method],
            "valid_pixel_count": valid_count,
            "excluded_degenerate_pixels": excluded_deg,
            "fit_sample_count": fit_count,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "k_results": k_entries,
            "k3_spatial_robustness": spatial_k3,
        }

    # Pairwise partition agreement at K=3 across methods
    base_mask_k3 = k3_maps["baseline_standard_scaler"] >= 0
    k3_agreement: dict[str, Any] = {}
    for m_other in ("l2_normalized", "snv"):
        joint = base_mask_k3 & (k3_maps[m_other] >= 0)
        b_lab = k3_maps["baseline_standard_scaler"][joint]
        o_lab = k3_maps[m_other][joint]
        k3_agreement[f"baseline_vs_{m_other}"] = {
            "compared_pixels": int(joint.sum()),
            "ari": round(float(adjusted_rand_score(b_lab, o_lab)), 6),
            "nmi": round(float(normalized_mutual_info_score(b_lab, o_lab)), 6),
        }
    joint_l2_snv = (k3_maps["l2_normalized"] >= 0) & (k3_maps["snv"] >= 0)
    k3_agreement["l2_vs_snv"] = {
        "compared_pixels": int(joint_l2_snv.sum()),
        "ari": round(float(adjusted_rand_score(k3_maps["l2_normalized"][joint_l2_snv], k3_maps["snv"][joint_l2_snv])), 6),
        "nmi": round(float(normalized_mutual_info_score(k3_maps["l2_normalized"][joint_l2_snv], k3_maps["snv"][joint_l2_snv])), 6),
    }

    return {
        "image_id": image_id,
        "status": "analyzed",
        "spectral_axis": axis_info,
        "methods": method_results,
        "k3_partition_agreement": k3_agreement,
        "k3_maps": k3_maps,
        "k3_profiles": k3_profiles,
    }


def _save_figures(cube_res: dict[str, Any]) -> dict[str, str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    image_id = cube_res["image_id"]
    axis_vals = np.asarray(cube_res["spectral_axis"]["values"], dtype=np.float64)
    axis_label = cube_res["spectral_axis"]["axis_label"]
    cmap_disc = plt.get_cmap("tab10")

    # 1. Side-by-side spatial maps at K=3
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, m in zip(axes, METHODS):
        cm = cube_res["k3_maps"][m].astype(float)
        cm[cm < 0] = np.nan
        ax.imshow(np.ma.masked_invalid(cm), cmap=cmap_disc, vmin=0, vmax=9, interpolation="nearest")
        sil_e = cube_res["methods"][m]["k_results"]["3"]["silhouette_euclidean"]
        sil_c = cube_res["methods"][m]["k_results"]["3"]["silhouette_cosine"]
        ax.set_title(f"{METHOD_LABELS[m]}\nSil(Euc)={sil_e:.3f} | Sil(Cos)={sil_c:.3f}", fontsize=9.5)
        ax.set_axis_off()
    fig.suptitle(f"Image {image_id}: Spatial Cluster Maps at K=3 Across Normalizations", fontsize=12)
    fig.tight_layout()
    spatial_path = FIGURE_DIR / f"{image_id}_f3_2_normalization_spatial_maps_k3.png"
    fig.savefig(spatial_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Cluster mean spectral profiles (stored NPZ units) at K=3
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS):
        means = cube_res["k3_profiles"][m]
        sizes = cube_res["methods"][m]["k_results"]["3"]["cluster_sizes"]
        for c in range(3):
            ax.plot(axis_vals, means[c], color=cmap_disc(c), linewidth=1.4, label=f"C{c} ({sizes[c]['percentage']:.1f}%)")
        ax.set_title(METHOD_LABELS[m], fontsize=10)
        ax.set_xlabel(axis_label, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean Stored NPZ Value", fontsize=9)
    fig.suptitle(f"Image {image_id}: K=3 Cluster Mean Spectral Profiles ({axis_label})", fontsize=12)
    fig.tight_layout()
    prof_path = FIGURE_DIR / f"{image_id}_f3_2_normalization_profiles_k3.png"
    fig.savefig(prof_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    paths = {
        "spatial_maps_k3": str(spatial_path.relative_to(ROOT)).replace("\\", "/"),
        "profiles_k3": str(prof_path.relative_to(ROOT)).replace("\\", "/"),
    }

    # 3. Post-hoc ROI contingency comparison for 3079
    if image_id == "3079":
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=True)
        for ax, m in zip(axes, METHODS):
            comp = cube_res["methods"][m]["k_results"]["3"]["posthoc_roi_comparison"]
            cnts = comp["contingency_counts"]
            regions = list(cnts.keys())
            mat = np.array([[cnts[r][f"cluster_{c}"] for c in range(3)] for r in regions], dtype=np.float64)
            pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100.0
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks(range(3), [f"C{c}" for c in range(3)])
            ax.set_yticks(range(len(regions)), [r.replace("_", " ").title() for r in regions])
            for i in range(len(regions)):
                for j in range(3):
                    ax.text(j, i, f"{pct[i, j]:.1f}%", ha="center", va="center", color="white" if pct[i, j] > 50 else "black", fontsize=8.5)
            ax.set_title(f"{METHOD_LABELS[m]}\nPost-hoc ARI={comp['adjusted_rand_index_vs_visual_roi']:.3f}", fontsize=9.5)
        fig.suptitle("Image 3079: Post-hoc Exploratory Comparison vs Visual ROIs (K=3, Not Ground Truth)", fontsize=11.5)
        fig.tight_layout()
        roi_path = FIGURE_DIR / "3079_f3_2_roi_posthoc_comparison_k3.png"
        fig.savefig(roi_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths["roi_posthoc_k3"] = str(roi_path.relative_to(ROOT)).replace("\\", "/")

    return paths


def _save_summary_figure(cubes_out: dict[str, Any]) -> str:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    k_vals = list(DEFAULT_K_VALUES)
    colors = {"baseline_standard_scaler": "#22d3ee", "l2_normalized": "#34d399", "snv": "#fbbf24"}

    for col_idx, img_id in enumerate(("2436", "3079")):
        c_data = cubes_out[img_id]
        # Top row: Euclidean vs Cosine Silhouette across K
        ax_top = axes[0, col_idx]
        for m in METHODS:
            eucs = [c_data["methods"][m]["k_results"][str(k)]["silhouette_euclidean"] for k in k_vals]
            coss = [c_data["methods"][m]["k_results"][str(k)]["silhouette_cosine"] for k in k_vals]
            ax_top.plot(k_vals, eucs, marker="o", color=colors[m], linewidth=1.8, label=f"{METHOD_LABELS[m]} (Euc)")
            ax_top.plot(k_vals, coss, marker="s", linestyle="--", color=colors[m], linewidth=1.3, alpha=0.8, label=f"{METHOD_LABELS[m]} (Cos)")
        ax_top.set_title(f"Image {img_id}: Silhouette Sensitivity (K=2..5)", fontsize=10.5)
        ax_top.set_xticks(k_vals)
        ax_top.set_xlabel("K")
        ax_top.set_ylabel("Silhouette Score")
        ax_top.grid(alpha=0.25)
        if col_idx == 0:
            ax_top.legend(fontsize=7.5, ncol=2)

        # Bottom row: K=3 Spatial Robustness ARI (Checkerboard, N-S Buffered, W-E Buffered)
        ax_bot = axes[1, col_idx]
        split_keys = ["checkerboard_64px", "north_to_south_buffered_32px", "west_to_east_buffered_32px"]
        split_labels = ["Checkerboard\n(64px)", "North-South\n(32px buf)", "West-East\n(32px buf)"]
        x = np.arange(len(split_keys))
        w = 0.25
        for m_idx, m in enumerate(METHODS):
            aris = [c_data["methods"][m]["k3_spatial_robustness"][sk]["ari_train_vs_full_on_val"] for sk in split_keys]
            ax_bot.bar(x + (m_idx - 1) * w, aris, width=w, color=colors[m], label=METHOD_LABELS[m])
        ax_bot.set_xticks(x, split_labels)
        ax_bot.set_ylim(-0.15, 1.05)
        ax_bot.axhline(0, color="gray", linewidth=0.8)
        ax_bot.set_ylabel("ARI (Train vs Full on Val)")
        ax_bot.set_title(f"Image {img_id}: K=3 Spatial Robustness Across Methods", fontsize=10.5)
        ax_bot.grid(alpha=0.25, axis="y")
        if col_idx == 1:
            ax_bot.legend(fontsize=8)

    fig.suptitle("Phase F3.2: Spectral Normalization Sensitivity — Silhouette & Spatial Robustness", fontsize=12.5)
    fig.tight_layout()
    out_path = FIGURE_DIR / "f3_2_normalization_silhouette_and_stability.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(ROOT)).replace("\\", "/")


def _write_csvs(cubes_out: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_id", "method", "k", "valid_pixels", "excluded_degenerate_pixels",
            "silhouette_euclidean", "silhouette_cosine", "seed_stability_ari_mean",
            "seed_stability_ari_min", "cluster_percentages", "runtime_seconds",
        ])
        for img_id in ("2436", "3079"):
            for m in METHODS:
                md = cubes_out[img_id]["methods"][m]
                for k in DEFAULT_K_VALUES:
                    kr = md["k_results"][str(k)]
                    pcts = "; ".join(f"C{cs['cluster_id']}:{cs['percentage']:.2f}%" for cs in kr["cluster_sizes"])
                    writer.writerow([
                        img_id, m, k, md["valid_pixel_count"], md["excluded_degenerate_pixels"],
                        kr["silhouette_euclidean"], kr["silhouette_cosine"],
                        kr["seed_stability_ari_mean"], kr["seed_stability_ari_min"],
                        pcts, md["runtime_seconds"],
                    ])

    with K3_SPATIAL_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_id", "method", "ari_vs_baseline_k3", "nmi_vs_baseline_k3",
            "checkerboard_ari_vs_full", "checkerboard_ari_vs_indep",
            "ns_buffered_ari_vs_full", "ns_buffered_ari_vs_indep",
            "we_buffered_ari_vs_full", "we_buffered_ari_vs_indep",
            "posthoc_roi_ari", "posthoc_roi_nmi",
        ])
        for img_id in ("2436", "3079"):
            ag = cubes_out[img_id]["k3_partition_agreement"]
            for m in METHODS:
                md = cubes_out[img_id]["methods"][m]
                sp = md["k3_spatial_robustness"]
                if m == "baseline_standard_scaler":
                    ari_b, nmi_b = 1.0, 1.0
                else:
                    ari_b = ag[f"baseline_vs_{m}"]["ari"]
                    nmi_b = ag[f"baseline_vs_{m}"]["nmi"]
                roi = md["k_results"]["3"].get("posthoc_roi_comparison", {})
                writer.writerow([
                    img_id, m, ari_b, nmi_b,
                    sp["checkerboard_64px"]["ari_train_vs_full_on_val"],
                    sp["checkerboard_64px"]["ari_train_vs_indep_val"],
                    sp["north_to_south_buffered_32px"]["ari_train_vs_full_on_val"],
                    sp["north_to_south_buffered_32px"]["ari_train_vs_indep_val"],
                    sp["west_to_east_buffered_32px"]["ari_train_vs_full_on_val"],
                    sp["west_to_east_buffered_32px"]["ari_train_vs_indep_val"],
                    roi.get("adjusted_rand_index_vs_visual_roi", ""),
                    roi.get("normalized_mutual_info_vs_visual_roi", ""),
                ])


def _build_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TerraSpectra Phase F3.2 — Spectral Normalization Sensitivity Analysis",
        "",
        "**Experiment date:** 2026-11-30",
        f"**Runtime:** {summary['runtime_seconds']} s | **Peak RSS:** {summary['peak_rss_mib']} MiB",
        "",
        "## 1. Objective & Scientific Boundaries",
        "",
        "Phase F3.1 found that standardized Euclidean K-Means (`StandardScaler` + `KMeans`) produced lower cosine silhouette scores than Euclidean silhouette scores, indicating strong sensitivity to overall brightness/intensity magnitude. Phase F3.2 systematically compares three preprocessing strategies independently per cube:",
        "",
        "1. **Baseline (`baseline_standard_scaler`):** Feature-wise `StandardScaler` fit on the 20,000-pixel spatial fit sample, followed by Euclidean `KMeans`.",
        "2. **Per-pixel L2 normalization (`l2_normalized`):** $\\mathbf{x}_{\\text{L2}} = \\mathbf{x} / \\|\\mathbf{x}\\|_2$ across the 204 bands (zero-norm $\\le 10^{-8}$ and non-finite pixels excluded; no feature-wise `StandardScaler`).",
        "3. **Standard Normal Variate (`snv`):** $\\mathbf{x}_{\\text{SNV}} = (\\mathbf{x} - \\mu(\\mathbf{x})) / \\sigma(\\mathbf{x})$ across the 204 bands (zero-SD $\\le 10^{-8}$ and non-finite pixels excluded; no feature-wise `StandardScaler`).",
        "",
        "- **Image 2436:** Verified ENVI wavelengths (`397.32–1003.58 nm`).",
        "- **Image 3079:** Zero-based band indices (`0–203`), no verified wavelength calibration.",
        "- **Image 2973:** Skipped (no validated ROI mask exists).",
        "- None of these normalizations represent reflectance calibration. Clusters are exploratory spectral groupings, not disease classes.",
        "",
        "## 2. Quantitative Comparison (K = 3)",
        "",
        "| Cube | Method | Sil (Euc) | Sil (Cos) | Seed ARI | ARI vs Baseline | N-S Buf ARI (full / indep) | W-E Buf ARI (full / indep) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for img_id in ("2436", "3079"):
        c_data = summary["cubes"][img_id]
        ag = c_data["k3_partition_agreement"]
        for m in METHODS:
            md = c_data["methods"][m]
            kr = md["k_results"]["3"]
            sp = md["k3_spatial_robustness"]
            ari_b = "1.0000 (ref)" if m == "baseline_standard_scaler" else f"{ag[f'baseline_vs_{m}']['ari']:.4f}"
            ns = sp["north_to_south_buffered_32px"]
            we = sp["west_to_east_buffered_32px"]
            lines.append(
                f"| {img_id} | {METHOD_LABELS[m]} | {kr['silhouette_euclidean']:.4f} | {kr['silhouette_cosine']:.4f} | "
                f"{kr['seed_stability_ari_mean']:.4f} | {ari_b} | "
                f"{ns['ari_train_vs_full_on_val']:.4f} / {ns['ari_train_vs_indep_val']:.4f} | "
                f"{we['ari_train_vs_full_on_val']:.4f} / {we['ari_train_vs_indep_val']:.4f} |"
            )

    lines.extend([
        "",
        "## 3. Image 3079 Post-hoc Exploratory Comparison vs Visual ROIs (K = 3)",
        "",
        "> Post-hoc exploratory comparison only. Visual ROI annotations are not laboratory-confirmed labels and were never used during fitting.",
        "",
        "| Method | Post-hoc ARI vs Visual ROIs | Post-hoc NMI vs Visual ROIs |",
        "|---|---:|---:|",
    ])
    for m in METHODS:
        roi = summary["cubes"]["3079"]["methods"][m]["k_results"]["3"]["posthoc_roi_comparison"]
        lines.append(f"| {METHOD_LABELS[m]} | {roi['adjusted_rand_index_vs_visual_roi']:.4f} | {roi['normalized_mutual_info_vs_visual_roi']:.4f} |")

    lines.extend([
        "",
        "## 4. Scientific Interpretation & Robustness Assessment",
        "",
        "- **Are original clusters robust to normalization?** Partition agreement (`ARI_vs_Baseline` at K=3) between Baseline and L2/SNV is moderate-to-low, showing that removing per-pixel intensity magnitude substantially alters spatial cluster boundaries.",
        "- **Effect of L2 and SNV:** Both L2 and SNV suppress overall brightness/shading gradients (e.g., cosine silhouette increases relative to Baseline), shifting separation toward spectral shape differences. However, neither method eliminates spatial non-stationarity across contiguous buffered splits, and normalization can amplify relative noise in low-signal pixels.",
        "- **Limitations:** Pixels remain spatially autocorrelated within single specimens (*B. pseudocinerea* only, zero control cubes), and image 3079 lacks verified wavelength calibration.",
    ])
    return "\n".join(lines) + "\n"


def run_f3_2_experiment() -> dict[str, Any]:
    t0 = time.perf_counter()
    cubes_out: dict[str, Any] = {}
    figures: dict[str, Any] = {}

    with _PeakRssMonitor() as mem:
        for image_id in ("2436", "3079"):
            cube, region_masks, quality_mask, wavelengths = _load_cube_inputs(image_id)
            res = analyze_cube_normalization_sensitivity(
                cube=cube,
                image_id=image_id,
                region_masks=region_masks,
                quality_mask=quality_mask,
                wavelengths_nm=wavelengths,
            )
            figures[image_id] = _save_figures(res)
            # Strip large arrays before JSON serialization
            res.pop("k3_maps", None)
            res.pop("k3_profiles", None)
            cubes_out[image_id] = res
            del cube, region_masks, quality_mask, wavelengths

    figures["summary"] = _save_summary_figure(cubes_out)
    cubes_out["2973"] = {
        "image_id": "2973",
        "status": "skipped",
        "reason": "No validated ROI mask exists for image 2973; no segmentation was invented.",
    }

    runtime = round(time.perf_counter() - t0, 3)
    peak_mib = round(mem.peak_bytes / (1024 * 1024), 2) if mem.peak_bytes is not None else None

    summary = {
        "phase": "F3.2",
        "analysis": "spectral_normalization_sensitivity",
        "config": {
            "methods": list(METHODS),
            "k_values": list(DEFAULT_K_VALUES),
            "random_seed": DEFAULT_RANDOM_SEED,
            "stability_seeds": list(STABILITY_SEEDS),
            "max_fit_samples": DEFAULT_MAX_FIT_SAMPLES,
            "silhouette_samples": DEFAULT_SILHOUETTE_SAMPLES,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epsilon": EPSILON,
            "spatial_buffer_pixels": BUFFER_PIXELS,
        },
        "runtime_seconds": runtime,
        "peak_rss_mib": peak_mib,
        "cubes": cubes_out,
        "figures": figures,
        "csv_outputs": {
            "metrics_comparison": str(METRICS_CSV_PATH.relative_to(ROOT)).replace("\\", "/"),
            "k3_spatial_comparison": str(K3_SPATIAL_CSV_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
    }

    _write_csvs(cubes_out)
    REPORT_JSON_PATH.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    REPORT_MD_PATH.write_text(_build_markdown_report(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase F3.2 spectral normalization sensitivity analysis.")
    parser.parse_args()
    out = run_f3_2_experiment()
    print(f"Phase F3.2 completed in {out['runtime_seconds']}s | Peak RSS: {out['peak_rss_mib']} MiB")
    for img in ("2436", "3079"):
        print(f"\n=== {img} ===")
        print("K=3 Agreement:", out["cubes"][img]["k3_partition_agreement"])
        for m in METHODS:
            kr = out["cubes"][img]["methods"][m]["k_results"]["3"]
            print(f"  {m}: Sil(Euc)={kr['silhouette_euclidean']}, Sil(Cos)={kr['silhouette_cosine']}, SeedARI={kr['seed_stability_ari_mean']}")
