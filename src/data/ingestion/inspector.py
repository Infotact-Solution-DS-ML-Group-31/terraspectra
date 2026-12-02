"""
Reproducible multi-format dataset inspection and inventory generator (Phase F4.2 / F4.2.1).
Read-only: never modifies raw datasets and never downloads external archives.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data.ingestion.adapters import registry
from src.data.ingestion.grouping import audit_biological_groups
from src.data.ingestion.metadata import StandardDatasetMetadata


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data/processed/reports/phase_f4_2_dataset_inventory.json"

# External source TSV plant mappings documented in Phase F2.3 (docs/phase_f2_3_alternaria_cube_validation.md)
ALTERNARIA_EXTERNAL_TSV_MAPPING: Dict[str, Dict[str, str]] = {
    "1797": {
        "plant_id": "alternaria:trial4_065/I",
        "sample_id": "alternaria:trial4_065/I_leaf2_G",
        "acquisition_date": "2025-07-07",
        "pathogen_label": "Alternaria protenta (isolate 065)",
    },
    "1827": {
        "plant_id": "alternaria:trial4_028/IV",
        "sample_id": "alternaria:trial4_028/IV_leaf2_2",
        "acquisition_date": "2025-07-10",
        "pathogen_label": "Alternaria protenta (isolate 028)",
    },
    "1855": {
        "plant_id": "alternaria:trial4_028/II",
        "sample_id": "alternaria:trial4_028/II_leaf1_8",
        "acquisition_date": "2025-07-14",
        "pathogen_label": "Alternaria protenta (isolate 028)",
    },
}


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _load_botrytis_metadata(meta_path: Path) -> Dict[str, Dict[str, Any]]:
    if not meta_path.is_file():
        return {}
    df = pd.read_csv(meta_path, sep="\t", dtype={"image_id": str})
    df["image_id"] = df["image_id"].str.strip()
    records: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        raw_plant_id = f"{row['replicate']}_{row['pathogen']}_S{row['sample']}"
        pathogen = str(row["pathogen"])
        records[img_id] = {
            "plant_id": f"botrytis:{raw_plant_id}",
            "sample_id": f"botrytis:{raw_plant_id}_{row['part']}",
            "pathogen_label": pathogen,
            "control_status": "control" if pathogen == "K" else "inoculated",
            "acquisition_date": str(row["date"]),
        }
    return records


def _load_2436_wavelength_range(wl_csv: Path) -> Optional[List[float]]:
    if not wl_csv.is_file():
        return None
    df = pd.read_csv(wl_csv)
    if "wavelength_nm" not in df.columns or df.empty:
        return None
    return [float(df["wavelength_nm"].min()), float(df["wavelength_nm"].max())]


def inspect_local_datasets(
    root: Path = PROJECT_ROOT,
    *,
    check_values: bool = True,
    compute_hash: bool = True,
) -> Dict[str, Any]:
    """
    Inspect all locally available TerraSpectra datasets using the standardized adapters.
    Preserves per-dataset biological sample counts, namespaced plant IDs, relative paths,
    healthy control readiness distinctions, and duplicate-content warnings.
    """
    files_metadata: List[StandardDatasetMetadata] = []
    per_dataset_records: Dict[str, List[Dict[str, Any]]] = {
        "botrytis_local": [],
        "alternaria_local": [],
        "zenodo_mat": [],
    }

    # 1. Tomato Botrytis local cubes (NPZ)
    botrytis_dir = root / "data/raw/tomato_botrytis"
    botrytis_meta = _load_botrytis_metadata(botrytis_dir / "metadata.tsv")
    wl_2436_range = _load_2436_wavelength_range(root / "data/processed/metadata/wavelengths_2436.csv")

    for cube_id in ("2436", "2973", "3079"):
        npz_path = botrytis_dir / f"{cube_id}.npz"
        if not npz_path.is_file():
            continue
        meta = registry.inspect_file(
            npz_path,
            dataset_id=f"botrytis_{cube_id}",
            spectral_axis=2,
            check_values=check_values,
            compute_hash=compute_hash,
        )
        meta.original_file_path = _rel_posix(npz_path, root)
        meta.source = "DataverseLV MPCTZC (Botrytis tomato)"
        meta.license = "CC BY 4.0"
        row_info = botrytis_meta.get(cube_id, {})
        meta.plant_id = row_info.get("plant_id")
        meta.sample_id = row_info.get("sample_id")
        meta.biological_independence_verified = bool(meta.plant_id)
        meta.pathogen_label = row_info.get("pathogen_label")
        meta.control_status = row_info.get("control_status", "unknown")
        meta.label_verified = bool(meta.pathogen_label)
        meta.acquisition_date = row_info.get("acquisition_date")
        if cube_id == "2436" and wl_2436_range is not None:
            meta.wavelength_available = True
            meta.wavelength_units = "nm"
            meta.wavelength_range = wl_2436_range
            meta.calibration_status = "verified_wavelength_header_unverified_reflectance"
            meta.validation_warnings = [
                w for w in meta.validation_warnings if "No embedded wavelength vector" not in w
            ]
        else:
            meta.calibration_status = "unverified_author_normalized"
        meta.recommended_use = "exploratory"
        files_metadata.append(meta)
        per_dataset_records["botrytis_local"].append(
            {
                "observation_id": meta.dataset_id,
                "dataset_id": "botrytis_local",
                "plant_id": meta.plant_id,
                "label": meta.pathogen_label or "unknown",
            }
        )

    # 2. Alternaria local cubes (NPZ) — preserve F2.3 external TSV plant mappings
    alt_dir = root / "data/raw/external/alternaria"
    if alt_dir.is_dir():
        for npz_path in sorted(alt_dir.glob("*.npz")):
            stem = npz_path.stem
            meta = registry.inspect_file(
                npz_path,
                dataset_id=f"alternaria_{stem}",
                spectral_axis=2,
                check_values=check_values,
                compute_hash=compute_hash,
            )
            meta.original_file_path = _rel_posix(npz_path, root)
            meta.source = "DataverseLV MODVMZ (Alternaria protenta)"
            meta.license = "CC BY 4.0"
            meta.calibration_status = "unverified_author_claimed_calibrated"
            ext_map = ALTERNARIA_EXTERNAL_TSV_MAPPING.get(stem, {})
            meta.plant_id = ext_map.get("plant_id")
            meta.sample_id = ext_map.get("sample_id")
            meta.acquisition_date = ext_map.get("acquisition_date")
            meta.biological_independence_verified = bool(meta.plant_id)
            meta.pathogen_label = ext_map.get("pathogen_label", "Alternaria protenta")
            meta.control_status = "inoculated"
            meta.label_verified = False  # F2.3: source grouping label only, no per-cube assay confirmation
            meta.recommended_use = "exploratory"
            meta.validation_warnings.append(
                "Plant mapping derived from external source TSV (Trial 4); no public control cube or verified wavelength vector."
            )
            files_metadata.append(meta)
            per_dataset_records["alternaria_local"].append(
                {
                    "observation_id": meta.dataset_id,
                    "dataset_id": "alternaria_local",
                    "plant_id": meta.plant_id,
                    "label": meta.pathogen_label or "unknown",
                }
            )

    # 3. Zenodo MAT subset
    zenodo_dir = root / "data/raw/external/zenodo_15800414"
    provisional_healthy_files = 0
    if zenodo_dir.is_dir():
        for mat_path in sorted(zenodo_dir.rglob("*.mat")):
            meta = registry.inspect_file(
                mat_path,
                dataset_id=f"zenodo_{mat_path.stem}",
                spectral_axis=2,
                check_values=check_values,
                compute_hash=compute_hash,
            )
            meta.original_file_path = _rel_posix(mat_path, root)
            meta.source = "Zenodo 15800414 (Botrytis / Healthy MAT)"
            meta.license = "CC BY 4.0"
            meta.biological_independence_verified = False
            meta.calibration_status = "unverified_scale_mismatch"
            if mat_path.stem.lower().startswith("healthy"):
                meta.control_status = "provisional_filename_only"
                provisional_healthy_files += 1
            else:
                meta.control_status = "unknown"
            meta.recommended_use = "not_suitable"
            meta.validation_warnings.append(
                "Filename-derived provisional class only; biological plant_id unavailable and never inferred from filename."
            )
            files_metadata.append(meta)
            per_dataset_records["zenodo_mat"].append(
                {
                    "observation_id": meta.dataset_id,
                    "dataset_id": "zenodo_mat",
                    "plant_id": None,
                    "label": "unknown",
                }
            )

    # 4. Synthetic HDF5 fixture
    syn_path = root / "data/mock/synthetic_hyperspectral.h5"
    if syn_path.is_file():
        meta = registry.inspect_file(
            syn_path,
            dataset_id="synthetic_hyperspectral",
            check_values=check_values,
            compute_hash=compute_hash,
        )
        meta.original_file_path = _rel_posix(syn_path, root)
        files_metadata.append(meta)

    # Duplicate content detection across inspected arrays
    hash_groups: Dict[str, List[str]] = defaultdict(list)
    for m in files_metadata:
        if m.content_sha256:
            hash_groups[m.content_sha256].append(m.dataset_id)

    duplicate_groups = [
        {"content_sha256": h, "dataset_ids": ids}
        for h, ids in hash_groups.items()
        if len(ids) > 1
    ]
    dup_id_set = {did for grp in duplicate_groups for did in grp["dataset_ids"]}
    for m in files_metadata:
        if m.dataset_id in dup_id_set:
            m.validation_warnings.append("Exact array content duplicate detected in inventory.")

    unique_healthy_hashes = {
        m.content_sha256
        for m in files_metadata
        if m.dataset_id.startswith("zenodo_Healthy_") and m.content_sha256
    }

    per_dataset_audits = {
        ds_name: audit_biological_groups(recs).model_dump()
        for ds_name, recs in per_dataset_records.items()
    }

    # Global grouping summary only across datasets with verified biological plant IDs (non-pooled note)
    all_real_records = [r for recs in per_dataset_records.values() for r in recs]
    global_grouping_audit = audit_biological_groups(all_real_records).model_dump()
    global_grouping_audit["scientific_note"] = (
        "Cross-study pooling of Botrytis, Alternaria, and Zenodo is scientifically invalid for supervised "
        "training due to distinct pathogens, protocols, and unresolved calibration; inspect per_dataset_grouping_audits."
    )

    healthy_control_readiness = {
        "provisionally_labelled_healthy_files": provisional_healthy_files,
        "unique_healthy_array_contents": len(unique_healthy_hashes),
        "verified_biological_control_samples": 0,
        "controls_eligible_for_supervised_learning": 0,
        "notes": (
            "Eight Zenodo Healthy MAT files represent four unique array contents (four exact duplicate pairs) "
            "with unresolved calibration and no verified plant mapping; they are NOT promoted to verified controls."
        ),
    }

    missing_summary = {
        "missing_plant_id_count": sum(1 for m in files_metadata if not m.is_synthetic and not m.plant_id),
        "missing_wavelength_count": sum(1 for m in files_metadata if not m.wavelength_available),
        "unverified_calibration_count": sum(
            1 for m in files_metadata if m.calibration_status.startswith("unverified") or m.calibration_status == "unknown"
        ),
        "unverified_label_count": sum(1 for m in files_metadata if not m.is_synthetic and not m.label_verified),
    }

    external_unacquired = [
        {
            "dataset_id": "usda_bacterial_leaf_spot_26046328",
            "doi": "10.15482/USDA.ADC/26046328",
            "download_status": "not_downloaded",
            "archive_size_gb_approx": 15.4,
            "recommended_use": "not_suitable",
            "notes": "Not downloaded automatically per Phase F4.2 safety policy.",
        }
    ]

    return {
        "schema_version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_local_files_inspected": len(files_metadata),
        "supported_formats": [c.model_dump() for c in registry.list_capabilities()],
        "duplicate_content_warnings": duplicate_groups,
        "missing_metadata_summary": missing_summary,
        "healthy_control_readiness": healthy_control_readiness,
        "per_dataset_grouping_audits": per_dataset_audits,
        "biological_grouping_audit": global_grouping_audit,
        "external_unacquired_datasets": external_unacquired,
        "datasets": [m.model_dump() for m in files_metadata],
    }


def generate_inventory_report(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    report = inspect_local_datasets(root=root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    res = generate_inventory_report()
    print(f"Inspected {res['total_local_files_inspected']} local files -> {DEFAULT_OUTPUT_PATH}")
