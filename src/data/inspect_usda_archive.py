"""Read-only inventory and safety inspection for the USDA tomato ZIP archive."""

from __future__ import annotations

import argparse
import csv
import json
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable


SCRIPT_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = ROOT / "data/raw/external/usda_tomato_bacterial_leaf_spot/tomato_leaf.zip"
REPORTS_DIR = ROOT / "data/processed/reports"
JSON_REPORT = REPORTS_DIR / "phase_f6_2_1_usda_archive_manifest.json"
INVENTORY_CSV = REPORTS_DIR / "phase_f6_2_1_usda_archive_inventory.csv"
DOC_REPORT = ROOT / "docs/phase_f6_2_1_usda_archive_acquisition.md"
EXPECTED_SIZE = 16_531_945_854
EXPECTED_MD5 = "77bbf35ab67b8893e66fd68c660905ea"

RESERVED_WINDOWS_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
EXECUTABLE_SUFFIXES = {
    ".exe", ".dll", ".com", ".bat", ".cmd", ".ps1", ".psm1",
    ".vbs", ".js", ".jse", ".scr", ".msi", ".msix", ".sh",
}
NESTED_ARCHIVE_SUFFIXES = {".zip", ".7z", ".rar", ".tar", ".tgz", ".gz", ".bz2", ".xz"}
HYPERSPECTRAL_SUFFIXES = {".hdr", ".raw", ".bil", ".bip", ".bsq", ".dat", ".tif", ".tiff", ".h5", ".hdf5", ".mat", ".npz"}
METADATA_SUFFIXES = {".csv", ".tsv", ".txt", ".json", ".xml", ".xlsx", ".xls", ".hdr", ".md", ".yaml", ".yml"}
ANNOTATION_SUFFIXES = {".csv", ".tsv", ".txt", ".json", ".xml", ".xlsx", ".xls", ".yaml", ".yml", ".shp", ".geojson"}


def normalize_member_path(name: str) -> str:
    return name.replace("\\", "/")


def windows_reserved_name(name: str) -> bool:
    base = name.rstrip(". ")
    stem = base.split(".")[0].lower()
    return stem in RESERVED_WINDOWS_NAMES


def validate_member(info: zipfile.ZipInfo) -> list[str]:
    raw_name = info.filename
    name = normalize_member_path(raw_name)
    findings: list[str] = []
    posix = PurePosixPath(name)
    windows = PureWindowsPath(raw_name)

    if name.startswith("/") or windows.is_absolute():
        findings.append("absolute_path")
    if len(windows.parts) > 0 and PureWindowsPath(windows.parts[0]).drive:
        findings.append("windows_drive_letter")
    if raw_name.startswith("//") or raw_name.startswith("\\\\"):
        findings.append("unc_path")
    if ".." in posix.parts:
        findings.append("parent_directory_traversal")
    if ":" in name.split("/")[-1]:
        findings.append("alternate_data_stream_syntax")
    if any(windows_reserved_name(part) for part in posix.parts):
        findings.append("windows_reserved_filename")

    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        findings.append("symbolic_link")
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
        findings.append("unsafe_special_file")
    suffix = posix.suffix.lower()
    if suffix in EXECUTABLE_SUFFIXES:
        findings.append("unexpected_executable")
    if info.compress_type not in (zipfile.ZIP_STORED,) and info.file_size > 0:
        ratio = info.compress_size / info.file_size
        if ratio < 0.005:
            findings.append("suspicious_compression_ratio")
    return sorted(set(findings))


def detect_duplicate_destinations(infos: Iterable[zipfile.ZipInfo]) -> tuple[list[str], list[str]]:
    exact: dict[str, list[str]] = {}
    folded: dict[str, list[str]] = {}
    for info in infos:
        name = normalize_member_path(info.filename)
        exact.setdefault(name, []).append(info.filename)
        folded.setdefault(name.casefold(), []).append(info.filename)
    duplicate_exact = sorted(name for name, names in exact.items() if len(names) > 1)
    duplicate_casefold = sorted(name for name, names in folded.items() if len(names) > 1)
    return duplicate_exact, duplicate_casefold


def top_level_directory(name: str) -> str | None:
    parts = PurePosixPath(normalize_member_path(name)).parts
    if len(parts) > 1:
        return parts[0]
    return None


def inspect_archive(archive: Path, max_metadata_bytes: int = 1_048_576) -> dict:
    archive = archive.resolve()
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")
    if not zipfile.is_zipfile(archive):
        raise zipfile.BadZipFile("File does not have a valid ZIP signature")

    members: list[dict] = []
    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        duplicate_exact, duplicate_casefold = detect_duplicate_destinations(infos)
        extensions: dict[str, int] = {}
        top_levels: dict[str, int] = {}
        metadata_files: list[str] = []
        hyperspectral_files: list[str] = []
        annotation_files: list[str] = []
        nested_archives: list[str] = []
        unsafe: list[dict] = []

        bad = zf.testzip()
        if bad:
            raise zipfile.BadZipFile(f"CRC mismatch for member: {bad}")

        for info in infos:
            name = normalize_member_path(info.filename)
            posix = PurePosixPath(name)
            suffix = posix.suffix.lower()
            if suffix:
                extensions[suffix] = extensions.get(suffix, 0) + 1
            else:
                extensions["[no extension]"] = extensions.get("[no extension]", 0) + 1
            top = top_level_directory(name)
            if top:
                top_levels[top] = top_levels.get(top, 0) + 1
            if suffix in METADATA_SUFFIXES:
                metadata_files.append(name)
            if suffix in HYPERSPECTRAL_SUFFIXES:
                hyperspectral_files.append(name)
            if suffix in ANNOTATION_SUFFIXES:
                annotation_files.append(name)
            if suffix in NESTED_ARCHIVE_SUFFIXES:
                nested_archives.append(name)

            findings = validate_member(info)
            if findings:
                unsafe.append({"member": name, "findings": findings})
            mode = info.external_attr >> 16
            zip64 = (info.file_size > 0xFFFFFFFF or info.compress_size > 0xFFFFFFFF
                     or bool(info.extra and b"\x01\x00" in info.extra))
            members.append({
                "index": len(members),
                "name": name,
                "is_directory": info.is_dir(),
                "compressed_size_bytes": info.compress_size,
                "uncompressed_size_bytes": info.file_size,
                "compression_type": info.compress_type,
                "zip64": zip64,
                "encrypted": bool(info.flag_bits & 1),
                "mode": f"{mode:06o}" if mode else None,
                "safety_findings": findings,
            })

    file_count = sum(not member["is_directory"] for member in members)
    directory_count = sum(member["is_directory"] for member in members)
    compressed = sum(member["compressed_size_bytes"] for member in members)
    uncompressed = sum(member["uncompressed_size_bytes"] for member in members)
    largest = sorted(
        (member for member in members if not member["is_directory"]),
        key=lambda member: member["uncompressed_size_bytes"],
        reverse=True,
    )[:20]

    return {
        "script_version": SCRIPT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive.relative_to(ROOT)).replace("\\", "/") if archive.is_relative_to(ROOT) else str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "expected_archive_size_bytes": EXPECTED_SIZE,
        "expected_archive_md5": EXPECTED_MD5,
        "zip_integrity": {"testzip_status": "passed", "valid_zip": True},
        "counts": {
            "all_members": len(members),
            "files": file_count,
            "directories": directory_count,
        },
        "sizes": {
            "compressed_bytes": compressed,
            "uncompressed_bytes": uncompressed,
            "complete_extraction_bytes": uncompressed,
            "metadata_only_estimate_bytes": sum(
                member["uncompressed_size_bytes"] for member in members
                if not member["is_directory"] and PurePosixPath(member["name"]).suffix.lower() in METADATA_SUFFIXES
            ),
        },
        "zip64": {
            "detected": any(member["zip64"] for member in members),
            "members": [member["name"] for member in members if member["zip64"]],
        },
        "top_level_directories": top_levels,
        "file_extensions": dict(sorted(extensions.items())),
        "metadata_files": sorted(metadata_files),
        "hyperspectral_image_files": sorted(hyperspectral_files),
        "annotation_files": sorted(annotation_files),
        "nested_archives": sorted(nested_archives),
        "largest_individual_files": [
            {key: member[key] for key in (
                "name", "compressed_size_bytes", "uncompressed_size_bytes",
            )}
            for member in largest
        ],
        "safety": {
            "unsafe_member_count": len(unsafe),
            "unsafe_members": unsafe,
            "duplicate_destination_count": len(duplicate_exact),
            "duplicate_destinations": duplicate_exact,
            "case_insensitive_collision_count": len(duplicate_casefold),
            "case_insensitive_collisions": duplicate_casefold,
            "extraction_permitted": len(unsafe) == 0 and len(duplicate_exact) == 0 and len(duplicate_casefold) == 0,
        },
        "members": members,
        "metadata_read_limit_bytes": max_metadata_bytes,
    }


def read_small_metadata(archive: Path, member_name: str, limit_bytes: int = 1_048_576) -> bytes:
    with zipfile.ZipFile(archive, "r") as zf:
        info = zf.getinfo(member_name)
        if info.file_size > limit_bytes:
            raise ValueError(f"Metadata member exceeds {limit_bytes} byte limit: {member_name}")
        with zf.open(info, "r") as handle:
            return handle.read(limit_bytes + 1)[:limit_bytes]


def write_reports(report: dict, csv_path: Path = INVENTORY_CSV, json_path: Path = JSON_REPORT) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "index", "name", "is_directory", "compressed_size_bytes",
            "uncompressed_size_bytes", "compression_type", "zip64",
            "encrypted", "mode", "safety_findings",
        ])
        writer.writeheader()
        for member in report["members"]:
            row = dict(member)
            row["safety_findings"] = ";".join(row["safety_findings"])
            writer.writerow(row)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", nargs="?", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--json-output", type=Path, default=JSON_REPORT)
    parser.add_argument("--csv-output", type=Path, default=INVENTORY_CSV)
    args = parser.parse_args()
    report = inspect_archive(args.archive)
    write_reports(report, args.csv_output, args.json_output)
    print(json.dumps({
        "archive": report["archive"],
        "counts": report["counts"],
        "sizes": report["sizes"],
        "safety": report["safety"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
