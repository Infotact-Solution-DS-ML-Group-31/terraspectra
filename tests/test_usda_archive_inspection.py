from pathlib import Path
import zipfile

import pytest

from src.data.inspect_usda_archive import (
    inspect_archive,
    read_small_metadata,
    validate_member,
)


def make_zip(tmp_path: Path, members: dict[str, bytes]) -> Path:
    path = tmp_path / "fixture.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_valid_zip_inspection(tmp_path):
    archive = make_zip(tmp_path, {"folder/a.txt": b"a", "image.hdr": b"header"})
    report = inspect_archive(archive)
    assert report["counts"]["files"] == 2
    assert report["counts"]["directories"] == 0
    assert report["sizes"]["uncompressed_bytes"] == 7
    assert report["zip_integrity"]["valid_zip"] is True
    assert report["metadata_files"] == ["folder/a.txt", "image.hdr"]


def test_invalid_zip_rejected(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(zipfile.BadZipFile):
        inspect_archive(bad)


def test_traversal_absolute_drive_and_reserved_detection(tmp_path):
    names = ["../escape.txt", "/absolute.txt", "C:/drive.txt", "CON.txt"]
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in names:
            zf.writestr(name, b"x")
    report = inspect_archive(archive)
    findings = {item["member"]: set(item["findings"]) for item in report["safety"]["unsafe_members"]}
    assert "parent_directory_traversal" in findings["../escape.txt"]
    assert "absolute_path" in findings["/absolute.txt"]
    assert "windows_drive_letter" in findings["C:/drive.txt"]
    assert "windows_reserved_filename" in findings["CON.txt"]


def test_symlink_detection(tmp_path):
    archive = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (0o120777 & 0xFFFF) << 16
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(info, "target")
    assert "symbolic_link" in validate_member(info)


def test_duplicate_and_casefold_collisions(tmp_path):
    archive = tmp_path / "duplicates.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("same.txt", b"a")
        zf.writestr("same.txt", b"b")
        zf.writestr("Folder/A.txt", b"a")
        zf.writestr("folder/a.txt", b"b")
    report = inspect_archive(archive)
    assert report["safety"]["duplicate_destination_count"] >= 1
    assert report["safety"]["case_insensitive_collision_count"] >= 1


def test_extension_and_nested_archive_inventory(tmp_path):
    archive = make_zip(tmp_path, {
        "folder/image.hdr": b"header",
        "folder/image.raw": b"raw",
        "nested/archive.zip": b"zip",
    })
    report = inspect_archive(archive)
    assert report["file_extensions"][".hdr"] == 1
    assert report["hyperspectral_image_files"] == ["folder/image.hdr", "folder/image.raw"]
    assert "nested/archive.zip" in report["nested_archives"]


def test_metadata_read_limit(tmp_path):
    archive = make_zip(tmp_path, {"metadata.txt": b"x" * 10})
    assert read_small_metadata(archive, "metadata.txt", limit_bytes=10) == b"x" * 10
    archive = make_zip(tmp_path, {"metadata.txt": b"x" * 20})
    with pytest.raises(ValueError):
        read_small_metadata(archive, "metadata.txt", limit_bytes=19)
