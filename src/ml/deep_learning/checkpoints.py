from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping

import torch


class CheckpointError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    metadata: Mapping[str, Any],
) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": dict(metadata)}, path)
    artifact = dict(metadata)
    artifact["artifact_checksum_sha256"] = sha256_file(path)
    metadata_path = path.with_suffix(path.suffix + ".json")
    metadata_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    return artifact


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    expected_spectral_bands: int,
    expected_num_classes: int,
    expected_checksum: str,
    strict: bool = True,
) -> dict:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint does not exist: {path}")
    if path.stat().st_size > 256 * 1024 * 1024:
        raise CheckpointError("Checkpoint exceeds the 256 MiB loading limit.")
    try:
        checkpoint_bytes = path.read_bytes()
    except OSError as exc:
        raise CheckpointError("Checkpoint could not be read.") from exc
    actual_checksum = hashlib.sha256(checkpoint_bytes).hexdigest()
    if actual_checksum.lower() != expected_checksum.lower():
        raise CheckpointError("Checkpoint SHA-256 does not match the trusted registry checksum.")
    try:
        payload = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"Checkpoint could not be loaded safely: {exc}") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload or "metadata" not in payload:
        raise CheckpointError("Checkpoint payload is missing state_dict or metadata.")
    metadata = payload["metadata"]
    if not isinstance(metadata, dict) or not isinstance(payload["state_dict"], dict):
        raise CheckpointError("Checkpoint metadata or weights have an invalid structure.")
    if metadata.get("spectral_bands") != expected_spectral_bands:
        raise CheckpointError("Checkpoint spectral band count is incompatible.")
    if metadata.get("num_classes") != expected_num_classes:
        raise CheckpointError("Checkpoint class count is incompatible.")
    if metadata.get("training_status") not in {
        "synthetic_smoke_test_only",
        "trained_not_validated",
        "evaluated_on_real_data",
    }:
        raise CheckpointError("Checkpoint state is not approved for weight loading.")
    try:
        model.load_state_dict(payload["state_dict"], strict=strict)
    except RuntimeError as exc:
        raise CheckpointError(f"Checkpoint weights are incompatible: {exc}") from exc
    return dict(metadata)
