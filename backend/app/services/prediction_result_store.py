from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import threading
import uuid

from pydantic import ValidationError

from backend.app.schemas.inference import PredictionResult


MAX_RESULTS = 1000
MAX_STORE_BYTES = 64 * 1024 * 1024
MAX_RESULT_BYTES = 64 * 1024
RESULT_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class ResultStoreError(ValueError):
    pass


class PredictionResultStore:
    """Bounded atomic JSON persistence for prediction metadata, never input arrays."""

    def __init__(
        self,
        root: Path,
        *,
        max_results: int = MAX_RESULTS,
        max_store_bytes: int = MAX_STORE_BYTES,
    ) -> None:
        self.root = Path(root)
        self.max_results = max_results
        self.max_store_bytes = max_store_bytes
        self._thread_lock = threading.RLock()

    @contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ResultStoreError("Result storage directory must not be a symbolic link.")
        lock_path = self.root / ".store.lock"
        with lock_path.open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def save(self, result: PredictionResult) -> PredictionResult:
        encoded = json.dumps(
            result.model_dump(mode="json"),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > MAX_RESULT_BYTES:
            raise ResultStoreError("Prediction result exceeds the per-record size limit.")
        target = self.root / f"{result.result_id}.json"
        temporary = self.root / f".{result.result_id}.{uuid.uuid4().hex}.tmp"
        with self._thread_lock, self._locked():
            try:
                existing = [
                    path for path in self.root.glob("*.json")
                    if path.is_file() and not path.is_symlink()
                ]
                current_size = sum(path.stat().st_size for path in existing)
                if target.exists():
                    raise ResultStoreError("Prediction result ID already exists.")
                if len(existing) >= self.max_results or current_size + len(encoded) > self.max_store_bytes:
                    raise ResultStoreError("Prediction result storage capacity has been reached.")
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
                descriptor = os.open(str(temporary), flags, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
            except OSError as exc:
                raise ResultStoreError("Prediction result could not be written atomically.") from exc
            finally:
                temporary.unlink(missing_ok=True)
        return result

    def get(self, result_id: str) -> PredictionResult | None:
        if not RESULT_ID_RE.fullmatch(result_id):
            return None
        path = self.root / f"{result_id}.json"
        with self._thread_lock:
            if not self.root.exists() or path.is_symlink() or not path.is_file():
                return None
            try:
                if not path.resolve().is_relative_to(self.root.resolve()):
                    raise ResultStoreError("Prediction result is outside the configured result directory.")
                if path.stat().st_size > MAX_RESULT_BYTES:
                    raise ResultStoreError("Prediction result exceeds the per-record size limit.")
                raw = json.loads(path.read_text(encoding="utf-8"))
                return PredictionResult.model_validate(raw)
            except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
                raise ResultStoreError("Prediction result record is corrupted or invalid.") from exc
