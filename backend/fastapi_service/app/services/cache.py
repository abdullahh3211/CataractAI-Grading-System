"""Thread-safe in-memory cache for Swin–BiLSTM inference results keyed by raw image bytes (SHA-256)."""

from __future__ import annotations

import copy
import hashlib
import threading
import time
from typing import Any

_lock = threading.Lock()
_inference_by_digest: dict[str, dict[str, Any]] = {}
_timestamp_by_digest: dict[str, float] = {}


def sha256_image_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def get_cached_inference(digest: str) -> dict[str, Any] | None:
    with _lock:
        hit = _inference_by_digest.get(digest)
        return copy.deepcopy(hit) if hit is not None else None


def set_cached_inference(digest: str, inference: dict[str, Any]) -> None:
    with _lock:
        _inference_by_digest[digest] = copy.deepcopy(inference)
        _timestamp_by_digest[digest] = time.time()


__all__ = ["get_cached_inference", "set_cached_inference", "sha256_image_bytes"]
