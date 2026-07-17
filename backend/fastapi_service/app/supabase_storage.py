"""Privileged Supabase Storage helpers (service role — server-side only)."""

from __future__ import annotations

import logging
from typing import Any

from .supabase_data import get_supabase_admin


logger = logging.getLogger(__name__)


def upload_bytes(*, bucket: str, storage_path: str, data: bytes, content_type: str) -> dict[str, Any]:
    """Upload raw bytes to Storage (path should be unique per request)."""

    client = get_supabase_admin()
    # upsert avoids hard failure if the same path is retried; content-type set for multipart tuple.
    opts: dict[str, str] = {
        "content-type": content_type,
        "cache-control": "3600",
        "upsert": "true",
    }
    bucket_ref = client.storage.from_(bucket)

    try:
        resp = bucket_ref.upload(storage_path, data, file_options=opts)
    except TypeError:
        resp = bucket_ref.upload(storage_path, data, opts)
    logger.info("storage.upload bucket=%s path=%s resp=%s", bucket, storage_path, getattr(resp, "path", resp))
    return {"bucket": bucket, "path": storage_path, "raw": resp}


__all__ = ["upload_bytes"]
