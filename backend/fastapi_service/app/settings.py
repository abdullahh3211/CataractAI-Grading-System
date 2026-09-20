"""Runtime configuration (Supabase URLs, JWT secret, filesystem storage)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache
def backend_root() -> Path:
    """Points to `/backend`."""

    return Path(__file__).resolve().parents[2]


SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY", "").strip()
SUPABASE_JWT_SECRET = os.environ.get("SUPABASE_JWT_SECRET", "").strip()
SUPABASE_JWKS_URL = os.environ.get("SUPABASE_JWKS_URL", "").strip()
SUPABASE_ISSUER = os.environ.get("SUPABASE_ISSUER", "").strip()

UPLOAD_BUCKET = os.environ.get("SUPABASE_UPLOAD_BUCKET", "clinical-uploads")
HEATMAP_BUCKET = os.environ.get("SUPABASE_HEATMAP_BUCKET", "clinical-heatmaps")

STORAGE_UPLOADS = Path(
    os.environ.get(
        "STORAGE_UPLOADS",
        default=str(backend_root() / "storage" / "uploads"),
    )
)
STORAGE_HEATMAPS = Path(
    os.environ.get(
        "STORAGE_HEATMAPS",
        default=str(backend_root() / "storage" / "heatmaps"),
    )
)

STORAGE_UPLOADS.mkdir(parents=True, exist_ok=True)
STORAGE_HEATMAPS.mkdir(parents=True, exist_ok=True)


def _truthy_env(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def validate_backend_environment() -> None:
    """Raise if required secrets are absent (fail fast — no degraded Supabase-backed mode)."""

    missing: list[str] = []
    if not SUPABASE_URL:
        missing.append("SUPABASE_URL")
    if not SUPABASE_SERVICE_ROLE_KEY:
        missing.append("SUPABASE_SERVICE_ROLE_KEY")

    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))


API_DOCS_ENABLED = _truthy_env(os.environ.get("API_DOCS_ENABLED", ""))

# Clinical / model metadata surfaced to clients (not training metrics — reported reference accuracy).
MODEL_NAME = os.environ.get("MODEL_DISPLAY_NAME", "Swin-BiLSTM").strip() or "Swin-BiLSTM"
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1").strip() or "v1"
try:
    MODEL_REPORTED_ACCURACY = float(os.environ.get("MODEL_REPORTED_ACCURACY", "0.95"))
except ValueError:
    MODEL_REPORTED_ACCURACY = 0.95

try:
    MODEL_TEMPERATURE = float(os.environ.get("MODEL_TEMPERATURE", "1.5"))
except ValueError:
    MODEL_TEMPERATURE = 1.5
if MODEL_TEMPERATURE <= 0:
    MODEL_TEMPERATURE = 1.5

SIGNED_URL_EXPIRES_SEC = int(os.environ.get("STORAGE_SIGNED_URL_EXPIRES_SEC", "3600"))


__all__ = [
    "backend_root",
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_ANON_KEY",
    "API_DOCS_ENABLED",
    "SUPABASE_JWT_SECRET",
    "SUPABASE_JWKS_URL",
    "SUPABASE_ISSUER",
    "UPLOAD_BUCKET",
    "HEATMAP_BUCKET",
    "STORAGE_UPLOADS",
    "STORAGE_HEATMAPS",
    "validate_backend_environment",
    "MODEL_NAME",
    "MODEL_VERSION",
    "MODEL_REPORTED_ACCURACY",
    "MODEL_TEMPERATURE",
    "SIGNED_URL_EXPIRES_SEC",
]
