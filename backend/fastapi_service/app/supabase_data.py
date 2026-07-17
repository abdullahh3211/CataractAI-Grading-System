"""Typed Supabase service-role accessors (PostgreSQL mutations + reads)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Tuple
from uuid import UUID

from supabase import Client, create_client

try:
    from postgrest.exceptions import APIError as PostgrestAPIError
except ImportError:  # pragma: no cover
    PostgrestAPIError = None  # type: ignore[misc, assignment]

from .settings import (
    HEATMAP_BUCKET,
    SIGNED_URL_EXPIRES_SEC,
    UPLOAD_BUCKET,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)


logger = logging.getLogger(__name__)

_SUPA: Client | None = None

# Columns accepted by PostgREST for INSERT into public.predictions (excludes id, created_at).
PREDICTIONS_INSERT_KEYS = frozenset(
    {
        "user_id",
        "upload_id",
        "label",
        "confidence",
        "class_index",
        "gradcam_notes",
        "train_feature_stats",
        "val_feature_stats",
        "logits",
        "inference_status",
        "xai_method",
        "heatmap_status",
        "predicted_class_id",
        "predicted_class_name",
        "model_accuracy",
        "explanation_text",
        "model_version",
        "full_json_response",
        "confidence_raw",
        "confidence_calibrated",
        "prediction_entropy",
        "reliability_score",
        "explanation_summary",
    }
)


def sanitize_prediction_insert_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Strip keys that are not real table columns (schema drift) and stash them under
    full_json_response._supabase_insert_overflow so inserts never fail on unknown fields.
    """
    safe: dict[str, Any] = {k: v for k, v in payload.items() if k in PREDICTIONS_INSERT_KEYS}
    unknown = {k: v for k, v in payload.items() if k not in PREDICTIONS_INSERT_KEYS}
    if unknown:
        fj: dict[str, Any] = dict(safe.get("full_json_response") or {})  # type: ignore[arg-type]
        overflow = fj.get("_supabase_insert_overflow")
        if not isinstance(overflow, dict):
            overflow = {}
        overflow.update(unknown)
        fj["_supabase_insert_overflow"] = overflow
        safe["full_json_response"] = fj
    return safe


def get_supabase_admin() -> Client:
    """Service-role Supabase REST client (*not* exposing auth login flows)."""

    global _SUPA

    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise RuntimeError("Supabase service credentials missing (SUPABASE_URL / SERVICE_ROLE_KEY).")

    if _SUPA is None:
        try:
            logger.info("Initialising Supabase admin client.")
            _SUPA = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
        except Exception as exc:
            logger.exception("supabase.create_client_failed")
            raise RuntimeError(f"Supabase client initialization failed: {exc!r}") from exc
    return _SUPA


def insert_upload(payload: dict[str, Any]) -> Any:
    try:
        return (
            get_supabase_admin()
            .table("uploads")
            .insert(payload)
            .execute()
            .data
        )

    except Exception as exc:
        logger.exception("insert_upload.failed %s", exc)
        raise


def format_prediction_insert_error(exc: BaseException) -> str:
    """Single-line detail for API / logs (includes PostgREST body when available)."""
    parts: list[str] = [f"{type(exc).__name__}: {exc!s}"]
    raw = getattr(exc, "_raw_error", None)
    if isinstance(raw, dict) and raw:
        parts.append(f"postgrest_body={raw!r}")
    if PostgrestAPIError is not None and isinstance(exc, PostgrestAPIError):
        parts.append(
            f"postgrest_message={exc.message!r} postgrest_code={exc.code!r} "
            f"hint={exc.hint!r} details={exc.details!r}"
        )
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if status_code is not None:
        parts.append(f"http_status={status_code}")
    cause = getattr(exc, "__cause__", None)
    if cause is not None:
        parts.append(f"cause={cause!r}")
    return " | ".join(parts)


def insert_prediction_try(payload: dict[str, Any]) -> Tuple[Any, str | None]:
    """
    Insert prediction row; never raises. Returns (execute().data or None, error_detail or None).
    On failure, logs full exception + PostgREST payload.
    """
    safe = sanitize_prediction_insert_payload(payload)
    try:
        data = (
            get_supabase_admin()
            .table("predictions")
            .insert(safe)
            .execute()
            .data
        )
        return data, None
    except Exception as exc:
        detail = format_prediction_insert_error(exc)
        if PostgrestAPIError is not None and isinstance(exc, PostgrestAPIError):
            logger.exception(
                "insert_prediction_try.postgrest_failed message=%s code=%s raw=%s",
                exc.message,
                exc.code,
                getattr(exc, "_raw_error", {}),
            )
        else:
            logger.exception("insert_prediction_try.failed %s", exc)
        return None, detail


def insert_prediction(payload: dict[str, Any]) -> Any:
    safe = sanitize_prediction_insert_payload(payload)
    try:
        return (
            get_supabase_admin()
            .table("predictions")
            .insert(safe)
            .execute()
            .data
        )

    except Exception as exc:
        if PostgrestAPIError is not None and isinstance(exc, PostgrestAPIError):
            logger.exception(
                "insert_prediction.postgrest_failed message=%s code=%s raw=%s",
                exc.message,
                exc.code,
                getattr(exc, "_raw_error", {}),
            )
        else:
            logger.exception("insert_prediction.failed %s", exc)
        raise


def insert_heatmap(payload: dict[str, Any]) -> Any:
    try:
        return (
            get_supabase_admin()
            .table("heatmaps")
            .insert(payload)
            .execute()
            .data
        )

    except Exception as exc:
        logger.exception("insert_heatmap.failed %s", exc)
        raise


def insert_model_log(payload: dict[str, Any]) -> Any:
    try:
        return (
            get_supabase_admin()
            .table("model_logs")
            .insert(payload)
            .execute()
            .data
        )

    except Exception as exc:
        logger.exception("insert_model_log.failed %s", exc)
        raise


def signed_storage_url(bucket: str, storage_path: str | None, expires_sec: int | None = None) -> str | None:
    """Short-lived signed URL for private bucket objects."""
    if not storage_path or not str(storage_path).strip():
        return None
    exp = expires_sec if expires_sec is not None else SIGNED_URL_EXPIRES_SEC
    try:
        client = get_supabase_admin()
    except Exception:
        logger.exception("signed_storage_url.admin_client_failed bucket=%s path=%s", bucket, storage_path)
        return None
    path = str(storage_path).strip().lstrip("/")
    bucket_ref = client.storage.from_(bucket)
    try:
        out = bucket_ref.create_signed_url(path, int(exp))
    except Exception as exc:
        logger.warning("signed_storage_url.failed bucket=%s path=%s %s", bucket, path, exc)
        return None
    if isinstance(out, dict):
        return (
            out.get("signedURL")
            or out.get("signedUrl")
            or (isinstance(out.get("signedUrl"), str) and out.get("signedUrl"))
            or None
        )
    if hasattr(out, "get"):
        return out.get("signedURL") or out.get("signedUrl")  # type: ignore[no-any-return]
    return None


def _norm_bucket_path(bucket: str | None, path: object | None) -> tuple[str, str] | None:
    b = str(bucket or "").strip()
    p = str(path).strip().lstrip("/") if path else ""
    if not b or not p:
        return None
    return (b, p)


def _batch_signed_storage_urls(pairs: list[tuple[str, object]], expires_sec: int) -> dict[tuple[str, str], str | None]:
    """
    Produce signed URLs for many objects without sequential round-trips.

    History enrichment previously issued one storage signing request per heatmap and per
    upload (O(rows)); this batches deduped paths and signs them concurrently.
    """

    uniq: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for bkt, raw_path in pairs:
        key = _norm_bucket_path(bkt, raw_path)
        if key is None or key in seen:
            continue
        seen.add(key)
        uniq.append(key)

    if not uniq:
        return {}

    max_workers = min(32, max(1, len(uniq)))

    def sign_one(key: tuple[str, str]) -> tuple[tuple[str, str], str | None]:
        bkt, path = key
        return key, signed_storage_url(bkt, path, expires_sec)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resolved = list(pool.map(sign_one, uniq))

    return dict(resolved)


def enrich_prediction_history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach signed image/heatmap URLs and normalize legacy rows for clinical UI."""
    if not rows:
        return []
    try:
        admin = get_supabase_admin()
        ids = [str(r["id"]) for r in rows if r.get("id")]

        hm_by_pid: dict[str, dict[str, Any]] = {}
        if ids:
            try:
                hm_data = admin.table("heatmaps").select("*").in_("prediction_id", ids).execute().data or []
                for h in hm_data:
                    pid = str(h.get("prediction_id") or "")
                    if pid:
                        hm_by_pid[pid] = h
            except Exception as exc:
                logger.warning("enrich.heatmaps.failed %s", exc)

        upload_ids = [r["upload_id"] for r in rows if r.get("upload_id")]
        up_by_id: dict[str, dict[str, Any]] = {}
        if upload_ids:
            try:
                up_data = admin.table("uploads").select("*").in_("id", upload_ids).execute().data or []
                for u in up_data:
                    uid = str(u.get("id") or "")
                    if uid:
                        up_by_id[uid] = u
            except Exception as exc:
                logger.warning("enrich.uploads.failed %s", exc)

        sign_pairs: list[tuple[str, object]] = []
        for r in rows:
            pid = str(r.get("id") or "")
            h = hm_by_pid.get(pid)
            if h:
                bkt = str(h.get("bucket") or HEATMAP_BUCKET)
                spath = h.get("storage_path")
                if spath:
                    sign_pairs.append((bkt, spath))
            uid = r.get("upload_id")
            if uid:
                u = up_by_id.get(str(uid))
                if u and u.get("storage_path"):
                    sign_pairs.append((str(u.get("storage_bucket") or UPLOAD_BUCKET), u.get("storage_path")))

        signed_map = _batch_signed_storage_urls(sign_pairs, SIGNED_URL_EXPIRES_SEC)

        out: list[dict[str, Any]] = []
        for r in rows:
            rr = dict(r)
            pid = str(r.get("id") or "")

            h = hm_by_pid.get(pid)
            if h:
                bkt = str(h.get("bucket") or HEATMAP_BUCKET)
                spath = h.get("storage_path")
                rr["heatmap_bucket"] = bkt
                rr["heatmap_path"] = spath
                hk = _norm_bucket_path(bkt, spath)
                rr["heatmap_url"] = signed_map.get(hk) if hk else None

            uid = r.get("upload_id")
            if uid:
                u = up_by_id.get(str(uid))
                if u:
                    ub = str(u.get("storage_bucket") or UPLOAD_BUCKET)
                    rr["upload_image_bucket"] = ub
                    rr["upload_image_path"] = u.get("storage_path")
                    uk = _norm_bucket_path(ub, u.get("storage_path"))
                    rr["image_url"] = signed_map.get(uk) if uk else None

            fj = rr.get("full_json_response")
            if isinstance(fj, dict):
                pred_block = fj.get("prediction")
                expl_block = fj.get("explanation")
                if isinstance(pred_block, dict):
                    if rr.get("predicted_class_name") is None:
                        rr["predicted_class_name"] = pred_block.get("class_name")
                    rr.setdefault("class_label", pred_block.get("class_label"))
                    rr.setdefault("display_label", pred_block.get("class_label"))
                if isinstance(expl_block, dict) and rr.get("explanation_text") is None:
                    rr["explanation_text"] = expl_block.get("text")

            if not rr.get("class_label"):
                cname = rr.get("predicted_class_name")
                cid = rr.get("predicted_class_id")
                if cid is None:
                    cid = rr.get("class_index")
                try:
                    ci = int(cid) if cid is not None else None
                except (TypeError, ValueError):
                    ci = None
                if isinstance(cname, str) and cname.strip() and ci is not None and 0 <= ci <= 3:
                    rr["class_label"] = f"{cname.strip()} (Class {ci})"
                elif isinstance(rr.get("label"), str) and rr["label"].strip():
                    lbl = str(rr["label"]).strip()
                    ci2 = rr.get("class_index")
                    try:
                        cix = int(ci2) if ci2 is not None else None
                    except (TypeError, ValueError):
                        cix = None
                    rr["class_label"] = f"{lbl} (Class {cix})" if cix is not None else lbl

            out.append(rr)
        return out
    except Exception:
        logger.exception("enrich_prediction_history.failed")
        return [dict(r) for r in rows]


def fetch_predictions_for_user(user_id: UUID | str, limit: int = 200) -> list[dict[str, Any]]:
    try:
        raw = (
            get_supabase_admin()
            .table("predictions")
            .select("*")
            .eq("user_id", str(user_id))
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
            or []
        )
        return enrich_prediction_history(raw)

    except Exception as exc:
        logger.exception("fetch_predictions.failed %s", exc)
        raise


__all__ = [
    "enrich_prediction_history",
    "fetch_predictions_for_user",
    "format_prediction_insert_error",
    "get_supabase_admin",
    "insert_heatmap",
    "insert_model_log",
    "insert_prediction",
    "insert_prediction_try",
    "PREDICTIONS_INSERT_KEYS",
    "sanitize_prediction_insert_payload",
    "insert_upload",
    "signed_storage_url",
]
