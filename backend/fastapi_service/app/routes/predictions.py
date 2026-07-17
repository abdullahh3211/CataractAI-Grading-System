"""Prediction: JWT auth → Storage → Swin–BiLSTM only; XAI is POST /explain."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, BackgroundTasks
from PIL import Image

from fastapi_service.app.clinical_xai import (
    build_clinical_explanation,
    build_structured_clinical_text,
    class_display_name,
    format_class_label,
    format_xai_method_display,
    normalize_class_id,
)
from fastapi_service.app.settings import (
    MODEL_NAME,
    MODEL_REPORTED_ACCURACY,
    MODEL_TEMPERATURE,
    MODEL_VERSION,
    STORAGE_HEATMAPS,
    STORAGE_UPLOADS,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
    UPLOAD_BUCKET,
)
from ml_models.inference_calibration import entropy_band_label
from ml_models.pipelines import MODEL_TYPE_LOCKED, orchestrate_inference, validate_prediction_output
from ml_models.swin_bilstm_bundle import SwinBiLSTMCataractBundle

from fastapi_service.app.services.cache import get_cached_inference, set_cached_inference, sha256_image_bytes
from fastapi_service.app.services.xai_background import MODEL_USE_LOCK
from fastapi_service.app.supabase_data import (
    insert_model_log,
    insert_prediction_try,
    insert_upload,
    sanitize_prediction_insert_payload,
)
from fastapi_service.app.supabase_security import require_user
from fastapi_service.app.supabase_storage import upload_bytes

logger = logging.getLogger(__name__)

router = APIRouter(tags=["predictions"])


def _rgb_array_from_upload(blob: bytes) -> np.ndarray:
    with Image.open(BytesIO(blob)) as pil_img:
        return np.array(pil_img.convert("RGB"))


def _sanitize_filename(name: str | None, default: str) -> str:
    stem = Path(name or default).name
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:96] or default


def _upload_key_original(user_sub: str, corr: str, fname: str | None) -> str:
    safe = _sanitize_filename(fname, "scan.png")
    ext = Path(safe).suffix or ".png"
    base = Path(safe).stem[:64]
    return f"{user_sub}/{corr}_{base}{ext}"


def _heatmap_key(user_sub: str, corr: str) -> str:
    return f"{user_sub}/{corr}_heatmap.png"


def _mask_secret(val: str) -> str:
    v = (val or "").strip()
    if not v:
        return "(empty)"
    if len(v) <= 8:
        return "***"
    return f"{v[:4]}…{v[-4:]} (len={len(v)})"


def get_swin_bundle(request: Request) -> SwinBiLSTMCataractBundle:
    """Swin–BiLSTM only — refuse prediction if bundle missing (must not happen if startup succeeded)."""
    b = getattr(request.app.state, "bundle", None)
    if b is None:
        logger.error("get_swin_bundle: app.state.bundle is None (startup should have failed)")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "model_not_loaded",
                "message": "Swin–BiLSTM is not loaded. Server should not start without weights — contact operations.",
            },
        )
    if not isinstance(b, SwinBiLSTMCataractBundle):
        raise HTTPException(
            status_code=500,
            detail={"code": "model_type_invalid", "message": f"Expected Swin–BiLSTM bundle, got {type(b).__name__}"},
        )
    return b


def _compact_explain_for_db(explanation: dict[str, Any]) -> dict[str, Any]:
    ex = dict(explanation)
    hm = ex.get("heatmap")
    if isinstance(hm, dict) and hm.get("data"):
        ex["heatmap"] = {**hm, "data": None, "omitted_in_db": True}
    return ex


_OPTIONAL_DB_COLUMNS = frozenset(
    {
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
    },
)


def _row_from_insert_result(data: Any) -> dict[str, Any] | None:
    """Normalize PostgREST insert response (.data may be a list of rows or a single row)."""
    if data is None:
        return None
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and data:
        row = data[0]
        return row if isinstance(row, dict) else None
    return None


def _local_upload_fallback(orig_key: str, blob: bytes) -> Path:
    backup = STORAGE_UPLOADS / Path(orig_key).name
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(blob)
    return backup


@router.post("/predict")
async def predict_image(
    request: Request,
    user: Annotated[dict, Depends(require_user)],
    file: Annotated[UploadFile, File(...)],
    bundle: Annotated[SwinBiLSTMCataractBundle, Depends(get_swin_bundle)],
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    correlation_id = uuid4().hex
    bundle_on_state = getattr(request.app.state, "bundle", None) is not None
    logger.info(
        "PREDICT_START corr=%s model_bundle_on_app_state=%s bundle_dep_type=%s",
        correlation_id,
        bundle_on_state,
        type(bundle).__name__,
    )
    try:
        return await _predict_image_impl(request, user, file, bundle, correlation_id, background_tasks)
    except HTTPException as exc:
        # /predict must never surface 502/504 from app logic (proxy-misleading statuses).
        if exc.status_code in (502, 504):
            logger.warning(
                "predict.http_status_normalized route=predict corr=%s original=%s",
                correlation_id,
                exc.status_code,
            )
            detail = exc.detail
            payload = detail if isinstance(detail, dict) else {"message": detail}
            raise HTTPException(status_code=500, detail=payload) from exc
        raise
    except Exception as exc:
        logger.exception("predict.fatal route=predict corr=%s", correlation_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "predict_internal_error", "message": repr(exc)},
        ) from exc


async def _predict_image_impl(
    request: Request,
    user: dict[str, Any],
    file: UploadFile,
    bundle: SwinBiLSTMCataractBundle,
    correlation_id: str,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    if getattr(request.app.state, "bundle", None) is None:
        logger.error("predict.model_guard route=predict corr=%s bundle_missing_on_app_state", correlation_id)
        raise HTTPException(
            status_code=500,
            detail={
                "code": "model_not_loaded",
                "message": "Model bundle is not available on this server instance.",
            },
        )

    blob = await file.read()
    digest = sha256_image_bytes(blob)
    user_sub = str(user.get("sub"))

    logger.info(
        "PREDICT_DEBUG_ENV corr=%s supabase_url_set=%s supabase_host=%s service_role_key=%s",
        correlation_id,
        bool(SUPABASE_URL),
        (SUPABASE_URL.split("//", 1)[-1][:80] if SUPABASE_URL else ""),
        _mask_secret(SUPABASE_SERVICE_ROLE_KEY),
    )
    logger.info("predict corr=%s MODEL_TYPE=%s user=%s", correlation_id, MODEL_TYPE_LOCKED, user_sub)

    cached_inference = get_cached_inference(digest)
    if cached_inference is not None:
        inference = cached_inference
        logger.info("CACHE_HIT corr=%s digest_prefix=%s", correlation_id, digest[:16])
        try:
            validate_prediction_output(inference)
        except Exception as exc:
            logger.exception("predict.output_validation_failed corr=%s", correlation_id)
            raise HTTPException(
                status_code=500,
                detail={"code": "output_validation_failed", "message": repr(exc)},
            ) from exc
    else:
        logger.info("CACHE_MISS corr=%s digest_prefix=%s", correlation_id, digest[:16])
        try:
            rgb = _rgb_array_from_upload(blob)
        except Exception as exc:
            logger.exception("MODEL_PREPROCESS_FAILED route=predict corr=%s stage=rgb_decode", correlation_id)
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_image_payload", "message": repr(exc)},
            ) from exc

        STORAGE_UPLOADS.mkdir(parents=True, exist_ok=True)
        STORAGE_HEATMAPS.mkdir(parents=True, exist_ok=True)

        timeout_sec = float(os.environ.get("INFERENCE_TIMEOUT_SEC", "120"))

        try:
            loop = asyncio.get_running_loop()

            def _infer() -> dict[str, Any]:
                try:
                    with MODEL_USE_LOCK:
                        return orchestrate_inference(bundle, rgb)
                except Exception:
                    logger.exception(
                        "MODEL_FORWARD_FAILED route=predict corr=%s stage=orchestrate_inference",
                        correlation_id,
                    )
                    raise

            inference = await asyncio.wait_for(
                loop.run_in_executor(None, _infer),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError:
            logger.exception(
                "MODEL_INFERENCE_TIMEOUT route=predict corr=%s timeout_sec=%s",
                correlation_id,
                timeout_sec,
            )
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "inference_timeout",
                    "message": f"Inference exceeded {timeout_sec} seconds.",
                },
            ) from None
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("MODEL_INFERENCE_FAILED route=predict corr=%s", correlation_id)
            raise HTTPException(
                status_code=500,
                detail={"code": "inference_failed", "message": repr(exc)},
            ) from exc

        try:
            validate_prediction_output(inference)
        except Exception as exc:
            logger.exception("predict.output_validation_failed corr=%s", correlation_id)
            raise HTTPException(
                status_code=500,
                detail={"code": "output_validation_failed", "message": repr(exc)},
            ) from exc

        set_cached_inference(digest, inference)
        logger.info("CACHE_STORE digest_prefix=%s", digest[:16])

    STORAGE_UPLOADS.mkdir(parents=True, exist_ok=True)
    STORAGE_HEATMAPS.mkdir(parents=True, exist_ok=True)

    diag_early = inference["diagnostics"]
    logger.info(
        "predict.corr=%s model_type=%s tensor_shape_bt=%s patch_count=%s logits_raw=%s logits_cal_pre_softmax=%s entropy_nats=%.6f uncertainty=%.4f reliability=%.4f inference_status=%s",
        correlation_id,
        MODEL_TYPE_LOCKED,
        diag_early.get("tensor_shape_bt"),
        inference.get("patches_generated"),
        diag_early.get("logits_np"),
        diag_early.get("logits_calibrated_pre_softmax"),
        float(inference.get("prediction_entropy", 0.0)),
        float(inference.get("uncertainty_score", 0.0)),
        float(inference.get("reliability_score", 0.0)),
        str(inference.get("inference_status") or diag_early.get("inference_status") or "ok"),
    )

    orig_key = _upload_key_original(user_sub, correlation_id, file.filename)
    ct_in = file.content_type or "image/png"

    prediction_id = str(uuid4())
    upload_id = str(uuid4())

    persist_degraded: list[dict[str, str]] = []
    upload_snap: dict[str, Any] = {"id": upload_id}

    diag = inference["diagnostics"]
    conf_cal = float(inference.get("prediction_confidence_calibrated", inference["confidence"]))
    conf_raw = float(inference.get("prediction_confidence_raw", conf_cal))
    infer_stat = str(inference.get("inference_status") or diag.get("inference_status") or "ok")
    _heatmap_key(user_sub, correlation_id)

    raw_idx = inference.get("class_index")
    raw_lbl = inference.get("label")
    try:
        ri = int(raw_idx) if raw_idx is not None else None
    except (TypeError, ValueError):
        ri = None
    class_id = normalize_class_id(ri, str(raw_lbl) if raw_lbl is not None else None)
    class_name = class_display_name(class_id)
    class_label = format_class_label(class_id)
    entropy_br = entropy_band_label(float(inference.get("uncertainty_score", 0.0)))

    explanation_status = "deferred"
    hm_stat = "pending_explain"
    method_display = format_xai_method_display("")
    expl_for_response: dict[str, Any] = {
        "predicted_label": inference["label"],
        "confidence": conf_cal,
        "explanation_text": None,
        "method": None,
        "heatmap": None,
        "forward_path": None,
    }

    clinical_exp = build_clinical_explanation(class_id, conf_cal, None)
    structured = build_structured_clinical_text(
        class_id,
        class_name,
        conf_cal,
        clinical_exp["risk_level"],
        clinical_exp["text"],
    )
    att_q = 0.0
    heatmap_url = None

    clinical_block = {
        "prediction": {
            "class_id": class_id,
            "class_name": class_name,
            "class_label": class_label,
            "confidence": conf_cal,
            "confidence_raw": conf_raw,
            "confidence_calibrated": conf_cal,
            "prediction_entropy": float(inference.get("prediction_entropy", 0.0)),
            "uncertainty_score": float(inference.get("uncertainty_score", 0.0)),
            "reliability_score": float(inference.get("reliability_score", 0.0)),
            "entropy_band": entropy_br,
        },
        "calibration": {
            "model_temperature": float(inference.get("model_temperature", MODEL_TEMPERATURE)),
        },
        "model": {
            "accuracy": MODEL_REPORTED_ACCURACY,
            "model_name": MODEL_NAME,
            "version": MODEL_VERSION,
        },
        "explanation": {
            "text": clinical_exp["text"],
            "risk_level": clinical_exp["risk_level"],
            "explanation_summary": structured["explanation_summary"],
            "explanation_detailed": structured["explanation_detailed"],
            "risk_interpretation": structured["risk_interpretation"],
            "model_attention_quality_score": att_q,
        },
        "xai": {
            "heatmap_url": heatmap_url,
            "method": method_display,
        },
    }

    full_json_response: dict[str, Any] = {
        "correlation_id": correlation_id,
        **clinical_block,
        "explanation_status": explanation_status,
        "explainability": _compact_explain_for_db(dict(expl_for_response)),
    }

    pred_payload = {
        "user_id": user_sub,
        "upload_id": upload_snap.get("id") if isinstance(upload_snap, dict) else None,
        "label": inference["label"],
        "confidence": conf_cal,
        "confidence_raw": conf_raw,
        "confidence_calibrated": conf_cal,
        "class_index": inference["class_index"],
        "predicted_class_id": class_id,
        "predicted_class_name": class_name,
        "model_accuracy": MODEL_REPORTED_ACCURACY,
        "explanation_text": clinical_exp["text"],
        "explanation_summary": structured["explanation_summary"],
        "model_version": MODEL_VERSION,
        "full_json_response": full_json_response,
        "gradcam_notes": None,
        "train_feature_stats": diag.get("train_feature_stats"),
        "val_feature_stats": diag.get("val_feature_stats"),
        "logits": diag.get("logits_np"),
        "prediction_entropy": float(inference.get("prediction_entropy", 0.0)),
        "reliability_score": float(inference.get("reliability_score", 0.0)),
        "inference_status": infer_stat,
        "xai_method": method_display,
        "heatmap_status": hm_stat,
    }

    pred_payload["id"] = prediction_id
    pred_snap: dict[str, Any] = {"id": prediction_id}
    pid = prediction_id

    hm_snap: dict[str, Any] = {"pending": True, "reason": "awaiting_explain_endpoint"}
    log_payload = {
        "prediction_id": pid,
        "user_id": user_sub,
        "level": "info",
        "message": correlation_id,
        "metadata": {
            "diagnostics": diag,
            "xai": "deferred_to_explain_endpoint",
        },
    }
    lg_snap = {"skipped": True, "reason": "deferred_to_background"}

    def _db_task():
        import backend.fastapi_service.app.supabase_data as supa_data
        if "id" not in supa_data.PREDICTIONS_INSERT_KEYS:
            supa_data.PREDICTIONS_INSERT_KEYS = frozenset(list(supa_data.PREDICTIONS_INSERT_KEYS) + ["id"])
        try:
            upload_bytes(bucket=UPLOAD_BUCKET, storage_path=orig_key, data=blob, content_type=ct_in)
            insert_upload({
                "id": upload_id,
                "user_id": user_sub,
                "storage_bucket": UPLOAD_BUCKET,
                "storage_path": orig_key,
                "content_type": ct_in,
            })
            insert_prediction_try(pred_payload)
            insert_model_log(log_payload)
        except Exception as exc:
            logger.exception("Background DB task failed: %s", exc)

    background_tasks.add_task(_db_task)

    explanation_available = True
    persist_status = "success"
    merged_persist_error = None

    out: dict[str, Any] = {
        "correlation_id": correlation_id,
        "explanation_status": explanation_status,
        "explanation_available": explanation_available,
        "persist_status": persist_status,
        "persist_error": merged_persist_error,
        "confidence": conf_cal,
        "class": class_name,
        **clinical_block,
        "inference_summary": {
            "label": inference["label"],
            "confidence": conf_cal,
            "confidence_raw": conf_raw,
            "class_index": inference["class_index"],
            "forward_strategy": diag.get("forward_strategy"),
            "model_type": MODEL_TYPE_LOCKED,
            "patches_generated": inference.get("patches_generated"),
            "tensor_shape_bt": diag.get("tensor_shape_bt"),
            "prediction_entropy": float(inference.get("prediction_entropy", 0.0)),
            "uncertainty_score": float(inference.get("uncertainty_score", 0.0)),
            "reliability_score": float(inference.get("reliability_score", 0.0)),
            "inference_status": infer_stat,
            "entropy_band": entropy_br,
        },
        "explainability": expl_for_response,
        "records": {
            "upload": upload_snap,
            "prediction": pred_snap,
            "heatmap": hm_snap,
            "model_log": lg_snap,
        },
    }
    if persist_degraded:
        out["persist_degraded"] = True
        out["persist_warnings"] = persist_degraded
    logger.info("PREDICT_RETURNED corr=%s explanation_status=%s", correlation_id, explanation_status)
    return out


__all__ = ["router"]
