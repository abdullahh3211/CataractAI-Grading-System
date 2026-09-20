"""POST /explain — XAI only (uses persisted prediction + stored image)."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException, Request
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
    HEATMAP_BUCKET,
    MODEL_NAME,
    MODEL_REPORTED_ACCURACY,
    MODEL_TEMPERATURE,
    MODEL_VERSION,
    SIGNED_URL_EXPIRES_SEC,
    STORAGE_HEATMAPS,
    STORAGE_UPLOADS,
    UPLOAD_BUCKET,
)
from fastapi_service.app.services.xai_background import MODEL_USE_LOCK
from fastapi_service.app.supabase_data import get_supabase_admin, insert_heatmap, insert_model_log, signed_storage_url
from fastapi_service.app.supabase_security import require_user
from fastapi_service.app.supabase_storage import upload_bytes
from ml_models.inference_calibration import entropy_band_label
from ml_models.swin_bilstm_bundle import SwinBiLSTMCataractBundle
from xai.cataract_explain import explain_swin_bilstm_rgb

logger = logging.getLogger(__name__)

router = APIRouter(tags=["explainability"])


def get_swin_bundle(request: Request) -> SwinBiLSTMCataractBundle:
    b = getattr(request.app.state, "bundle", None)
    if b is None:
        logger.error("get_swin_bundle: app.state.bundle is None (startup should have failed)")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "model_unavailable",
                "message": "Swin–BiLSTM is not loaded.",
            },
        )
    if not isinstance(b, SwinBiLSTMCataractBundle):
        raise HTTPException(status_code=500, detail={"code": "model_type_invalid"})
    return b


def _rgb_from_bytes(blob: bytes) -> np.ndarray:
    with Image.open(BytesIO(blob)) as pil_img:
        return np.array(pil_img.convert("RGB"))


def _compact_explain_for_db(explanation: dict[str, Any]) -> dict[str, Any]:
    ex = dict(explanation)
    hm = ex.get("heatmap")
    if isinstance(hm, dict) and hm.get("data"):
        # base64 kept for history fallback
        pass
    return ex


def _sanitize_local_segment(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-/]", "_", path.split("/")[-1])[:128] or "image.bin"


import time

def _fetch_prediction_row(prediction_id: str, user_sub: str) -> dict[str, Any]:
    for _ in range(15):
        rows = (
            get_supabase_admin()
            .table("predictions")
            .select("*")
            .eq("id", prediction_id)
            .eq("user_id", user_sub)
            .limit(1)
            .execute()
            .data
            or []
        )
        if rows:
            return rows[0]
        time.sleep(0.2)
    raise LookupError("prediction_not_found")


def _fetch_upload_row(upload_id: str) -> dict[str, Any]:
    rows = (
        get_supabase_admin()
        .table("uploads")
        .select("*")
        .eq("id", upload_id)
        .limit(1)
        .execute()
        .data
        or []
    )
    if not rows:
        raise LookupError("upload_not_found")
    return rows[0]


def _download_image_bytes(bucket: str, storage_path: str) -> bytes:
    try:
        return get_supabase_admin().storage.from_(bucket).download(storage_path)
    except Exception:
        local = STORAGE_UPLOADS / _sanitize_local_segment(storage_path)
        if local.is_file():
            return local.read_bytes()
        raise


def _explain_job(
    prediction_id: str,
    user_sub: str,
    bundle: SwinBiLSTMCataractBundle,
) -> dict[str, Any]:
    pred_row = _fetch_prediction_row(prediction_id, user_sub)
    upload_id = pred_row.get("upload_id")
    if not upload_id:
        raise ValueError("prediction_has_no_upload")

    up_row = _fetch_upload_row(str(upload_id))
    bucket = str(up_row.get("storage_bucket") or UPLOAD_BUCKET)
    path = str(up_row.get("storage_path") or "").strip()
    if not path:
        raise ValueError("upload_has_no_path")

    blob = _download_image_bytes(bucket, path)
    rgb = _rgb_from_bytes(blob)

    fj = pred_row.get("full_json_response")
    if not isinstance(fj, dict):
        fj = {}

    inf = fj.get("inference_summary")
    if not isinstance(inf, dict):
        inf = {}

    fwd = str(inf.get("forward_strategy") or "swin_bilstm_attention")

    raw_idx = pred_row.get("class_index")
    raw_lbl = pred_row.get("label")
    try:
        ri = int(raw_idx) if raw_idx is not None else None
    except (TypeError, ValueError):
        ri = None
    class_id = normalize_class_id(ri, str(raw_lbl) if raw_lbl is not None else None)
    label_txt = str(pred_row.get("label") or inf.get("label") or class_display_name(class_id))
    conf_cal = float(
        pred_row.get("confidence_calibrated")
        or pred_row.get("confidence")
        or inf.get("confidence")
        or 0.0,
    )
    conf_raw = float(pred_row.get("confidence_raw") or conf_cal)
    try:
        class_idx = int(pred_row.get("class_index"))
    except (TypeError, ValueError):
        class_idx = int(class_id)

    correlation_id = str(fj.get("correlation_id") or prediction_id)

    with MODEL_USE_LOCK:
        explanation = explain_swin_bilstm_rgb(
            rgb,
            bundle,
            class_idx,
            conf_cal,
            label_txt,
            fwd,
        )
    explanation["predicted_label"] = label_txt
    explanation["confidence"] = conf_cal

    heat_key = f"{user_sub}/{prediction_id}_heatmap.png"
    STORAGE_HEATMAPS.mkdir(parents=True, exist_ok=True)
    png_payload = explanation.get("heatmap")
    try:
        if isinstance(png_payload, dict) and png_payload.get("format") == "base64_png":
            png_bytes = base64.b64decode(png_payload["data"])
            upload_bytes(bucket=HEATMAP_BUCKET, storage_path=heat_key, data=png_bytes, content_type="image/png")
            local_copy = STORAGE_HEATMAPS / f"{prediction_id}_{user_sub}.png"
            local_copy.write_bytes(png_bytes)
    except Exception as exc:
        logger.exception("explain.heatmap_storage_failed prediction_id=%s %s", prediction_id, exc)
        explanation["heatmap_storage_error"] = repr(exc)

    heat_ok = bool(
        isinstance(png_payload, dict)
        and png_payload.get("format") == "base64_png"
        and not explanation.get("heatmap_storage_error"),
    )
    diag = inf
    infer_stat = str(pred_row.get("inference_status") or inf.get("inference_status") or "ok")
    hm_stat = "stored" if heat_ok else ("missing" if explanation.get("heatmap") is None else "failed")

    class_name = class_display_name(class_id)
    class_label = format_class_label(class_id)
    xt = explanation.get("explanation_text")
    clinical_exp = build_clinical_explanation(
        class_id,
        conf_cal,
        str(xt) if isinstance(xt, str) else None,
    )
    structured = build_structured_clinical_text(
        class_id,
        class_name,
        conf_cal,
        clinical_exp["risk_level"],
        clinical_exp["text"],
    )
    method_display = format_xai_method_display(str(explanation.get("method") or ""))
    entropy_br = entropy_band_label(float(inf.get("uncertainty_score") or pred_row.get("uncertainty_score") or 0.0))
    att_q = float(explanation.get("model_attention_quality_score") or 0.0)

    heatmap_url = None
    if heat_ok and not explanation.get("heatmap_storage_error"):
        heatmap_url = signed_storage_url(HEATMAP_BUCKET, heat_key, SIGNED_URL_EXPIRES_SEC)

    clinical_block = {
        "prediction": {
            "class_id": class_id,
            "class_name": class_name,
            "class_label": class_label,
            "confidence": conf_cal,
            "confidence_raw": conf_raw,
            "confidence_calibrated": conf_cal,
            "prediction_entropy": float(pred_row.get("prediction_entropy") or inf.get("prediction_entropy") or 0.0),
            "uncertainty_score": float(inf.get("uncertainty_score") or 0.0),
            "reliability_score": float(pred_row.get("reliability_score") or inf.get("reliability_score") or 0.0),
            "entropy_band": entropy_br,
        },
        "calibration": {
            "model_temperature": float(inf.get("model_temperature") or MODEL_TEMPERATURE),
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
        "explanation_status": "complete",
        "explainability": _compact_explain_for_db(dict(explanation)),
    }

    digest_meta: dict[str, Any] = {
        "explanation_method": explanation.get("method"),
        "forward_path": explanation.get("forward_path"),
        "heatmap_in_storage": bool(isinstance(png_payload, dict) and explanation.get("heatmap_storage_error") is None),
    }

    hm_payload = {
        "prediction_id": prediction_id,
        "user_id": user_sub,
        "bucket": HEATMAP_BUCKET,
        "storage_path": heat_key if isinstance(png_payload, dict) and not explanation.get("heatmap_storage_error") else None,
        "base64_digest": digest_meta,
    }

    try:
        insert_heatmap(hm_payload)
    except Exception as exc:
        logger.warning("explain.heatmap_insert_failed prediction_id=%s %s", prediction_id, exc)

    explain_fail = explanation.get("explanation_text") if explanation.get("method") == "failure" else None
    log_payload = {
        "prediction_id": prediction_id,
        "user_id": user_sub,
        "level": "info",
        "message": correlation_id,
        "metadata": {
            "diagnostics": diag,
            "heatmap_error": explanation.get("heatmap_storage_error"),
            "explain_failure": explain_fail,
            "source": "explain_endpoint",
        },
    }
    try:
        insert_model_log(log_payload)
    except Exception as exc:
        logger.warning("explain.model_log_failed prediction_id=%s %s", prediction_id, exc)

    try:
        get_supabase_admin().table("predictions").update(
            {
                "explanation_text": clinical_exp["text"],
                "explanation_summary": structured["explanation_summary"],
                "full_json_response": full_json_response,
                "gradcam_notes": explanation.get("explanation_text"),
                "xai_method": method_display,
                "heatmap_status": hm_stat,
            },
        ).eq("id", prediction_id).eq("user_id", user_sub).execute()
    except Exception as exc:
        logger.exception("explain.prediction_update_failed prediction_id=%s %s", prediction_id, exc)

    explanation_map: dict[str, Any] = {
        "prediction_id": prediction_id,
        "correlation_id": correlation_id,
        "method": explanation.get("method"),
        "forward_path": explanation.get("forward_path"),
        "patch_count": explanation.get("patch_count"),
        "heatmap_variance": explanation.get("heatmap_variance"),
        "model_attention_quality_score": explanation.get("model_attention_quality_score"),
        "explanation_text": explanation.get("explanation_text"),
        "inference_status": infer_stat,
        "heatmap_status": hm_stat,
    }

    return {
        "explanation_map": explanation_map,
        "status": "success",
        "xai_method": method_display,
        "lime_heatmap_url": lime_heatmap_url,
        "shap_heatmap_url": shap_heatmap_url,
        "methods_available": explanation.get("methods_available", ["eigen_cam"]),
        "explainability": explanation,
    }


@router.post("/explain")
async def explain_prediction(
    request: Request,
    user: Annotated[dict, Depends(require_user)],
    bundle: Annotated[SwinBiLSTMCataractBundle, Depends(get_swin_bundle)],
    prediction_id: Annotated[str, Form(...)],
) -> dict[str, Any]:
    user_sub = str(user.get("sub"))
    pid = (prediction_id or "").strip()
    if not pid:
        raise HTTPException(status_code=422, detail={"code": "missing_prediction_id", "message": "prediction_id required"})

    loop = asyncio.get_running_loop()

    def _run() -> dict[str, Any]:
        try:
            return _explain_job(pid, user_sub, bundle)
        except LookupError as exc:
            return {"_xai_err": "lookup", "_msg": str(exc)}
        except ValueError as exc:
            return {"_xai_err": "value", "_msg": repr(exc)}
        except Exception as exc:
            logger.exception("XAI_FAILED prediction_id=%s", pid)
            return {"_xai_err": "fail", "_msg": repr(exc)}

    result = await loop.run_in_executor(None, _run)
    if isinstance(result, dict) and result.get("_xai_err") == "lookup":
        code = "not_found"
        if result.get("_msg") == "prediction_not_found":
            code = "prediction_not_found"
        elif result.get("_msg") == "upload_not_found":
            code = "upload_not_found"
        raise HTTPException(status_code=404, detail={"code": code, "message": result.get("_msg")})
    if isinstance(result, dict) and result.get("_xai_err") == "value":
        raise HTTPException(status_code=400, detail={"code": "invalid_explain_request", "message": result.get("_msg")})
    if isinstance(result, dict) and result.get("_xai_err") == "fail":
        return {
            "explanation_map": None,
            "heatmap": None,
            "status": "failed",
            "error": result.get("_msg"),
        }
    return result


__all__ = ["router"]
