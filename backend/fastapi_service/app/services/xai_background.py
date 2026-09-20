"""Serial model use + asynchronous XAI follow-up (post-/predict)."""

from __future__ import annotations

import base64
import logging
import threading
from typing import Any

import numpy as np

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
)
from fastapi_service.app.supabase_data import get_supabase_admin, insert_heatmap, insert_model_log, signed_storage_url
from fastapi_service.app.supabase_storage import upload_bytes
from ml_models.inference_calibration import entropy_band_label
from ml_models.swin_bilstm_bundle import SwinBiLSTMCataractBundle
from xai.cataract_explain import explain_swin_bilstm_rgb

logger = logging.getLogger(__name__)

# RLock avoids self-deadlock if model/XAI code paths nest on the same thread.
MODEL_USE_LOCK = threading.RLock()
_XAI_INFLIGHT: set[str] = set()


def _compact_explain_for_db(explanation: dict[str, Any]) -> dict[str, Any]:
    ex = dict(explanation)
    hm = ex.get("heatmap")
    if isinstance(hm, dict) and hm.get("data"):
        # base64 kept for history fallback
        pass
    return ex


def _heatmap_signed_url(heat_ok: bool, explanation_err: Any, heat_key: str) -> str | None:
    if not heat_ok or explanation_err:
        return None
    return signed_storage_url(HEATMAP_BUCKET, heat_key, SIGNED_URL_EXPIRES_SEC)


def run_xai_followup(
    correlation_id: str,
    user_sub: str,
    rgb: np.ndarray,
    bundle: SwinBiLSTMCataractBundle,
    inference: dict[str, Any],
    prediction_id: str | None,
    heat_key: str,
    diag: dict[str, Any],
) -> None:
    if correlation_id in _XAI_INFLIGHT:
        logger.warning("XAI_QUEUED duplicate skipped corr=%s", correlation_id)
        return

    _XAI_INFLIGHT.add(correlation_id)
    try:
        logger.info("XAI_QUEUED corr=%s prediction_id=%s", correlation_id, prediction_id)
        fwd = str(diag.get("forward_strategy") or "n/a")
        conf_cal = float(inference.get("prediction_confidence_calibrated", inference["confidence"]))
        conf_raw = float(inference.get("prediction_confidence_raw", conf_cal))

        with MODEL_USE_LOCK:
            explanation = explain_swin_bilstm_rgb(
                rgb,
                bundle,
                int(inference["class_index"]),
                conf_cal,
                str(inference["label"]),
                fwd,
            )
        explanation["predicted_label"] = inference["label"]
        explanation["confidence"] = conf_cal

        def _upload_hm(key: str, payload_key: str, suffix: str):
            payload = explanation.get(payload_key)
            if isinstance(payload, dict) and payload.get("format") == "base64_png":
                try:
                    b = base64.b64decode(payload["data"])
                    upload_bytes(bucket=HEATMAP_BUCKET, storage_path=key, data=b, content_type="image/png")
                    (STORAGE_HEATMAPS / f"{correlation_id}_{user_sub}{suffix}.png").write_bytes(b)
                    return True, None
                except Exception as exc:
                    logger.exception("XAI_FAILED %s_storage corr=%s %s", payload_key, correlation_id, exc)
                    return False, repr(exc)
            return False, None

        lime_heat_key = heat_key.replace("_heatmap.png", "_lime_heatmap.png")
        shap_heat_key = heat_key.replace("_heatmap.png", "_shap_heatmap.png")

        STORAGE_HEATMAPS.mkdir(parents=True, exist_ok=True)

        heat_ok, h_err = _upload_hm(heat_key, "heatmap", "")
        if h_err:
            explanation["heatmap_storage_error"] = h_err

        lime_heat_ok, l_err = _upload_hm(lime_heat_key, "lime_heatmap", "_lime")
        if l_err:
            explanation["lime_heatmap_storage_error"] = l_err

        shap_heat_ok, s_err = _upload_hm(shap_heat_key, "shap_heatmap", "_shap")
        if s_err:
            explanation["shap_heatmap_storage_error"] = s_err

        hm_stat = "stored" if heat_ok else ("missing" if explanation.get("heatmap") is None else "failed")

        raw_idx = inference.get("class_index")
        raw_lbl = inference.get("label")
        try:
            ri = int(raw_idx) if raw_idx is not None else None
        except (TypeError, ValueError):
            ri = None
        class_id = normalize_class_id(ri, str(raw_lbl) if raw_lbl is not None else None)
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
        entropy_br = entropy_band_label(float(inference.get("uncertainty_score", 0.0)))
        att_q = float(explanation.get("model_attention_quality_score") or 0.0)

        heatmap_url = _heatmap_signed_url(heat_ok, explanation.get("heatmap_storage_error"), heat_key)
        lime_heatmap_url = _heatmap_signed_url(lime_heat_ok, explanation.get("lime_heatmap_storage_error"), lime_heat_key)
        shap_heatmap_url = _heatmap_signed_url(shap_heat_ok, explanation.get("shap_heatmap_storage_error"), shap_heat_key)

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
            "heatmap_in_storage": heat_ok,
        }

        hm_payload = {
            "prediction_id": prediction_id,
            "user_id": user_sub,
            "bucket": HEATMAP_BUCKET,
            "storage_path": heat_key if heat_ok else None,
            "base64_digest": digest_meta,
        }

        try:
            insert_heatmap(hm_payload)
        except Exception as exc:
            logger.warning("XAI_FAILED heatmap_insert corr=%s %s", correlation_id, exc)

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
            },
        }
        try:
            insert_model_log(log_payload)
        except Exception as exc:
            logger.warning("XAI_FAILED model_log corr=%s %s", correlation_id, exc)

        if prediction_id:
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
                ).eq("id", prediction_id).execute()
            except Exception as exc:
                logger.exception("XAI_FAILED prediction_update corr=%s %s", correlation_id, exc)

    except Exception as exc:
        logger.exception("XAI_FAILED corr=%s %s", correlation_id, exc)
    finally:
        _XAI_INFLIGHT.discard(correlation_id)


__all__ = ["MODEL_USE_LOCK", "run_xai_followup"]
