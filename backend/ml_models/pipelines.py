"""Swin–BiLSTM inference only — patch grid → tensors → logits (no legacy full-image path)."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import cv2
import numpy as np
import torch

from ml_models.inference_calibration import (
    clinical_inference_status,
    reliability_score,
    softmax_entropy_nats,
    uncertainty_score_normalized,
)
from ml_models.clinical_labels import CANONICAL_CLASS_NAMES
from ml_models.retinal_preprocess import extract_patches_grid, patches_to_tensor_batch
from ml_models.swin_bilstm_bundle import SwinBiLSTMCataractBundle

logger = logging.getLogger(__name__)

MODEL_TYPE_LOCKED = "Swin-BiLSTM (LOCKED)"
MODEL_TYPE_LOG = "Swin-BiLSTM_LOCKED"

_PIPELINE_DEBUG_FIRST_N = 5
_orchestrate_inference_calls = 0


def _model_temperature() -> float:
    try:
        t = float(os.environ.get("MODEL_TEMPERATURE", os.environ.get("MODEL_INFERENCE_TEMPERATURE", "1.5")))
    except ValueError:
        t = 1.5
    if t <= 0:
        raise RuntimeError(f"MODEL_TEMPERATURE must be > 0, got {t}")
    return t


def _uncertain_entropy_threshold() -> float:
    try:
        return float(os.environ.get("MODEL_UNCERTAIN_ENTROPY_FRAC", "0.75"))
    except ValueError:
        return 0.75


def label_from_class_index(idx: int, class_aliases: list[str] | None) -> str:
    if class_aliases is not None and 0 <= idx < len(class_aliases):
        return class_aliases[idx]
    if 0 <= idx < len(CANONICAL_CLASS_NAMES):
        return CANONICAL_CLASS_NAMES[idx]
    return f"class_{idx}"


def _validate_patch_consistency(rgb: np.ndarray, pcfg: dict[str, Any], patches_rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> None:
    """12 patches (3×4), deterministic row-major extraction, no missing slots."""
    if patches_rgb.ndim != 4 or patches_rgb.shape[0] != 12:
        raise RuntimeError(
            f"{MODEL_TYPE_LOCKED}: expected patches (12, H, W, 3), got {getattr(patches_rgb, 'shape', None)}",
        )
    if len(boxes) != 12:
        raise RuntimeError(f"{MODEL_TYPE_LOCKED}: expected 12 patch boxes, got {len(boxes)}")

    patches2, boxes2 = extract_patches_grid(rgb, pcfg)
    if patches2.shape != patches_rgb.shape:
        raise RuntimeError(
            f"{MODEL_TYPE_LOCKED}: patch shape mismatch on repeat extraction {patches_rgb.shape} vs {patches2.shape}",
        )
    if not np.array_equal(patches_rgb, patches2):
        raise RuntimeError(f"{MODEL_TYPE_LOCKED}: patch pixels differ on repeat extraction (non-deterministic pipeline)")
    if list(boxes) != list(boxes2):
        raise RuntimeError(f"{MODEL_TYPE_LOCKED}: patch box ordering differs on repeat extraction (grid/order unstable)")


def orchestrate_inference(bundle: SwinBiLSTMCataractBundle, rgb: np.ndarray) -> dict[str, Any]:
    """
    Swin–BiLSTM only: 12 patches (3×4 default) → normalized tensor (1,T,3,H,W) → logits.

    Inference bundles must be constructed via ``load_swin_bundle_required()`` (or equivalent
    ``SwinBiLSTMCataractBundle`` factory methods); this module does not load checkpoints.
    """
    if not isinstance(bundle, SwinBiLSTMCataractBundle):
        raise TypeError(f"{MODEL_TYPE_LOCKED}: expected SwinBiLSTMCataractBundle, got {type(bundle).__name__}")

    return _orchestrate_swin_bilstm(bundle, rgb)


def _orchestrate_swin_bilstm(bundle: SwinBiLSTMCataractBundle, rgb: np.ndarray) -> dict[str, Any]:
    global _orchestrate_inference_calls

    pcfg = bundle.preprocessing_cfg
    rows = int(pcfg.get("patch_rows", 3))
    cols = int(pcfg.get("patch_cols", 4))
    expected = rows * cols
    if rows != 3 or cols != 4 or expected != 12:
        raise RuntimeError(
            f"{MODEL_TYPE_LOCKED}: preprocessing.json must use patch_rows=3 and patch_cols=4 (12 patches); "
            f"got rows={rows} cols={cols}",
        )

    patches_rgb, boxes = extract_patches_grid(rgb, pcfg)
    t_patches = int(patches_rgb.shape[0])
    if t_patches != 12:
        raise RuntimeError(
            f"{MODEL_TYPE_LOCKED}: requires exactly 12 patches (3×4), got {t_patches}.",
        )

    _validate_patch_consistency(rgb, pcfg, patches_rgb, boxes)

    tensor_bt = patches_to_tensor_batch(patches_rgb, pcfg)
    temp = _model_temperature()
    thr_unc = _uncertain_entropy_threshold()

    _orchestrate_inference_calls += 1
    call_n = _orchestrate_inference_calls
    patch_means_uint8 = [float(np.mean(patches_rgb[i])) for i in range(t_patches)]

    logger.info(
        "%s patches=%s tensor_shape=%s temperature=%.4f",
        MODEL_TYPE_LOG,
        t_patches,
        tuple(tensor_bt.shape),
        temp,
    )

    diagnostics: dict[str, Any] = {
        "bundle_load_notes": getattr(bundle, "load_error", None),
        "train_feature_stats": None,
        "val_feature_stats": None,
        "patch_shape": list(patches_rgb.shape),
        "model_type": MODEL_TYPE_LOCKED,
        "tensor_shape_bt": list(tensor_bt.shape),
        "model_temperature": temp,
    }

    want_pipeline_debug = call_n <= _PIPELINE_DEBUG_FIRST_N
    if want_pipeline_debug:
        bundle.model._collect_pipeline_debug = True  # type: ignore[attr-defined]

    logits_t, fwd_name = bundle.forward_logits(tensor_bt)
    logits_cpu = logits_t.detach().cpu()

    if want_pipeline_debug:
        snap = getattr(bundle.model, "_pipeline_debug_snapshot", None)
        logger.info(
            "%s PIPELINE_DEBUG call=%s/%s patch_means_uint8=%s snapshot=%s",
            MODEL_TYPE_LOG,
            call_n,
            _PIPELINE_DEBUG_FIRST_N,
            [round(x, 5) for x in patch_means_uint8],
            snap,
        )
        if hasattr(bundle.model, "_pipeline_debug_snapshot"):
            delattr(bundle.model, "_pipeline_debug_snapshot")

    logits_2d = logits_cpu.view(logits_cpu.shape[0], -1)
    if not torch.isfinite(logits_2d).all():
        raise RuntimeError(f"{MODEL_TYPE_LOCKED}: logits contain NaN or Inf — refusing prediction")
    raw = logits_2d.numpy().astype(np.float64)
    logits_raw_t = logits_2d.float()
    logits_cal_t = logits_raw_t / temp

    probs_raw = torch.softmax(logits_raw_t, dim=-1)
    probs_cal = torch.softmax(logits_cal_t, dim=-1)

    prob_raw_vec = probs_raw.detach().cpu().numpy().reshape(-1).tolist()
    prob_cal_vec = probs_cal.detach().cpu().numpy().reshape(-1).tolist()

    conf_cal, idx_sel = probs_cal.max(dim=-1)
    cls_idx = int(idx_sel.item())
    conf_cal_f = float(conf_cal.item())
    conf_raw_f = float(probs_raw[0, cls_idx].item())
    label = label_from_class_index(cls_idx, bundle.class_names)

    ent_nats = softmax_entropy_nats(prob_cal_vec)
    unc_norm = uncertainty_score_normalized(ent_nats, num_classes=logits_2d.shape[-1])
    rel = reliability_score(conf_cal_f, unc_norm)
    inf_status = clinical_inference_status(
        conf_cal_f,
        unc_norm,
        uncertain_entropy_threshold=thr_unc,
    )

    diagnostics["logits_min"] = float(raw.min())
    diagnostics["logits_max"] = float(raw.max())
    diagnostics["logits_np"] = raw.tolist()
    diagnostics["logits_calibrated_pre_softmax"] = (logits_cal_t.detach().cpu().numpy().tolist())
    diagnostics["softmax_probs_raw"] = prob_raw_vec
    diagnostics["softmax_probs_calibrated"] = prob_cal_vec
    diagnostics["prediction_entropy_nats"] = float(ent_nats)
    diagnostics["uncertainty_score"] = float(unc_norm)
    diagnostics["reliability_score"] = float(rel)
    diagnostics["inference_status"] = inf_status
    diagnostics["forward_strategy"] = fwd_name

    logger.info(
        "%s logits_raw=%s logits_cal_pre_softmax=%s forward=%s",
        MODEL_TYPE_LOG,
        np.round(raw, 4).tolist(),
        np.round(logits_cal_t.detach().cpu().numpy(), 4).tolist(),
        fwd_name,
    )
    logger.info(
        "%s logits_min=%.6f logits_max=%.6f probs_raw=%s probs_cal=%s entropy_nats=%.6f uncertainty=%.4f reliability=%.4f status=%s",
        MODEL_TYPE_LOG,
        diagnostics["logits_min"],
        diagnostics["logits_max"],
        [round(x, 6) for x in prob_raw_vec],
        [round(x, 6) for x in prob_cal_vec],
        ent_nats,
        unc_norm,
        rel,
        inf_status,
    )

    prob_sum_raw = float(probs_raw.sum().item())
    prob_sum_cal = float(probs_cal.sum().item())
    if not math.isfinite(prob_sum_raw) or abs(prob_sum_raw - 1.0) > 1e-3:
        raise RuntimeError(f"raw softmax invalid: sum={prob_sum_raw}")
    if not math.isfinite(prob_sum_cal) or abs(prob_sum_cal - 1.0) > 1e-3:
        raise RuntimeError(f"calibrated softmax invalid: sum={prob_sum_cal}")

    if logits_2d.shape != (1, 4):
        raise RuntimeError(f"logits shape must be (1, 4), got {tuple(logits_2d.shape)}")
    if cls_idx < 0 or cls_idx > 3:
        raise RuntimeError(f"class index out of range: {cls_idx}")

    logger.info(
        "%s class_id=%s confidence_cal=%.6f confidence_raw=%.6f label=%s",
        MODEL_TYPE_LOG,
        cls_idx,
        conf_cal_f,
        conf_raw_f,
        label,
    )

    size = int(bundle.preprocessing_cfg.get("image_size", 224))
    resized_rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

    return {
        "label": label,
        "class_index": cls_idx,
        "confidence": conf_cal_f,
        "prediction_confidence_raw": conf_raw_f,
        "prediction_confidence_calibrated": conf_cal_f,
        "prediction_entropy": float(ent_nats),
        "uncertainty_score": float(unc_norm),
        "reliability_score": float(rel),
        "inference_status": inf_status,
        "model_temperature": temp,
        "rgb_for_gradcam": resized_rgb,
        "bundle": bundle,
        "diagnostics": diagnostics,
        "tensor_input": tensor_bt,
        "primary_logits": raw.tolist(),
        "raw_logits_pre_softmax": raw.tolist(),
        "patches_generated": t_patches,
    }


def run_model_startup_validation(bundle: SwinBiLSTMCataractBundle) -> None:
    """Random-input forward pass — fails fast if graph or activations are broken."""
    if not isinstance(bundle, SwinBiLSTMCataractBundle):
        raise TypeError(f"{MODEL_TYPE_LOCKED}: startup validation requires SwinBiLSTMCataractBundle")
    pcfg = bundle.preprocessing_cfg
    pr = int(pcfg.get("patch_rows", 3))
    pc = int(pcfg.get("patch_cols", 4))
    if pr * pc != 12:
        raise RuntimeError(f"startup validation: expected 12 patches from config, got {pr}x{pc}")
    h = w = int(pcfg.get("image_size", 224))
    mean = torch.tensor(pcfg.get("mean", [0.485, 0.456, 0.406]), dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor(pcfg.get("std", [0.229, 0.224, 0.225]), dtype=torch.float32).view(1, 1, 3, 1, 1)
    g = torch.rand(1, 12, 3, h, w, dtype=torch.float32)
    g = (g - mean) / std
    with torch.no_grad():
        logits, _fwd = bundle.forward_logits(g)
    logits = logits.reshape(logits.shape[0], -1)
    if not torch.isfinite(logits).all():
        raise RuntimeError("startup validation: non-finite logits from dummy forward")
    if tuple(logits.shape) != (1, 4):
        raise RuntimeError(f"startup validation: expected logits (1,4), got {tuple(logits.shape)}")
    sm = torch.softmax(logits.float(), dim=-1)
    s = float(sm.sum().item())
    if not math.isfinite(s) or abs(s - 1.0) > 1e-2:
        raise RuntimeError(f"startup validation: softmax sum invalid ({s})")
    logger.info("%s startup_dummy_forward_ok shape=%s", MODEL_TYPE_LOG, tuple(logits.shape))


def validate_prediction_output(inference: dict[str, Any]) -> None:
    """Re-validate before HTTP response (redundant safety)."""
    logits = inference.get("diagnostics", {}).get("logits_np")
    if not isinstance(logits, list) or len(logits) != 1 or len(logits[0]) != 4:
        raise RuntimeError("invalid logits layout in diagnostics")
    ci = inference.get("class_index")
    if not isinstance(ci, int) or ci < 0 or ci > 3:
        raise RuntimeError("invalid class_index")
    if int(inference.get("patches_generated", 0)) != 12:
        raise RuntimeError("patch count must be 12")


__all__ = [
    "MODEL_TYPE_LOCKED",
    "orchestrate_inference",
    "run_model_startup_validation",
    "validate_prediction_output",
]
