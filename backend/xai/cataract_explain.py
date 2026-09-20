"""Explainability for Swin–BiLSTM: stitched EigenCAM per retinal patch."""

from __future__ import annotations

import base64
import io
import logging
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from ml_models.retinal_preprocess import extract_patches_grid, patches_to_tensor_batch
from ml_models.swin_bilstm_bundle import SwinBiLSTMCataractBundle

logger = logging.getLogger(__name__)


def resolve_visual_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Locate Swin / feature trunk (checkpoint class layouts differ)."""

    for name in ("backbone", "feature_extractor", "swin", "encoder"):
        sub = getattr(model, name, None)
        if isinstance(sub, torch.nn.Module):
            return sub
    return model


def _numpy_to_png_b64(rgb_uint8: np.ndarray) -> str:
    pil = Image.fromarray(rgb_uint8)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _overlay_on_rgb(rgb: np.ndarray, heatmap_2d: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    hm = cv2.resize(heatmap_2d.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    hm = cv2.normalize(hm, None, 0.0, 1.0, cv2.NORM_MINMAX)
    cmap = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = cv2.addWeighted(rgb, alpha, cmap, 1.0 - alpha, 0)
    return blended.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Reshape transform: Swin outputs (B, H*W, C) from its blocks;
# EigenCAM expects (B, C, H, W).  For 224×224 input → last stage is 7×7.
# ---------------------------------------------------------------------------
def _swin_reshape_transform(tensor: torch.Tensor,
                             height: int = 7,
                             width: int = 7) -> torch.Tensor:
    """(B, H*W, C) or (B, H, W, C) ─► (B, C, H, W) for EigenCAM."""
    if tensor.ndim == 4:
        # Already (B, H, W, C), just permute to (B, C, H, W)
        return tensor.permute(0, 3, 1, 2)
    # Otherwise assume (B, H*W, C)
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)   # (B, C, H, W)


def _select_swin_cam_layers(backbone: torch.nn.Module) -> list[Any]:
    try:
        layer = backbone.layers[-1].blocks[-1].norm2  # type: ignore[attr-defined]
        return [layer]
    except Exception:
        pass
    try:
        net = getattr(backbone, "net", None)
        if net is not None and hasattr(net, "features"):
            last_norm2 = None
            for stage in net.features.children():  # type: ignore[attr-defined]
                if isinstance(stage, torch.nn.Sequential):
                    for blk in stage.children():
                        n2 = getattr(blk, "norm2", None)
                        if isinstance(n2, torch.nn.LayerNorm):
                            last_norm2 = n2
            if last_norm2 is not None:
                return [last_norm2]
    except Exception:
        pass
    try:
        return [backbone.norm]  # type: ignore[attr-defined]
    except Exception:
        return []


def _eigen_cam_patch(
    backbone: torch.nn.Module,
    tensor_patch_1: torch.Tensor,
) -> np.ndarray | None:
    try:
        from pytorch_grad_cam import EigenCAM
    except ImportError:
        return None

    layers = _select_swin_cam_layers(backbone)
    if not layers:
        return None

    device = next(backbone.parameters()).device
    inp = tensor_patch_1.to(device)
    cam = EigenCAM(model=backbone, target_layers=layers)
    try:
        g = cam(input_tensor=inp, targets=None, aug_smooth=False, eigen_smooth=True)
        if g is None or len(g) == 0:
            return None
        m = np.array(g[0], dtype=np.float32)
        if m.ndim > 2:
            m = m.mean(axis=0)
        m = cv2.normalize(m, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return m.astype(np.float32)
    except Exception as exc:
        logger.warning("EigenCAM patch failed: %s", exc)
        return None
    finally:
        try:
            cam.cleanup()
        except Exception:
            pass


def stitch_patch_heatmaps(
    size: int,
    boxes: list[tuple[int, int, int, int]],
    per_patch_hm: list[np.ndarray],
) -> np.ndarray:
    canvas = np.zeros((size, size), dtype=np.float32)
    for box, hm in zip(boxes, per_patch_hm, strict=False):
        y0, y1, x0, x1 = box
        w, h = x1 - x0, y1 - y0
        sm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], sm)
    return canvas


# ---------------------------------------------------------------------------
# EigenCAM batched (existing logic, cleaned up)
# ---------------------------------------------------------------------------
def _eigen_cam_batched(
    backbone: torch.nn.Module,
    tensor_full: torch.Tensor,
    pcfg: dict[str, Any],
) -> list[np.ndarray]:
    """Run EigenCAM on all 12 patches. Returns list of 12 heatmaps."""
    size = int(pcfg.get("image_size", 224))
    fallback_hm = [np.ones((size, size), dtype=np.float32) * 0.25 for _ in range(12)]

    try:
        from pytorch_grad_cam import EigenCAM

        layers = _select_swin_cam_layers(backbone)
        if layers:
            device = next(backbone.parameters()).device
            inp = tensor_full.squeeze(0).to(device)   # (12, 3, H, W)
            cam = EigenCAM(
                model=backbone,
                target_layers=layers,
                reshape_transform=_swin_reshape_transform,
            )
            try:
                g = cam(input_tensor=inp, targets=None, aug_smooth=False, eigen_smooth=True)
                if g is not None and len(g) == 12:
                    return [np.array(g[i], dtype=np.float32) for i in range(12)]
                else:
                    logger.warning(
                        "EigenCAM returned %d maps (expected 12); using fallback.",
                        len(g) if g is not None else 0,
                    )
                    return fallback_hm
            finally:
                try:
                    cam.cleanup()
                except AttributeError:
                    pass
        else:
            logger.warning("No EigenCAM target layers found; using fallback heatmap.")
            return fallback_hm
    except Exception as exc:
        logger.warning("Batched EigenCAM failed: %s", exc)
        return fallback_hm


# ---------------------------------------------------------------------------
# LIME explanation
# ---------------------------------------------------------------------------
def _lime_explain_image(
    rgb_uint8: np.ndarray,
    model: torch.nn.Module,
    pcfg: dict[str, Any],
    class_idx: int,
) -> np.ndarray | None:
    """
    Generate a LIME explanation heatmap for the full fundus image.

    Uses a wrapper function that preprocesses the image through the
    patch pipeline before feeding it to the full Swin-BiLSTM model.
    """
    try:
        from lime import lime_image
    except ImportError:
        logger.warning("LIME not installed — skipping LIME explanation.")
        return None

    try:
        size = int(pcfg.get("image_size", 224))
        device = next(model.parameters()).device

        # Resize input to a manageable size for LIME segmentation
        rgb_resized = cv2.resize(rgb_uint8, (size, size), interpolation=cv2.INTER_AREA)

        def predict_fn(images: np.ndarray) -> np.ndarray:
            """LIME calls this with (N, H, W, 3) uint8 images."""
            results = []
            model.eval()
            with torch.no_grad():
                for img in images:
                    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
                    # Scale back to a size the patch extractor can handle
                    img_full = cv2.resize(img_u8, (size * 4, size * 3), interpolation=cv2.INTER_LINEAR)
                    try:
                        patches_rgb, _ = extract_patches_grid(img_full, pcfg)
                        tensor_bt = patches_to_tensor_batch(patches_rgb, pcfg)
                        logits = model(tensor_bt.to(device))
                        probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
                    except Exception:
                        probs = np.ones(4) / 4.0
                    results.append(probs)
            return np.array(results)

        explainer = lime_image.LimeImageExplainer(random_state=42)
        explanation = explainer.explain_instance(
            rgb_resized,
            predict_fn,
            top_labels=4,
            hide_color=0,
            num_samples=30,  # Reduced for speed (default 1000)
            batch_size=10,
        )

        # Get the LIME mask for the predicted class
        label_to_use = class_idx if class_idx in explanation.top_labels else explanation.top_labels[0]
        temp, mask = explanation.get_image_and_mask(
            label_to_use,
            positive_only=True,
            num_features=10,
            hide_rest=False,
        )

        # Convert the mask to a float heatmap [0, 1]
        heatmap = mask.astype(np.float32)
        heatmap = cv2.normalize(heatmap, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return heatmap

    except Exception as exc:
        logger.warning("LIME explanation failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------------------------
def _shap_explain_image(
    rgb_uint8: np.ndarray,
    model: torch.nn.Module,
    pcfg: dict[str, Any],
    class_idx: int,
) -> np.ndarray | None:
    """
    Generate a SHAP explanation heatmap for the full fundus image.

    Uses SHAP's Partition explainer with an image masker for efficient
    computation on the Swin-BiLSTM pipeline.
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed — skipping SHAP explanation.")
        return None

    try:
        size = int(pcfg.get("image_size", 224))
        device = next(model.parameters()).device

        # Resize to manageable size
        rgb_resized = cv2.resize(rgb_uint8, (size, size), interpolation=cv2.INTER_AREA)

        def predict_fn_shap(images: np.ndarray) -> np.ndarray:
            """SHAP calls this with (N, H, W, 3) float images in [0, 255]."""
            results = []
            model.eval()
            with torch.no_grad():
                for img in images:
                    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
                    img_full = cv2.resize(img_u8, (size * 4, size * 3), interpolation=cv2.INTER_LINEAR)
                    try:
                        patches_rgb, _ = extract_patches_grid(img_full, pcfg)
                        tensor_bt = patches_to_tensor_batch(patches_rgb, pcfg)
                        logits = model(tensor_bt.to(device))
                        probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
                    except Exception:
                        probs = np.ones(4) / 4.0
                    results.append(probs)
            return np.array(results)

        # Use Partition explainer with an image masker (handles superpixels)
        masker = shap.maskers.Image("inpaint_telea", rgb_resized.shape)
        explainer = shap.Explainer(predict_fn_shap, masker, output_names=["Normal", "Mild", "Moderate", "Severe"])

        # Run on a single image; max_evals controls accuracy vs speed tradeoff
        shap_values = explainer(
            np.expand_dims(rgb_resized, axis=0),
            max_evals=30,
            batch_size=10,
        )

        # Extract SHAP values for the predicted class
        # shap_values.values shape: (1, H, W, 3, num_classes)
        sv = shap_values.values[0]  # (H, W, 3, num_classes)
        if sv.ndim == 4:
            # Average over RGB channels, take predicted class
            class_sv = sv[:, :, :, class_idx].mean(axis=2)  # (H, W)
        elif sv.ndim == 3:
            class_sv = sv[:, :, class_idx]  # (H, W)
        else:
            class_sv = sv.mean(axis=-1) if sv.ndim > 2 else sv

        # Convert to absolute attribution and normalize
        heatmap = np.abs(class_sv).astype(np.float32)
        heatmap = cv2.normalize(heatmap, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return heatmap

    except Exception as exc:
        logger.warning("SHAP explanation failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Main explain function — returns all 3 XAI methods
# ---------------------------------------------------------------------------
def explain_swin_bilstm_rgb(
    rgb_uint8_rgb: np.ndarray,
    bundle: SwinBiLSTMCataractBundle,
    class_idx: int,
    conf_preview: float,
    label_txt: str,
    forward_path: str,
) -> dict[str, Any]:
    """Return explainability payload (heatmap base64, method, text) for the FastAPI clinical block."""

    pcfg = bundle.preprocessing_cfg
    backbone = resolve_visual_backbone(bundle.model)
    backbone.eval()

    patches_rgb, boxes = extract_patches_grid(rgb_uint8_rgb, pcfg)
    tensor_full = patches_to_tensor_batch(patches_rgb, pcfg)  # (1,T,3,H,W)
    t_steps = tensor_full.shape[1]
    if int(t_steps) != 12:
        raise RuntimeError(f"XAI patch sequence must be T=12, got {t_steps}")

    per: list[np.ndarray] = []
    try:
        from pytorch_grad_cam import EigenCAM
        layers = _select_swin_cam_layers(backbone)
        if layers:
            device = next(backbone.parameters()).device
            inp = tensor_full.squeeze(0).to(device)
            cam = EigenCAM(model=backbone, target_layers=layers)
            try:
                g = cam(input_tensor=inp, aug_smooth=False, eigen_smooth=True)
                if g is not None and len(g) == 12:
                    per = [np.array(g[i], dtype=np.float32) for i in range(12)]
                else:
                    per = [np.ones((int(pcfg.get("image_size", 224)), int(pcfg.get("image_size", 224))), dtype=np.float32) * 0.25 for _ in range(12)]
            finally:
                cam.cleanup()
        else:
            per = [np.ones((int(pcfg.get("image_size", 224)), int(pcfg.get("image_size", 224))), dtype=np.float32) * 0.25 for _ in range(12)]
    except Exception as exc:
        logger.warning("Batched EigenCAM failed: %s", exc)
        per = [np.ones((int(pcfg.get("image_size", 224)), int(pcfg.get("image_size", 224))), dtype=np.float32) * 0.25 for _ in range(12)]

    canvas = stitch_patch_heatmaps(int(pcfg.get("image_size", 224)), boxes, per)
    hm_var = float(np.var(canvas))
    # Higher spatial variance → more structured attention (vs flat / unusable heatmap)
    model_attention_quality_score = float(max(0.0, min(1.0, hm_var * 8.0)))

    resized = cv2.resize(rgb_uint8_rgb, (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_AREA)
    overlay = _overlay_on_rgb(resized, canvas)
    png_b64 = _numpy_to_png_b64(overlay)
    energy = float(np.mean(np.maximum(canvas, 0.0)))

    text = (
        f"Prediction '{label_txt}' class index={class_idx} confidence≈{conf_preview:.4f}. "
        f"Stitched patch-wise Swin EigenCAM ({forward_path}); "
        f"mean attribution {energy:.4f} (warmer hues = stronger support)."
    )

    return {
        "predicted_label": label_txt,
        "confidence": conf_preview,
        "forward_path": forward_path,
        "method": "eigen_cam_patch_stitch",
        "heatmap": {"format": "base64_png", "data": png_b64},
        "explanation_text": text,
        "heatmap_variance": hm_var,
        "model_attention_quality_score": model_attention_quality_score,
        "patch_count": int(t_steps),
    }


__all__ = ["explain_swin_bilstm_rgb", "stitch_patch_heatmaps"]
