"""Retinal fundus preprocessing — 3×4 patch grid, config-driven normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


def load_preprocessing_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def _maybe_rgb_to_grayscale_then_stack(rgb: np.ndarray, grayscale_to_rgb: bool) -> np.ndarray:
    if not grayscale_to_rgb:
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def resize_square(rgb: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def extract_patches_grid(rgb_uint8: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Training-aligned patch extraction (**no global resize before slicing**):

    1. grayscale → 3-channel RGB stack (optional, config-driven)
    2. ``ph = H // patch_rows``, ``pw = W // patch_cols`` on **native** ``H × W``
    3. row-major crops: outer loop ``i ∈ [0, patch_rows)``, inner ``j ∈ [0, patch_cols)``
       ``patch = img[i*ph:(i+1)*ph, j*pw:(j+1)*pw]``
    4. each crop resized to ``image_size × image_size`` (``cv2.INTER_LINEAR``)
    5. ``boxes`` map patch footprints onto an ``image_size × image_size`` canvas (scaled coords)
       for CAM stitching only — **model tensors use resized patches only**.

    Returns:
      patches_rgb: ``(12, image_size, image_size, 3)`` uint8
      boxes: 12 tuples ``(y0, y1, x0, x1)`` on the square canvas ``[0, image_size)``
    """
    size = int(cfg.get("image_size", 224))
    rows = int(cfg.get("patch_rows", 3))
    cols = int(cfg.get("patch_cols", 4))

    if rows != 3 or cols != 4:
        raise RuntimeError(
            "Training-locked Swin–BiLSTM preprocessing requires patch_rows=3 and patch_cols=4 "
            f"(12 patches row-major); got rows={rows} cols={cols}",
        )

    img = _maybe_rgb_to_grayscale_then_stack(rgb_uint8, bool(cfg.get("grayscale_to_rgb", True)))
    h, w = int(img.shape[0]), int(img.shape[1])
    ph = h // rows
    pw = w // cols
    if ph <= 0 or pw <= 0:
        raise RuntimeError(
            f"Invalid native image shape {(h, w)} for {rows}×{cols} grid (ph={ph}, pw={pw})",
        )

    sy = size / float(h)
    sx = size / float(w)

    interp = cv2.INTER_LINEAR
    raw_interp = str(cfg.get("patch_resize_interpolation", "linear")).lower()
    if raw_interp in ("area", "inter_area"):
        interp = cv2.INTER_AREA

    patches: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []

    for i in range(rows):
        for j in range(cols):
            y0, y1 = i * ph, (i + 1) * ph
            x0, x1 = j * pw, (j + 1) * pw
            crop = img[y0:y1, x0:x1]
            crop_rs = cv2.resize(crop, (size, size), interpolation=interp)

            cy0 = min(size, max(0, int(round(y0 * sy))))
            cx0 = min(size, max(0, int(round(x0 * sx))))
            cy1 = max(cy0 + 1, min(size, int(round(y1 * sy))))
            cx1 = max(cx0 + 1, min(size, int(round(x1 * sx))))

            patches.append(crop_rs)
            boxes.append((cy0, cy1, cx0, cx1))

    stacked = np.stack(patches, axis=0).astype(np.uint8)
    if stacked.shape != (rows * cols, size, size, 3):
        raise RuntimeError(f"patch stack shape mismatch: got {stacked.shape}, expected ({rows * cols}, {size}, {size}, 3)")
    return stacked, boxes


# Training-aligned defaults (ImageNet statistics on 3-channel input after grayscale→RGB stack).
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def patches_to_tensor_batch(patches_rgb: np.ndarray, cfg: dict[str, Any]) -> torch.Tensor:
    """``(T, H, W, 3)`` uint8 patches → ``(1, T, 3, H, W)`` float32, ``/255``, ImageNet-normalised."""
    mean = cfg.get("mean", _IMAGENET_MEAN)
    std = cfg.get("std", _IMAGENET_STD)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 1, 3, 1, 1)

    x = np.asarray(patches_rgb, dtype=np.float32)
    t = torch.from_numpy(x)
    t = t / 255.0
    t = t.permute(0, 3, 1, 2).unsqueeze(0)
    t = (t - mean_t) / std_t
    return t


def load_class_names(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        keys = sorted(raw.keys(), key=lambda k: int(k) if str(k).isdigit() else k)
        return [str(raw[k]) for k in keys]
    if isinstance(raw, list):
        return [str(x) for x in raw]
    raise ValueError("class_names.json must be a dict index→name or a list")


__all__ = [
    "extract_patches_grid",
    "load_class_names",
    "load_preprocessing_config",
    "patches_to_tensor_batch",
    "resize_square",
]
