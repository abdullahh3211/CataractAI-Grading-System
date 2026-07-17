"""Inference-only temperature scaling, entropy, and reliability (no weight updates)."""

from __future__ import annotations

import math
from typing import Any

import torch

_NUM_CLASSES_DEFAULT = 4


def softmax_entropy_nats(probs_1d: list[float] | torch.Tensor) -> float:
    if isinstance(probs_1d, torch.Tensor):
        p = probs_1d.detach().float().reshape(-1).clamp(min=1e-12)
    else:
        p = torch.tensor(probs_1d, dtype=torch.float32).clamp(min=1e-12)
    return float(-(p * p.log()).sum().item())


def uncertainty_score_normalized(entropy_nats: float, num_classes: int = _NUM_CLASSES_DEFAULT) -> float:
    """0 = deterministic one-hot, 1 = uniform over num_classes."""
    denom = math.log(float(num_classes))
    if denom <= 0:
        return 0.0
    return float(max(0.0, min(1.0, entropy_nats / denom)))


def reliability_score(confidence_calibrated: float, uncertainty_norm: float) -> float:
    """Higher when calibrated confidence is high and predictive entropy is low."""
    c = max(0.0, min(1.0, float(confidence_calibrated)))
    u = max(0.0, min(1.0, float(uncertainty_norm)))
    return float(max(0.0, min(1.0, c * (1.0 - u))))


def clinical_inference_status(
    max_prob_calibrated: float,
    uncertainty_norm: float,
    *,
    low_confidence_threshold: float = 0.5,
    uncertain_entropy_threshold: float = 0.75,
) -> str:
    """Single status string for DB + API (priority: low confidence > uncertain > ok)."""
    if max_prob_calibrated < low_confidence_threshold:
        return "low_confidence"
    if uncertainty_norm >= uncertain_entropy_threshold:
        return "uncertain"
    return "ok"


def entropy_band_label(uncertainty_norm: float) -> str:
    if uncertainty_norm < 0.33:
        return "low"
    if uncertainty_norm < 0.66:
        return "medium"
    return "high"


__all__ = [
    "clinical_inference_status",
    "entropy_band_label",
    "reliability_score",
    "softmax_entropy_nats",
    "uncertainty_score_normalized",
]
