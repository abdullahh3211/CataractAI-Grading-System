"""
Legacy Transformer–LSTM Grad-CAM has been removed from the codebase.

Clinical XAI uses ``xai.cataract_explain.explain_swin_bilstm_rgb`` with the
``SwinBiLSTMCataractBundle`` loaded at application startup.

This module remains as a hard failure surface so any stale import fails loudly
instead of silently loading a deprecated inference path.
"""

from __future__ import annotations

_MSG = (
    "utils.gradcam was removed: inference is Swin–BiLSTM only. "
    "Use xai.cataract_explain.explain_swin_bilstm_rgb for explainability."
)


def __getattr__(name: str) -> None:
    raise RuntimeError(_MSG)
