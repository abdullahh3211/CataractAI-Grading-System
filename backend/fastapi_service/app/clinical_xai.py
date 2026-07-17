"""Clinical labeling, rule-based explanations, and risk mapping for cataract severity (0–3)."""

from __future__ import annotations

import re

from ml_models.clinical_labels import CANONICAL_CLASS_NAMES

CLASS_NAMES: dict[int, str] = {i: CANONICAL_CLASS_NAMES[i] for i in range(len(CANONICAL_CLASS_NAMES))}

_CONF_UNCERTAIN_MAX = 0.55
_CONF_HIGH_MIN = 0.80


def normalize_class_id(raw: int | None, label_fallback: str | None) -> int:
    """Clamp to 0..3; infer from label text using canonical training names only."""

    if raw is not None and isinstance(raw, (int, float)):
        cid = int(raw)
        if 0 <= cid <= 3:
            return cid
    if label_fallback:
        t = label_fallback.strip().lower()
        ranked = sorted(enumerate(CANONICAL_CLASS_NAMES), key=lambda iv: -len(iv[1]))
        for i, name in ranked:
            if name.lower() in t:
                return int(i)
        if "severe" in t:
            return 3
        if "moderate" in t:
            return 2
        if "mild" in t:
            return 1
        if "normal" in t or t == "none":
            return 0
    return 0


def class_display_name(class_id: int) -> str:
    return CLASS_NAMES.get(int(class_id), "Unknown")


def format_class_label(class_id: int) -> str:
    """e.g. Mild (Class 1)."""
    name = class_display_name(class_id)
    return f"{name} (Class {int(class_id)})"


def _confidence_tone(confidence: float) -> str:
    if confidence < _CONF_UNCERTAIN_MAX:
        return "uncertain findings; results should be interpreted with caution"
    if confidence >= _CONF_HIGH_MIN:
        return "strong indicators present on this image"
    return "moderate certainty for this automated assessment"


def _base_sentence(class_id: int) -> str:
    return {
        0: "The lens appears clear with no significant opacity suggesting advanced cataract.",
        1: "The image shows early lens opacity consistent with mild cataract progression.",
        2: "The image shows significant lens clouding that may affect visual function.",
        3: "The image shows advanced cataract with pronounced lens opacity and visual obstruction risk.",
    }.get(int(class_id), "Automated analysis completed; review the clinical image for context.")


def clinical_risk_level(class_id: int, confidence: float) -> str:
    if confidence < _CONF_UNCERTAIN_MAX:
        return "Uncertain"
    if class_id >= 3:
        return "High"
    if class_id == 2:
        return "Medium"
    if class_id == 1:
        return "Low"
    return "Very Low"


def build_clinical_explanation(
    class_id: int,
    confidence: float,
    xai_explanation: str | None,
) -> dict[str, str]:
    """Rule-based narrative merged with model XAI text."""
    tone = _confidence_tone(float(confidence))
    base = _base_sentence(class_id)
    rule = f"{base} The model confidence suggests {tone}."
    merged = rule
    xt = (xai_explanation or "").strip()
    if xt:
        if xt.lower() not in merged.lower():
            merged = f"{base} {xt}".strip()
        else:
            merged = f"{base} Additional model detail: {xt}".strip()
    risk = clinical_risk_level(class_id, float(confidence))
    return {"text": merged, "risk_level": risk}


def risk_interpretation_text(class_id: int, class_name: str) -> str:
    """Short clinical reasoning line for severity bucket (rule-based, not pathology-specific)."""
    cid = int(class_id)
    if cid == 0:
        return (
            f"{class_name}: no substantial automated lens opacity signal; correlate with vision symptoms and slit-lamp."
        )
    if cid == 1:
        return (
            f"{class_name}: early opacities may be present; consider follow-up and symptom review before major intervention."
        )
    if cid == 2:
        return (
            f"{class_name}: clinically meaningful clouding likely; evaluate impact on activities and consider referral."
        )
    return (
        f"{class_name}: advanced opacity pattern on imaging; urgent specialist correlation is appropriate if symptomatic."
    )


def build_structured_clinical_text(
    class_id: int,
    class_name: str,
    confidence_calibrated: float,
    risk_level: str,
    merged_clinical_text: str,
) -> dict[str, str]:
    """Short summary + detailed narrative + risk interpretation (doctor-facing)."""
    cc = float(confidence_calibrated)
    explanation_summary = (
        f"{class_name} — calibrated confidence {cc:.0%}. Risk outlook: {risk_level}. Review imaging and clinical context."
    )
    explanation_detailed = merged_clinical_text.strip()
    risk_interpretation = risk_interpretation_text(class_id, class_name)
    return {
        "explanation_summary": explanation_summary[:800],
        "explanation_detailed": explanation_detailed[:4000],
        "risk_interpretation": risk_interpretation[:2000],
    }


def format_xai_method_display(method: str | None) -> str:
    """Human-readable method line (e.g. EigenCAM)."""
    if not method or not str(method).strip():
        return "EigenCAM"
    m = str(method).strip()
    if re.search(r"eigen|eigencam", m, re.I):
        return "EigenCAM"
    if re.search(r"grad|gradcam", m, re.I):
        return "Grad-CAM"
    if m.lower() in {"fallback", "failure"}:
        return "Fallback"
    return m.replace("_", " ").title()


__all__ = [
    "CLASS_NAMES",
    "build_clinical_explanation",
    "build_structured_clinical_text",
    "class_display_name",
    "clinical_risk_level",
    "format_class_label",
    "format_xai_method_display",
    "normalize_class_id",
    "risk_interpretation_text",
]
