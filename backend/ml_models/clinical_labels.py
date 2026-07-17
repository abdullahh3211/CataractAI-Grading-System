"""Canonical cataract severity labels — MUST match training folder semantics (index → name).

Training-derived mapping (do not reorder):
  0 → Normal
  1 → Mild Cataract
  2 → Moderate Cataract
  3 → Severe Cataract
"""

from __future__ import annotations

CANONICAL_CLASS_NAMES: tuple[str, ...] = (
    "Normal",
    "Mild Cataract",
    "Moderate Cataract",
    "Severe Cataract",
)

CLASS_NAMES_BY_ID: dict[int, str] = {i: CANONICAL_CLASS_NAMES[i] for i in range(len(CANONICAL_CLASS_NAMES))}


def class_name_from_id(class_id: int) -> str:
    cid = int(class_id)
    return CLASS_NAMES_BY_ID.get(cid, "Unknown")


__all__ = ["CANONICAL_CLASS_NAMES", "CLASS_NAMES_BY_ID", "class_name_from_id"]
