"""Read-only prediction history via Supabase (service-role client)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from fastapi_service.app.supabase_data import fetch_predictions_for_user

from fastapi_service.app.supabase_security import require_user


logger = logging.getLogger(__name__)


router = APIRouter(tags=["history"])


@router.get("/history/{user_id}")
def prediction_history(user_id: str, viewer: Annotated[dict, Depends(require_user)]) -> dict:
    try:
        viewer_sub = viewer.get("sub")
        vn = str(viewer_sub).strip().lower()
        tn = str(user_id).strip().lower()

        if not viewer_sub or vn != tn:
            logger.warning("history.scope_denied viewer=%s target=%s", viewer_sub, user_id)
            raise HTTPException(
                status_code=403,
                detail={"code": "user_scope_mismatch", "message": "Token subject must match requested user."},
            )

        try:
            items = fetch_predictions_for_user(user_id)
        except Exception:
            # Downgrade to 200 + empty list so clients do not treat this as service-unavailable;
            # full traceback is in logs (fetch_predictions_for_user also logs).
            logger.exception("history.fetch.failed route=prediction_history user=%s", user_id)
            return {
                "user_id": user_id,
                "items": [],
                "history_fetch_ok": False,
                "error": {
                    "code": "supabase_history_failed",
                    "message": "Prediction history could not be loaded; see server logs.",
                },
            }

        if items is None:
            items = []

        logger.info("history.fetch user=%s rows=%s", user_id, len(items))

        return {"user_id": user_id, "items": items, "history_fetch_ok": True}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("history.unhandled route=prediction_history user=%s", user_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "history_internal_error", "message": repr(exc)},
        ) from exc


__all__ = ["router"]
