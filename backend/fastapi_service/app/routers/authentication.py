"""Supabase JWT proxy endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from fastapi_service.app.supabase_security import decode_supabase_jwt, require_user

router = APIRouter(prefix="/auth", tags=["auth"])


class TokenEnvelope(BaseModel):
    access_token: str


class SessionSummary(BaseModel):
    sub: str | None = None
    email: str | None = None
    claims: dict | None = None


@router.post("/verify")
def verify_token(body: TokenEnvelope) -> SessionSummary:
    payload = decode_supabase_jwt(body.access_token)
    if payload.get("email_verified") is False:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "email_unverified",
                "message": "Email address is not verified.",
            },
        )
    return SessionSummary(sub=payload.get("sub"), email=payload.get("email"), claims=payload)


@router.post("/session")
def session(user: Annotated[dict, Depends(require_user)]) -> SessionSummary:
    return SessionSummary(sub=user.get("sub"), email=user.get("email"), claims=user)


__all__ = ["router"]
