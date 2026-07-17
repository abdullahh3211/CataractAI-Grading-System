"""Supabase JWT validation — aligns with hosted Auth (OTP/2FA on Supabase dashboard)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Annotated, Any

import jwt
from fastapi import Header, HTTPException

from jwt import PyJWKClient

from .settings import SUPABASE_JWT_SECRET, SUPABASE_ISSUER, SUPABASE_JWKS_URL, SUPABASE_URL


logger = logging.getLogger(__name__)


@lru_cache
def _jwk_source() -> str:
    if SUPABASE_JWKS_URL:
        return SUPABASE_JWKS_URL
    base = SUPABASE_URL.rstrip("/")

    return f"{base}/auth/v1/.well-known/jwks.json"


@lru_cache
def _jwk_client() -> PyJWKClient:
    return PyJWKClient(_jwk_source())


def _expected_issuer() -> str:
    if SUPABASE_ISSUER:
        return SUPABASE_ISSUER.rstrip("/")
    base = SUPABASE_URL.rstrip("/")

    return f"{base}/auth/v1"


def decode_supabase_jwt(raw_token: str) -> dict[str, Any]:
    if not str(SUPABASE_URL or "").strip():
        raise HTTPException(
            status_code=500,
            detail={"code": "supabase_misconfigured", "message": "SUPABASE_URL is required."},
        )

    try:
        header = jwt.get_unverified_header(raw_token)
    except Exception as exc:
        logger.exception("jwt.unverified_header_failed")
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "message": repr(exc)},
        ) from exc

    alg = header.get("alg")

    if alg == "HS256":

        if not SUPABASE_JWT_SECRET:


            logger.error("HS256 JWT but SUPABASE_JWT_SECRET unset.")
            raise HTTPException(
                status_code=500,

                detail={"code": "jwt_secret_missing", "message": "Set SUPABASE_JWT_SECRET from Supabase project settings."},
            )


        try:
            return jwt.decode(
                raw_token,
                SUPABASE_JWT_SECRET,

                algorithms=["HS256"],

                audience="authenticated",

                issuer=_expected_issuer(),

                options={"require": ["exp", "sub"], "verify_aud": True, "verify_iss": True},
                leeway=10,

            )


        except jwt.ExpiredSignatureError:


            logger.warning("jwt.expired")
            raise HTTPException(status_code=401, detail={"code": "token_expired", "message": "Token expired."}) from None


        except jwt.InvalidAudienceError:


            logger.warning("jwt.bad_aud")


            raise HTTPException(
                status_code=401,
                detail={"code": "invalid_audience", "message": "Unexpected audience claim."},

            ) from None

        except jwt.PyJWTError as exc:


            logger.warning("jwt.invalid %s", exc)
            raise HTTPException(status_code=401, detail={"code": "invalid_token", "message": str(exc)}) from exc

        except Exception as exc:

            logger.exception("jwt.unexpected_hs256_decode_failure")
            raise HTTPException(
                status_code=401,
                detail={"code": "invalid_token", "message": repr(exc)},
            ) from exc

    issuer = _expected_issuer()

    try:
        signing_key = _jwk_client().get_signing_key_from_jwt(raw_token)
    except Exception as exc:
        logger.exception("jwt.jwks_or_key_resolution_failed")
        raise HTTPException(
            status_code=500,
            detail={"code": "jwt_jwks_unavailable", "message": repr(exc)},
        ) from exc

    try:


        decoded = jwt.decode(
            raw_token,
            signing_key.key,

            algorithms=[alg or "ES256"],

            audience="authenticated",

            issuer=issuer,

            options={"require": ["exp", "sub"], "verify_aud": True, "verify_iss": True},
            leeway=10,

        )


        return decoded


    except jwt.ExpiredSignatureError:


        logger.warning("jwt.expired")
        raise HTTPException(status_code=401, detail={"code": "token_expired", "message": "Token expired."}) from None


    except jwt.PyJWTError as exc:


        logger.warning("jwt.invalid asymmetric %s", exc)
        raise HTTPException(status_code=401, detail={"code": "invalid_token", "message": str(exc)}) from exc

    except Exception as exc:

        logger.exception("jwt.unexpected_asymmetric_decode_failure")
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_token", "message": repr(exc)},
        ) from exc


def require_user(authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
    try:
        if authorization is None:

            raise HTTPException(status_code=401, detail={"code": "missing_authorization_header", "message": "Bearer token missing."})

        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() != "bearer" or not credential.strip():
            raise HTTPException(
                status_code=401,

                detail={"code": "invalid_authorization_scheme", "message": "Expected Authorization: Bearer <access_token>."},
            )

        payload = decode_supabase_jwt(credential.strip())
        if payload.get("email_verified") is False:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "email_unverified",
                    "message": "Email address is not verified. Complete OTP verification before using the API.",
                },
            )

        return payload
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("require_user.unexpected_failure route_dependency=require_user")
        raise HTTPException(
            status_code=500,
            detail={"code": "auth_dependency_failed", "message": repr(exc)},
        ) from exc


__all__ = ["decode_supabase_jwt", "require_user"]
