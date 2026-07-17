"""FastAPI inference façade — Swin–BiLSTM + XAI only (fails startup if model unavailable)."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

load_dotenv(BACKEND_ROOT / ".env")

from ml_models import load_swin_bundle_required  # noqa: E402
from ml_models.pipelines import MODEL_TYPE_LOCKED, run_model_startup_validation  # noqa: E402

import torch  # noqa: E402

from fastapi_service.app.settings import (  # noqa: E402
    API_DOCS_ENABLED,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
    validate_backend_environment,
)

from fastapi_service.app.routers import authentication as auth_router  # noqa: E402

from fastapi_service.app.routers import history as history_router  # noqa: E402

from fastapi_service.app.routes import explain as explain_router  # noqa: E402

from fastapi_service.app.routes import predictions as predict_router  # noqa: E402

from fastapi_service.app.routers import uploads as uploads_router  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

_LOGGER = logging.getLogger("fastapi")


def _http_error_payload(exc: HTTPException) -> dict:
    envelope = {"error": {"status": exc.status_code, "code": "http_exception"}}
    detail = exc.detail
    if isinstance(detail, dict):
        envelope["error"]["code"] = str(detail.get("code") or envelope["error"]["code"])
        envelope["error"]["detail"] = detail
    else:
        envelope["error"]["detail"] = {"message": detail}
    return envelope


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_backend_environment()
    _LOGGER.info(
        "STARTUP_CONFIG supabase_url_configured=%s service_role_key_configured=%s",
        bool(str(SUPABASE_URL or "").strip()),
        bool(str(SUPABASE_SERVICE_ROLE_KEY or "").strip()),
    )
    bundle_load_error: str | None = None

    # Swin–BiLSTM only — no legacy fallback. Startup fails if weights/config are invalid.
    try:
        bundle = load_swin_bundle_required()
        setattr(app.state, "bundle", bundle)
        setattr(app.state, "bundle_load_error", None)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_grad_enabled(False)
        _LOGGER.info(
            "%s armed swin=%s lstm=%s",
            MODEL_TYPE_LOCKED,
            bundle.swin_path,
            bundle.lstm_path,
        )
        run_model_startup_validation(bundle)
        if getattr(app.state, "bundle", None) is None:
            raise RuntimeError("Internal error: bundle missing after successful load_swin_bundle_required().")
        _LOGGER.info(
            "STARTUP_CONFIG model_bundle_loaded=%s",
            getattr(app.state, "bundle", None) is not None,
        )
    except Exception as exc:
        bundle_load_error = repr(exc)
        setattr(app.state, "bundle_load_error", bundle_load_error)
        _LOGGER.critical(
            "Swin–BiLSTM failed to load — API will refuse inference until fixed: %s",
            bundle_load_error,
        )
        raise RuntimeError(
            "Swin–BiLSTM bundle could not be loaded. Fix checkpoints under MODEL_CHECKPOINT_DIR / "
            "ml_models/checkpoints. No degraded inference mode is enabled.",
        ) from exc

    yield


app = FastAPI(
    title="CataractAI Inference",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if API_DOCS_ENABLED else None,
    redoc_url="/redoc" if API_DOCS_ENABLED else None,
    openapi_url="/openapi.json" if API_DOCS_ENABLED else None,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    return JSONResponse(_http_error_payload(exc), status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    payload = {
        "error": {
            "status": 422,
            "code": "validation_error",
            "path": request.url.path,
            "detail": {"errors": exc.errors()},
        }
    }
    return JSONResponse(payload, status_code=422)


@app.exception_handler(Exception)
async def catastrophic_guard(request: Request, exc: Exception):
    _LOGGER.exception("Unhandled FastAPI fault on %s: %s", request.url.path, exc)
    payload = {
        "error": {
            "status": 500,
            "code": type(exc).__name__,
            "path": request.url.path,
            "detail": {"message": repr(exc)},
        }
    }
    return JSONResponse(payload, status_code=500)


@app.get("/healthz")
async def readiness() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(auth_router.router)

app.include_router(uploads_router.router)

app.include_router(predict_router.router)

app.include_router(explain_router.router)

app.include_router(history_router.router)


__all__ = ["app"]
