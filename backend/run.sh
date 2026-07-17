#!/usr/bin/env sh
# Run FastAPI on 127.0.0.1:8002 (from backend directory).
cd "$(dirname "$0")" || exit 1
exec python3 -m uvicorn fastapi_service.app.main:app --host 127.0.0.1 --port 8002
