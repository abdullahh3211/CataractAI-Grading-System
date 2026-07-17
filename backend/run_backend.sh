#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ ! -x "${HOME}/ml_env/bin/python" ]]; then
  echo "Missing venv interpreter: ${HOME}/ml_env/bin/python" >&2
  exit 1
fi
RELOAD=""
if [[ "${DEV_MODE:-}" == "true" ]]; then
  RELOAD="--reload"
fi
exec "${HOME}/ml_env/bin/python" -m uvicorn fastapi_service.app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  $RELOAD
