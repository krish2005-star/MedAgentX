#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PORT="${MEDAGENTX_BACKEND_PORT:-8000}"
FRONTEND_PORT="${MEDAGENTX_FRONTEND_PORT:-5173}"
PORTAL_ROOT="${MEDAGENTX_PORTAL_ROOT:-$ROOT/.medagentx/patient-portal}"
LOG_DIR="$ROOT/.medagentx/logs"
APPROVAL_FILE=""
APPROVAL_SHA256=""
BACKEND_PID=""
FRONTEND_PID=""

usage() {
  cat <<'EOF'
Usage:
  ./start-medagentx.sh
  ./start-medagentx.sh --local-approval FILE --approval-sha256 SHA256

Default mode serves the authenticated portal with offline assessments only.
Approved-local mode accepts an existing one-use approval. It never creates or
replaces approvals. The approval is consumed only when an assessment is submitted.
EOF
}

while (($#)); do
  case "$1" in
    --local-approval) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; APPROVAL_FILE="$2"; shift 2 ;;
    --approval-sha256) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; APPROVAL_SHA256="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$APPROVAL_FILE" || -n "$APPROVAL_SHA256" ]]; then
  [[ -n "$APPROVAL_FILE" && -n "$APPROVAL_SHA256" ]] || { echo "Approved-local mode requires both approval arguments." >&2; exit 2; }
  [[ "$APPROVAL_SHA256" =~ ^[[:xdigit:]]{64}$ ]] || { echo "Approval SHA-256 must contain 64 hexadecimal characters." >&2; exit 2; }
  [[ -f "$APPROVAL_FILE" && ! -L "$APPROVAL_FILE" && -r "$APPROVAL_FILE" ]] || { echo "Approval must be a readable regular file." >&2; exit 2; }
  ACTUAL_SHA256="$(sha256sum -- "$APPROVAL_FILE" | cut -d' ' -f1)"
  [[ "$ACTUAL_SHA256" == "${APPROVAL_SHA256,,}" ]] || { echo "Approval file SHA-256 does not match." >&2; exit 2; }
else
  unset MEDAGENTX_LOCAL_APPROVAL_FILE MEDAGENTX_LOCAL_APPROVAL_SHA256 || true
fi

[[ -x "$ROOT/.venv/bin/python" ]] || { echo "Missing project virtual environment at $ROOT/.venv. Create it and install requirements-api.txt." >&2; exit 1; }
[[ -x "$ROOT/frontend/node_modules/.bin/vite" ]] || { echo "Missing frontend dependencies. Run npm ci in $ROOT/frontend." >&2; exit 1; }
command -v node >/dev/null && command -v npm >/dev/null || { echo "Node.js and npm are required." >&2; exit 1; }
[[ -f "$ROOT/app/portal_server.py" && -f "$ROOT/frontend/package.json" ]] || { echo "Run this launcher from the MedAgentX checkout." >&2; exit 1; }

port_available() {
  "$ROOT/.venv/bin/python" - "$1" <<'PY'
import socket, sys
with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError:
        raise SystemExit(1)
PY
}
port_available "$BACKEND_PORT" || { echo "Backend port $BACKEND_PORT is unavailable. Set MEDAGENTX_BACKEND_PORT to a free localhost port." >&2; exit 1; }
port_available "$FRONTEND_PORT" || { echo "Frontend port $FRONTEND_PORT is unavailable. Set MEDAGENTX_FRONTEND_PORT to a free localhost port." >&2; exit 1; }

mkdir -p -- "$PORTAL_ROOT" "$LOG_DIR"
chmod 700 -- "$PORTAL_ROOT" "$LOG_DIR"
export MEDAGENTX_PORTAL_ROOT="$PORTAL_ROOT"
export MEDAGENTX_PORTAL_PROXY="http://127.0.0.1:$BACKEND_PORT"
export MEDAGENTX_API_ENABLE_LIVE=false MEDAGENTX_API_ENABLE_PATIENT_DEMO=false
export MEDAGENTX_API_CORS_ORIGINS="http://127.0.0.1:$FRONTEND_PORT,http://localhost:$FRONTEND_PORT"
export MEDAGENTX_API_MAX_CONCURRENT_RUNS=1 MEDAGENTX_API_MAX_QUEUED_RUNS=2
if [[ -n "$APPROVAL_FILE" ]]; then
  export MEDAGENTX_LOCAL_APPROVAL_FILE="$(realpath -- "$APPROVAL_FILE")"
  export MEDAGENTX_LOCAL_APPROVAL_SHA256="${APPROVAL_SHA256,,}"
fi

BACKEND_LOG="$LOG_DIR/backend.log"
FRONTEND_LOG="$LOG_DIR/frontend.log"
cleanup() {
  trap - INT TERM EXIT
  [[ -z "$FRONTEND_PID" ]] || kill -TERM "$FRONTEND_PID" 2>/dev/null || true
  [[ -z "$BACKEND_PID" ]] || kill -TERM "$BACKEND_PID" 2>/dev/null || true
  [[ -z "$FRONTEND_PID" ]] || wait "$FRONTEND_PID" 2>/dev/null || true
  [[ -z "$BACKEND_PID" ]] || wait "$BACKEND_PID" 2>/dev/null || true
  echo "MedAgentX launcher processes stopped. Portal data remains at $PORTAL_ROOT"
}
trap cleanup INT TERM EXIT

echo "Starting MedAgentX patient portal in $([[ -n "$APPROVAL_FILE" ]] && echo approved-local || echo offline) mode."
echo "Portal storage: $PORTAL_ROOT"
echo "Backend log: $BACKEND_LOG"
echo "Frontend log: $FRONTEND_LOG"
(
  cd "$ROOT"
  exec .venv/bin/python -m uvicorn app.portal_server:create_portal_app --factory --host 127.0.0.1 --port "$BACKEND_PORT" --no-access-log
) >"$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!
(
  cd "$ROOT/frontend"
  exec ./node_modules/.bin/vite --host 127.0.0.1 --strictPort --port "$FRONTEND_PORT"
) >"$FRONTEND_LOG" 2>&1 &
FRONTEND_PID=$!

ready=0
for _ in {1..60}; do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null || ! kill -0 "$FRONTEND_PID" 2>/dev/null; then break; fi
  if "$ROOT/.venv/bin/python" - "$BACKEND_PORT" "$FRONTEND_PORT" <<'PY'
import sys, urllib.request
for port, path in ((sys.argv[1], "/health/live"), (sys.argv[2], "/")):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=0.5) as response:
            if response.status != 200: raise SystemExit(1)
    except Exception: raise SystemExit(1)
PY
  then ready=1; break; fi
  sleep 0.5
done
if [[ "$ready" != 1 ]]; then echo "Startup failed. Review $BACKEND_LOG and $FRONTEND_LOG" >&2; exit 1; fi
echo "Patient portal ready: http://127.0.0.1:$FRONTEND_PORT/"
echo "Press Ctrl+C to stop only the backend and frontend started by this launcher."
wait -n "$BACKEND_PID" "$FRONTEND_PID"
echo "A MedAgentX process exited. Check $BACKEND_LOG and $FRONTEND_LOG" >&2
exit 1
