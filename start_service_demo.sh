set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
  echo "Виртуальное окружение .venv не найдено."
  echo "   python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[web,viz,ml]'"
  exit 1
fi

source .venv/bin/activate
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

BACKEND_HOST="${B2B_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${B2B_BACKEND_PORT:-8000}"
FRONTEND_HOST="${B2B_FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${B2B_FRONTEND_PORT:-8501}"
export B2B_BACKEND_URL="${B2B_LOCAL_BACKEND_URL:-http://${BACKEND_HOST}:${BACKEND_PORT}}"

MODE="both"
for arg in "$@"; do
  case "$arg" in
    --backend) MODE="backend" ;;
    --frontend) MODE="frontend" ;;
    --prepare) MODE="prepare" ;;
    -h|--help)
      echo "Usage: $0 [--backend|--frontend|--prepare]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg"
      exit 2
      ;;
  esac
done

if [ "$MODE" = "prepare" ] || { [ "$MODE" != "frontend" ] && [ ! -f "data/processed/service_demo.sqlite3" ]; }; then
  echo "Готовим демо-данные..."
  python scripts/10_prepare_service_demo.py
fi

ensure_bindable() {
  local host="$1"
  local port="$2"
  local label="$3"
  HOST_TO_CHECK="$host" PORT_TO_CHECK="$port" LABEL_TO_CHECK="$label" python - <<'PY'
import os
import socket
import sys

host = os.environ["HOST_TO_CHECK"]
port = int(os.environ["PORT_TO_CHECK"])
label = os.environ["LABEL_TO_CHECK"]
sock = socket.socket()
try:
    sock.bind((host, port))
except PermissionError:
    print(f"❌ {label}: среда не разрешает открыть {host}:{port} (Permission denied / Operation not permitted).")
    print("   Попробуй запустить проект вне песочницы Codex или разрешить локальные порты в среде запуска.")
    sys.exit(1)
except OSError as exc:
    print(f"❌ {label}: порт {host}:{port} недоступен: {exc}.")
    print("   Освободи порт или переопредели его через B2B_BACKEND_PORT / B2B_FRONTEND_PORT.")
    sys.exit(1)
finally:
    sock.close()
PY
}

run_backend() {
  echo "Backend on http://${BACKEND_HOST}:${BACKEND_PORT}"
  python -m uvicorn app_backend:app --host "$BACKEND_HOST" --port "$BACKEND_PORT"
}

run_frontend() {
  echo "Streamlit on http://${FRONTEND_HOST}:${FRONTEND_PORT} (backend: ${B2B_BACKEND_URL})"
  python -m streamlit run app_unified.py --server.address "$FRONTEND_HOST" --server.port "$FRONTEND_PORT"
}

case "$MODE" in
  prepare)
    echo "Демо-данные готовы"
    ;;
  backend)
    ensure_bindable "$BACKEND_HOST" "$BACKEND_PORT" "Backend"
    exec python -m uvicorn app_backend:app --reload --host "$BACKEND_HOST" --port "$BACKEND_PORT"
    ;;
  frontend)
    ensure_bindable "$FRONTEND_HOST" "$FRONTEND_PORT" "Frontend"
    exec python -m streamlit run app_unified.py --server.address "$FRONTEND_HOST" --server.port "$FRONTEND_PORT"
    ;;
  both)
    ensure_bindable "$BACKEND_HOST" "$BACKEND_PORT" "Backend"
    ensure_bindable "$FRONTEND_HOST" "$FRONTEND_PORT" "Frontend"
    trap 'echo "Stopping..."; kill 0; exit 0' INT TERM
    run_backend &
    BACKEND_PID=$!
    for _ in $(seq 1 30); do
      if curl -fsS "${B2B_BACKEND_URL}/api/health" > /dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    run_frontend
    wait "$BACKEND_PID"
    ;;
esac
