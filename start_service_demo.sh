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

run_backend() {
  echo "Backend on http://127.0.0.1:8000"
  python -m uvicorn app_backend:app --host 127.0.0.1 --port 8000
}

run_frontend() {
  echo "Streamlit on http://localhost:8501"
  python -m streamlit run app_unified.py
}

case "$MODE" in
  prepare)
    echo "Демо-данные готовы"
    ;;
  backend)
    exec python -m uvicorn app_backend:app --reload --host 127.0.0.1 --port 8000
    ;;
  frontend)
    exec python -m streamlit run app_unified.py
    ;;
  both)
    trap 'echo "Stopping..."; kill 0; exit 0' INT TERM
    run_backend &
    BACKEND_PID=$!
    for _ in $(seq 1 30); do
      if curl -fsS "http://127.0.0.1:8000/api/health" > /dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    run_frontend
    wait "$BACKEND_PID"
    ;;
esac
