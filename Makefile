ifeq ($(OS),Windows_NT)
  VENV_BIN := .venv/Scripts
  PY ?= python
else
  VENV_BIN := .venv/bin
  PY ?= $(firstword \
          $(shell command -v python3.13 2>/dev/null) \
          $(shell command -v python3.12 2>/dev/null) \
          $(shell command -v python3.11 2>/dev/null) \
          $(shell command -v python3.14 2>/dev/null) \
          $(shell command -v python3 2>/dev/null) \
          $(shell command -v python 2>/dev/null))
endif

VENV ?= .venv
COMPOSE ?= docker compose

.PHONY: help install install-dev install-ml prepare lock sync \
        dev dev-backend dev-frontend \
        test test-cov lint format type-check \
        build up down stop logs ps clean clean-all \
        env-check

help:
	@echo "Targets: install install-dev test lint format type-check build up down clean"

install:
	$(PY) -c "import sys; sys.exit(0) if sys.version_info>=(3,11) else (print('Python >=3.11 required, got %d.%d' % sys.version_info[:2]),sys.exit(1))"
	$(PY) -m venv $(VENV)
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -e ".[web]"

install-dev: install
	$(VENV_BIN)/pip install -e ".[web,dev]"

install-ml:
	$(VENV_BIN)/pip install -e ".[ml]"

prepare:
	$(VENV_BIN)/python scripts/05_prepare_marker_data.py --raw-dir data/interim/marker_reports
	$(VENV_BIN)/python scripts/10_prepare_service_demo.py

lock:
	uv lock

sync:
	uv sync --frozen

dev-backend:
	$(VENV_BIN)/uvicorn app_backend:app --reload --host 127.0.0.1 --port 8000

dev-frontend:
	$(VENV_BIN)/streamlit run app_unified.py

ifeq ($(OS),Windows_NT)
dev:
	powershell -ExecutionPolicy Bypass -File start_service_demo.ps1
else
dev:
	@bash start_service_demo.sh
endif

test:
	$(VENV_BIN)/pytest -q

test-cov:
	$(VENV_BIN)/pytest --cov=src/b2b --cov-report=term-missing

lint:
	$(VENV_BIN)/ruff check src tests app_backend.py app_unified.py

format:
	$(VENV_BIN)/ruff format src tests app_backend.py app_unified.py
	$(VENV_BIN)/ruff check --fix src tests app_backend.py app_unified.py

type-check:
	$(VENV_BIN)/mypy src/b2b || true

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

stop:
	$(COMPOSE) stop

logs:
	$(COMPOSE) logs -f

ps:
	$(COMPOSE) ps

env-check:
	$(PY) -c "import sys,os; sys.exit(0) if os.path.exists('.env') else (print('.env not found. Copy .env.example to .env'),sys.exit(1))"

clean:
	$(PY) -c "import shutil,os,glob; [shutil.rmtree(p,ignore_errors=True) for p in glob.glob('**/__pycache__',recursive=True)+['.pytest_cache','.mypy_cache','.ruff_cache','build','dist','htmlcov']]; [os.remove(f) for pat in ['*.egg-info','.coverage'] for f in glob.glob(pat) if os.path.exists(f)]"

clean-all: clean
	$(PY) -c "import shutil; shutil.rmtree('$(VENV)', ignore_errors=True)"
