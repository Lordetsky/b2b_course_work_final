## Команды для запуска

Проект можно запустить как в Docker, так и локально. К сожалению данные не влезаю на Github, поэтому они есть в отдельных архивах в папке data.

### Вариант 1: Запуск через Docker Compose (Рекомендуется)

1. Создайте файл с переменными окружения из примера:
   ```bash
   cp .env.example .env
   ```
2. Соберите образы и запустите контейнеры:
   ```bash
   make build
   make up
   ```
3. Откройте в браузере:
   - **Streamlit UI**: http://localhost:8501
   - **FastAPI Swagger**: http://localhost:8000/docs
   - *(Опционально)* Nginx reverse proxy: http://localhost/

Для остановки используйте: `make down`

### Вариант 2: Локальный запуск (Windows / macOS / Linux)

1. Установите зависимости и создайте виртуальное окружение:
   ```bash
   make install-dev
   ```
2. Подготовьте базу данных (SQLite):
   ```bash
   make prepare
   ```
3. Запустите сервисы:
   - **Через make (Linux/macOS):**
     ```bash
     make dev
     ```
   - **На Windows (PowerShell):**
     ```powershell
     .\start_service_demo.ps1
     ```

---

## Тестирование и Линтинг

В проекте настроены инструменты для контроля качества кода:
- `make test` — запуск тестов (pytest)
- `make lint` — проверка кода линтером (Ruff)
- `make format` — автоматическое форматирование кода (Ruff format)
- `make type-check` — проверка типов (mypy)
