## Команды для запуска

Проект можно запустить как в Docker, так и локально. Финальная переносимая версия уже содержит подготовленные данные, модели и operational database в папке `data`.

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
2. Запустите сервисы:
   - **Через make (Linux/macOS):**
     ```bash
     make dev
     ```
   - **На Windows (PowerShell):**
     ```powershell
     .\start_service_demo.ps1
     ```

`make prepare` обычно не нужен для финальной версии: он используется только если вы хотите заново пересобрать данные из raw Marker exports.

### Настройка локальных портов

Если `8000` или `8501` заняты, переопределите их через переменные окружения:

```bash
export B2B_BACKEND_PORT=18000
export B2B_FRONTEND_PORT=18501
export B2B_BACKEND_HOST=127.0.0.1
export B2B_FRONTEND_HOST=127.0.0.1
make dev
```

Или точечно:

```bash
B2B_BACKEND_PORT=18000 B2B_FRONTEND_PORT=18501 bash start_service_demo.sh
```

Локальный launcher теперь сначала проверяет, можно ли открыть указанные порты, и даёт понятную ошибку, если порт занят или если среда запрещает `localhost`.

---

## Тестирование и Линтинг

В проекте настроены инструменты для контроля качества кода:
- `make test` — запуск тестов (pytest)
- `make lint` — проверка кода линтером (Ruff)
- `make format` — автоматическое форматирование кода (Ruff format)
- `make type-check` — проверка типов (mypy)
