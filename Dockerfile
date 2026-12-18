FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/app /app/backend/app
COPY frontend /app/frontend
COPY sample_data /app/sample_data

RUN cd /app/backend && uv sync --no-dev

RUN useradd --create-home appuser && mkdir -p /app/data/sessions && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

WORKDIR /app/backend
CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
