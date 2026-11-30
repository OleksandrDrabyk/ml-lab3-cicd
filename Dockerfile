# ===== Target: trainer =====
FROM python:3.10-slim AS trainer
WORKDIR /build

# Встановлюємо системні залежності для аудіо
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-train.txt .
RUN pip install --no-cache-dir -r requirements-train.txt

COPY src/ ./src/

# Навчання запускається під час docker run, а не docker build
ENTRYPOINT ["python", "-m", "src.train"]
CMD ["--classes", "yes", "no", "up", "down", "--epochs", "10", "--seed", "42", "--out", "/artifacts"]

# ===== Target: runtime =====
FROM python:3.10-slim AS runtime
WORKDIR /app

# Встановлюємо curl для healthcheck та системні залежності для аудіо
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/

# Модель береться з каталогу artifacts/, а не з етапу trainer
COPY artifacts/ ./artifacts/

ENV MODEL_PATH=/app/artifacts/model.pt \
    METRICS_PATH=/app/artifacts/metrics.json \
    PORT=8000 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]