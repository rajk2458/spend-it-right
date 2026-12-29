FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required by LightGBM on slim Linux containers
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY web ./web
COPY models ./models
COPY models_2026 ./models_2026
COPY data/processed ./data/processed
COPY artifacts ./artifacts

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
