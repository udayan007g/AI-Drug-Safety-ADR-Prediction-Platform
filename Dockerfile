FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY models/ ./models/
COPY results/ ./results/
COPY data/curated/ ./data/curated/
COPY data/processed/drug_catalog.json ./data/processed/drug_catalog.json
COPY data/processed/individual_meta.json ./data/processed/individual_meta.json
COPY data/processed/pair_meta.json ./data/processed/pair_meta.json
COPY data/processed/preprocessing_summary.json ./data/processed/preprocessing_summary.json

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
