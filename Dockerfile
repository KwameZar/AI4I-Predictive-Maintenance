
FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY Src/ ./Src/
COPY Models/ ./Models/
COPY Reports/model_thresholds.json ./Reports/model_thresholds.json

# Set the monitoring database location inside the container
ENV MONITORING_DB_PATH=/app/monitoring-data/monitoring.db

EXPOSE 8000

CMD ["uvicorn", "Src.api:app", "--host", "0.0.0.0", "--port", "8000"]
