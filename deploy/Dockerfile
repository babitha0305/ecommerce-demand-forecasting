# Vertex AI custom serving container (also runs locally).
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY artifacts/model.joblib ./artifacts/model.joblib
ENV MODEL_PATH=/app/artifacts/model.joblib AIP_HTTP_PORT=8080
EXPOSE 8080
CMD ["python", "-m", "edf.serve"]
