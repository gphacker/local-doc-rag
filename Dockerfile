FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY niop_rag ./niop_rag
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps . \
    && useradd --create-home appuser && mkdir -p /app/data /app/.chroma && chown -R appuser /app
USER appuser

ENV OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 8000
CMD ["uvicorn", "niop_rag.api:build_default_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
