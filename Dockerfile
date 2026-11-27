FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml config.yaml .env.example ./
COPY forgeai/ ./forgeai/
COPY api/ ./api/
COPY cli/ ./cli/
COPY prompts/ ./prompts/

RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
