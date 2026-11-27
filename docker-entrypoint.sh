#!/bin/sh
# docker-entrypoint.sh – starts FastAPI + Streamlit inside one container
# (suitable for Hugging Face Spaces which allows only one container)

set -e

# Start FastAPI in background
echo "[ForgeAI] Starting FastAPI backend on port 8000..."
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Wait for API to be ready
echo "[ForgeAI] Waiting for API..."
for i in $(seq 1 30); do
    if curl -sf -H "Authorization: Bearer ${FORGEAI_API_TOKEN:-forgeai-dev-token}" \
         http://localhost:8000/health > /dev/null 2>&1; then
        echo "[ForgeAI] API ready."
        break
    fi
    sleep 2
done

# Choose which Streamlit app to start based on APP_MODE
if [ "${APP_MODE}" = "dev" ]; then
    echo "[ForgeAI] Starting Dev Dashboard on port 8502..."
    python -m streamlit run ui/app.py \
        --server.port 8502 \
        --server.headless true \
        --server.address 0.0.0.0 \
        --server.enableCORS false \
        --server.enableXsrfProtection false
else
    echo "[ForgeAI] Starting User Portal on port 8501..."
    python -m streamlit run ui/app_user.py \
        --server.port 8501 \
        --server.headless true \
        --server.address 0.0.0.0 \
        --server.enableCORS false \
        --server.enableXsrfProtection false
fi
