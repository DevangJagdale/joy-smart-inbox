# Single-service production image for Render: build the React app, then serve it
# (plus the API) from one FastAPI process. One URL, no CORS, no cross-service wiring.

# ---- stage 1: build the frontend ----
FROM node:20-slim AS frontend
WORKDIR /fe
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
# No VITE_API_BASE → the bundle calls the API at a same-origin relative path.
RUN npm run build          # outputs /fe/dist

# ---- stage 2: backend + bundled frontend ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEMO_MODE=true

WORKDIR /app
COPY backend/requirements.txt .
RUN pip install -r requirements.txt

COPY backend/app ./app
# The built React bundle, served by FastAPI at "/".
COPY --from=frontend /fe/dist ./static

# Non-root — defense in depth for a service handling PHI.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
# Render injects $PORT; default to 8000 locally. Shell form so $PORT expands.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
