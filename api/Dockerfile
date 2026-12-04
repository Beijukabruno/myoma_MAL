# Myoma MAL API — CPU image. Build from the repo root:
#   docker compose up --build
FROM python:3.11-slim

ARG INSTALL_DEV=false
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MAL_WEIGHTS_DIR=/app/weights \
    MAL_SAM_TOOLKIT_DIR=/app/sam_toolkit

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Heavy, rarely-changing layers first.
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt api/requirements-dev.txt api/
RUN if [ "$INSTALL_DEV" = "true" ]; then pip install -r api/requirements-dev.txt; \
    else pip install -r api/requirements.txt; fi

# Model code, then service code.
COPY sam_toolkit/models sam_toolkit/models
COPY sam_toolkit/utils sam_toolkit/utils
COPY api api

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /home/app/.cache/huggingface && chown -R app /app /home/app/.cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fs http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
