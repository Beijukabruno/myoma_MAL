# Detector training/evaluation environment (CPU). From the repo root:
#   docker build -f detection/Dockerfile -t myoma-detector .
#   docker run --rm -v "$PWD":/work -w /work myoma-detector python -m pytest -q detection/tests
# For a GPU machine, use an NVIDIA PyTorch base image instead and drop the torch install line.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/mpl

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
 && rm -rf /var/lib/apt/lists/*

RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY detection/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt pytest==8.3.4 nbconvert==7.16.4 ipykernel==6.29.5

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /work
