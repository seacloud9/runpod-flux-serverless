# FLUX.1-dev text-to-image worker for Runpod Serverless (queue-based).
#
# Slim image: handler + Python dependencies only (no model weights). At runtime
# the worker loads black-forest-labs/FLUX.1-dev from Runpod's model cache, set by
# the endpoint's "Model" field. To ship the weights inside the image instead,
# see Dockerfile.baked.
#
# This file deliberately avoids BuildKit-only syntax (RUN --mount, secrets) so it
# builds on Runpod's GitHub integration as well as with docker buildx.

# Official Runpod PyTorch base: CUDA 12.8.1 + torch 2.9.1 on Ubuntu 24.04 (Python 3.12).
# CUDA 12.8 covers Ampere, Ada, Hopper and Blackwell GPUs.
FROM runpod/pytorch:2.2.0-cu1281-torch291-ubuntu2404

# The base points HF_HOME at /workspace and enables hf_transfer; serverless
# workers have no /workspace volume, and downloads use hf_xet instead.
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    MODEL_ID=black-forest-labs/FLUX.1-dev \
    MODEL_REVISION=main

WORKDIR /app

# Dependencies before code, so a code-only change reuses this (large) layer.
# Keep pip installs separate from Debian-owned packages (cryptography has no
# pip RECORD to uninstall). Inherit system packages to reuse CUDA torch.
# The constraint stops pip from swapping out the base image's CUDA build of torch.
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
COPY requirements.txt .
RUN python3 -m venv --system-site-packages "${VIRTUAL_ENV}" \
 && "${VIRTUAL_ENV}/bin/python3" -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch-constraint.txt \
 && "${VIRTUAL_ENV}/bin/python3" -m pip install --no-cache-dir -c /tmp/torch-constraint.txt -r requirements.txt \
 && "${VIRTUAL_ENV}/bin/python3" -c "import torch, cryptography, runpod; from diffusers import FluxPipeline; print('Worker imports OK; torch', torch.__version__)" \
 && rm /tmp/torch-constraint.txt

COPY src/ ./src/
COPY scripts/ ./scripts/

# Queue workers run the handler as the main process. The base image's /start.sh
# (SSH, Jupyter) is for interactive Pods and is not needed here.
CMD ["python3", "-u", "src/handler.py"]
