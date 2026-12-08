# syntax=docker/dockerfile:1
#
# ruskin — MoE LoRA fine-tuning straight from GGUF on 8 GB+ VRAM.
#
# Build (default cu126 works on NVIDIA drivers r550+; use cu130 for r580+ / Blackwell):
#   docker build -t ruskin .
#   docker build --build-arg CUDA_WHEEL=cu130 -t ruskin:cu130 .
#   docker build --build-arg EXTRAS="[datasets,wandb]" -t ruskin .
#
# Recommended run (adjust --memory to host RAM minus 4-8 GiB on desktops; omit on dedicated boxes):
#   docker run --rm -it \
#     --gpus all \
#     --ipc=host \
#     --ulimit memlock=-1 \
#     --memory=24g --memory-swap=24g \
#     -v /path/to/models:/models \
#     -v /path/to/data:/data:ro \
#     -v /path/to/runs:/runs \
#     -v "${HOME}/.cache/ruskin-docker:/cache" \
#     ruskin doctor
#
# Optional: add `--security-opt seccomp=unconfined` on Linux ext4/xfs/btrfs NVMe hosts to enable
# io_uring (Docker's default seccomp blocks io_uring; ruskin automatically falls back to pthread pread).

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_WHEEL=cu126
ARG EXTRAS=""

# System deps:
# - python3 + python3-dev: Python 3.12 runtime and headers (required by Triton JIT C wrappers)
# - gcc + libc6-dev + linux-libc-dev: compiles ruskin/csrc/{_io.c,_copy.c} with <linux/io_uring.h>
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        gcc \
        git \
        libc6-dev \
        linux-libc-dev \
        python3 \
        python3-dev \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    XDG_CACHE_HOME=/cache \
    RUSKIN_CACHE_DIR=/cache/ruskin \
    HF_HOME=/cache/huggingface \
    TRITON_CACHE_DIR=/cache/triton

RUN uv venv --python python3 "${VIRTUAL_ENV}"

# Install PyTorch first in its own layer so code changes don't re-download multi-GB CUDA wheels.
RUN uv pip install --no-cache \
        --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL}" \
        "torch>=2.14"

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY ruskin ./ruskin

# Install ruskin while constraining torch to the CUDA wheel selected above.
RUN python -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch.constraints \
    && uv pip install --no-cache -c /tmp/torch.constraints "/app${EXTRAS}" \
    && rm -f /tmp/torch.constraints \
    && python -c "import torch; assert torch.version.cuda, 'Expected CUDA PyTorch wheel'"

ENV HOME=/cache
RUN mkdir -p /models /data /runs /cache /workspace \
    && chmod 1777 /models /runs /cache /workspace

WORKDIR /workspace
ENTRYPOINT ["ruskin"]
CMD ["doctor"]
