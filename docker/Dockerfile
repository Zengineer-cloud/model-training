# mtlab training image.
#
# Base: NVIDIA CUDA 12.8.1 runtime on Ubuntu 24.04. This matches the cu128
# PyTorch wheels and provides the userspace CUDA libraries. Blackwell (sm_120,
# RTX 5070 Ti) is supported via cu128.
#
# RUNTIME REQUIREMENTS (host):
#   * NVIDIA driver new enough for CUDA 12.8+ (the 5070 Ti driver reports CUDA
#     13.3 UMD, which is backward compatible).
#   * nvidia-container-toolkit installed and configured.
#   * Run with GPU access, e.g.:
#       docker run --gpus all -it mtlab
#     or use docker/docker-compose.yml which reserves the GPU declaratively.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

# Non-interactive apt; unbuffered Python for live logs.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# --- System packages: Python 3.12 (+venv/dev) and git -----------------------
# Ubuntu 24.04 ships Python 3.12 as the default python3.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        python3-pip \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# --- Virtualenv on PATH so plain `python`/`pip` use it ----------------------
ENV VIRTUAL_ENV=/opt/venv
RUN python3.12 -m venv "${VIRTUAL_ENV}"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
RUN python -m pip install --upgrade pip

WORKDIR /workspace

# --- Dependency layer: copy only project metadata first for cache reuse -----
# Editable install needs the package importable, so we copy src too, but the
# pyproject COPY is its own layer so dependency installs are not invalidated by
# unrelated source edits below.
COPY pyproject.toml ./

# PyTorch + torchvision: Blackwell sm_120 cu128 wheels (stable, no nightly).
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# --- Application + extras ---------------------------------------------------
COPY src ./src
RUN pip install -e ".[track1,track2]"

# Unsloth Blackwell path. bitsandbytes cu128 wheels work out of the box;
# triton must be >=3.3.1 for sm_120.
RUN pip install unsloth unsloth_zoo bitsandbytes "triton>=3.3.1"

# Drop into a shell by default; override with `python -m ...` as needed.
CMD ["bash"]
