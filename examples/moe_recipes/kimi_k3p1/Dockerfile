# syntax=docker/dockerfile:1.7
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Kimi-K3.1 training dependencies for GB200/GB300 (ARM64): the Kimi-K3 image plus the
# kernels that DSA sparse attention needs.
#
# Build the Kimi-K3 image first (../kimi_k3/Dockerfile), then run from the Megatron-LM
# repository root:
#   docker build --platform=linux/arm64 \
#       --build-arg KIMI_K3_IMAGE=megatron-kimi-k3:blackwell \
#       -f examples/moe_recipes/kimi_k3p1/Dockerfile -t megatron-kimi-k3p1:blackwell .
#
ARG KIMI_K3_IMAGE=megatron-kimi-k3:blackwell
FROM ${KIMI_K3_IMAGE} AS frontend
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Keep the FE 1.35.1 bindings and KDA. Replace the entire DSA package with
# cuDNN frontend PR 3692 for single-launch H96 and D576 backward index reuse.
ARG FE_WHEEL_SHA256=a6d3025ba0589b990d2826cea7e5b8d1ee4cccd77dfa90b01ed7494b04eab0e4
ARG DSA_COMMIT=498ccda1e5915066ce497852695f15606a9abc05
ARG DSA_SHA256=76668f23e46900504d1b21c3822e47106b2c4d08c3c4ba9a15fc5918e7aaea21
WORKDIR /build
RUN unset PIP_CONSTRAINT && \
    python -m pip install --no-cache-dir --no-deps wheel==0.45.1 && \
    python -m pip download --no-deps --only-binary=:all: nvidia-cudnn-frontend==1.35.1 && \
    curl --fail --location --retry 3 -o frontend.tar.gz \
        "https://codeload.github.com/NVIDIA/cudnn-frontend/tar.gz/${DSA_COMMIT}"

# Repack to update RECORD and avoid leaving files from the wheel's older DSA.
RUN <<'BASH'
set -euo pipefail
wheel=(nvidia_cudnn_frontend-1.35.1-cp312-*_aarch64.whl)
echo "${FE_WHEEL_SHA256}  ${wheel[0]}" | sha256sum -c -
echo "${DSA_SHA256}  frontend.tar.gz" | sha256sum -c -
python -m wheel unpack "${wheel[0]}" -d src
pkg=src/nvidia_cudnn_frontend-1.35.1
dsa=cudnn/deepseek_sparse_attention
rm -r "${pkg}/${dsa}"
tar -xzf frontend.tar.gz -C "${pkg}" --strip-components=2 "cudnn-frontend-${DSA_COMMIT}/python/${dsa}"
mkdir -p dist
python -m wheel pack "${pkg}" -d dist
BASH

FROM ${KIMI_K3_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN --mount=from=frontend,source=/build/dist,target=/wheels \
    unset PIP_CONSTRAINT && python -m pip install --no-cache-dir --no-deps /wheels/*.whl

# Keep FlashMLA available for head counts that select its sparse forward.
ARG FLASH_MLA_COMMIT=b7643bd54521f563b839b98289b5cd048c062ba2

# SM100 only; the SM90 kernels are not built.
RUN git clone https://github.com/deepseek-ai/FlashMLA.git /opt/FlashMLA && \
    cd /opt/FlashMLA && git checkout "${FLASH_MLA_COMMIT}" && \
    git submodule update --init --recursive && \
    unset PIP_CONSTRAINT && \
    FLASH_MLA_DISABLE_SM90=1 NVCC_THREADS=16 \
    CFLAGS="-I/usr/local/cuda/include/cccl" CXXFLAGS="-I/usr/local/cuda/include/cccl" \
    python -m pip install --no-build-isolation --no-cache-dir .

RUN python -m pip check
RUN python - <<'PY'
import hashlib
from importlib.metadata import version
from pathlib import Path

import cudnn

assert cudnn.__version__ == version("nvidia-cudnn-frontend") == "1.35.1"
assert version("nvidia-cutlass-dsl") == "4.8.1"
root = Path(cudnn.__file__).parent
dsa = root / "deepseek_sparse_attention"
checks = {
    root / "linear_attention/ops/kda.py":
        "8357942308f5a81b8cfb0bce051957cf095113f014c19c915609c5e3d3493b9f",
    dsa / "sparse_attention_forward/_interface_sm100.py":
        "a02b9e14a3d9a584469e548b73e561d9c0edfdecbc3e40598afbc24940f67513",
    dsa / "sparse_attention_forward/dsa_fwd_sm100_head128.py":
        "7d6312e04006c8329b0ed89731fcd79af9816d1319e4543411d9af3b6a6146a8",
    dsa / "sparse_attention_backward/dsa_bwd_sm100_h128_d576_2cta.py":
        "5657207200643ab2d6f8ce5bb19ede87f63da8de2f72df4eb59d7ec635f8ade4",
}
for path, expected in checks.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Unexpected cuDNN frontend source: {path}")
print("FlashMLA", version("flash_mla"))
PY
WORKDIR /workspace/Megatron-LM
