# syntax=docker/dockerfile:1
#
# llm-engine 的環境包：Python 3.12、uv.lock 裡的套件、docker CLI。
#
# 只放環境，不放程式碼。程式碼包（make bundle）每次迭代都換，執行時掛載進來；
# 環境包只在 uv.lock 改變時重建。image 的 tag 是 uv.lock 的 sha256 前 12 碼，
# preflight 會比對容器裡記錄的雜湊與程式碼包的 uv.lock，兩者不同就不往下跑。
#
# torch 的 wheel 自帶 CUDA 函式庫（uv.lock 裡的 nvidia-*），所以基底不需要 CUDA image；
# 執行時用 --gpus 讓 NVIDIA container toolkit 把 driver 掛進來。
#
# docker CLI 是給 accept 流程用的：它在這個容器裡，透過掛進來的 /var/run/docker.sock
# 叫主機的 Docker 啟動 vLLM 的容器。
#
# 建置：make env-image（見 env/build.sh）
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.8.9
ARG DOCKER_CLI_IMAGE=docker:28.3.2-cli

FROM ${UV_IMAGE} AS uv
FROM ${DOCKER_CLI_IMAGE} AS dockercli

FROM ${PYTHON_IMAGE}
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker

# 用 image 裡的 Python 3.12，不讓 uv 另外下載直譯器
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1

WORKDIR /opt/env
COPY pyproject.toml uv.lock ./
# --frozen：完全照 uv.lock 安裝，不重新解析依賴，也不需要連外查詢。--no-dev：不裝 pytest 與 ruff。
# 最後兩行是建置時的檢查：套件 import 得起來、複製進來的 docker 執行檔在這個基底上跑得動。
# 有問題要在這裡就失敗，不要等到隔離環境裡才發現。
RUN uv sync --frozen --no-dev \
    && sha256sum uv.lock | cut -d' ' -f1 > /opt/env/uv.lock.sha256 \
    && /opt/venv/bin/python -c "import torch, transformers, safetensors, accelerate, httpx, tiktoken; print(torch.__version__, transformers.__version__)" \
    && docker --version

ENV PATH=/opt/venv/bin:$PATH \
    PYTHON=/opt/venv/bin/python \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# PYTHONDONTWRITEBYTECODE：容器裡是 root，不這樣設的話會在掛進來的程式碼包裡留下 root 擁有的
# __pycache__，主機使用者之後刪不掉。site-packages 已經在建置時預先編譯過，不受影響。
WORKDIR /
