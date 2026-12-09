from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

# 測試不碰網路
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
THINKING = {"default": {}, "off": {"enable_thinking": False}, "low": {"reasoning_effort": "low"}}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_server_cmd(port: int, *extra: str) -> list[str]:
    return [sys.executable, "-m", "tests.support.fake_openai", "--port", str(port), *extra]


@pytest.fixture
def fake_server():
    """啟動假的 OpenAI server，回傳 base_url。用法：url = fake_server("--token-delay", "0.001")"""
    processes = []

    def start(*extra: str) -> str:
        port = free_port()
        proc = subprocess.Popen(
            fake_server_cmd(port, *extra),
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(proc)
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                if httpx.get(url + "/health", timeout=1.0).status_code == 200:
                    return url
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise RuntimeError("假 server 沒有啟動")

    yield start
    for proc in processes:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="session")
def tiny_qwen3_8(tmp_path_factory) -> Path:
    from tests.support.tiny import save_tiny

    return save_tiny("qwen3_8", tmp_path_factory.mktemp("tiny-qwen3_8"))


@pytest.fixture(scope="session")
def tiny_qwen4(tmp_path_factory) -> Path:
    from tests.support.tiny import save_tiny

    return save_tiny("qwen4", tmp_path_factory.mktemp("tiny-qwen4"))


def tiny_config(model_path: Path, work_dir: Path, **golden) -> dict:
    return {
        "run": {"gpu_label": "cpu", "work_dir": str(work_dir)},
        "models": {
            "tiny": {
                "path": str(model_path),
                "served_name": "fake-model",
                "bench_vocab_max": 400,
                "golden": {
                    "device_map": "cpu",
                    "max_new_tokens": 16,
                    "module_max_tokens": 64,
                    "max_saved_positions": 512,
                    "thinking": THINKING,
                }
                | golden,
            }
        },
    }
