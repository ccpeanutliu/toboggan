"""Offline CUDA smoke test for the current Python environment, without model weights."""

import json
import subprocess
import sys
from importlib.metadata import version

from tools.accept.preflight import check_gpu, check_imports


def check_dependencies():
    result = subprocess.run(
        ["uv", "pip", "check", "--offline", "--python", sys.executable],
        capture_output=True,
        text=True,
        timeout=60,
    )
    detail = {"output": (result.stdout + result.stderr).strip()}
    return ("fail" if result.returncode else "pass"), detail


def check_packages():
    status, detail = check_imports()
    for package in ("triton", "nvidia-nvjitlink"):
        try:
            if package == "triton":
                import triton  # noqa: F401

            detail["versions"][package] = version(package)
        except Exception as exc:
            detail["errors"][package] = f"{type(exc).__name__}: {exc}"
            status = "fail"
    return status, detail


def check_bf16():
    import torch

    devices = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
            device = {
                "device": f"cuda:{index}",
                "name": torch.cuda.get_device_name(index),
                "free_gib": round(free / 2**30, 2),
                "total_gib": round(total / 2**30, 2),
                "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
                "matmul_verified": False,
            }
            devices.append(device)
            if not device["native_bf16"]:
                continue
            try:
                x = torch.ones((1024, 1024), dtype=torch.bfloat16, device=f"cuda:{index}")
                device["matmul_verified"] = (x @ x).eq(1024).all().item()
                del x
            except Exception as exc:
                device["error"] = f"{type(exc).__name__}: {exc}"
    ok = devices and all(d["matmul_verified"] for d in devices)
    return ("pass" if ok else "fail"), {"devices": devices}


def main():
    checks = {}

    def run(name, fn):
        try:
            status, detail = fn()
        except Exception as exc:
            status, detail = "fail", {"error": f"{type(exc).__name__}: {exc}"}
        checks[name] = {"status": status, **detail}

    run("dependencies", check_dependencies)
    run("packages", check_packages)
    run("cuda", lambda: check_gpu(required=True))
    if checks["cuda"]["status"] == "pass":
        run("bf16", check_bf16)
    else:
        checks["bf16"] = {"status": "skip", "reason": "CUDA probe failed"}
    ok = all(check["status"] == "pass" for check in checks.values())
    print(json.dumps({"status": "pass" if ok else "fail", **checks}, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
