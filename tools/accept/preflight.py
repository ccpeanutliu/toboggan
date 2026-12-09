"""Preflight：程式碼包、GPU、套件、離線設定、權重。任何一項失敗就不往下跑（計畫第 11 節）。"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from tools.common.version import (
    MANIFEST_FILE,
    REPO_ROOT,
    VERSION_FILE,
    sha256_file,
    verify_manifest,
)

PACKAGES = ("torch", "transformers", "safetensors", "accelerate", "httpx", "tiktoken")
# 環境包（env/Dockerfile）建置時把 uv.lock 的雜湊寫在這裡
ENV_LOCK_MARKER = Path("/opt/env/uv.lock.sha256")
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def check_bundle(root: Path = REPO_ROOT) -> tuple[str, dict]:
    if (root / VERSION_FILE).is_file() and (root / MANIFEST_FILE).is_file():
        result = verify_manifest(root)
        return ("pass" if not result["problems"] else "fail"), result
    if (root / ".git").exists():
        return "skip", {"reason": "從 git checkout 執行，不是 bundle；報告只能當開發用"}
    return "fail", {"reason": "沒有 VERSION，也不是 git checkout，無法識別程式碼版本"}


def check_env(root: Path = REPO_ROOT, marker: Path = ENV_LOCK_MARKER) -> tuple[str, dict]:
    """環境包和程式碼包是不是用同一份 uv.lock。新的程式碼配舊的環境會跑出無法解釋的結果。"""
    if not marker.is_file():
        return "skip", {"reason": "不是在環境包的容器裡執行，無法確認套件版本和 uv.lock 一致"}
    lock_path = root / "uv.lock"
    if not lock_path.is_file():
        return "fail", {"error": "程式碼包裡沒有 uv.lock"}
    detail = {
        "env_lock_sha256": marker.read_text().strip(),
        "bundle_lock_sha256": sha256_file(lock_path),
    }
    if detail["env_lock_sha256"] != detail["bundle_lock_sha256"]:
        return "fail", detail | {
            "error": "環境包是用另一份 uv.lock 建的，要重建環境包（make env-image）"
        }
    return "pass", detail


def _docker(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def check_docker(servers: list[dict]) -> tuple[str, dict]:
    """用 docker 啟動的組合：確認連得到 Docker daemon，而且要用的 image 已經在本機。

    Image 不在的話啟動會立刻失敗，報告裡看起來像「vLLM 在這張 GPU 上跑不起來」，
    但那其實是準備工作沒做完。所以在這裡先擋下來。
    """
    uses_docker = [s for s in servers if s["cmd"][0] == "docker"]
    if not uses_docker:
        return "skip", {"reason": "沒有用 docker 啟動的組合"}
    if shutil.which("docker") is None:
        return "fail", {"error": "找不到 docker 指令"}
    detail: dict = {}
    try:
        version = _docker("version", "--format", "{{.Client.Version}} {{.Server.Version}}")
    except (OSError, subprocess.SubprocessError) as exc:
        return "fail", {"error": f"{type(exc).__name__}: {exc}"}
    if version.returncode != 0:
        return "fail", {
            "error": "連不到 Docker daemon。在環境包的容器裡執行時，要掛載 /var/run/docker.sock（用 run-in-env.sh）",
            "output": (version.stdout + version.stderr)[-1000:],
        }
    client, _, server = version.stdout.strip().partition(" ")
    detail |= {"client_version": client, "server_version": server}
    images = sorted({s["image"] for s in uses_docker if s.get("image")})
    missing = []
    for image in images:
        try:
            if _docker("image", "inspect", image).returncode != 0:
                missing.append(image)
        except (OSError, subprocess.SubprocessError):
            missing.append(image)
    detail |= {"images": images, "missing_images": missing}
    unchecked = [s["name"] for s in uses_docker if not s.get("image")]
    if unchecked:
        detail["servers_without_image_field"] = unchecked
    if missing:
        return "fail", detail | {"error": "這些 image 不在本機，先 docker load"}
    return "pass", detail


def check_gpu(required: bool) -> tuple[str, dict]:
    detail: dict = {"platform": platform.platform(), "python": platform.python_version()}
    smi = shutil.which("nvidia-smi")
    if smi is None:
        detail["error"] = "找不到 nvidia-smi"
        return ("fail" if required else "skip"), detail
    query = "index,name,memory.total,driver_version"
    proc = subprocess.run(
        [smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        detail["error"] = (proc.stderr or proc.stdout)[-2000:]
        return ("fail" if required else "skip"), detail
    gpus = []
    for line in proc.stdout.strip().splitlines():
        index, name, memory, driver = (part.strip() for part in line.split(","))
        gpus.append(
            {"index": int(index), "name": name, "memory_mib": int(memory), "driver": driver}
        )
    detail["gpus"] = gpus
    try:
        import torch

        detail["torch_cuda_available"] = torch.cuda.is_available()
        detail["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            for gpu in gpus:
                if gpu["index"] < torch.cuda.device_count():
                    major, minor = torch.cuda.get_device_capability(gpu["index"])
                    gpu["arch"] = f"sm{major}{minor}"
    except Exception as exc:  # noqa: BLE001
        detail["torch_error"] = f"{type(exc).__name__}: {exc}"
    ok = bool(gpus) and detail.get("torch_cuda_available") is True
    return ("pass" if ok or not required else "fail"), detail


def check_imports() -> tuple[str, dict]:
    versions, errors = {}, {}
    for name in PACKAGES:
        try:
            importlib.import_module(name)
            versions[name] = importlib.metadata.version(name)
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {exc}"
    return ("fail" if errors else "pass"), {"versions": versions, "errors": errors}


def check_offline() -> tuple[str, dict]:
    values = {name: os.environ.get(name) for name in OFFLINE_ENV}
    # 只記有沒有設，不記內容（proxy 的網址可能帶帳密）。本專案打本機時一律不走 proxy。
    proxies = sorted(
        n for n in os.environ if n.lower() in ("http_proxy", "https_proxy", "all_proxy")
    )
    status = "pass" if all(v == "1" for v in values.values()) else "fail"
    return status, values | {"proxy_env_set": proxies}


def parse_sha256_list(text: str) -> dict[str, str]:
    """讀 `sha256sum` 格式的清單：`<雜湊>  <檔名>`，也接受 `*檔名`（binary 模式）與帶目錄的路徑。"""
    out = {}
    for line in text.split("\n"):
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[Path(parts[1].strip().lstrip("*")).name] = parts[0].lower()
    return out


_BROKEN_SYMLINK_HINT = "這些檔案是 symlink，指向的檔案讀不到。在容器裡執行時，把實際存放的目錄加進設定檔的 run.extra_mounts"


def _hash_weights(files: list[Path], cache_path: Path) -> dict:
    """權重的 sha256。很慢，所以用（檔名、大小、mtime）當 key 快取在 work_dir。"""
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    out = {}
    for f in files:
        stat = f.stat()
        key = f"{f.name}:{stat.st_size}:{int(stat.st_mtime)}"
        if key not in cache:
            cache[key] = sha256_file(f)
            cache_path.write_text(json.dumps(cache, indent=1))
        out[f.name] = cache[key]
    return out


def check_weights(name: str, model: dict, work_dir: Path, do_hash: bool) -> tuple[str, dict]:
    path = Path(model["path"])
    detail: dict = {"path": str(path)}
    if not path.is_dir():
        return "fail", detail | {"error": "目錄不存在"}
    config_path = path / "config.json"
    if config_path.is_symlink() and not config_path.exists():
        # HF cache 的 snapshot 結構：連 config.json 都是 symlink
        return "fail", detail | {"error": _BROKEN_SYMLINK_HINT, "broken_symlinks": ["config.json"]}
    if not config_path.is_file():
        return "fail", detail | {"error": "沒有 config.json"}
    config = json.loads(config_path.read_text())
    detail |= {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "transformers_version": config.get("transformers_version"),
        "config_sha256": sha256_file(config_path),
    }
    shards = sorted(path.glob("*.safetensors"))
    # 斷掉的 symlink：檔案實際放在別的目錄，而那個目錄沒有掛進容器
    broken = [f.name for f in shards if not f.exists()]
    if broken:
        return "fail", detail | {
            "error": _BROKEN_SYMLINK_HINT,
            "broken_symlinks": broken,
        }
    detail |= {"shards": len(shards), "bytes": sum(s.stat().st_size for s in shards)}
    # 指向目錄外面的 symlink（例如 HF cache 的 snapshot 結構）：這裡讀得到，但 container 只掛載
    # 這個目錄時讀不到，會被誤記成 vLLM 啟動失敗
    outside = [
        f.name for f in shards if f.is_symlink() and path.resolve() not in f.resolve().parents
    ]
    if outside:
        detail["symlinks_outside_model_dir"] = outside
    if not shards:
        return "fail", detail | {"error": "沒有 .safetensors 檔"}
    problems = []
    if do_hash:
        work_dir.mkdir(parents=True, exist_ok=True)
        hashes = _hash_weights(shards, work_dir / f"weights-sha256-{name}.json")
        detail["sha256"] = hashes
        if expected_file := model.get("expected_sha256_file"):
            expected = parse_sha256_list(Path(expected_file).read_text())
            mismatched = [n for n, d in hashes.items() if n in expected and expected[n] != d]
            unlisted = [n for n in hashes if n not in expected]
            # 清單裡有、磁碟上沒有的 shard：權重不完整
            absent = sorted(n for n in expected if n.endswith(".safetensors") and n not in hashes)
            problems = mismatched + unlisted + absent
            detail |= {
                "expected_sha256_file": expected_file,
                "mismatched": mismatched,
                "not_in_expected_list": unlisted,
                "missing_on_disk": absent,
            }
        else:
            detail["note"] = "沒有設定 expected_sha256_file，只記錄雜湊，沒有比對"
    return ("fail" if problems else "pass"), detail
