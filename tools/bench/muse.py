"""Alternate two local, offline servers on the same allocated GPU. No deployment."""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from tools.bench.muse_compare import compare
from tools.bench.muse_replay import replay
from tools.golden.muse_prompts import muse_cases
from tools.verify_a100.__main__ import save
from tools.verify_muse.__main__ import verify

_ALIAS = "muse"
_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
    "TOBOGGAN_PROFILE": "default",
}


def command(name, model, port, concurrency, vllm):
    if name == "toboggan":
        launch = [sys.executable, "-m", "engine.server", "--model", str(model)]
    elif name == "vllm":
        launch = [vllm, "serve", str(model)]
    else:
        raise ValueError(name)
    return launch + [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        _ALIAS,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        str(concurrency),
        "--max-num-batched-tokens",
        "8192",
        "--tensor-parallel-size",
        "1",
        "--no-enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.92",
        "--generation-config",
        "vllm",
    ]


def _wait_ready(proc, url):
    deadline = time.monotonic() + 1800
    with httpx.Client(base_url=url, timeout=5, trust_env=False) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited before readiness ({proc.returncode})")
            try:
                if client.get("/health").status_code == 200:
                    response = client.get("/v1/models")
                    response.raise_for_status()
                    cards = response.json()["data"]
                    if (
                        len(cards) != 1
                        or cards[0]["id"] != _ALIAS
                        or cards[0]["max_model_len"] != 8192
                    ):
                        raise ValueError("server model or context mismatch")
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
    raise TimeoutError("server readiness timed out")


@contextmanager
def _server(cmd, log, env):
    with log.open("w") as stream:
        proc = subprocess.Popen(
            cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            yield proc
        finally:
            _stop_group(proc)


def _stop_group(proc):
    """Wait for this server's entire process group, including orphaned workers."""
    for sig, grace in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            proc.wait(timeout=grace)
            return
        deadline = time.monotonic() + grace
        while True:
            proc.poll()  # reap the direct child so its zombie cannot keep the group alive
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                proc.wait(timeout=grace)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
    raise TimeoutError("server group still present, refusing to start another engine")


def _uuid():
    # Resolve CUDA_VISIBLE_DEVICES in a short-lived process so the coordinator
    # does not retain a second CUDA context throughout the paired experiment.
    code = "import torch;print(torch.cuda.get_device_properties(0).uuid)"
    uid = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    if not uid or uid == "None":
        raise ValueError("cannot identify allocated GPU")
    return "GPU-" + uid.removeprefix("GPU-")


def _memory(uid):
    query = [
        "nvidia-smi",
        f"--id={uid}",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]
    return int(subprocess.check_output(query, text=True, timeout=10).strip())


def run_server(name, model, work, prompts, round_no, concurrency, vllm, uid, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = command(name, model, port, concurrency, vllm)
    log = work / f"{round_no}-{name}.log"
    peak = [_memory(uid)]
    done = threading.Event()
    errors = []

    def sample():
        while not done.wait(0.5):
            try:
                peak[0] = max(peak[0], _memory(uid))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(exc)
                return

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.monotonic()
    try:
        with _server(cmd, log, env) as proc:
            _wait_ready(proc, url)
            startup = time.monotonic() - start
            result = replay(url, _ALIAS, prompts, concurrency=concurrency)
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited during replay")
    finally:
        done.set()
        monitor.join()
    if errors:
        raise errors[0]
    return result | {"startup_s": startup, "peak_mib": peak[0], "args": cmd[cmd.index("--host") :]}


def measure(model, work, round_count, concurrency, vllm):
    if round_count < 3 or concurrency not in (1, 2, 4, 8):
        raise ValueError("require at least 3 paired rounds and 1/2/4/8 active requests")
    if work.is_relative_to(model) or model.is_relative_to(work):
        raise ValueError("separate benchmark output from the model")
    if work.name == "verify-muse":
        raise ValueError("reserve verify-muse for K results")
    if work.exists() and any(work.iterdir()):
        raise ValueError("choose an empty output directory for each paired run")
    executable = shutil.which(vllm)
    if executable is None:
        raise ValueError("supply the path to the approved offline vLLM executable")
    work.mkdir(parents=True, exist_ok=True)
    output = work / "comparison.json"
    report = {"status": "running", "rollout": False, "rounds": []}
    save(output, report)
    try:
        env = dict(os.environ, **_ENV)
        # Both benchmark servers are loopback-only. Never hand a service secret to vLLM.
        env.pop("TOBOGGAN_API_KEY", None)
        report["vllm_version"] = (
            subprocess.check_output([executable, "--version"], env=env, text=True, timeout=120)
            .strip()
            .splitlines()[-1]
        )
        # Recheck hardware and model digests. Only complete, current K receipts may be reused.
        if verify(model, work.parent / "verify-muse"):
            raise ValueError("K verification failed")
        identity = json.loads((work.parent / "verify-muse/report.json").read_text())["identity"]
        report["identity"] = identity
        prompts = muse_cases(model)
        uid = _uuid()
        for i in range(round_count):
            pair = {"order": ["toboggan", "vllm"] if i % 2 == 0 else ["vllm", "toboggan"]}
            report["rounds"].append(pair)
            for name in pair["order"]:
                print(f"Round {i + 1} / {name}", flush=True)
                pair[name] = run_server(
                    name, model, work, prompts, i + 1, concurrency, executable, uid, env
                )
                save(output, report)
        report["comparison"] = compare(report["rounds"])
        report["status"] = "measured"
        return report["comparison"]
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="incomplete", error=type(exc).__name__)
        raise
    finally:
        save(output, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("work/muse-pair"))
    p.add_argument("--vllm", default="vllm")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--concurrency", type=int, choices=(1, 2, 4, 8), default=8)
    a = p.parse_args()
    result = measure(a.model_dir.resolve(), a.work_dir.resolve(), a.rounds, a.concurrency, a.vllm)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
