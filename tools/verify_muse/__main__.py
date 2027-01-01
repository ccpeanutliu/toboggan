"""Offline single A100 80 GB verification. Use one exclusive work directory per run."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from tools.common.version import REPO_ROOT, read_version, sha256_file, sha256_text
from tools.golden.muse_prompts import CASE_IDS, MUSE_SHA256
from tools.muse_preflight import MANIFEST_SHA256, REVISION, inspect_release
from tools.verify_a100.__main__ import gpu_check, heartbeat, save

STAGES = ("reference", "compare", "batch", "http")


def _hardware():
    if platform.system() != "Linux":
        raise ValueError("requires Linux on the allocated A100")
    stage = {}
    info = gpu_check(stage)
    card = stage["probe"]["bf16"]["devices"][0]
    if card["total_gib"] < 75 or not card["native_bf16"]:
        raise ValueError("requires the 80 GB A100 with native BF16")
    return info | {"total_gib": card["total_gib"]}


def _identity(hardware):
    # A dirty worktree or a file-only bundle can keep the same HEAD across edits.
    files = sorted(
        p
        for sub in ("engine", "tools", "configs")
        for p in (REPO_ROOT / sub).rglob("*")
        if p.is_file() and p.suffix in (".py", ".toml", ".sha256")
    )
    code = sha256_text(json.dumps([(str(p.relative_to(REPO_ROOT)), sha256_file(p)) for p in files]))
    return {
        "hardware": hardware,
        "version": read_version(),
        "code_sha256": code,
        "release": REVISION,
        "snapshot_sha256": MANIFEST_SHA256,
        "inputs_sha256": MUSE_SHA256,
        "dtype": "bfloat16",
        "context": 8192,
        "concurrency": [1, 2, 4, 8],
    }


def _run(name, model, work):
    if name == "reference" and shutil.disk_usage(work).free < 8 * 2**30:
        raise ValueError("reserve at least 8 GiB for HF captures")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cmd = [sys.executable, "-u", "-m", "tools.verify_muse.worker", name, str(model), str(work)]
    with (work / f"{name}.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def _validate(name, result):
    if result["passed"] is not True:
        raise ValueError(f"{name} reported a mismatch")
    if name in ("reference", "compare") and (
        result["same"] != 20
        or result["total"] != 20
        or result["one_passed"] is not True
        or result["cross_window_passed"] is not True
        or set(result["cases"]) != set(CASE_IDS)
        or not all(row["passed"] is True for row in result["cases"].values())
    ):
        raise ValueError("incomplete single-request evidence")

    if name == "batch":
        levels = result["levels"]
        if set(levels) != {"2", "4", "8"} or not all(
            r["passed"] is True
            and r["same"] == 18
            and r["concurrency"] == int(k)
            and r["max_tokens"] == 64
            and r["scope"] == "muse_30b"
            and r["case_set_sha256"] == MUSE_SHA256
            for k, r in levels.items()
        ):
            raise ValueError("incomplete batch evidence")
    if name == "http":
        cases = result["cases"]
        if set(cases) != {"ready", "chat_zh", "raw_one_word", "context", "idle"} or not all(
            r["passed"] is True for r in cases.values()
        ):
            raise ValueError("incomplete HTTP evidence")


def _outputs(work, name):
    files = [work / f"{name}.json"]
    if name == "reference":
        files.append(work / "reference" / "manifest.json")
        files.extend(work / "reference" / f"{key}.safetensors" for key in CASE_IDS)
    return {str(p.relative_to(work)): sha256_file(p) for p in files}


def _reuse(work, name, key):
    try:
        receipt = json.loads((work / f"{name}.ok").read_text())
        if receipt["key"] != key or receipt["files"] != _outputs(work, name):
            return False
        _validate(name, json.loads((work / f"{name}.json").read_text()))
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def verify(model: Path, work: Path, resume=True):
    model, work = model.resolve(), work.resolve()
    if model.is_relative_to(work) or work.is_relative_to(model):
        raise ValueError("keep the model and verification directories separate")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "report.json"
    report = {"status": "running", "stages": {}, "vllm": "unverified", "rollout": False}
    stages = report["stages"]
    for name in ("gpu", "weights", *STAGES):
        stages[name] = entry = {"status": "running"}
        report["current"] = name
        save(path, report)
        print(f"[{name}] checking", flush=True)
        try:
            with heartbeat(name):
                if name == "gpu":
                    report["identity"] = _identity(_hardware())
                    key = sha256_text(json.dumps(report["identity"], sort_keys=True))
                elif name == "weights":
                    release = inspect_release(model)
                    if not release["weights_verified"]:
                        raise ValueError("physical weights required")
                    save(work / "weights.json", release)
                else:
                    resume = resume and _reuse(work, name, key)
                    entry["reused"] = resume
                    receipt = work / f"{name}.ok"
                    if not resume:
                        # Invalidate the receipt before working, even on Ctrl-C.
                        save(receipt, {})
                        save(work / f"{name}.json", {"passed": False, "status": "running"})
                        _run(name, model, work)
                    result = json.loads((work / f"{name}.json").read_text())
                    _validate(name, result)
                    if not resume:
                        save(receipt, {"key": key, "files": _outputs(work, name)})
                    key = sha256_file(receipt)
                    for field in (
                        "elapsed_seconds",
                        "peak_allocated_bytes",
                        "peak_reserved_bytes",
                        "same",
                    ):
                        if field in result:
                            entry[field] = result[field]
                    entry["raw"] = f"{name}.json"
            entry.update(status="pass", exit_code=0)
            report["last_success"] = name
        except (Exception, KeyboardInterrupt) as exc:
            code = 130 if isinstance(exc, KeyboardInterrupt) else getattr(exc, "returncode", 1) or 1
            entry.update(status="failed", exit_code=code, error=type(exc).__name__)
            report.update(status="failed", retry="python -m tools.verify_muse --model-dir MODEL")
            save(path, report)
            print(
                f"[{name}] {exc}. Inspect {path} and local logs. Repeat the same command to resume.",
                file=sys.stderr,
            )
            return code
    report["status"] = "pass"
    save(path, report)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("work/verify-muse"))
    parser.add_argument("--fresh", action="store_true", help="do not reuse previous passing stages")
    args = parser.parse_args(argv)
    try:
        return verify(args.model_dir, args.work_dir, not args.fresh)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
