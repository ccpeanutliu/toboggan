"""Offline Qwen3.8-27B BF16 verification on one visible A100. No downloads or Docker."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from tools.common.version import REPO_ROOT, read_version, sha256_file, sha256_text
from tools.golden.prompts import LONG_PROMPT_IDS, PROMPTS

MODEL = "qwen3_8_27b"
ONE = ["raw_one_word"]
ALL = [p.id for p in PROMPTS]
BATCH = [pid for pid in ALL if pid not in LONG_PROMPT_IDS]
STAGES = ("gpu", "weights", "golden_one", "diff_one", "golden", "diff", "m2")


@contextmanager
def heartbeat(name):
    done = threading.Event()

    def notify():
        start = time.monotonic()
        while not done.wait(30):
            print(f"[{name}] 執行中，已過 {int(time.monotonic() - start)} 秒", flush=True)

    thread = threading.Thread(target=notify, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def configuration(model, work):
    return f"""[run]
gpu_label = "a100"
work_dir = {json.dumps(str(work), ensure_ascii=False)}

[models.{MODEL}]
path = {json.dumps(str(model), ensure_ascii=False)}
served_name = "Qwen/Qwen3.8-27B"

[models.{MODEL}.golden]
dtypes = ["bf16"]
device_map = "auto"
trust_remote_code = false

[models.{MODEL}.golden.thinking]
default = {{}}
off = {{ enable_thinking = false }}
low = {{ reasoning_effort = "low" }}
"""


def gpu_check(stage):
    proc = subprocess.run([sys.executable, "-m", "tools.check_gpu"], capture_output=True, text=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    data = json.loads(proc.stdout)
    stage["probe"] = data
    if proc.returncode or data["status"] != "pass":
        raise ValueError(f"GPU 檢查失敗，請看 gpu.probe 或執行 {sys.executable} -m tools.check_gpu")
    cards = data["bf16"]["devices"]
    if len(cards) != 1:
        raise ValueError("需要一張可見卡，請確認 CUDA_VISIBLE_DEVICES")
    card = cards[0]
    if "A100" not in card["name"] or data["cuda"]["cuda_devices"][0]["arch"] != "sm80":
        raise ValueError(f"需要 A100 (sm80)，目前為 {card['name']}")
    print(f"{card['name']} 可用 {card['free_gib']} / {card['total_gib']} GiB")
    return {
        "versions": data["packages"]["versions"],
        "cuda": data["cuda"],
        "gpu": card["name"],
        "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
    }


def inspect_model(model):
    from engine.loader.safetensors import checkpoint_files
    from engine.models.config import Qwen3_8Config

    cfg = Qwen3_8Config.from_dir(model)
    if (cfg.num_hidden_layers, cfg.hidden_size) != (64, 5120):
        raise ValueError("預期 Qwen3.8-27B 的 64 層、hidden_size 5120，請確認 --model-dir")
    shards = checkpoint_files(model)
    if not shards or set(shards) != set(model.glob("*.safetensors")):
        raise ValueError("分片與索引不一致，請確認模型目錄")
    if not (model / "tokenizer.json").is_file():
        raise ValueError("模型目錄缺少 tokenizer.json")
    hashes = {}
    for i, shard in enumerate(shards, 1):
        print(f"  SHA-256 {i}/{len(shards)} {shard.name}", flush=True)
        hashes[shard.name] = sha256_file(shard)
    for f in sorted(model.rglob("*")):
        if f.is_file() and f.suffix in (".json", ".jinja", ".txt", ".model"):
            hashes[str(f.relative_to(model))] = sha256_file(f)
    return {
        "sha256": hashes,
        "bytes": sum(p.stat().st_size for p in shards),
        "layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "shards": len(shards),
    }


def fingerprint(model, hardware, weights):
    sources = {
        str(p.relative_to(REPO_ROOT)): sha256_file(p)
        for folder in ("tools", "engine")
        for p in sorted((REPO_ROOT / folder).rglob("*.py"))
    }
    return sha256_text(json.dumps([str(model), hardware, weights, sources], sort_keys=True))


def command(name, root):
    args = ["--config", str(root / "config.toml"), "--model", MODEL, "--dtype", "bf16"]
    if name.endswith("_one"):
        args += ["--prompts", *ONE]
    if name.startswith("golden"):
        out = root / "golden" / MODEL / "bf16"
        if name.endswith("_one"):
            out = root / "smoke"
            args += ["--out", str(out)]
        return ["golden", *args], out / "manifest.json"
    args += ["--device", "cuda"]
    if name == "m2":
        return ["m2", *args, "--max-tokens", "64"], root / "m2" / f"invariance-{MODEL}-bf16.json"
    if name.endswith("_one"):
        args += ["--golden", str(root / "smoke")]
    path = root / f"{name}.json"
    return ["layerdiff", *args, "--out", str(path)], path


def validate(name, path):
    data = json.loads(path.read_text())
    expected = ONE if name.endswith("_one") else ALL
    if name.startswith("golden"):
        rows = data["prompts"]
        passed = [r["id"] for r in rows if r["status"] == "ok"]
    elif name == "m2":
        expected = BATCH
        rows = data["results"]
        passed = [
            r["prompt"]
            for r in rows
            if r["first_diff"] is None
            and r["error"] is None
            and r["alone_tokens"] == r["batch_tokens"] == 64
        ]
        if set(data["skipped_prompts"]) != set(LONG_PROMPT_IDS) or data["max_tokens"] != 64:
            raise ValueError("混批範圍不符，請核對 skipped_prompts 與 max_tokens")
    else:
        rows = data["results"]
        passed = [r["prompt"] for r in rows if r["ok"]]
    if passed != expected or len(rows) != len(expected):
        raise ValueError(f"{name} 通過 {len(passed)}/{len(expected)}，題目不符或有失敗，見 {path}")
    return len(passed)


def artifacts(name, path):
    hashes = {path.name: sha256_file(path)}
    if name.startswith("golden"):
        for pid in ONE if name.endswith("_one") else ALL:
            for ext in (".json", ".safetensors"):
                file = path.parent / (pid + ext)
                hashes[file.name] = sha256_file(file)
    return hashes


def run_worker(args, metrics, log):
    cmd = [sys.executable, "-u", "-m", "tools.verify_a100.worker", str(metrics), *args]
    with (
        log.open("w") as stream,
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as child,
    ):
        try:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            return child.wait()
        except BaseException:
            child.kill()
            raise


def execute(root, name, stage, resume):
    args, output = command(name, root)
    receipt = root / f"{name}.done.json"
    metrics = root / f"{name}.memory.json"
    log = root / f"{name}.log"
    stage.update(output=str(output), log=str(log))
    if resume and receipt.is_file():
        try:
            previous = json.loads(receipt.read_text())
            if previous["peak"]["allocated_bytes"] > 0 and previous["hashes"] == artifacts(
                name, output
            ):
                stage.update(passed=validate(name, output), peak=previous["peak"], resumed=True)
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
    # Recomputing an upstream result invalidates reports based on its previous contents.
    for later in STAGES[STAGES.index(name) :]:
        (root / f"{later}.done.json").unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    metrics.unlink(missing_ok=True)
    if not resume and name.startswith("golden"):
        args.append("--no-resume")
    stage["exit_code"] = run_worker(args, metrics, log)
    if metrics.exists():
        stage["peak"] = json.loads(metrics.read_text())
    if stage["exit_code"] in (130, -2):
        raise KeyboardInterrupt
    if stage["exit_code"] != 0:
        raise ValueError(f"{name} 退出碼 {stage['exit_code']}，見 {log}")
    stage["passed"] = validate(name, output)
    if not stage.get("peak", {}).get("allocated_bytes"):
        raise ValueError("沒有 CUDA 顯存紀錄，無法確認 GPU 執行")
    save(receipt, {"hashes": artifacts(name, output), "peak": stage["peak"]})


def verify(model, work, resume):
    report = {
        "status": "running",
        "started": datetime.now(UTC).isoformat(),
        "version": read_version(),
        "model_dir": str(model),
        "stages": {name: {"status": "pending"} for name in STAGES},
    }
    report_path = work / "report.json"
    print(f"報告 {report_path}", flush=True)
    for i, (name, stage) in enumerate(report["stages"].items(), 1):
        print(f"[{i}/{len(STAGES)}] {name}", flush=True)
        start = time.monotonic()
        stage["status"] = "running"
        save(report_path, report)
        try:
            if name == "gpu":
                hardware = gpu_check(stage)
            elif name == "weights":
                weights = inspect_model(model)
                stage.update(weights)
                root = work / fingerprint(model, hardware, weights)
                root.mkdir(exist_ok=True)
                (root / "config.toml").write_text(configuration(model, root))
                report["run_dir"] = str(root)
            else:
                with heartbeat(name):
                    execute(root, name, stage, resume)
                print(f"  {'沿用' if stage.get('resumed') else '通過'} {stage['passed']} 題")
            stage["status"] = "pass"
        except (KeyboardInterrupt, Exception) as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            report["status"] = stage["status"] = "interrupted" if interrupted else "fail"
            stage["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{name}] {stage['error']}，報告 {report_path}", file=sys.stderr)
            return 130 if interrupted else 1
        finally:
            stage["seconds"] = round(time.monotonic() - start, 2)
            save(report_path, report)
    report["status"] = "pass"
    save(report_path, report)
    print(f"PASS：逐層比對 {len(ALL)}/{len(ALL)}，混批 {len(BATCH)}/{len(BATCH)}。{report_path}")
    return 0


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(prog="python -m tools.verify_a100", description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work/verify-a100"))
    parser.add_argument("--no-resume", action="store_true", help="重算所有階段與 Golden")
    args = parser.parse_args(argv)
    model, work = (p.expanduser().resolve() for p in (args.model_dir, args.work_dir))
    if not (model / "config.json").is_file():
        parser.error("請提供含 config.json 的本機模型目錄")
    if work.is_relative_to(model):
        parser.error("請將工作目錄放在模型目錄之外")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("同一工作目錄已有驗證在執行")
        return verify(model, work, not args.no_resume)


if __name__ == "__main__":
    sys.exit(main())
