import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.common.config import load_config
from tools.verify_a100 import __main__ as cli


def test_config_offline_and_scoped(tmp_path):
    path = tmp_path / "verify.toml"
    model = tmp_path / '有 空格"'
    path.write_text(cli.configuration(model, tmp_path))
    cfg = load_config(path)
    assert not cfg.get("servers") and list(cfg["models"]) == [cli.MODEL]
    m = cfg["models"][cli.MODEL]
    assert m["path"] == str(model)
    assert m["golden"]["dtypes"] == ["bf16"]
    assert not m["golden"]["trust_remote_code"]
    assert "cuda_visible_devices" not in m["golden"]


@pytest.mark.parametrize("card,count", [("A100", 1), ("A100", 2), ("V100", 1)])
def test_gpu_gate(monkeypatch, card, count):
    probe = dict(
        status="pass",
        bf16={"devices": [dict(name=card, free_gib=70, total_gib=80)] * count},
        cuda={"cuda_devices": [{"arch": "sm80"}]},
        packages={"versions": {}},
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout=json.dumps(probe), returncode=0, stderr=""),
    )
    if card == "A100" and count == 1:
        assert cli.gpu_check({})["gpu"] == card
    else:
        with pytest.raises(ValueError):
            cli.gpu_check({})


def test_inventory_rejects_proxy_and_incomplete_index(tiny_qwen3_8, tmp_path, monkeypatch):
    from engine.models.config import Qwen3_8Config

    with pytest.raises(ValueError, match="27B"):
        cli.inspect_model(tiny_qwen3_8)
    monkeypatch.setattr(
        Qwen3_8Config,
        "from_dir",
        lambda path: SimpleNamespace(num_hidden_layers=64, hidden_size=5120),
    )
    index = tmp_path / "model.safetensors.index.json"
    cli.save(index, {"weight_map": {"a": "a.safetensors"}})
    cli.save(tmp_path / "tokenizer.json", {})
    with pytest.raises(RuntimeError, match="不存在"):
        cli.inspect_model(tmp_path)
    file = tmp_path / "a.safetensors"
    file.write_bytes(b"abc")
    info = cli.inspect_model(tmp_path)
    assert info["bytes"] == 3
    file.write_bytes(b"xyz")
    assert cli.fingerprint(tmp_path, {}, info) != cli.fingerprint(
        tmp_path, {}, cli.inspect_model(tmp_path)
    )


def batch_result():
    return dict(
        max_tokens=64,
        skipped_prompts=dict.fromkeys(cli.LONG_PROMPT_IDS, 5000),
        results=[
            dict(prompt=p, first_diff=None, error=None, alone_tokens=64, batch_tokens=64)
            for p in cli.BATCH
        ],
    )


@pytest.mark.parametrize("change", ["missing", "duplicate", "short", "error", "different", "skips"])
def test_no_false_batch_pass(change, tmp_path):
    out = tmp_path / "batch.json"
    data = batch_result()
    rows = data["results"]
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "short":
        rows[0].update(alone_tokens=63, batch_tokens=63)
    elif change == "error":
        rows[0]["error"] = "oom"
    elif change == "different":
        rows[0]["first_diff"] = 3
    else:
        data["skipped_prompts"] = {}
    cli.save(out, data)
    with pytest.raises(ValueError):
        cli.validate("m2", out)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    calls = []
    model = tmp_path / "model"
    model.mkdir()
    cli.save(model / "config.json", {})
    monkeypatch.setattr(cli, "gpu_check", lambda stage: {"driver": "test"})
    monkeypatch.setattr(cli, "inspect_model", lambda model: {"hash": "test"})
    work = tmp_path / "work"

    def worker(args, metrics, log):
        name = metrics.name.split(".")[0]
        calls.append(name)
        assert args[args.index("--dtype") + 1] == "bf16"
        assert args[args.index("--model") + 1] == cli.MODEL
        if name.endswith("_one"):
            assert args[args.index("--prompts") + 1] == "raw_one_word"
        cli.save(metrics, {"allocated_bytes": 100, "reserved_bytes": 200})
        ids = cli.ONE if name.endswith("_one") else cli.ALL
        root = metrics.parent
        if args[0] == "golden":
            out = (
                Path(args[args.index("--out") + 1])
                if "--out" in args
                else root / "golden" / cli.MODEL / "bf16"
            )
            out.mkdir(parents=True, exist_ok=True)
            for pid in ids:
                cli.save(out / (pid + ".json"), {})
                (out / (pid + ".safetensors")).write_bytes(b"tensor")
            cli.save(out / "manifest.json", {"prompts": [dict(id=p, status="ok") for p in ids]})
        else:
            assert args[args.index("--device") + 1] == "cuda"
            if args[0] == "layerdiff":
                cli.save(
                    Path(args[args.index("--out") + 1]),
                    {"results": [dict(prompt=p, ok=True) for p in ids]},
                )
            else:
                (root / "m2").mkdir(exist_ok=True)
                cli.save(root / "m2" / f"invariance-{cli.MODEL}-bf16.json", batch_result())
        return 0

    monkeypatch.setattr(cli, "run_worker", worker)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return calls, ["--work-dir", str(work), "--model-dir", str(model)], work / "report.json"


@pytest.mark.skipif(sys.platform == "win32", reason="A100 Linux workdir lock")
def test_resume_and_invalidate(pipeline):
    calls, args, report = pipeline
    assert cli.main(args) == 0
    assert calls == list(cli.STAGES[2:])
    calls.clear()
    assert cli.main(args) == 0 and not calls
    data = json.loads(report.read_text())
    assert data["status"] == "pass" and data["stages"]["m2"]["resumed"]
    root = Path(data["run_dir"])
    (root / "golden" / cli.MODEL / "bf16" / "raw_one_word.safetensors").write_bytes(b"changed")
    assert cli.main(args) == 0 and calls == ["golden", "diff", "m2"]
    calls.clear()
    assert cli.main([*args, "--no-resume"]) == 0 and calls == list(cli.STAGES[2:])


@pytest.mark.parametrize("interrupt", [True, False])
def test_stop_without_stale_pass_and_continue(pipeline, monkeypatch, interrupt):
    calls, args, report = pipeline
    original = cli.run_worker

    def broken(args, metrics, log):
        if args[0] == "layerdiff":
            if interrupt:
                raise KeyboardInterrupt
            return 1
        return original(args, metrics, log)

    monkeypatch.setattr(cli, "run_worker", broken)
    work = report.parent
    work.mkdir()
    model = work.parent / "model"
    assert cli.verify(model, work, True) == (130 if interrupt else 1)
    data = json.loads(report.read_text())
    assert data["status"] == ("interrupted" if interrupt else "fail")
    assert data["stages"]["golden"]["status"] == "pending"
    monkeypatch.setattr(cli, "run_worker", original)
    assert cli.verify(model, work, True) == 0
    assert calls == list(cli.STAGES[2:])
