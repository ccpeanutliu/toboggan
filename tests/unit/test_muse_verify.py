"""Offline orchestration only. Never use simulated evidence as an A100 result."""

import json
import subprocess

import pytest

from tools.verify_muse import __main__ as cli


@pytest.fixture
def fake(monkeypatch, tmp_path):
    work = tmp_path / "work"
    calls = []
    monkeypatch.setattr(cli, "_hardware", lambda: {"kind": "simulated"})
    monkeypatch.setattr(cli, "_identity", lambda x: x)
    monkeypatch.setattr(cli, "inspect_release", lambda p: {"weights_verified": True})

    def run(name, model, root):
        calls.append(name)
        if name == "reference":
            ref = root / name
            ref.mkdir(exist_ok=True)
            (ref / "manifest.json").write_text("{}")
            for key in cli.CASE_IDS:
                (ref / f"{key}.safetensors").write_text(key)
        result = {"passed": True}
        if name in ("reference", "compare"):
            result.update(
                same=20,
                total=20,
                one_passed=True,
                cross_window_passed=True,
                cases={k: {"passed": True} for k in cli.CASE_IDS},
            )
        if name == "http":
            result["cases"] = {
                k: {"passed": True} for k in ["ready", "chat_zh", "raw_one_word", "context", "idle"]
            }
        if name == "batch":
            result["levels"] = {
                str(i): dict(
                    passed=True,
                    same=18,
                    concurrency=i,
                    max_tokens=64,
                    scope="muse_30b",
                    case_set_sha256=cli.MUSE_SHA256,
                )
                for i in (2, 4, 8)
            }
        cli.save(root / f"{name}.json", result)

    monkeypatch.setattr(cli, "_run", run)
    return tmp_path / "model", work, calls


def test_resume_mutation_and_fresh(fake, monkeypatch):
    model, work, calls = fake
    assert cli.verify(model, work) == 0
    assert cli.verify(model, work) == 0
    assert calls == list(cli.STAGES)
    (work / "batch.json").write_text("{}")
    calls.clear()
    assert cli.verify(model, work) == 0
    assert calls == ["batch", "http"]
    (work / "reference" / "raw_one_word.safetensors").write_text("stale")
    for i in range(3):
        calls.clear()
        if i == 1:
            monkeypatch.setattr(cli, "_identity", lambda x: {"changed": True})
        assert cli.verify(model, work, resume=i != 2) == 0
        assert calls == list(cli.STAGES)


@pytest.mark.parametrize(
    "exc,code", [(KeyboardInterrupt(), 130), (subprocess.CalledProcessError(7, "worker"), 7)]
)
def test_resume_interruption(fake, monkeypatch, exc, code):
    model, work, calls = fake
    run = cli._run

    def interrupt(name, *args):
        if name == "compare":
            raise exc
        run(name, *args)

    monkeypatch.setattr(cli, "_run", interrupt)
    assert cli.verify(model, work) == code
    data = json.loads((work / "report.json").read_text())
    assert data["status"] == "failed" and data["last_success"] == "reference"
    assert data["stages"]["compare"]["exit_code"] == code
    assert data["rollout"] is False and data["vllm"] == "unverified"
    monkeypatch.setattr(cli, "_run", run)
    assert cli.verify(model, work) == 0
    assert calls == list(cli.STAGES)


@pytest.mark.parametrize("kind", ["wrong_card", "missing_weights", "small_card"])
def test_preflight_blocks_workers(fake, monkeypatch, kind):
    model, work, calls = fake
    if kind == "missing_weights":
        monkeypatch.setattr(cli, "inspect_release", lambda p: {"weights_verified": False})
    else:
        monkeypatch.undo()
        monkeypatch.setattr(cli.platform, "system", lambda: "Linux")

        def probe(stage):
            if kind == "wrong_card":
                raise ValueError("not an A100")
            stage["probe"] = {"bf16": {"devices": [{"total_gib": 40, "native_bf16": True}]}}
            return {}

        monkeypatch.setattr(cli, "gpu_check", probe)
    assert cli.verify(model, work) == 1
    assert not calls


@pytest.mark.parametrize("stage", cli.STAGES)
def test_empty_success_is_not_evidence(stage):
    with pytest.raises((KeyError, ValueError)):
        cli._validate(stage, {"passed": True})


def test_keep_results_separate(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        cli.verify(tmp_path, tmp_path / "work")
