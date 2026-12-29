"""交替計時要配對、排除暖身且不可接受錯誤的輸出。"""

from types import SimpleNamespace

import pytest

from tools import rmsnorm_bench as bench


def test_compare(monkeypatch):
    table = SimpleNamespace(rms_norm="orig")
    engine = SimpleNamespace(model=SimpleNamespace(K=table))
    args = SimpleNamespace(mode="greedy", warmup=1, repeats=2)
    seen = []

    def measure(engine, ids, params, mode, expected, cuda):
        assert expected == ([5, 6] if seen else None)
        seen.append(table.rms_norm)
        return [5, 6], {"prefill_step_ms": len(seen), "decode_steps_ms": [1, len(seen)]}

    monkeypatch.setattr(bench, "_measure", measure)
    kernels = {"ref": "A", "fused": "B"}
    result = bench._compare(engine, [1], None, args, kernels)
    assert seen == ["A", "B", "A", "B", "B", "A"]
    for entry in result.values():
        assert entry["prefill_ms"] == 4.5 and entry["decode_ms"] == 5.5
        assert len(entry["samples"]) == 2
    assert table.rms_norm == "orig"

    def fail(*args):
        raise RuntimeError("token mismatch")

    monkeypatch.setattr(bench, "_measure", fail)
    with pytest.raises(RuntimeError, match="token mismatch"):
        bench._compare(engine, [1], None, args, kernels)
    assert table.rms_norm == "orig"


@pytest.mark.parametrize("extra", [[], ["--device", "cuda", "--dtype", "bf16", "--repeats", "3"]])
def test_invalid_experiment(tmp_path, monkeypatch, capsys, extra):
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--model-dir", str(tmp_path), "--mode", "sample", *extra])
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_no_silent_fallback(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    engine = SimpleNamespace(model=SimpleNamespace(K=SimpleNamespace(arch="sm80")))
    monkeypatch.setattr(bench, "build_engine", lambda _: engine)
    with pytest.raises(SystemExit) as exc:
        bench.main(
            [
                "--model-dir",
                str(tmp_path),
                "--mode",
                "greedy",
                "--device",
                "cuda",
                "--dtype",
                "bf16",
            ]
        )
    assert exc.value.code == 2 and "sm89" in capsys.readouterr().err
