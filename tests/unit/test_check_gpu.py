import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools import check_gpu as cli


def test_dependencies_target_current_python(monkeypatch):
    def run(args, **kwargs):
        assert args == ["uv", "pip", "check", "--offline", "--python", sys.executable]
        return SimpleNamespace(returncode=1, stdout="", stderr="bad dependency")

    monkeypatch.setattr(cli.subprocess, "run", run)
    assert cli.check_dependencies() == ("fail", {"output": "bad dependency"})


@pytest.mark.parametrize("case", ["pass", "unsupported", "wrong", "oom", "empty"])
def test_each_visible_device(case, monkeypatch):
    torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    cuda = torch.cuda
    cuda.device_count.return_value = 0 if case == "empty" else 2
    cuda.device.side_effect = lambda index: nullcontext()
    cuda.mem_get_info.return_value = (64 << 30, 80 << 30)
    cuda.is_bf16_supported.side_effect = [True, case != "unsupported"]
    x = torch.ones.return_value
    y = x.__matmul__.return_value
    y.eq.return_value.all.return_value.item.side_effect = [True, case != "wrong"]
    if case == "oom":
        torch.ones.side_effect = [x, RuntimeError("oom")]
    status, detail = cli.check_bf16()
    assert (status == "pass") == (case == "pass")
    if case == "empty":
        assert not detail["devices"]
        return
    first, second = detail["devices"]
    assert first["matmul_verified"] and first["total_gib"] == 80
    assert second["matmul_verified"] == (case == "pass")
    y.eq.assert_called_with(1024)
    if case == "oom":
        assert "oom" in second["error"]


@pytest.mark.parametrize("failure", [None, "dependencies", "cuda", "bf16"])
def test_exit_and_report(failure, monkeypatch, capsys):
    def probe(name):
        def check(**kwargs):
            if name == failure:
                raise RuntimeError("probe error")
            return "pass", {}

        return check

    for target, key in [
        ("check_dependencies", "dependencies"),
        ("check_packages", "packages"),
        ("check_gpu", "cuda"),
        ("check_bf16", "bf16"),
    ]:
        monkeypatch.setattr(cli, target, probe(key))
    assert cli.main() == int(bool(failure))
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == ("fail" if failure else "pass")
    assert (result["bf16"]["status"] == "skip") == (failure == "cuda")
    if failure:
        assert result[failure]["error"] == "RuntimeError: probe error"
