"""M4-B 的定位實驗。CPU 驗證控制組與錯誤處理，實際分歧依硬體重播。"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from engine.loader.safetensors import load_qwen3_8
from tools import batch_drift as drift


def test_tied_winner_and_first_change():
    solo = drift._scores(torch.tensor([0.5, 0.7, 0.6]))
    tied = drift._scores(torch.tensor([0.7, 0.7, 0.6]))
    assert tied[0][0] == 0 and tied[1][0] == 1
    assert drift._difference([solo], [solo]) is None
    assert drift._difference([solo, solo, tied], [solo, tied, solo]) == {
        "step": 2,
        "solo": solo,
        "mixed": tied,
    }
    with pytest.raises(ValueError):
        drift._difference([solo], [])


def test_sizes():
    assert drift._lengths(5, [2, 3]) == [2, 3]
    assert drift._lengths(20, [2, 3]) == [8, 12]
    assert drift._lengths(2, [2, 3]) == [1, 1]
    with pytest.raises(ValueError):
        drift._lengths(7, [2, 3])


def test_tiny_end_to_end(tiny_qwen3_8):
    model, _ = load_qwen3_8(tiny_qwen3_8, torch.float32)
    report = drift.diagnose(model, {"short": [7], "long": [8, 9, 10, 11]}, 3)
    assert report["lengths"] == {"short": 1, "long": 4}
    assert set(report["differences"]) == {"batch", "linear", "norm", "both", "all_steps"}
    assert all(not errors for errors in report["differences"].values())
    with pytest.raises(ValueError):
        drift.diagnose(model, {"short": [1]}, 2)


@pytest.mark.parametrize(
    ("mode", "expected"), [("batch", 3), ("linear", 2), ("norm", 1), ("both", 2)]
)
def test_counterfactual_replays_same_input_and_restores(mode, expected, monkeypatch):
    seqs = [object(), object()]
    labels = {id(seq): key for seq, key in zip(seqs, ["a", "b"], strict=True)}
    trace = {"a": {}, "b": {}}
    w = torch.ones(1, 1)
    x = torch.tensor([[1.0], [2.0], [3.0]])
    rows = []

    def linear(t, weight):
        rows.append(t.size(0))
        return t + t.size(0)

    def forward(batch, cache):
        y = F.linear(x, w)
        assert y[:, 0].tolist() == ([2, 4, 5] if mode in ("linear", "both") else [4, 5, 6])
        raise RuntimeError("abort")

    monkeypatch.setattr(F, "linear", linear)
    model = SimpleNamespace(
        forward=forward,
        named_parameters=lambda: [("projection.weight", w)],
        K=SimpleNamespace(rms_norm=object(), rms_norm_gated=object()),
    )
    original = model.K.rms_norm
    batch = SimpleNamespace(is_prefill=True, seqs=seqs, cu_seqlens=torch.tensor([0, 1, 3]))
    with pytest.raises(RuntimeError, match="abort"), drift._controls(model, mode, labels, trace):
        model.forward(batch, None)
    assert F.linear is linear and model.K.rms_norm is original and model.forward is forward
    assert len(rows) == expected
    if mode == "batch":
        assert trace["a"]["linear"]["max_abs"] == 2
        assert trace["b"]["linear"]["changed"] == 2
