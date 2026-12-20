"""離線驗證 fixture 的判定與 GPU preflight，不需要 server 或 GPU。"""

from __future__ import annotations

import json
import subprocess
import sys
from functools import partial
from unittest.mock import Mock, call

import httpx
import pytest

from tools.accept import preflight
from tools.record import recorder
from tools.record.cases import Case


def _record(monkeypatch, tmp_path, cases, responses):
    def reply(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text="# metrics")
        response = responses[request.url.path]
        if isinstance(response, Exception):
            raise response
        return response

    client = partial(httpx.Client, transport=httpx.MockTransport(reply))
    monkeypatch.setattr(recorder.httpx, "Client", client)
    monkeypatch.setattr(recorder, "build_cases", lambda *_: cases)
    monkeypatch.setattr(recorder, "read_version", lambda: {})
    summary = recorder.record("https://mock.invalid", "m", {}, tmp_path)
    assert json.loads((tmp_path / "index.json").read_text()) == summary
    assert (tmp_path / "metrics_after.txt").read_text() == "# metrics"
    return summary


def test_fixture_status_and_transport_errors_keep_evidence(monkeypatch, tmp_path):
    cases = [
        Case("ok", "/ok"),
        Case("redirect", "/redirect"),
        Case("unavailable", "/unavailable"),
        Case("bad_request", "/bad_request", expect="error", stream=True),
        Case("accepted", "/accepted", expect="error"),
        Case("crash", "/crash", expect="error"),
        Case("explore", "/explore", expect="any"),
        Case("unknown", "/unknown", expect="any"),
        Case("timeout", "/timeout"),
    ]
    responses = {
        "/ok": httpx.Response(204),
        "/redirect": httpx.Response(302),
        "/unavailable": httpx.Response(503, text="overloaded"),
        "/bad_request": httpx.Response(422, json={"error": "expected"}),
        "/accepted": httpx.Response(200),
        "/crash": httpx.Response(500),
        "/explore": httpx.Response(200),
        "/unknown": httpx.Response(404),
        "/timeout": httpx.ReadTimeout("timeout"),
    }
    summary = _record(monkeypatch, tmp_path, cases, responses)
    invalid = ["redirect", "unavailable", "accepted", "crash", "timeout"]
    assert summary["invalid"] == summary["unexpected"] == invalid
    assert set(summary["diagnostics"]) == set(invalid)
    assert "503" in summary["diagnostics"]["unavailable"]
    assert "ReadTimeout" in summary["diagnostics"]["timeout"]
    assert (
        json.loads((tmp_path / "unavailable.json").read_text())["response"]["body_text"]
        == "overloaded"
    )
    assert "ReadTimeout" in json.loads((tmp_path / "timeout.json").read_text())["error"]


_CHUNK = 'data: {"choices": [{"delta": {"content": ""}, "finish_reason": "stop"}]}\n\n'
_DONE = "data: [DONE]\n\n"


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (_CHUNK + _DONE, None),
        (_CHUNK.replace('"stop"', '"abort"') + _DONE, "finish_reason"),
        (_CHUNK.replace('""', '"a\u2028b"') + _DONE, None),
        (_CHUNK.rstrip() + "\n" + _DONE, "SSE"),
        (_CHUNK + _CHUNK + _DONE, "finish"),
        (_CHUNK + 'data: {"choices":[{"index":1,"delta":{}}]}\n\n' + _DONE, "finish"),
        (_CHUNK + 'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n' + _DONE, None),
        ((_CHUNK + _DONE).replace("\n", "\r\n"), None),
        (_CHUNK + 'data: {"usage": {}}\n\n', "DONE"),
        (_CHUNK + "data: [DON", "DONE"),
        (_CHUNK + "data: [DONE]\n", "DONE"),
        (_CHUNK + 'data: "[DONE]"\n\n', "DONE"),
        (_CHUNK + 'data: {"error": {"code": 500}}\n\n' + _DONE, "error"),
        (_CHUNK + 'event: error\ndata: {"message": "oops"}\n\n' + _DONE, "error"),
        (_CHUNK + "data: {broken\n\n" + _DONE, "JSON"),
        (_CHUNK + 'data: {"score": NaN}\n\n' + _DONE, "JSON"),
        (_CHUNK + _DONE + _CHUNK, "DONE"),
        (_CHUNK + _DONE + _DONE, "DONE"),
        (_DONE, "empty"),
    ],
)
def test_fixture_stream_checks_preserve_raw(monkeypatch, tmp_path, text, problem):
    response = httpx.Response(
        200, text=text, headers={"content-type": "text/event-stream; charset=utf-8"}
    )
    summary = _record(monkeypatch, tmp_path, [Case("stream", "/s", stream=True)], {"/s": response})
    assert summary["unexpected"] == []
    assert summary["invalid"] == (["stream"] if problem else [])
    if problem:
        assert problem in summary["diagnostics"]["stream"]
    else:
        assert summary["diagnostics"] == {}
    saved = json.loads((tmp_path / "stream.json").read_text())["response"]
    assert saved["raw"] == text
    if "{broken" in text:
        assert {"_unparsed": "{broken"} in saved["events"]


def test_fixture_only_required_success_needs_sse(monkeypatch, tmp_path):
    cases = [
        Case("stream", "/stream", stream=True),
        Case("probe", "/probe", expect="any", stream=True),
        Case("rejected", "/rejected", expect="error", stream=True),
    ]
    responses = {
        "/stream": httpx.Response(200, json={"choices": []}),
        "/probe": httpx.Response(200, json={"choices": []}),
        "/rejected": httpx.Response(
            400, text="data: error", headers={"content-type": "text/event-stream"}
        ),
    }
    summary = _record(monkeypatch, tmp_path, cases, responses)
    assert summary["invalid"] == ["stream"]
    assert "SSE" in summary["diagnostics"]["stream"]


@pytest.fixture
def gpu_mock(monkeypatch):
    smi = Mock(return_value="nvidia-smi")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "0, Mock, 1234, 1.0\n", ""))
    monkeypatch.setattr(preflight.platform, "platform", lambda: "mock")
    monkeypatch.setattr(preflight.shutil, "which", smi)
    monkeypatch.setattr(preflight.subprocess, "run", run)
    torch = Mock()
    torch.version.cuda = "12.0"
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = 1
    torch.cuda.get_device_capability.return_value = (8, 0)
    torch.ones.return_value.add.return_value.item.return_value = 2.0
    monkeypatch.setitem(sys.modules, "torch", torch)
    return smi, run, torch


@pytest.mark.parametrize(("required", "expected"), [(True, "fail"), (False, "skip")])
@pytest.mark.parametrize("failure", ["missing", "failed", "timeout", "empty", "malformed"])
def test_gpu_inventory_failure(gpu_mock, required, expected, failure):
    smi, run, torch = gpu_mock
    if failure == "missing":
        smi.return_value = None
    elif failure == "failed":
        run.return_value = subprocess.CompletedProcess([], 1, "", "driver error")
    elif failure == "timeout":
        run.side_effect = subprocess.TimeoutExpired("nvidia-smi", 60)
    else:
        run.return_value.stdout = "  \n" if failure == "empty" else "broken row"
    status, detail = preflight.check_gpu(required)
    assert status == expected
    assert detail["required"] is required
    assert detail["error"]
    torch.cuda.is_available.assert_not_called()


@pytest.mark.parametrize(("required", "expected"), [(True, "fail"), (False, "skip")])
@pytest.mark.parametrize(
    "failure",
    ["unavailable", "zero", "capability", "allocation", "compute", "readback", "wrong_result"],
)
def test_gpu_cuda_failure(gpu_mock, required, expected, failure):
    _, _, torch = gpu_mock
    if failure == "unavailable":
        torch.cuda.is_available.return_value = False
    elif failure == "zero":
        torch.cuda.device_count.return_value = 0
    elif failure == "capability":
        torch.cuda.get_device_capability.side_effect = RuntimeError("capability")
    elif failure == "allocation":
        torch.ones.side_effect = RuntimeError("allocation")
    elif failure == "compute":
        torch.ones.return_value.add.side_effect = RuntimeError("compute")
    elif failure == "readback":
        torch.ones.return_value.add.return_value.item.side_effect = RuntimeError("readback")
    else:
        torch.ones.return_value.add.return_value.item.return_value = 0
    status, detail = preflight.check_gpu(required)
    assert status == expected
    assert detail["error"]
    assert detail["torch_cuda_available"] is (failure != "unavailable")
    assert detail["gpus"][0]["index"] == 0
    if failure in {"capability", "allocation", "compute", "readback"}:
        assert failure in detail["error"]


@pytest.mark.parametrize("required", [True, False])
def test_gpu_probes_visible_cuda_ordinals_not_smi_indices(gpu_mock, required):
    _, run, torch = gpu_mock
    run.return_value.stdout = "3, Mock, 1234, 1.0\n"
    torch.cuda.device_count.return_value = 2
    torch.cuda.get_device_capability.side_effect = [(8, 0), (9, 0)]
    status, detail = preflight.check_gpu(required)
    assert status == "pass"
    assert detail["required"] is required
    assert detail["cuda_devices"] == [
        {"device": "cuda:0", "arch": "sm80", "compute_verified": True},
        {"device": "cuda:1", "arch": "sm90", "compute_verified": True},
    ]
    assert torch.ones.call_args_list == [call(1, device="cuda:0"), call(1, device="cuda:1")]
    assert torch.ones.return_value.add.call_args_list == [call(1), call(1)]
    assert torch.ones.return_value.add.return_value.item.call_count == 2
    assert "arch" not in detail["gpus"][0]


def test_gpu_second_device_failure_keeps_first_result(gpu_mock):
    _, _, torch = gpu_mock
    torch.cuda.device_count.return_value = 2
    torch.cuda.get_device_capability.side_effect = [(8, 0), RuntimeError("unsupported")]
    status, detail = preflight.check_gpu(True)
    assert status == "fail"
    assert detail["cuda_devices"][0]["compute_verified"]
    assert not detail["cuda_devices"][1]["compute_verified"]
    assert "cuda:1" in detail["error"]


@pytest.mark.parametrize("card", [None, {}, {"id": ""}, {"id": "test", "max_model_len": "broken"}])
def test_invalid_model_list_is_not_a_reference(monkeypatch, tmp_path, card):
    response = httpx.Response(200, json={"data": [card]})
    summary = _record(
        monkeypatch, tmp_path, [Case("models", "/v1/models")], {"/v1/models": response}
    )
    assert summary["invalid"] == ["models"]
