"""Offline launcher tests. No actual subprocess or GPU needed."""

import json
from contextlib import contextmanager

import pytest

from tools.bench import muse


def test_both_argv_pin_conditions(tmp_path):
    a, b = [muse.command(name, tmp_path, 43210, 4, "/vllm") for name in ("toboggan", "vllm")]
    assert a[a.index("--host") :] == b[b.index("--host") :]
    for key, expected in [
        ("--host", "127.0.0.1"),
        ("--dtype", "bfloat16"),
        ("--max-num-seqs", "4"),
        ("--max-model-len", "8192"),
    ]:
        assert a[a.index(key) + 1] == expected
    assert "--no-enable-prefix-caching" in a


@pytest.fixture
def paired(tmp_path, monkeypatch):
    def verify(model, work):
        work.mkdir()
        muse.save(work / "report.json", {"identity": {"code_sha256": "test"}})
        return 0

    monkeypatch.setattr(muse, "verify", verify)
    monkeypatch.setattr(muse.shutil, "which", lambda _: "/bin/vllm")
    monkeypatch.setattr(muse.subprocess, "check_output", lambda *a, **kw: "test-version\n")
    monkeypatch.setattr(muse, "_uuid", lambda: "test")
    monkeypatch.setattr(muse, "muse_cases", lambda path: {})
    return tmp_path / "model", tmp_path / "pair"


def test_rounds_are_alternated_and_not_merged_with_old_measurements(paired, monkeypatch):
    seen = []

    def run(name, *args):
        seen.append(name)
        return {"served": name}

    monkeypatch.setattr(muse, "run_server", run)
    monkeypatch.setattr(muse, "compare", lambda rows: {"rounds": len(rows)})
    assert muse.measure(*paired, 3, 8, "vllm") == {"rounds": 3}
    assert seen == ["toboggan", "vllm", "vllm", "toboggan", "toboggan", "vllm"]
    data = json.loads((paired[1] / "comparison.json").read_text())
    assert data["status"] == "measured" and data["rollout"] is False
    with pytest.raises(ValueError):
        muse.measure(*paired, 3, 8, "vllm")


def test_service_key_is_private_to_parent_during_local_benchmark(paired, monkeypatch):
    monkeypatch.setenv("TOBOGGAN_API_KEY", "test-secret")
    seen = []

    def version(cmd, *, env, **kwargs):
        assert "TOBOGGAN_API_KEY" not in env
        seen.append("version")
        return "test-version"

    def run(name, *args):
        assert "TOBOGGAN_API_KEY" not in args[-1]
        seen.append(name)
        return {"served": name}

    monkeypatch.setattr(muse.subprocess, "check_output", version)
    monkeypatch.setattr(muse, "run_server", run)
    monkeypatch.setattr(muse, "compare", lambda rows: {})
    muse.measure(*paired, 3, 1, "vllm")
    assert seen[0] == "version" and seen.count("toboggan") == seen.count("vllm") == 3
    assert muse.os.environ["TOBOGGAN_API_KEY"] == "test-secret"
    assert "test-secret" not in (paired[1] / "comparison.json").read_text()


def test_require_verified_model_before_any_servers(paired, monkeypatch):
    monkeypatch.setattr(muse, "verify", lambda *args: 1)
    with pytest.raises(ValueError, match="K verification"):
        muse.measure(*paired, 3, 8, "vllm")
    report = json.loads((paired[1] / "comparison.json").read_text())
    assert report["status"] == "incomplete" and not report["rounds"]


def test_monitor_and_process_close_on_replay_exception(tmp_path, monkeypatch):
    exited = []

    @contextmanager
    def process(*args):
        try:
            yield object()
        finally:
            exited.append(True)

    def fail(*args, **kwargs):
        raise RuntimeError("no stream")

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, addr):
            pass

        def getsockname(self):
            return ("", 9876)

    monkeypatch.setattr(muse.socket, "socket", FakeSocket)
    monkeypatch.setattr(muse, "_server", process)
    monkeypatch.setattr(muse, "_wait_ready", lambda *args: None)
    monkeypatch.setattr(muse, "_memory", lambda uid: 200)
    monkeypatch.setattr(muse, "replay", fail)
    with pytest.raises(RuntimeError, match="no stream"):
        muse.run_server("toboggan", tmp_path, tmp_path, {}, 1, 4, "vllm", "GPU-id", {})
    assert exited == [True]


@pytest.mark.parametrize("leader_gone,ignore_term", [(True, False), (False, True), (True, True)])
def test_reap_group_even_if_parent_finishes(leader_gone, ignore_term, monkeypatch):
    alive = True
    signals = []

    class Server:
        pid = 71234

        def poll(self):
            return 0 if leader_gone or signals else None

        def wait(self, timeout):
            assert not alive

    def killpg(pgid, sig):
        nonlocal alive
        assert pgid == Server.pid
        if not alive:
            raise ProcessLookupError
        if sig:
            signals.append(sig)
            if sig == muse.signal.SIGKILL or not ignore_term:
                alive = False

    ticks = iter(range(0, 1000, 61))
    monkeypatch.setattr(muse.os, "killpg", killpg)
    monkeypatch.setattr(muse.time, "monotonic", lambda: next(ticks))
    muse._stop_group(Server())
    assert not alive
    assert signals == [muse.signal.SIGTERM] + ([muse.signal.SIGKILL] if ignore_term else [])


def test_never_launch_next_if_workers_survive(monkeypatch):
    from types import SimpleNamespace

    ticks = iter(range(0, 1000, 61))
    monkeypatch.setattr(muse.os, "killpg", lambda *args: None)
    monkeypatch.setattr(muse.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError, match="refusing"):
        muse._stop_group(SimpleNamespace(pid=71234, poll=lambda: 0))
