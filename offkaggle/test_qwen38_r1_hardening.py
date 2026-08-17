from __future__ import annotations

import ast
import io
from pathlib import Path
import subprocess
import threading
import time

import pytest

from offkaggle import qwen38_r1_orchestrate as orchestrate
from offkaggle import qwen38_replay_trace as replay


REPO = Path(__file__).resolve().parents[1]


def test_orchestrator_installs_cleanup_before_modal_and_uses_no_secret_args() -> None:
    source = (REPO / "offkaggle/qwen38_r1_orchestrate.py").read_text()
    tree = ast.parse(source)
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    cleanup_line = next(node.lineno for node in calls
                        if isinstance(node.func, ast.Name)
                        and node.func.id == "_install_cleanup")
    popen_line = next(node.lineno for node in calls
                      if isinstance(node.func, ast.Attribute)
                      and node.func.attr == "Popen")
    assert cleanup_line < popen_line
    assert '["modal", "app", "stop", "-y", self.app_name]' in source
    assert "pass_fds=(challenge_fd, bearer_fd)" in source
    modal_serve = source[source.index('["modal", "serve"'):source.index(
        "stdout=subprocess.PIPE")]
    for secret_name in ("challenge", "receipt_private_key", "bearer"):
        assert secret_name not in modal_serve


def test_orchestrator_cleanup_terminates_waits_stops_app_and_clears_secrets(
    monkeypatch,
) -> None:
    events: list[object] = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout):
            events.append(("wait", timeout))

    def stop_app(command, **kwargs):
        events.append(command)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    run = orchestrate._Run("one-use-app")
    run.process = Process()
    run.secrets[:] = ["secret-one", "secret-two"]
    run.cleanup()

    assert events == [
        "terminate", ("wait", 15),
        ["modal", "app", "stop", "-y", "one-use-app"],
    ]
    assert run.secrets == ["", ""]


def test_cleanup_still_stops_app_and_clears_secrets_when_reaping_fails(
    monkeypatch,
) -> None:
    events: list[object] = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

        def wait(self, timeout):
            events.append(("wait", timeout))
            raise subprocess.TimeoutExpired("modal serve", timeout)

    def stop_app(command, **kwargs):
        events.append(command)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    run = orchestrate._Run("stranded-app")
    run.process = Process()
    run.secrets[:] = ["secret-one", "secret-two"]
    run.cleanup()

    assert ["modal", "app", "stop", "-y", "stranded-app"] in events
    assert run.secrets == ["", ""]


def test_cleanup_retries_nonzero_stop_and_remains_retryable_after_exhaustion(
    monkeypatch,
) -> None:
    returncodes = [1, 1, 1, 0]
    commands: list[list[str]] = []

    def stop_app(command, **kwargs):
        commands.append(command)
        return type("Result", (), {
            "returncode": returncodes.pop(0), "stderr": "not stopped"})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    run = orchestrate._Run("retry-stop-app")
    run.secrets[:] = ["must-clear"]

    run.cleanup()
    assert run._cleaned is False
    assert run.secrets == [""]
    assert len(commands) == 3

    run.cleanup()
    assert run._cleaned is True
    assert len(commands) == 4


def test_cleanup_retries_arbitrary_stop_exception(monkeypatch) -> None:
    calls = 0

    def stop_app(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("unexpected CLI decode failure")
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    run = orchestrate._Run("exception-stop-app")
    run.secrets[:] = ["clear-me"]
    run.cleanup()

    assert calls == 2
    assert run._cleaned is True
    assert run.secrets == [""]


def test_deferred_signal_finishes_cleanup_before_exit(monkeypatch) -> None:
    monkeypatch.setattr(orchestrate.subprocess, "run", lambda *args, **kwargs: type(
        "Result", (), {"returncode": 0, "stderr": ""})())
    run = orchestrate._Run("signal-app")
    run.secrets[:] = ["clear-before-exit"]
    run._cleaning = True
    assert run.defer_signal_if_cleaning(15) is True
    run._cleaning = False

    with pytest.raises(SystemExit, match="143"):
        run.cleanup()

    assert run._cleaned is True
    assert run.secrets == [""]


def test_endpoint_reader_consumes_text_wrapper_buffered_lines(capsys) -> None:
    class Process:
        stdout = io.StringIO(
            "first line\nhttps://owner--arc3-r1-serve-dev.modal.run\n")

        def poll(self):
            return None

    run = orchestrate._Run("buffered-app")
    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)

    assert endpoint == "https://owner--arc3-r1-serve-dev.modal.run/v1"
    assert "first line" in capsys.readouterr().err


def test_endpoint_reader_redacted_drains_same_burst_after_url(monkeypatch) -> None:
    secret = "do-not-leak-this"

    class Process:
        stdout = io.StringIO(
            "https://owner--arc3-r1-serve-dev.modal.run\n"
            f"same burst {secret}\n")

        def poll(self):
            return None

    stderr = io.StringIO()
    monkeypatch.setattr(orchestrate.sys, "stderr", stderr)
    run = orchestrate._Run("burst-app")
    run.secrets[:] = [secret]
    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)
    for _ in range(100):
        if "same burst" in stderr.getvalue():
            break
        time.sleep(0.001)

    assert endpoint.endswith(".modal.run/v1")
    assert "same burst [REDACTED]" in stderr.getvalue()
    assert secret not in stderr.getvalue()


def test_late_reader_output_after_cleanup_cannot_leak_cleared_secret(
    monkeypatch,
) -> None:
    release = threading.Event()
    secret = "late-secret-value"

    class Output:
        def __init__(self):
            self.index = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.index += 1
            if self.index == 1:
                return "https://owner--arc3-r1-serve-dev.modal.run\n"
            if self.index == 2:
                release.wait(timeout=1)
                return f"buffered {secret}\n"
            raise StopIteration

    class Process:
        stdout = Output()

        def poll(self):
            return None

    stderr = io.StringIO()
    monkeypatch.setattr(orchestrate.sys, "stderr", stderr)
    monkeypatch.setattr(orchestrate.subprocess, "run", lambda *args, **kwargs: type(
        "Result", (), {"returncode": 0, "stderr": ""})())
    run = orchestrate._Run("late-log-app")
    run.secrets[:] = [secret]
    orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)
    run.cleanup()
    release.set()
    time.sleep(0.01)

    assert secret not in stderr.getvalue()
    assert run.secrets == [""]


def test_endpoint_reader_drains_later_logs_without_queue_retention(
    monkeypatch,
) -> None:
    release = threading.Event()

    class Output:
        def __init__(self):
            self.index = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.index += 1
            if self.index == 1:
                return "https://owner--arc3-r1-serve-dev.modal.run\n"
            if self.index == 2:
                release.wait(timeout=1)
                return "later remote log\n"
            raise StopIteration

    class Process:
        stdout = Output()

        def poll(self):
            return None

    stderr = io.StringIO()
    monkeypatch.setattr(orchestrate.sys, "stderr", stderr)
    endpoint = orchestrate._read_modal_endpoint(Process(), orchestrate._Run("app"),
                                                 timeout_s=1)
    release.set()
    for _ in range(100):
        if "later remote log" in stderr.getvalue():
            break
        time.sleep(0.001)

    assert endpoint.endswith(".modal.run/v1")
    assert "later remote log" in stderr.getvalue()


def test_remote_capture_has_manifest_bound_six_hour_cost_guard_and_cleanup() -> None:
    source = (REPO / "offkaggle/modal_qwen38_r1_capture.py").read_text()
    tree = ast.parse(source)
    assignments = {
        node.targets[0].id: ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    assert replay.REPLAY_HTTP_REQUEST_TIMEOUT_S == 300
    assert replay.REPLAY_TOTAL_SESSION_DEADLINE_S == 21600
    assert assignments["R1_CAPTURE_HARD_TIMEOUT_S"] == (
        "REPLAY_TOTAL_SESSION_DEADLINE_S")
    assert assignments["R1_CAPTURE_PLATFORM_TIMEOUT_S"] == (
        "R1_CAPTURE_HARD_TIMEOUT_S + 900")
    assert replay.REPLAY_TOTAL_SESSION_DEADLINE_S + 900 <= 23400
    assert "max_containers=1" in source
    assert "@modal.concurrent(max_inputs=1)" in source
    finally_block = source[source.index("    finally:"):]
    assert "server._stop_auth_proxy(proxy, proxy_thread)" in finally_block
    assert "server._terminate_transport_process(process)" in finally_block
    assert "        finally:\n            server._terminate_transport_process(process)" in source
    assert ("persistence_hook=server.hf_cache_vol.commit,\n"
            "            upstream_timeout_s=REPLAY_HTTP_REQUEST_TIMEOUT_S"
            in source)
    assert "server._start_lifetime_watchdog" not in source
