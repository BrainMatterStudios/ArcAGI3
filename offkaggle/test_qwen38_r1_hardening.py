from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.error

import pytest

from offkaggle import qwen38_r1_orchestrate as orchestrate
from offkaggle import qwen38_replay_trace as replay


REPO = Path(__file__).resolve().parents[1]
APP_ID = "ap-HASX1234567890abcdef12"
DECOY_APP_ID = "ap-DECOY1234567890abcdef1"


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
    assert "pass_fds=(challenge_fd, bearer_fd)" in source
    modal_serve = source[source.index('["modal", "serve"'):source.index(
        "stdout=subprocess.PIPE")]
    for secret_name in ("challenge", "receipt_private_key", "bearer"):
        assert secret_name not in modal_serve


def test_cleanup_attempts_app_name_fallback_when_exact_app_id_is_unknown(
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


def test_cleanup_upgrades_name_fallback_to_exact_id_between_retries(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    run = orchestrate._Run("best-effort-display-name")

    def stop_app(command, **_kwargs):
        commands.append(command)
        if len(commands) == 1:
            run.record_app_id(APP_ID)
            return type("Result", (), {
                "returncode": 1, "stderr": "name not found",
            })()
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)

    run.cleanup()

    assert commands == [
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", APP_ID],
    ]
    assert run._cleaned is True


def test_cleanup_rechecks_late_exact_id_after_successful_name_fallback(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    run = orchestrate._Run("best-effort-display-name")

    def stop_app(command, **_kwargs):
        commands.append(command)
        if len(commands) == 1:
            run.record_app_id(APP_ID)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)

    run.cleanup()

    assert commands == [
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", APP_ID],
    ]
    assert run._cleaned is True


def test_late_reader_id_invalidates_name_success_for_main_owned_cleanup(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    run = orchestrate._Run("best-effort-display-name")

    def stop_app(command, **_kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)

    run.cleanup()
    reader = threading.Thread(target=run.record_app_id, args=(APP_ID,))
    reader.start()
    reader.join(timeout=1)

    assert reader.is_alive() is False
    assert commands == [[
        "modal", "app", "stop", "-y", "best-effort-display-name",
    ]]
    assert run._cleaned is False

    run.cleanup()

    assert commands == [
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", APP_ID],
    ]
    assert run._cleaned is True


def test_cleanup_tolerates_signal_before_output_reader_thread_starts(
    monkeypatch,
) -> None:
    class Process:
        def poll(self):
            return 0

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(orchestrate.subprocess, "run", lambda *_a, **_kw: type(
        "Result", (), {"returncode": 0, "stderr": ""})())
    run = orchestrate._Run("best-effort-display-name")
    run.process = Process()
    run._output_reader = threading.Thread(target=lambda: None)

    run.cleanup()

    assert run._cleaned is True


def test_cleanup_grants_exact_attempt_after_name_retry_budget_is_spent(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    returncodes = iter((1, 1, 0, 0))
    run = orchestrate._Run("best-effort-display-name")

    def stop_app(command, **_kwargs):
        commands.append(command)
        if len(commands) == 3:
            run.record_app_id(APP_ID)
        return type("Result", (), {
            "returncode": next(returncodes), "stderr": "not stopped",
        })()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)

    run.cleanup()

    assert commands == [
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", "best-effort-display-name"],
        ["modal", "app", "stop", "-y", APP_ID],
    ]
    assert run._cleaned is True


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
            "first line\n"
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\n"
            "Created web function serve_replay => "
            "https://owner--arc3-r1-serve-dev.modal.run\n")

        def poll(self):
            return None

    run = orchestrate._Run("buffered-app")
    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)

    assert endpoint == "https://owner--arc3-r1-serve-dev.modal.run/v1"
    assert getattr(run, "app_id", None) == APP_ID
    assert "first line" in capsys.readouterr().err


def test_endpoint_reader_accepts_exact_rich_wrapped_launch_records() -> None:
    class Process:
        stdout = io.StringIO(
            "\x1b[32m✓ Initialized. View run at \x1b[0m\r\n"
            "\x1b[4mhttps://modal.com/apps/workspace/main/"
            f"{APP_ID}\x1b[0m\r\n"
            "\x1b[2m└── \x1b[0m\x1b[32m🔨 Created web function "
            "serve_replay => \x1b[0m\r\n"
            "    \x1b[35mhttps://owner--real-capture.modal\x1b[0m\r\n"
            "    \x1b[35m.run\x1b[0m\r\n")

        def poll(self):
            return None

    run = orchestrate._Run("display-name")

    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)

    assert run.app_id == APP_ID
    assert endpoint == "https://owner--real-capture.modal.run/v1"


@pytest.mark.parametrize(
    "endpoint_lines",
    [
        ["https://owner--real-capture.modal.run"],
        ["https://owner--real-cap", "ture.modal.run"],
        ["https://owner--real-capture.modal", ".run"],
    ],
)
def test_endpoint_reader_accepts_no_wrap_and_arbitrary_host_wraps(
    endpoint_lines: list[str],
) -> None:
    output = (
        "Initialized. View run at \r\n"
        "https://modal.com/apps/workspace/main/\r\n"
        f"{APP_ID}\r\n"
        "Created web function serve_replay => \r\n"
        + "".join(f"    {line}\r\n" for line in endpoint_lines)
    )

    class Process:
        stdout = io.StringIO(output)

        def poll(self):
            return None

    endpoint = orchestrate._read_modal_endpoint(
        Process(), orchestrate._Run("display-name"), timeout_s=1,
    )

    assert endpoint == "https://owner--real-capture.modal.run/v1"


def test_endpoint_reader_binds_id_and_endpoint_to_modal_launch_records() -> None:
    real_app_id = "ap-REALX1234567890abcdef1"

    class Process:
        stdout = io.StringIO(
            "remote text https://decoy--model.modal.run\n"
            f"remote text {DECOY_APP_ID}\n"
            "Initialized. View run at "
            f"https://modal.com/apps/{real_app_id}\n"
            "Created web function other => https://other--fn.modal.run\n"
            "Created web function serve_replay => "
            "https://owner--real-capture.modal.run\n")

        def poll(self):
            return None

    run = orchestrate._Run("display-name")

    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)

    assert run.app_id == real_app_id
    assert endpoint == "https://owner--real-capture.modal.run/v1"


def test_endpoint_reader_discards_exact_serve_endpoint_seen_before_app_id() -> None:
    class Process:
        stdout = io.StringIO(
            "Created web function serve_replay => "
            "https://decoy--capture.modal.run\n"
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\n"
            "Created web function serve_replay => "
            "https://owner--real-capture.modal.run\n")

        def poll(self):
            return None

    run = orchestrate._Run("display-name")

    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)

    assert run.app_id == APP_ID
    assert endpoint == "https://owner--real-capture.modal.run/v1"


@pytest.mark.parametrize(
    "poisoned_output",
    [
        (
            "UNTRUSTED REMOTE LOG: View run at "
            f"https://modal.com/apps/{APP_ID}\r\n"
            "Created web function serve_replay => "
            "https://attacker--spoof.modal.run\r\n"
        ),
        (
            f"Initialized. {DECOY_APP_ID} View run at "
            f"https://modal.com/apps/{APP_ID}\r\n"
            "Created web function serve_replay => "
            "https://attacker--spoof.modal.run\r\n"
        ),
        (
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\r\n"
            "UNTRUSTED REMOTE LOG: Created web function serve_replay => "
            "https://attacker--spoof.modal.run\r\n"
        ),
    ],
)
def test_endpoint_reader_rejects_labels_embedded_in_untrusted_log_text(
    poisoned_output: str,
) -> None:
    class Process:
        stdout = io.StringIO(poisoned_output)

        def poll(self):
            return 1

    with pytest.raises(RuntimeError, match="before publishing an endpoint"):
        orchestrate._read_modal_endpoint(
            Process(), orchestrate._Run("display-name"), timeout_s=1,
        )


@pytest.mark.parametrize(
    "poisoned_output",
    [
        (
            " " * 3000
            + "Initialized. View run at "
            + f"https://modal.com/apps/{APP_ID}\r\n"
            + "Created web function serve_replay => "
            + "https://attacker--spoof.modal.run\r\n"
        ),
        (
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\r\n"
            + " " * 3000
            + "Created web function serve_replay => "
            + "https://attacker--spoof.modal.run\r\n"
        ),
        (
            "\x1b[31m" * 500
            + "Initialized. View run at "
            + f"https://modal.com/apps/{APP_ID}\x1b[0m\r\n"
            + "Created web function serve_replay => "
            + "https://attacker--spoof.modal.run\r\n"
        ),
        (
            " " * 1000
            + "Initialized. View run at \r\n"
            + " " * 1100
            + f"https://modal.com/apps/{APP_ID}\r\n"
            + "Created web function serve_replay => "
            + "https://attacker--spoof.modal.run\r\n"
        ),
    ],
)
def test_endpoint_reader_rejects_oversized_raw_label_lines(
    poisoned_output: str,
) -> None:
    class Process:
        stdout = io.StringIO(poisoned_output)

        def poll(self):
            return 1

    with pytest.raises(RuntimeError, match="before publishing an endpoint"):
        orchestrate._read_modal_endpoint(
            Process(), orchestrate._Run("display-name"), timeout_s=1,
        )


@pytest.mark.parametrize(
    "poisoned_output",
    [
        (
            "Initialized. View run at \r\n"
            + "x" * 3000 + "\r\n"
            + f"https://modal.com/apps/workspace/main/{APP_ID}\r\n"
            + "Created web function serve_replay => "
            + "https://owner--real-capture.modal.run\r\n"
        ),
        (
            "Initialized. View run at \r\n"
            "    \r\n"
            "    \r\n"
            "    \r\n"
            "    \r\n"
            f"https://modal.com/apps/workspace/main/{APP_ID}\r\n"
            "Created web function serve_replay => "
            "https://owner--real-capture.modal.run\r\n"
        ),
        (
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\r\n"
            "Created web function serve_replay => \r\n"
            + "https://owner--" + "x" * 3000 + "\r\n"
            + "https://owner--real-capture.modal.run\r\n"
        ),
        (
            "Initialized. View run at \r\n"
            "https://modal.com/apps/workspace/main/\r\n"
            "Created web function other => https://decoy--fn.modal.run\r\n"
            f"{APP_ID}\r\n"
            "Created web function serve_replay => "
            "https://owner--real-capture.modal.run\r\n"
        ),
        (
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\r\n"
            "Created web function serve_replay => \r\n"
            "https://owner--real-\r\n"
            "Created web function other => https://decoy--fn.modal.run\r\n"
            "capture.modal.run\r\n"
        ),
        (
            "Initialized. View run at \r\n"
            "https://modal.com/apps/decoy/ap-short\r\n"
            f"https://modal.com/apps/workspace/main/{APP_ID}\r\n"
            "Created web function serve_replay => "
            "https://owner--real-capture.modal.run\r\n"
        ),
    ],
)
def test_endpoint_reader_fails_closed_on_overflow_decoys_and_interleaving(
    poisoned_output: str,
) -> None:
    class Process:
        stdout = io.StringIO(poisoned_output)

        def poll(self):
            return 1

    with pytest.raises(RuntimeError, match="before publishing an endpoint"):
        orchestrate._read_modal_endpoint(
            Process(), orchestrate._Run("display-name"), timeout_s=1,
        )


def test_run_rejects_non_modal_app_id_shape() -> None:
    run = orchestrate._Run("display-name")

    with pytest.raises(ValueError, match="invalid Modal app ID"):
        run.record_app_id("ap-short")


def test_cleanup_stops_exact_app_id_parsed_from_modal_view_run(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []

    class Process:
        stdout = io.StringIO(
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\n"
            "Created web function serve_replay => "
            "https://owner--arc3-r1-serve-dev.modal.run\n")

        def poll(self):
            return 0

    def stop_app(command, **_kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    run = orchestrate._Run("display-name-is-not-an-app-id")
    endpoint = orchestrate._read_modal_endpoint(Process(), run, timeout_s=1)
    run.cleanup()

    assert endpoint == "https://owner--arc3-r1-serve-dev.modal.run/v1"
    assert commands == [[
        "modal", "app", "stop", "-y", APP_ID,
    ]]


def test_endpoint_reader_redacted_drains_same_burst_after_url(monkeypatch) -> None:
    secret = "do-not-leak-this"

    class Process:
        stdout = io.StringIO(
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\n"
            "Created web function serve_replay => "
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
                return (
                    "Initialized. View run at "
                    f"https://modal.com/apps/{APP_ID}\n"
                )
            if self.index == 2:
                return (
                    "Created web function serve_replay => "
                    "https://owner--arc3-r1-serve-dev.modal.run\n"
                )
            if self.index == 3:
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
                return (
                    "Initialized. View run at "
                    f"https://modal.com/apps/{APP_ID}\n"
                )
            if self.index == 2:
                return (
                    "Created web function serve_replay => "
                    "https://owner--arc3-r1-serve-dev.modal.run\n"
                )
            if self.index == 3:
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


class _ReadinessResponse:
    def __init__(
        self, payload: object, *, status: int = 200,
        final_url: str = "https://capture.modal.run/v1/models",
    ) -> None:
        self.status = status
        self.body = json.dumps(payload).encode("utf-8")
        self.read_limits: list[int] = []
        self.final_url = final_url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, limit: int) -> bytes:
        self.read_limits.append(limit)
        return self.body[:limit]

    def geturl(self) -> str:
        return self.final_url


class _ReadinessClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_model_readiness_retries_transient_failures_without_auth_or_ledger(
    monkeypatch,
) -> None:
    expected = {"data": [{"id": "Qwen/Qwen3.8-27B-FP8"}]}
    ready = _ReadinessResponse(expected)
    outcomes: list[object] = [
        urllib.error.URLError("sensitive backend failure"),
        _ReadinessResponse({"data": []}, status=503),
        _ReadinessResponse("not a model response"),
        ready,
    ]
    requests: list[tuple[object, float]] = []
    clock = _ReadinessClock()

    def urlopen(request, *, timeout):
        requests.append((request, timeout))
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(orchestrate.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(orchestrate.time, "sleep", clock.sleep)
    monkeypatch.setattr(orchestrate, "_open_readiness_response", urlopen)
    process = type("Process", (), {"poll": lambda self: None})()

    orchestrate._wait_for_model_ready(
        process, "https://capture.modal.run/v1", deadline=20)

    assert len(requests) == 4
    assert all(request.full_url == "https://capture.modal.run/v1/models"
               for request, _timeout in requests)
    assert all(not request.header_items() for request, _timeout in requests)
    assert all(0 < timeout <= orchestrate._READINESS_ATTEMPT_TIMEOUT_S
               for _request, timeout in requests)
    assert ready.read_limits == [orchestrate._MAX_MODELS_RESPONSE_BYTES + 1]


def test_model_readiness_rejects_wrong_model_without_leaking_it(
    monkeypatch,
) -> None:
    wrong_model = "private/wrong-backend-model"
    response = _ReadinessResponse({"data": [{"id": wrong_model}]})
    monkeypatch.setattr(
        orchestrate, "_open_readiness_response",
        lambda *_args, **_kwargs: response)
    process = type("Process", (), {"poll": lambda self: None})()

    with pytest.raises(RuntimeError) as error:
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1", deadline=time.monotonic() + 5)

    assert wrong_model not in str(error.value)
    assert "backend" not in str(error.value).lower()


def test_model_readiness_fails_before_network_when_modal_process_exits(
    monkeypatch,
) -> None:
    calls = 0

    def forbidden_urlopen(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("network must not be attempted")

    monkeypatch.setattr(orchestrate, "_open_readiness_response", forbidden_urlopen)
    process = type("Process", (), {"poll": lambda self: 19})()

    with pytest.raises(RuntimeError, match="readiness") as error:
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1", deadline=time.monotonic() + 5)

    assert calls == 0
    assert "19" not in str(error.value)


def test_model_readiness_timeout_is_bounded_and_hides_network_error(
    monkeypatch,
) -> None:
    clock = _ReadinessClock()
    timeouts: list[float] = []

    def unavailable(_request, *, timeout):
        timeouts.append(timeout)
        clock.now += timeout
        raise urllib.error.URLError("raw private backend details")

    monkeypatch.setattr(orchestrate.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(orchestrate.time, "sleep", clock.sleep)
    monkeypatch.setattr(orchestrate, "_open_readiness_response", unavailable)
    process = type("Process", (), {"poll": lambda self: None})()

    with pytest.raises(TimeoutError) as error:
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1", deadline=7)

    assert 0 < len(timeouts) <= 2
    assert all(0 < timeout <= orchestrate._READINESS_ATTEMPT_TIMEOUT_S
               for timeout in timeouts)
    assert clock.now == 7
    assert "private" not in str(error.value)


def test_model_readiness_rechecks_deadline_and_process_after_body_read(
    monkeypatch,
) -> None:
    clock = _ReadinessClock()
    process_state = {"returncode": None}
    response = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })

    def read_after_deadline(limit: int) -> bytes:
        clock.now = 100
        process_state["returncode"] = 9
        return response.body[:limit]

    response.read = read_after_deadline
    monkeypatch.setattr(orchestrate.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(orchestrate, "_open_readiness_response",
                        lambda *_a, **_kw: response)
    process = type("Process", (), {
        "poll": lambda self: process_state["returncode"],
    })()

    with pytest.raises((RuntimeError, TimeoutError)):
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1", deadline=5)


def test_model_readiness_retries_after_attempt_wall_clock_expiry(
    monkeypatch,
) -> None:
    slow = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })
    ready = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })
    responses = iter((slow, ready))
    calls = 0

    def slow_trickle(limit: int) -> bytes:
        time.sleep(0.03)
        return slow.body[:limit]

    def open_response(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return next(responses)

    slow.read = slow_trickle
    monkeypatch.setattr(orchestrate, "_READINESS_ATTEMPT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(orchestrate, "_open_readiness_response", open_response)
    process = type("Process", (), {"poll": lambda self: None})()
    started = time.monotonic()

    orchestrate._wait_for_model_ready(
        process, "https://capture.modal.run/v1",
        deadline=time.monotonic() + 1)

    assert calls == 2
    assert time.monotonic() - started < 0.2


@pytest.mark.parametrize("late_state", ["mismatch", "redirect"])
def test_model_readiness_preserves_fatal_result_after_attempt_expiry(
    monkeypatch, late_state: str,
) -> None:
    first = _ReadinessResponse({
        "data": [{"id": "wrong/model"}],
    }, final_url=(
        "https://untrusted.invalid/v1/models"
        if late_state == "redirect"
        else "https://capture.modal.run/v1/models"
    ))
    ready = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })
    responses = iter((first, ready))
    calls = 0
    original_read = first.read
    original_geturl = first.geturl

    def slow_read(limit: int) -> bytes:
        time.sleep(0.03)
        return original_read(limit)

    def slow_geturl() -> str:
        time.sleep(0.03)
        return original_geturl()

    if late_state == "mismatch":
        first.read = slow_read
    else:
        first.geturl = slow_geturl

    def open_response(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return next(responses)

    monkeypatch.setattr(orchestrate, "_READINESS_ATTEMPT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(orchestrate, "_open_readiness_response", open_response)
    process = type("Process", (), {"poll": lambda self: None})()

    with pytest.raises(RuntimeError, match=late_state):
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1",
            deadline=time.monotonic() + 1)

    assert calls == 1


def test_model_readiness_closes_http_error_response(monkeypatch) -> None:
    stream = io.BytesIO(b"redirect response")
    error = urllib.error.HTTPError(
        "https://capture.modal.run/v1/models", 302, "redirect", {}, stream,
    )

    def raise_http_error(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(orchestrate, "_open_readiness_response", raise_http_error)
    request = orchestrate.urllib.request.Request(
        "https://capture.modal.run/v1/models", method="GET",
    )

    assert orchestrate._readiness_attempt(
        request, "https://capture.modal.run/v1/models", timeout_s=0.1,
    ) == "redirect"
    assert stream.closed is True


def test_model_readiness_stuck_attempt_does_not_accumulate_workers(
    monkeypatch,
) -> None:
    release = threading.Event()
    entered = threading.Event()
    response = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })
    calls = 0

    def stuck_read(limit: int) -> bytes:
        entered.set()
        release.wait(timeout=1)
        return response.body[:limit]

    def open_response(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return response

    response.read = stuck_read
    monkeypatch.setattr(orchestrate, "_READINESS_ATTEMPT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(orchestrate, "_open_readiness_response", open_response)
    process = type("Process", (), {"poll": lambda self: None})()
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="deadline"):
            orchestrate._wait_for_model_ready(
                process, "https://capture.modal.run/v1",
                deadline=time.monotonic() + 0.05)
        assert entered.is_set()
        assert calls == 1
    finally:
        release.set()

    assert time.monotonic() - started < 0.2


def test_model_readiness_rechecks_process_while_expired_worker_finishes(
    monkeypatch,
) -> None:
    release = threading.Event()
    process_state = {"returncode": None}
    response = _ReadinessResponse({
        "data": [{"id": "Qwen/Qwen3.8-27B-FP8"}],
    })

    def stuck_read(limit: int) -> bytes:
        process_state["returncode"] = 23
        release.wait(timeout=1)
        return response.body[:limit]

    response.read = stuck_read
    monkeypatch.setattr(orchestrate, "_READINESS_ATTEMPT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(orchestrate, "_open_readiness_response",
                        lambda *_a, **_kw: response)
    process = type("Process", (), {
        "poll": lambda self: process_state["returncode"],
    })()
    try:
        with pytest.raises(RuntimeError, match="readiness"):
            orchestrate._wait_for_model_ready(
                process, "https://capture.modal.run/v1",
                deadline=time.monotonic() + 1)
    finally:
        release.set()


def test_model_readiness_rejects_redirected_response(monkeypatch) -> None:
    response = _ReadinessResponse(
        {"data": [{"id": "Qwen/Qwen3.8-27B-FP8"}]},
        final_url="https://untrusted.invalid/v1/models")
    monkeypatch.setattr(orchestrate, "_open_readiness_response",
                        lambda *_a, **_kw: response)
    process = type("Process", (), {"poll": lambda self: None})()

    with pytest.raises(RuntimeError, match="redirect"):
        orchestrate._wait_for_model_ready(
            process, "https://capture.modal.run/v1",
            deadline=time.monotonic() + 1)


def test_model_readiness_rejects_duplicate_json_keys(monkeypatch) -> None:
    response = _ReadinessResponse({})
    response.body = (
        b'{"data":[{"id":"wrong","id":"Qwen/Qwen3.8-27B-FP8"}]}'
    )
    monkeypatch.setattr(orchestrate, "_open_readiness_response",
                        lambda *_a, **_kw: response)
    process = type("Process", (), {"poll": lambda self: None})()

    assert orchestrate._model_response_state(response.body) == "retry"


def test_readiness_precedes_bundle_and_replay_with_one_startup_budget() -> None:
    source = (REPO / "offkaggle/qwen38_r1_orchestrate.py").read_text()
    tree = ast.parse(source)
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    readiness_line = next(node.lineno for node in calls
                          if isinstance(node.func, ast.Name)
                          and node.func.id == "_wait_for_model_ready")
    prepare_line = next(node.lineno for node in calls
                        if isinstance(node.func, ast.Name)
                        and node.func.id == "prepare_capture_bundle_v1")
    replay_line = next(node.lineno for node in calls
                       if isinstance(node.func, ast.Attribute)
                       and node.func.attr == "run")

    assert readiness_line < prepare_line < replay_line
    assert "startup_deadline = time.monotonic() + _STARTUP_BUDGET_S" in source
    assert "deadline=startup_deadline" in source


def test_readiness_failure_cleans_up_without_preparing_replay(
    monkeypatch, tmp_path,
) -> None:
    events: list[object] = []

    class Process:
        stdout = io.StringIO(
            f"Initialized. View run at https://modal.com/apps/{APP_ID}\n"
            "Created web function serve_replay => https://capture.modal.run\n")

        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout):
            events.append(("wait", timeout))

    monkeypatch.setattr(orchestrate, "_install_cleanup", lambda _run: None)
    monkeypatch.setattr(orchestrate.subprocess, "Popen", lambda *_a, **_kw: Process())
    monkeypatch.setattr(
        orchestrate, "_wait_for_model_ready",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("not ready")))
    monkeypatch.setattr(
        orchestrate, "prepare_capture_bundle_v1",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("replay preparation must not happen")))

    def stop_app(command, **_kwargs):
        events.append(command)
        return type("Result", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(orchestrate.subprocess, "run", stop_app)
    output_dir = tmp_path / "capture"

    with pytest.raises(TimeoutError, match="not ready"):
        orchestrate.main(["--output-dir", str(output_dir)])

    assert events == [
        "terminate", ("wait", 15),
        ["modal", "app", "stop", "-y", APP_ID],
    ]
    assert not output_dir.exists()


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
