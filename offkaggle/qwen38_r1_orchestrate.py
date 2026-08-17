"""Fail-closed one-command orchestration for the Qwen3.8 R1 replay."""
from __future__ import annotations

import argparse
import atexit
import json
import os
from pathlib import Path
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from offkaggle.qwen38_r1_capture import prepare_capture_bundle_v1


_APP_ID_TEXT = r"ap-[a-zA-Z0-9]{22}"
_APP_ID = re.compile(_APP_ID_TEXT)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_VIEW_RUN_LABEL = re.compile(
    r"^\s*(?:[✓✔]\s*)?Initialized\.\s+View run at(?=\s|$)"
)
_CREATED_WEB_FUNCTION_LABEL = re.compile(
    r"^\s*(?:(?:├──|└──)\s*)?(?:🔨\s*)?Created web function\s+"
    r"(?P<function>[a-zA-Z0-9_.-]+)\s*=>"
)
_VIEW_RUN_URL = re.compile(
    rf"https://modal\.com/apps/(?:[a-zA-Z0-9._~-]+/)*"
    rf"(?P<app_id>{_APP_ID_TEXT})/?"
)
_SERVE_REPLAY_URL = re.compile(
    r"(?P<endpoint>https://[a-zA-Z0-9-]+\.modal\.run)"
)
_VIEW_RUN_URL_PREFIX = "https://modal.com/apps/"
_SERVE_REPLAY_URL_PREFIX = "https://"
_MAX_LAUNCH_RECORD_LINES = 4
_MAX_LAUNCH_RECORD_CHARS = 2048
_EXPECTED_MODEL_ID = "Qwen/Qwen3.8-27B-FP8"
_STARTUP_BUDGET_S = 45 * 60
_READINESS_ATTEMPT_TIMEOUT_S = 5.0
_READINESS_POLL_INTERVAL_S = 2.0
_READINESS_WORKER_POLL_S = 0.05
_MAX_MODELS_RESPONSE_BYTES = 64 * 1024


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_READINESS_OPENER = urllib.request.build_opener(_RejectRedirects())


class _ReadinessAttemptExpired(TimeoutError):
    def __init__(
        self, worker: threading.Thread, outcomes: queue.Queue[str],
    ) -> None:
        super().__init__("model readiness attempt expired")
        self.worker = worker
        self.outcomes = outcomes


def _write_pipe(value: str) -> int:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, value.encode("ascii"))
    finally:
        os.close(write_fd)
    return read_fd


class _Run:
    def __init__(self, app_name: str) -> None:
        self.app_name = app_name
        self.app_id: str | None = None
        self.process: subprocess.Popen[str] | None = None
        self._cleaned = False
        self._cleaning = False
        self._stopped_target: str | None = None
        self._pending_signal: int | None = None
        self._lock = threading.RLock()
        self._output_reader: threading.Thread | None = None
        self._secret_lock = threading.Lock()
        self._redaction_closed = False
        self.secrets: list[str] = []

    def record_app_id(self, app_id: str) -> None:
        if _APP_ID.fullmatch(app_id) is None:
            raise ValueError("invalid Modal app ID")
        with self._lock:
            if self.app_id is None:
                self.app_id = app_id
            elif self.app_id != app_id:
                raise RuntimeError("conflicting Modal app IDs")
            if self._stopped_target not in {None, app_id}:
                self._cleaned = False

    def redact(self, text: str) -> str:
        with self._secret_lock:
            if self._redaction_closed:
                return ""
            for secret in self.secrets:
                if secret:
                    text = text.replace(secret, "[REDACTED]")
            return text

    def defer_signal_if_cleaning(self, signum: int) -> bool:
        with self._lock:
            if not self._cleaning:
                return False
            self._pending_signal = signum
            return True

    def cleanup(self) -> None:
        with self._lock:
            if self._cleaned or self._cleaning:
                return
            self._cleaning = True
        remote_stopped = False
        exact_attempts = 0
        try:
            process = self.process
            if process is not None:
                try:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            pass
                except (OSError, subprocess.SubprocessError):
                    pass
                with self._lock:
                    output_reader = self._output_reader
                if (output_reader is not None
                        and output_reader is not threading.current_thread()):
                    try:
                        output_reader.join(timeout=15)
                    except RuntimeError:
                        # A signal can enter cleanup after the reader is
                        # registered but immediately before Thread.start().
                        pass
        finally:
            try:
                name_attempts = 0
                while True:
                    with self._lock:
                        current_app_id = self.app_id
                    if current_app_id is None:
                        if name_attempts >= 3:
                            break
                        name_attempts += 1
                        stop_target = self.app_name
                    else:
                        if exact_attempts >= 3:
                            break
                        exact_attempts += 1
                        stop_target = current_app_id
                    try:
                        stopped = subprocess.run(
                            ["modal", "app", "stop", "-y", stop_target],
                            text=True, capture_output=True, check=False, timeout=30)
                    except Exception:  # noqa: BLE001 - cleanup must keep retrying
                        continue
                    with self._lock:
                        current_app_id = self.app_id
                        target_superseded = (
                            current_app_id is not None
                            and stop_target != current_app_id
                        )
                        if stopped.returncode == 0 and not target_superseded:
                            self._stopped_target = stop_target
                            self._cleaned = True
                            remote_stopped = True
                            break
                    if stopped.returncode != 0:
                        sys.stderr.write(self.redact(stopped.stderr))
            finally:
                with self._secret_lock:
                    for index in range(len(self.secrets)):
                        self.secrets[index] = ""
                    self._redaction_closed = True
                with self._lock:
                    rerun_for_exact_id = (
                        self.app_id is not None
                        and exact_attempts == 0
                        and self._stopped_target != self.app_id
                    )
                    if not remote_stopped or rerun_for_exact_id:
                        self._cleaned = False
                    self._cleaning = False
                    pending_signal = self._pending_signal
                    self._pending_signal = None
                if rerun_for_exact_id:
                    self.cleanup()
                if pending_signal is not None:
                    raise SystemExit(128 + pending_signal)


class _ModalLaunchRecordParser:
    """Parse only tightly bounded, explicitly labelled Modal launch records."""

    def __init__(self, run: _Run) -> None:
        self._run = run
        self._kind: str | None = None
        self._value = ""
        self._lines = 0
        self._raw_chars = 0

    def _reset(self) -> None:
        self._kind = None
        self._value = ""
        self._lines = 0
        self._raw_chars = 0

    @staticmethod
    def _has_viable_prefix(value: str, fixed_prefix: str) -> bool:
        if len(value) < len(fixed_prefix):
            return fixed_prefix.startswith(value)
        return value.startswith(fixed_prefix)

    def _consume_fragment(
        self, fragment: str, *, raw_chars: int,
    ) -> str | None:
        if self._kind is None:
            return None
        self._lines += 1
        self._raw_chars += raw_chars
        if (self._lines > _MAX_LAUNCH_RECORD_LINES
                or self._raw_chars > _MAX_LAUNCH_RECORD_CHARS):
            self._reset()
            return None

        self._value += re.sub(r"\s+", "", fragment)
        if self._kind == "view":
            if not self._has_viable_prefix(
                self._value, _VIEW_RUN_URL_PREFIX,
            ):
                self._reset()
                return None
            match = _VIEW_RUN_URL.fullmatch(self._value)
            if match is not None:
                self._run.record_app_id(match.group("app_id"))
                self._reset()
            return None

        if not self._has_viable_prefix(
            self._value, _SERVE_REPLAY_URL_PREFIX,
        ):
            self._reset()
            return None
        match = _SERVE_REPLAY_URL.fullmatch(self._value)
        if match is None:
            return None
        endpoint = match.group("endpoint") + "/v1"
        self._reset()
        return endpoint

    def feed(self, raw_line: str) -> str | None:
        raw_chars = len(raw_line)
        if raw_chars > _MAX_LAUNCH_RECORD_CHARS:
            self._reset()
            return None
        line = _ANSI_ESCAPE.sub("", raw_line).rstrip("\r\n")
        labels: list[tuple[int, int, str]] = []
        view_match = _VIEW_RUN_LABEL.match(line)
        if view_match is not None:
            labels.append((
                view_match.start(),
                view_match.end(),
                "view",
            ))
        for match in _CREATED_WEB_FUNCTION_LABEL.finditer(line):
            kind = (
                "endpoint"
                if match.group("function") == "serve_replay"
                else "competing"
            )
            labels.append((match.start(), match.end(), kind))

        # More than one semantic label in a physical record is ambiguous.
        if len(labels) > 1:
            self._reset()
            return None
        if labels:
            _start, end, kind = labels[0]
            self._reset()
            if kind == "competing":
                return None
            if kind == "endpoint" and self._run.app_id is None:
                return None
            self._kind = kind
            return self._consume_fragment(line[end:], raw_chars=raw_chars)
        return self._consume_fragment(line, raw_chars=raw_chars)


def _install_cleanup(run: _Run) -> None:
    atexit.register(run.cleanup)

    def stop(_signum, _frame) -> None:
        if run.defer_signal_if_cleaning(_signum):
            return
        run.cleanup()
        raise SystemExit(128 + _signum)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def _read_modal_endpoint(
    process: subprocess.Popen[str], run: _Run, *, timeout_s: float,
) -> str:
    if process.stdout is None:
        raise RuntimeError("modal serve output is unavailable")
    endpoints: queue.Queue[str | None] = queue.Queue(maxsize=1)

    def read_lines() -> None:
        endpoint_sent = False
        endpoint: str | None = None
        launch_records = _ModalLaunchRecordParser(run)
        try:
            for line in process.stdout:
                sys.stderr.write(run.redact(line))
                parsed_endpoint = launch_records.feed(line)
                if endpoint is None and parsed_endpoint is not None:
                    endpoint = parsed_endpoint
                if run.app_id is not None and endpoint is not None and not endpoint_sent:
                    endpoints.put(endpoint)
                    endpoint_sent = True
        finally:
            if not endpoint_sent:
                endpoints.put(None)

    output_reader = threading.Thread(target=read_lines, daemon=True)
    with run._lock:
        run._output_reader = output_reader
    output_reader.start()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            endpoint = endpoints.get(
                timeout=min(1.0, deadline - time.monotonic()))
        except queue.Empty:
            if process.poll() is not None:
                raise RuntimeError(
                    "modal serve exited before publishing an endpoint")
            continue
        if endpoint is None:
            raise RuntimeError("modal serve exited before publishing an endpoint")
        return endpoint
    raise TimeoutError("modal serve did not publish an endpoint")


def _model_response_state(body: bytes) -> str:
    """Return ready, retry, or mismatch without exposing response contents."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON member")
            result[key] = value
        return result

    try:
        payload = json.loads(
            body.decode("utf-8"),
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError()),
            object_pairs_hook=unique_object,
        )
    except (UnicodeError, ValueError):
        return "retry"
    if not isinstance(payload, dict):
        return "retry"
    models = payload.get("data")
    if not isinstance(models, list) or not models:
        return "retry"
    if len(models) != 1:
        return "mismatch"
    model = models[0]
    if not isinstance(model, dict) or not isinstance(model.get("id"), str):
        return "retry"
    return "ready" if model["id"] == _EXPECTED_MODEL_ID else "mismatch"


def _open_readiness_response(request, *, timeout: float):
    return _READINESS_OPENER.open(request, timeout=timeout)


def _readiness_attempt(
    request: urllib.request.Request, models_url: str, *, timeout_s: float,
) -> str:
    """Run one complete network attempt under a hard caller-side wall clock."""
    outcomes: queue.Queue[str] = queue.Queue(maxsize=1)
    response_lock = threading.Lock()
    active_response: list[object | None] = [None]

    def fetch() -> None:
        state = "retry"
        try:
            response = _open_readiness_response(request, timeout=timeout_s)
            with response_lock:
                active_response[0] = response
            try:
                with response:
                    if response.geturl() != models_url:
                        state = "redirect"
                    elif response.status == 200:
                        body = response.read(_MAX_MODELS_RESPONSE_BYTES + 1)
                        if len(body) <= _MAX_MODELS_RESPONSE_BYTES:
                            state = _model_response_state(body)
            finally:
                with response_lock:
                    if active_response[0] is response:
                        active_response[0] = None
        except urllib.error.HTTPError as error:
            try:
                if 300 <= error.code < 400:
                    state = "redirect"
            finally:
                try:
                    error.close()
                except Exception:  # noqa: BLE001 - retain readiness state
                    pass
        except Exception:  # noqa: BLE001 - network failures are retryable
            pass
        outcomes.put_nowait(state)

    worker = threading.Thread(target=fetch, daemon=True)
    worker.start()
    try:
        return outcomes.get(timeout=timeout_s)
    except queue.Empty:
        with response_lock:
            response = active_response[0]
        close = getattr(response, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 - cleanup must not mask timeout
                pass
        raise _ReadinessAttemptExpired(worker, outcomes) from None


def _wait_for_model_ready(
    process: subprocess.Popen[str], endpoint: str, *, deadline: float,
) -> None:
    """Wait for the exact served model without authenticating or binding replay."""
    models_url = endpoint.rstrip("/") + "/models"
    request = urllib.request.Request(models_url, method="GET")
    while True:
        if process.poll() is not None:
            raise RuntimeError("modal serve exited during model readiness")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("model readiness deadline expired")

        attempt_timeout = min(_READINESS_ATTEMPT_TIMEOUT_S, remaining)
        try:
            state = _readiness_attempt(
                request, models_url, timeout_s=attempt_timeout)
        except _ReadinessAttemptExpired as error:
            # Never start another attempt while the previous worker can still
            # own a response. A responsive timeout is retryable, while a truly
            # stuck operation consumes only the existing global startup budget.
            while error.worker.is_alive():
                if process.poll() is not None:
                    raise RuntimeError(
                        "modal serve exited during model readiness")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "model readiness deadline expired") from None
                error.worker.join(timeout=min(
                    _READINESS_WORKER_POLL_S, remaining))
            try:
                late_state = error.outcomes.get_nowait()
            except queue.Empty:
                late_state = "retry"
            if late_state == "mismatch":
                raise RuntimeError("model readiness identity mismatch")
            if late_state == "redirect":
                raise RuntimeError("model readiness redirect rejected")
            continue

        if process.poll() is not None:
            raise RuntimeError("modal serve exited during model readiness")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("model readiness deadline expired")
        if state == "ready":
            return
        if state == "mismatch":
            raise RuntimeError("model readiness identity mismatch")
        if state == "redirect":
            raise RuntimeError("model readiness redirect rejected")
        time.sleep(min(_READINESS_POLL_INTERVAL_S, remaining))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one signed Qwen3.8 R1 capture")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    app_name = f"arc3-qwen38-r1-{secrets.token_hex(8)}"
    run = _Run(app_name)
    _install_cleanup(run)  # Must precede the first process that owns remote state.

    challenge = secrets.token_hex(32)
    receipt_private_key = secrets.token_hex(32)
    bearer = secrets.token_hex(32)
    run.secrets[:] = [challenge, receipt_private_key, bearer]
    modal_env = dict(os.environ)
    modal_env.update({
        "ARC3_REPLAY_RECEIPT_PRIVATE_KEY": receipt_private_key,
        "ARC3_R1_BEARER_TOKEN": bearer,
    })
    try:
        startup_deadline = time.monotonic() + _STARTUP_BUDGET_S
        run.process = subprocess.Popen(
            ["modal", "serve", "-n", app_name,
             "offkaggle/modal_qwen38_r1_capture.py"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1, env=modal_env,
        )
        modal_env.clear()
        endpoint = _read_modal_endpoint(
            run.process, run,
            timeout_s=max(0.0, startup_deadline - time.monotonic()),
        )
        _wait_for_model_ready(
            run.process, endpoint, deadline=startup_deadline)

        bundle = args.output_dir / "bundle"
        trace = args.output_dir / "trace"
        args.output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        anchor = prepare_capture_bundle_v1(
            bundle, endpoint=endpoint, run_challenge=challenge,
            receipt_private_key=receipt_private_key)
        challenge_fd = _write_pipe(challenge)
        bearer_fd = _write_pipe(bearer)
        try:
            completed = subprocess.run(
                [
                    sys.executable, "-m", "offkaggle.qwen38_replay_trace",
                    "--capture-all", "--manifest", str(bundle / "replay-manifest.json"),
                    "--expected-manifest-sha256", anchor["manifest_sha256"],
                    "--corpus", str(bundle / "corpus.json"),
                    "--public-synthetic-authority",
                    str(bundle / "public-synthetic-authority.json"),
                    "--trace-dir", str(trace), "--endpoint", endpoint,
                    "--run-challenge-fd", str(challenge_fd),
                    "--bearer-token-fd", str(bearer_fd),
                ],
                pass_fds=(challenge_fd, bearer_fd), text=True,
                capture_output=True, check=False,
            )
        finally:
            os.close(challenge_fd)
            os.close(bearer_fd)
        sys.stderr.write(run.redact(completed.stderr))
        if completed.returncode != 0:
            raise RuntimeError("signed replay capture failed")
        result = json.loads(completed.stdout)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0
    finally:
        challenge = receipt_private_key = bearer = ""
        modal_env.clear()
        run.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
