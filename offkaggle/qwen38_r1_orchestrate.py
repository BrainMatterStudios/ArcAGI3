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

from offkaggle.qwen38_r1_capture import prepare_capture_bundle_v1


_URL = re.compile(r"https://[a-zA-Z0-9-]+(?:--[a-zA-Z0-9-]+)?\.modal\.run")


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
        self.process: subprocess.Popen[str] | None = None
        self._cleaned = False
        self._lock = threading.Lock()
        self.secrets: list[str] = []

    def redact(self, text: str) -> str:
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return text

    def cleanup(self) -> None:
        with self._lock:
            if self._cleaned:
                return
            self._cleaned = True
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
        finally:
            try:
                stopped = subprocess.run(
                    ["modal", "app", "stop", "-y", self.app_name],
                    text=True, capture_output=True, check=False, timeout=30)
                if stopped.returncode not in {0, 1}:
                    sys.stderr.write(self.redact(stopped.stderr))
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                for index in range(len(self.secrets)):
                    self.secrets[index] = ""


def _install_cleanup(run: _Run) -> None:
    atexit.register(run.cleanup)

    def stop(_signum, _frame) -> None:
        run.cleanup()
        raise SystemExit(128 + _signum)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def _read_modal_endpoint(
    process: subprocess.Popen[str], run: _Run, *, timeout_s: float,
) -> str:
    if process.stdout is None:
        raise RuntimeError("modal serve output is unavailable")
    lines: queue.Queue[str | None] = queue.Queue()
    endpoint_found = threading.Event()

    def read_lines() -> None:
        try:
            for line in process.stdout:
                if endpoint_found.is_set():
                    sys.stderr.write(run.redact(line))
                else:
                    lines.put(line)
        finally:
            if not endpoint_found.is_set():
                lines.put(None)

    threading.Thread(target=read_lines, daemon=True).start()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            line = lines.get(timeout=min(1.0, deadline - time.monotonic()))
        except queue.Empty:
            if process.poll() is not None:
                raise RuntimeError(
                    "modal serve exited before publishing an endpoint")
            continue
        if line is None:
            raise RuntimeError("modal serve exited before publishing an endpoint")
        sys.stderr.write(run.redact(line))
        match = _URL.search(line)
        if match is not None:
            endpoint_found.set()
            return match.group(0).rstrip("/") + "/v1"
    raise TimeoutError("modal serve did not publish an endpoint")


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
        run.process = subprocess.Popen(
            ["modal", "serve", "-n", app_name,
             "offkaggle/modal_qwen38_r1_capture.py"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1, env=modal_env,
        )
        modal_env.clear()
        endpoint = _read_modal_endpoint(run.process, run, timeout_s=45 * 60)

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
