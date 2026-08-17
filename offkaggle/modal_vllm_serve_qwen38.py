# =============================================================================
# CANDIDATE-ARM VARIANT (2026-08-15): Qwen/Qwen3.8-27B-FP8 on the otherwise
# byte-identical scored serving stack (vllm 0.19.0 / torch 2.10.0 / flashinfer
# 0.6.6, same flags). App "arc3-vllm38", shared cache volume. This file is NOT
# pinned by test_offkaggle.py — modal_vllm_serve.py remains the scored-config
# source of truth. Purpose: (1) empirical serve-compat check of the qwen3_5
# hybrid retrain under our pinned wheelhouse; (2) A/B waves vs the 3.6 arm.
# =============================================================================
# Off-Kaggle certification rig — exact-fidelity vLLM server on Modal.
#
# Replicates the SCORED eval serving config byte-for-byte on the semantic
# surface. Source of truth: `git show HEAD:scratchpad/taaf_scored_ref/
# setup_commands.json` (the scored kernel's setup command). Every constant
# below that mirrors that blob is pinned by offkaggle/test_offkaggle.py, which
# parses the git blob and diffs it against this module — drift fails the test.
#
# What the scored config does (and this file reproduces):
#   * model: local HF snapshot of vrfai/Qwen3.6-27B-FP8, served under the
#     alias 'vrfai/Qwen3.6-27B-FP8' (Kaggle mirror dataset:
#     driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot). HF repo id VERIFIED LIVE
#     2026-08-10: GET https://huggingface.co/api/models/vrfai/Qwen3.6-27B-FP8
#     -> 200, public, fp8/w8a8 compressed-tensors, base Qwen/Qwen3.6-27B.
#   * pins: vllm==0.19.0 torch==2.10.0 flashinfer==0.6.6 (the wheelhouse
#     STAMP_TEXT). PyPI ships flashinfer as 'flashinfer-python'.
#   * serve flags: --enable-auto-tool-choice --tool-call-parser qwen3_coder
#     --generation-config vllm --enable-prefix-caching
#     --default-chat-template-kwargs '{"preserve_thinking": true}'
#     --reasoning-parser qwen3 --max-model-len 65536 --tensor-parallel-size 1
#   * entrypoint: python -m vllm.entrypoints.openai.api_server (NOT `vllm
#     serve` — same module the scored kernel launches).
#
# Auth: a bearer token from the Modal secret 'arc3-vllm-token' guards the
# endpoint via a tiny stdlib reverse proxy in front of vLLM. Create it once:
#     modal secret create arc3-vllm-token TOKEN=<random>
# GET /v1/models and GET /health are DELIBERATELY exempt from auth:
# pc_driver._pc_serving_probe (submission/_ab_patch_closure/pc_driver.py:288)
# hits /models with a bare urllib request carrying NO Authorization header,
# and that file must stay byte-identical to the rig. Everything else
# (chat/completions included) requires `Authorization: Bearer <TOKEN>` — which
# the duck harness sends natively when LOCAL_ANALYZER_API_KEY is set
# (tool_agent.py:959-973 -> openai_compat.build_headers).
#
# Cost guards: scale-to-zero after IDLE_TIMEOUT_S with no requests (Modal
# scaledown_window), plus an in-container hard lifetime cap MAX_LIFETIME_S
# enforced by a watchdog thread (Modal has no per-container lifetime knob for
# web servers; the watchdog exits the process, Modal cold-starts on the next
# request). max_containers=1 so a burst can never spin up a second H100.
#
# Deploy / run (requires `pip install modal` + `modal setup`; see README.md):
#     modal run    offkaggle/modal_vllm_serve.py::warm    # CPU-only snapshot warm
#     modal deploy offkaggle/modal_vllm_serve.py          # prints the web URL
#     modal run    offkaggle/modal_vllm_serve.py::smoke --url https://...
# =============================================================================
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import hmac
import importlib.metadata
import json
import os
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

try:
    from qwen38_replay_receipt import (
        canonical_bytes as _receipt_canonical_bytes,
        decode_header_document as _decode_receipt_header,
        encode_header_document as _encode_receipt_header,
        public_key_v1_from_private_hex as _receipt_public_key,
        sign_document_v1 as _sign_receipt_document,
        verify_document_v1 as _verify_receipt_document,
    )
except ModuleNotFoundError:
    from offkaggle.qwen38_replay_receipt import (
        canonical_bytes as _receipt_canonical_bytes,
        decode_header_document as _decode_receipt_header,
        encode_header_document as _encode_receipt_header,
        public_key_v1_from_private_hex as _receipt_public_key,
        sign_document_v1 as _sign_receipt_document,
        verify_document_v1 as _verify_receipt_document,
    )

try:  # modal is only needed to deploy/run; test_offkaggle.py imports this
    import modal  # noqa: F401  # module on a host without the modal client.
except ModuleNotFoundError:  # pragma: no cover - exercised on bare hosts
    modal = None

APP_NAME = "arc3-vllm38"
VOLUME_NAME = "arc3-hf-cache"
SECRET_NAME = "arc3-vllm-token"  # modal secret create arc3-vllm-token TOKEN=<random>

# --- GPU CHOICE -------------------------------------------------------------
# The scored eval runs on a Kaggle RTX Pro 6000 (Blackwell, 96 GB, native FP8
# tensor cores). The model is FP8 W8A8 compressed-tensors, so the replica GPU
# MUST have hardware FP8 or vLLM falls back to different kernels and the
# numerics drift. On Modal the cheapest GPU with native FP8 and enough memory
# is the H100 (Hopper, 80 GB): A100 is Ampere (NO FP8 units), L40S is Ada with
# FP8 but only 48 GB (~30 GB weights + 65536-ctx KV for 28 clones does not
# fit), H200/B200 cost more for no fidelity gain. Known residual gap, noted in
# the pre-registration: 80 GB vs 96 GB means a smaller KV cache (more
# preemption under load) and SM90-vs-SM120 kernel selection — throughput and
# bitwise numerics are NOT identical, the serving semantics are.
GPU_KIND = "H100"
N_GPU = 1

# --- the scored serving contract (test-pinned against the HEAD blob) --------
VLLM_VERSION = "0.19.0"
TORCH_VERSION = "2.10.0"
FLASHINFER_VERSION = "0.6.6"
HF_MODEL_REPO = "Qwen/Qwen3.8-27B-FP8"
HF_MODEL_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
SERVED_MODEL_NAME = "Qwen/Qwen3.8-27B-FP8"
VLLM_MAX_MODEL_LEN = 65536
VLLM_TENSOR_PARALLEL_SIZE = 1
# The exact non-plumbing serve flags from the scored setup command, in the
# scored order. Host/port/model-path are plumbing and differ; these are the
# semantics.
VLLM_EVAL_FLAGS = [
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen3_coder",
    "--generation-config", "vllm",
    "--enable-prefix-caching",
    "--default-chat-template-kwargs", '{"preserve_thinking": true}',
    "--reasoning-parser", "qwen3",
    "--max-model-len", str(VLLM_MAX_MODEL_LEN),
]

# --- plumbing ---------------------------------------------------------------
VLLM_HOST = "127.0.0.1"   # vLLM binds loopback; only the auth proxy is public
VLLM_PORT = 8000
PROXY_PORT = 8080          # the port Modal exposes
CACHE_DIR = "/cache"       # the modal.Volume mount (HF snapshot ~30 GB)
STARTUP_TIMEOUT_S = 45 * 60   # cold start = 30 GB download + FP8 load
VLLM_READY_TIMEOUT_S = 40 * 60
PROXY_UPSTREAM_TIMEOUT_S = 3600  # per-request read timeout proxy -> vLLM
_REPLAY_PROCESS_ID = secrets.token_hex(32)  # changes on every container process

# Task 7 is a one-shot remote function, never a web endpoint.  Its outer
# platform cap includes startup; its shorter internal deadline reserves time
# for forced child-process cleanup before Modal tears the container down.
TRANSPORT_GATE_FUNCTION_TIMEOUT_S = 1500
TRANSPORT_GATE_STARTUP_TIMEOUT_S = 900
TRANSPORT_GATE_INTERNAL_DEADLINE_S = 1420
TRANSPORT_PROCESS_GROUP_GRACE_S = 1.0

# --- cost guards (deploy-time env overrides; defaults are the contract) -----
IDLE_TIMEOUT_S = int(os.environ.get("ARC3_IDLE_TIMEOUT_S", "600"))       # 10 min
MAX_LIFETIME_S = int(os.environ.get("ARC3_MAX_LIFETIME_S", str(6 * 3600)))  # 6 h

# Auth exemptions: (method, exact path). GET /v1/models MUST stay exempt —
# see the header comment (pc_driver's serving probe sends no auth header).
AUTH_EXEMPT = {
    ("GET", "/v1/models"),
    ("GET", "/health"),
}


def vllm_cmd(model_path: str) -> list[str]:
    """The exact scored launch: module entrypoint + local snapshot path +
    served alias + the pinned semantic flags."""
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--served-model-name", SERVED_MODEL_NAME,
        "--host", VLLM_HOST,
        "--port", str(VLLM_PORT),
        "--tensor-parallel-size", str(VLLM_TENSOR_PARALLEL_SIZE),
        *VLLM_EVAL_FLAGS,
    ]


def _download_snapshot() -> str:
    """Snapshot into the volume-backed HF cache (idempotent; repeat launches
    hit the cache and skip the ~30 GB download)."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(repo_id=HF_MODEL_REPO, revision=HF_MODEL_REVISION)
    print(f"[arc3-vllm38] snapshot ready at {path} ({round(time.time() - t0, 1)}s)",
          flush=True)
    return path


def _snapshot_server_identity(
    model_path: str, runtime_versions: dict[str, str],
) -> dict[str, object]:
    """Derive identity fields from an exact pinned snapshot and supplied pins."""
    snapshot = os.path.realpath(model_path)
    if os.path.basename(snapshot) != HF_MODEL_REVISION:
        raise RuntimeError("model snapshot identity is invalid")
    try:
        with open(os.path.join(snapshot, "tokenizer.json"), "rb") as handle:
            tokenizer_bytes = handle.read()
        with open(os.path.join(snapshot, "tokenizer_config.json"),
                  encoding="utf-8") as handle:
            tokenizer_config = json.load(handle)
        chat_template = tokenizer_config["chat_template"]
        if type(chat_template) is not str or not chat_template:
            raise ValueError
        if (type(runtime_versions) is not dict
                or set(runtime_versions) != {"vllm", "torch", "flashinfer"}
                or any(type(key) is not str for key in runtime_versions)
                or any(type(value) is not str or not value
                       for value in runtime_versions.values())):
            raise ValueError
    except (KeyError, OSError, TypeError, ValueError):
        raise RuntimeError("model snapshot identity is invalid") from None
    return {
        "model_revision": HF_MODEL_REVISION,
        "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "chat_template_sha256": hashlib.sha256(
            chat_template.encode("utf-8")).hexdigest(),
        "runtime_versions": runtime_versions,
        "reasoning_parser": "qwen3",
        "tool_parser": "qwen3_coder",
        "default_chat_template_kwargs": {"preserve_thinking": True},
        "max_model_len": VLLM_MAX_MODEL_LEN,
        "kv_cache_dtype": "auto",
        "mtp": {"enabled": False, "num_speculative_tokens": 0},
    }


def derive_expected_server_identity_v1(model_path: str) -> dict[str, object]:
    """Derive preregistration JSON from public local bytes and version pins."""
    return _snapshot_server_identity(model_path, {
        "vllm": VLLM_VERSION,
        "torch": TORCH_VERSION,
        "flashinfer": FLASHINFER_VERSION,
    })


def _realized_server_identity(model_path: str) -> dict[str, object]:
    """Derive the public identity from snapshot bytes and live packages."""
    if os.path.basename(os.path.realpath(model_path)) != HF_MODEL_REVISION:
        raise RuntimeError("model snapshot identity is invalid")
    try:
        runtime_versions = {
            "vllm": importlib.metadata.version("vllm"),
            "torch": importlib.metadata.version("torch"),
            "flashinfer": importlib.metadata.version("flashinfer-python"),
        }
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError("model snapshot identity is invalid") from None
    return _snapshot_server_identity(model_path, runtime_versions)


def _wait_for_vllm(timeout_s: float, process: "subprocess.Popen") -> None:
    url = f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"vLLM server exited with rc={process.returncode} before ready")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
            if SERVED_MODEL_NAME in ids:
                print(f"[arc3-vllm38] vLLM ready, serving {ids}", flush=True)
                return
            raise RuntimeError(f"vLLM serves {ids}, expected {SERVED_MODEL_NAME!r}")
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(5)
    raise TimeoutError(f"vLLM not ready after {timeout_s}s")


def _start_lifetime_watchdog() -> None:
    """Hard lifetime cap: after MAX_LIFETIME_S the container exits no matter
    what, so a wedged session cannot silently burn credits."""
    cap = int(os.environ.get("ARC3_MAX_LIFETIME_S", str(MAX_LIFETIME_S)))

    def _reaper() -> None:
        time.sleep(cap)
        print(f"[arc3-vllm38] MAX LIFETIME {cap}s reached — exiting container "
              "(cost guard; Modal cold-starts a fresh one on the next request)",
              flush=True)
        os._exit(0)

    threading.Thread(target=_reaper, daemon=True).start()


def _terminate_transport_process(process: "subprocess.Popen | None") -> None:
    """Terminate and reap the isolated vLLM process group, including workers."""
    if process is None:
        return
    # ``start_new_session=True`` makes the leader PID the process-group ID,
    # which remains addressable even after a crashing leader leaves workers.
    process_group = process.pid
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    # A prompt leader exit does not mean that all vLLM workers honored TERM.
    # Keep the group as the authority and escalate independently of leader state.
    time.sleep(TRANSPORT_PROCESS_GROUP_GRACE_S)
    try:
        os.killpg(process_group, 0)
    except (ProcessLookupError, PermissionError):
        pass
    else:
        try:
            os.killpg(process_group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if process.poll() is None:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # The Modal function timeout remains the final hard backstop.
            pass


def _auth_proxy_handler(
    token: str, server_identity: dict[str, object], *,
    receipt_private_key: str | None = None,
    persistence_hook=None, upstream_timeout_s: int = PROXY_UPSTREAM_TIMEOUT_S,
):
    """Create the proxy handler while retaining secrets only in its closure."""
    import http.server

    if type(upstream_timeout_s) is not int or not 1 <= upstream_timeout_s <= 3600:
        raise ValueError("invalid upstream timeout")

    identity_body = json.dumps(
        server_identity, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    replay_ledger_dir = os.environ.get(
        "ARC3_REPLAY_CHALLENGE_LEDGER", "/cache/arc3-replay-challenges")
    persistence_lock = threading.Lock()
    durability_failed = threading.Event()
    try:
        replay_public_key = (
            None if receipt_private_key is None
            else _receipt_public_key(receipt_private_key))
    except ValueError:
        replay_public_key = None

    def validate_ledger_ancestors() -> None:
        current = os.path.dirname(os.path.abspath(replay_ledger_dir))
        ancestors = []
        while True:
            ancestors.append(current)
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        for ancestor in reversed(ancestors):
            if not stat.S_ISDIR(os.lstat(ancestor).st_mode):
                raise OSError("invalid replay ledger")

    def open_ledger_directory() -> int:
        validate_ledger_ancestors()
        os.makedirs(replay_ledger_dir, mode=0o700, exist_ok=True)
        before = os.lstat(replay_ledger_dir)
        if not stat.S_ISDIR(before.st_mode):
            raise OSError("invalid replay ledger")
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        directory_fd = os.open(replay_ledger_dir, flags)
        opened = os.fstat(directory_fd)
        if ((opened.st_dev, opened.st_ino, stat.S_IFMT(opened.st_mode))
                != (before.st_dev, before.st_ino, stat.S_IFMT(before.st_mode))):
            os.close(directory_fd)
            raise OSError("invalid replay ledger")
        return directory_fd

    def persist_replay_state() -> None:
        if persistence_hook is None or durability_failed.is_set():
            raise OSError("replay persistence unavailable")
        with persistence_lock:
            if durability_failed.is_set():
                raise OSError("replay persistence unavailable")
            for _attempt in range(3):
                try:
                    persistence_hook()
                    return
                except Exception:  # noqa: BLE001 - quarantine on durability loss
                    continue
            durability_failed.set()
            raise OSError("replay persistence unavailable")

    def create_replay_state(challenge_sha256: str, state: dict[str, object]) -> str:
        directory_fd = -1
        fd = -1
        try:
            directory_fd = open_ledger_directory()
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(
                f"challenge-{challenge_sha256}.json", flags, 0o600,
                dir_fd=directory_fd)
            payload = _receipt_canonical_bytes(state)
            offset = 0
            while offset < len(payload):
                written = os.write(fd, payload[offset:])
                if written <= 0:
                    raise OSError("short replay state write")
                offset += written
            os.fsync(fd)
            os.fsync(directory_fd)
            persist_replay_state()
            return "created"
        except FileExistsError:
            return "duplicate"
        except (OSError, ValueError):
            return "unavailable"
        finally:
            if fd >= 0:
                os.close(fd)
            if directory_fd >= 0:
                os.close(directory_fd)

    def with_locked_replay_state(challenge_sha256: str):
        directory_fd = open_ledger_directory()
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(
                f"challenge-{challenge_sha256}.json", flags,
                dir_fd=directory_fd)
        except Exception:
            os.close(directory_fd)
            raise
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            os.close(fd)
            os.close(directory_fd)
            raise OSError("invalid replay state")
        fcntl.flock(fd, fcntl.LOCK_EX)
        return directory_fd, fd

    def read_locked_replay_state(fd: int) -> dict[str, object]:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 65_537)
        if not raw or len(raw) > 65_536:
            raise OSError("invalid replay state")
        value = json.loads(raw)
        if type(value) is not dict or _receipt_canonical_bytes(value) != raw:
            raise OSError("invalid replay state")
        return value

    def write_locked_replay_state(directory_fd: int, fd: int, state: dict[str, object]) -> None:
        try:
            payload = _receipt_canonical_bytes(state)
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            offset = 0
            while offset < len(payload):
                written = os.write(fd, payload[offset:])
                if written <= 0:
                    raise OSError("short replay state write")
                offset += written
            os.fsync(fd)
            os.fsync(directory_fd)
            persist_replay_state()
        except Exception:
            durability_failed.set()
            raise

    def consume_replay_challenge(challenge: str) -> str:
        """Persistently consume one identity challenge, failing closed."""
        try:
            os.makedirs(replay_ledger_dir, mode=0o700, exist_ok=True)
            directory_stat = os.lstat(replay_ledger_dir)
            if not stat.S_ISDIR(directory_stat.st_mode):
                return "unavailable"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            marker = os.path.join(replay_ledger_dir, challenge)
            fd = os.open(marker, flags, 0o600)
            try:
                payload = hashlib.sha256(identity_body).hexdigest().encode("ascii")
                if os.write(fd, payload) != len(payload):
                    return "unavailable"
                os.fsync(fd)
            finally:
                os.close(fd)
        except FileExistsError:
            return "duplicate"
        except OSError:
            return "unavailable"
        return "consumed"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def __getattr__(self, name: str):
            if name.startswith("do_") and len(name) > 3:
                return self._handle
            raise AttributeError(name)

        def log_message(self, fmt, *args):  # quiet; Modal captures stdout
            pass

        def _reply(self, code: int, body: bytes,
                   ctype: str = "application/json",
                   replay_challenge: str | None = None,
                   replay_session: str | None = None,
                   response_receipt: str | None = None,
                   append_capability: str | None = None,
                   replay_final: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if replay_challenge is not None:
                self.send_header("X-ARC3-Replay-Challenge", replay_challenge)
            if replay_session is not None:
                self.send_header("X-ARC3-Replay-Session", replay_session)
            if response_receipt is not None:
                self.send_header("X-ARC3-Response-Receipt", response_receipt)
            if append_capability is not None:
                self.send_header("X-ARC3-Append-Capability", append_capability)
            if replay_final is not None:
                self.send_header("X-ARC3-Replay-Final", replay_final)
            self.end_headers()
            self.wfile.write(body)

        def _handle(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if durability_failed.is_set() and path_only in {
                    "/v1/identity", "/v1/chat/completions", "/v1/replay/finalize"}:
                self._reply(503, b'{"error":"service unavailable"}')
                return
            replay_challenge = (
                self.headers.get("X-ARC3-Replay-Challenge")
                if path_only == "/v1/identity" else None)
            if replay_challenge is not None and (
                type(replay_challenge) is not str
                or len(replay_challenge) != 64
                or any(char not in "0123456789abcdef" for char in replay_challenge)
            ):
                self._reply(400, b'{"error":"invalid request"}')
                return
            if (self.command, path_only) not in AUTH_EXEMPT:
                if not token:
                    self._reply(503, b'{"error":"service unavailable"}')
                    return
                authorization = self.headers.get("Authorization", "")
                scheme, separator, credential = authorization.partition(" ")
                valid_bearer = (
                    type(authorization) is str
                    and separator == " "
                    and scheme.casefold() == "bearer"
                    and type(credential) is str
                    and bool(credential)
                    and " " not in credential
                    and hmac.compare_digest(credential, token)
                )
                if not valid_bearer:
                    self._reply(401, b'{"error":"unauthorized"}')
                    return
            if path_only == "/v1/identity":
                if self.command != "GET":
                    self._reply(405, b'{"error":"method not allowed"}')
                    return
                raw_challenge = self.headers.get("X-ARC3-Run-Challenge")
                if raw_challenge is not None:
                    manifest_sha256 = self.headers.get("X-ARC3-Manifest-SHA256")
                    claimed_identity_sha256 = self.headers.get(
                        "X-ARC3-Server-Identity-SHA256")
                    if (replay_public_key is None or persistence_hook is None
                            or type(raw_challenge) is not str
                            or len(raw_challenge) != 64
                            or any(char not in "0123456789abcdef" for char in raw_challenge)
                            or type(manifest_sha256) is not str
                            or len(manifest_sha256) != 64
                            or any(char not in "0123456789abcdef" for char in manifest_sha256)
                            or claimed_identity_sha256 != hashlib.sha256(identity_body).hexdigest()):
                        self._reply(503, b'{"error":"service unavailable"}')
                        return
                    challenge_sha256 = hashlib.sha256(
                        bytes.fromhex(raw_challenge)).hexdigest()
                    session_payload = {
                        "schema_version": 2,
                        "domain": "arc3-qwen38-replay-session-v2",
                        "manifest_sha256": manifest_sha256,
                        "run_challenge_sha256": challenge_sha256,
                        "session_id": secrets.token_hex(32),
                        "server_identity_sha256": claimed_identity_sha256,
                        "receipt_public_key_sha256": hashlib.sha256(
                            _receipt_canonical_bytes(replay_public_key)).hexdigest(),
                        "server_process_id": _REPLAY_PROCESS_ID,
                        "expected_record_count": 120,
                    }
                    try:
                        authority = _sign_receipt_document(
                            receipt_private_key, session_payload)
                        authority_header = _encode_receipt_header(authority)
                    except ValueError:
                        self._reply(503, b'{"error":"service unavailable"}')
                        return
                    state = {
                        "schema_version": 2,
                        "session_authority_v1": authority,
                        "next_sequence": 0,
                        "attempts": 0,
                        "successes": 0,
                        "errors": 0,
                        "finalize_attempted": False,
                        "finalized": False,
                    }
                    status = create_replay_state(challenge_sha256, state)
                    if status == "duplicate":
                        self._reply(409, b'{"error":"replay rejected"}')
                        return
                    if status != "created":
                        self._reply(503, b'{"error":"service unavailable"}')
                        return
                    self._reply(200, identity_body, replay_session=authority_header)
                    return
                if replay_challenge is not None:
                    challenge_status = consume_replay_challenge(replay_challenge)
                    if challenge_status == "duplicate":
                        self._reply(409, b'{"error":"replay rejected"}')
                        return
                    if challenge_status != "consumed":
                        self._reply(503, b'{"error":"service unavailable"}')
                        return
                self._reply(200, identity_body, replay_challenge=replay_challenge)
                return
            get_all = getattr(self.headers, "get_all", None)
            if callable(get_all):
                content_lengths = get_all("Content-Length", []) or []
            else:
                raw_content_length = self.headers.get("Content-Length")
                content_lengths = (
                    [] if raw_content_length is None else [raw_content_length])
            try:
                length = int(content_lengths[0]) if len(content_lengths) == 1 else 0
            except (TypeError, ValueError):
                length = -1
            length_valid = (
                len(content_lengths) <= 1 and 0 <= length <= 8_388_608)
            body = None
            session_header = self.headers.get("X-ARC3-Replay-Session")
            if session_header is not None:
                is_chat = path_only == "/v1/chat/completions" and self.command == "POST"
                is_finalize_path = path_only == "/v1/replay/finalize"
                is_finalize = is_finalize_path and self.command == "POST"
                if (not (is_chat or is_finalize_path)
                        or replay_public_key is None or persistence_hook is None):
                    self._reply(400, b'{"error":"invalid request"}')
                    return
                try:
                    authority = _decode_receipt_header(session_header)
                    session_payload = _verify_receipt_document(replay_public_key, authority)
                except ValueError:
                    self._reply(400, b'{"error":"invalid request"}')
                    return
                authority_keys = {
                    "schema_version", "domain", "manifest_sha256",
                    "run_challenge_sha256", "session_id", "server_identity_sha256",
                    "receipt_public_key_sha256", "server_process_id",
                    "expected_record_count",
                }
                try:
                    sequence = int(self.headers.get("X-ARC3-Sequence", ""))
                except ValueError:
                    sequence = -1
                request_sha256 = self.headers.get("X-ARC3-Request-SHA256")
                request_correlation = self.headers.get("X-ARC3-Request-Correlation")
                expected_correlation = hashlib.sha256(_receipt_canonical_bytes({
                    "domain": "arc3-qwen38-request-correlation-v2",
                    "manifest_sha256": session_payload.get("manifest_sha256"),
                    "run_challenge_sha256": session_payload.get("run_challenge_sha256"),
                    "session_id": session_payload.get("session_id"),
                    "sequence": sequence,
                    "request_sha256": request_sha256,
                })).hexdigest()
                if (set(session_payload) != authority_keys
                        or session_payload.get("schema_version") != 2
                        or session_payload.get("domain") != "arc3-qwen38-replay-session-v2"
                        or session_payload.get("server_identity_sha256")
                        != hashlib.sha256(identity_body).hexdigest()
                        or session_payload.get("receipt_public_key_sha256")
                        != hashlib.sha256(_receipt_canonical_bytes(replay_public_key)).hexdigest()
                        or session_payload.get("server_process_id")
                        != _REPLAY_PROCESS_ID
                        or session_payload.get("expected_record_count") != 120
                        or type(session_payload.get("run_challenge_sha256")) is not str
                        or len(session_payload["run_challenge_sha256"]) != 64
                        or any(char not in "0123456789abcdef" for char in
                               session_payload["run_challenge_sha256"])):
                    self._reply(400, b'{"error":"invalid request"}')
                    return
                directory_fd = -1
                state_fd = -1
                try:
                    directory_fd, state_fd = with_locked_replay_state(
                        session_payload["run_challenge_sha256"])
                    state = read_locked_replay_state(state_fd)
                    if (set(state) != {
                            "schema_version", "session_authority_v1", "next_sequence",
                            "attempts", "successes", "errors",
                            "finalize_attempted", "finalized"}
                            or state.get("schema_version") != 2
                            or _receipt_canonical_bytes(state.get("session_authority_v1"))
                            != _receipt_canonical_bytes(authority)
                            or any(type(state.get(key)) is not int for key in (
                                "next_sequence", "attempts", "successes", "errors"))
                            or any(state[key] < 0 for key in (
                                "next_sequence", "attempts", "successes", "errors"))
                            or type(state.get("finalized")) is not bool
                            or type(state.get("finalize_attempted")) is not bool
                            or state["attempts"] != state["successes"] + state["errors"]
                            or state["next_sequence"] != state["successes"]
                            or not 0 <= state["next_sequence"] <= 120):
                        self._reply(409, b'{"error":"replay rejected"}')
                        return
                    if is_finalize_path:
                        if state["finalize_attempted"]:
                            self._reply(409, b'{"error":"replay rejected"}')
                            return
                        state["finalize_attempted"] = True
                        write_locked_replay_state(directory_fd, state_fd, state)
                        if (not is_finalize
                                or content_lengths != ["0"]
                                or self.headers.get("Transfer-Encoding") is not None
                                or self.headers.get(
                                    "X-ARC3-Replay-Challenge") is not None):
                            self._reply(400, b'{"error":"invalid request"}')
                            return
                        if state != {
                            "schema_version": 2,
                            "session_authority_v1": authority,
                            "next_sequence": 120,
                            "attempts": 120,
                            "successes": 120,
                            "errors": 0,
                            "finalize_attempted": True,
                            "finalized": False,
                        }:
                            self._reply(409, b'{"error":"replay rejected"}')
                            return
                        final_payload = {
                            "schema_version": 2,
                            "domain": "arc3-qwen38-replay-final-v2",
                            "manifest_sha256": session_payload["manifest_sha256"],
                            "run_challenge_sha256": session_payload[
                                "run_challenge_sha256"],
                            "session_id": session_payload["session_id"],
                            "server_identity_sha256": session_payload[
                                "server_identity_sha256"],
                            "attempts": 120,
                            "successes": 120,
                            "errors": 0,
                            "next_sequence": 120,
                            "policy": "exactly_one_no_retry_abort_on_non_2xx",
                        }
                        final_document = _sign_receipt_document(
                            receipt_private_key, final_payload)
                        state["finalized"] = True
                        write_locked_replay_state(directory_fd, state_fd, state)
                        self._reply(
                            200, b'{"status":"finalized"}',
                            replay_final=_encode_receipt_header(final_document))
                        return
                    request_headers_valid = (
                        length_valid and length > 0
                        and type(sequence) is int and 0 <= sequence < 120
                        and type(request_sha256) is str
                        and len(request_sha256) == 64
                        and all(char in "0123456789abcdef" for char in request_sha256)
                        and request_correlation == expected_correlation)
                    session_healthy = (
                        not state["finalize_attempted"]
                        and not state["finalized"]
                        and state["errors"] == 0
                        and state["attempts"] == state["successes"]
                        and state["next_sequence"] == sequence)
                    state["attempts"] += 1
                    write_locked_replay_state(directory_fd, state_fd, state)
                    if not (request_headers_valid and session_healthy):
                        state["errors"] += 1
                        write_locked_replay_state(directory_fd, state_fd, state)
                        self._reply(
                            400 if not request_headers_valid else 409,
                            b'{"error":"invalid request"}'
                            if not request_headers_valid
                            else b'{"error":"replay rejected"}')
                        return
                    body = self.rfile.read(length)
                    if (type(body) is not bytes or len(body) != length
                            or request_sha256
                            != hashlib.sha256(body).hexdigest()):
                        state["errors"] += 1
                        write_locked_replay_state(directory_fd, state_fd, state)
                        self._reply(400, b'{"error":"invalid request"}')
                        return
                    req = urllib.request.Request(
                        f"http://{VLLM_HOST}:{VLLM_PORT}{self.path}",
                        data=body, method=self.command)
                    for header in ("Content-Type", "Accept"):
                        if self.headers.get(header):
                            req.add_header(header, self.headers[header])
                    try:
                        with urllib.request.urlopen(
                                req, timeout=upstream_timeout_s) as upstream:
                            data = upstream.read()
                            parsed = json.loads(data)
                            response_id = parsed.get("id") if type(parsed) is dict else None
                            if (type(response_id) is not str or not 1 <= len(response_id) <= 128
                                    or any(char not in (
                                        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                        "0123456789._-") for char in response_id)):
                                raise ValueError("invalid response")
                            try:
                                from qwen38_replay_trace import response_trace_claims_sha256
                            except ModuleNotFoundError:
                                from offkaggle.qwen38_replay_trace import (
                                    response_trace_claims_sha256,
                                )
                            receipt_payload = {
                                "schema_version": 2,
                                "domain": "arc3-qwen38-response-receipt-v2",
                                "manifest_sha256": session_payload["manifest_sha256"],
                                "run_challenge_sha256": session_payload[
                                    "run_challenge_sha256"],
                                "session_id": session_payload["session_id"],
                                "sequence": sequence,
                                "request_sha256": request_sha256,
                                "request_correlation_id": request_correlation,
                                "response_id": response_id,
                                "response_body_sha256": hashlib.sha256(data).hexdigest(),
                                "trace_claims_sha256": response_trace_claims_sha256(
                                    json.loads(body), parsed),
                                "response_diagnostics_sha256": "",
                                "append_capability_sha256": "",
                                "server_identity_sha256": session_payload[
                                    "server_identity_sha256"],
                            }
                            append_capability = secrets.token_hex(32)
                            try:
                                from qwen38_replay_trace import (
                                    canonical_json_sha256, response_diagnostics_v1)
                            except ModuleNotFoundError:
                                from offkaggle.qwen38_replay_trace import (
                                    canonical_json_sha256, response_diagnostics_v1)
                            receipt_payload["response_diagnostics_sha256"] = (
                                canonical_json_sha256(response_diagnostics_v1(
                                    json.loads(body), parsed)))
                            receipt_payload["append_capability_sha256"] = hashlib.sha256(
                                bytes.fromhex(append_capability)).hexdigest()
                            receipt = _sign_receipt_document(
                                receipt_private_key, receipt_payload)
                            receipt_header = _encode_receipt_header(receipt)
                            state["successes"] += 1
                            state["next_sequence"] = sequence + 1
                            write_locked_replay_state(directory_fd, state_fd, state)
                            self._reply(
                                upstream.status, data,
                                upstream.headers.get("Content-Type", "application/json"),
                                response_receipt=receipt_header,
                                append_capability=append_capability)
                            return
                    except urllib.error.HTTPError as error:
                        state["errors"] += 1
                        write_locked_replay_state(directory_fd, state_fd, state)
                        self._reply(error.code, error.read() or b"{}")
                        return
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    if state_fd >= 0:
                        try:
                            state = read_locked_replay_state(state_fd)
                            if (type(state) is dict
                                    and state.get("attempts", 0)
                                    > state.get("successes", 0) + state.get("errors", 0)):
                                state["errors"] += 1
                                write_locked_replay_state(directory_fd, state_fd, state)
                        except (OSError, TypeError, ValueError, json.JSONDecodeError):
                            pass
                    self._reply(502, b'{"error":"upstream unavailable"}')
                    return
                finally:
                    if state_fd >= 0:
                        os.close(state_fd)
                    if directory_fd >= 0:
                        os.close(directory_fd)
            if not length_valid:
                self._reply(400, b'{"error":"invalid request"}')
                return
            body = self.rfile.read(length) if length else None
            req = urllib.request.Request(
                f"http://{VLLM_HOST}:{VLLM_PORT}{self.path}",
                data=body, method=self.command)
            for h in ("Content-Type", "Accept"):
                if self.headers.get(h):
                    req.add_header(h, self.headers[h])
            try:
                with urllib.request.urlopen(
                        req, timeout=upstream_timeout_s) as r:
                    data = r.read()
                    self._reply(
                        r.status, data,
                        r.headers.get("Content-Type", "application/json"),
                        replay_challenge=replay_challenge)
            except urllib.error.HTTPError as error:
                self._reply(
                    error.code, error.read() or b"{}",
                    replay_challenge=replay_challenge)
            except Exception:  # noqa: BLE001
                self._reply(502, b'{"error":"upstream unavailable"}')

        do_CONNECT = _handle  # noqa: N815
        do_DELETE = _handle   # noqa: N815
        do_GET = _handle      # noqa: N815
        do_HEAD = _handle     # noqa: N815
        do_OPTIONS = _handle  # noqa: N815
        do_PATCH = _handle    # noqa: N815
        do_POST = _handle     # noqa: N815
        do_PUT = _handle      # noqa: N815
        do_TRACE = _handle    # noqa: N815

    return Handler


def _run_auth_proxy(
    server_identity: dict[str, object], *, persistence_hook=None,
    bind_host: str = "0.0.0.0",
    upstream_timeout_s: int = PROXY_UPSTREAM_TIMEOUT_S,
) -> tuple[object, threading.Thread]:
    """Bearer-token reverse proxy in front of vLLM, stdlib only.

    The harness never streams (build_chat_payload pins "stream": False), so a
    plain buffered forward is faithful. Threaded server: 28 concurrent
    long-poll analyzer calls is the working regime.
    """
    import http.server

    token = os.environ.get("TOKEN", "").strip()
    receipt_private_key = os.environ.get(
        "ARC3_REPLAY_RECEIPT_PRIVATE_KEY", "").strip() or None

    Handler = _auth_proxy_handler(
        token, server_identity, receipt_private_key=receipt_private_key,
        persistence_hook=persistence_hook,
        upstream_timeout_s=upstream_timeout_s)
    srv = http.server.ThreadingHTTPServer((bind_host, PROXY_PORT), Handler)
    srv.daemon_threads = True
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    print(f"[arc3-vllm38] auth proxy on :{PROXY_PORT} "
          f"(exempt: {sorted(AUTH_EXEMPT)})", flush=True)
    return srv, thread


def _stop_auth_proxy(server: object | None, thread: threading.Thread | None) -> None:
    """Release the server/handler closure, including its mounted-secret token."""
    if server is not None:
        server.shutdown()
        server.server_close()
    if thread is not None:
        thread.join(timeout=10)


# Env the scored setup exports around vLLM (vllm_env() in the blob), plus HF
# cache redirection into the volume.
_CONTAINER_ENV = {
    "USE_TF": "0",
    "TRANSFORMERS_NO_TF": "1",
    "TRANSFORMERS_NO_TORCHVISION": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "HF_HOME": f"{CACHE_DIR}/huggingface",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "ARC3_MAX_LIFETIME_S": str(MAX_LIFETIME_S),
    # The 27B's GDN prefill path makes flashinfer JIT-compile CUDA modules at
    # first request (gen_gdn_prefill_sm90_module) — that needs nvcc, hence the
    # cuda-devel base image below. Persist the JIT artifacts in the volume so
    # the multi-minute compile is paid once, not per cold start.
    "FLASHINFER_WORKSPACE_BASE": f"{CACHE_DIR}/flashinfer",
}


if modal is not None:
    app = modal.App(APP_NAME)
    hf_cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    # cuda-DEVEL base (not slim): flashinfer JIT needs nvcc + CUDA headers at
    # /usr/local/cuda (first smoke failed with "Could not find nvcc" on
    # debian_slim — Kaggle's image ships the toolkit, so the scored runs never
    # hit this). 12.8 devel matches the torch 2.10 cu12x runtime ABI.
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
        .uv_pip_install(
            f"vllm=={VLLM_VERSION}",
            f"torch=={TORCH_VERSION}",
            f"flashinfer-python=={FLASHINFER_VERSION}",
            "cryptography==48.0.1",
            "huggingface_hub[hf_transfer]",
        )
        .env(_CONTAINER_ENV)
        .add_local_python_source("offkaggle")
    )

    # Keep the packaging proof deliberately small: it has no volume, secret,
    # network action, or GPU request.  It imports exactly the local modules
    # transport_gate needs after Modal has mounted the package source.
    package_import_probe_image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("cryptography==48.0.1")
        .add_local_python_source("offkaggle")
    )

    @app.function(image=package_import_probe_image, timeout=120)
    def package_import_probe() -> dict[str, object]:
        """CPU-only proof that Task 7's packaged local modules import remotely."""
        from offkaggle.qwen38_replay_receipt import canonical_bytes
        from offkaggle.qwen38_replay_trace import extract_exact_vllm_token_ids
        from offkaggle.qwen38_transport_gate import run_transport_gate

        if canonical_bytes({"probe": True}) != b'{"probe":true}':
            raise RuntimeError("packaged receipt module did not behave as expected")
        if not callable(extract_exact_vllm_token_ids) or not callable(run_transport_gate):
            raise RuntimeError("packaged transport modules did not import correctly")
        return {
            "package": "offkaggle",
            "imports": [
                "qwen38_replay_receipt",
                "qwen38_replay_trace",
                "qwen38_transport_gate",
            ],
        }

    @app.local_entrypoint()
    def packaging_probe() -> None:
        """Invoke the CPU import probe and print its safe, fixed receipt."""
        print(json.dumps(package_import_probe.remote(), sort_keys=True))

    @app.function(image=image, timeout=120)
    def top_level_schema_probe() -> dict[str, object]:
        """CPU-only vLLM/FastAPI validation receipt for top-level xhigh."""
        from fastapi.exceptions import RequestValidationError
        from pydantic import ValidationError
        from types import SimpleNamespace
        from vllm.entrypoints.openai.api_server import validation_exception_handler
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )

        payload = {
            "model": "validation-probe",
            "messages": [{"role": "user", "content": "validation probe"}],
            "reasoning_effort": "xhigh",
        }

        def summarize(errors: object) -> list[dict[str, object]]:
            if type(errors) is not list:
                raise RuntimeError("vLLM validation errors were unavailable")
            summarized: list[dict[str, object]] = []
            for error in errors:
                if (type(error) is not dict
                        or type(error.get("loc")) not in {list, tuple}
                        or any(type(part) not in {str, int} for part in error["loc"])
                        or type(error.get("type")) is not str
                        or type(error.get("msg")) is not str):
                    raise RuntimeError("vLLM validation error schema changed")
                summarized.append({
                    "loc": list(error["loc"]),
                    "type": error["type"],
                    "message_sha256": hashlib.sha256(
                        error["msg"].encode("utf-8")).hexdigest(),
                })
            return summarized

        try:
            ChatCompletionRequest.model_validate(payload)
        except ValidationError as error:
            raw_errors = error.errors()
            direct = summarize(error.errors())
        else:
            raise RuntimeError("vLLM accepted top-level xhigh")
        if (len(raw_errors) != 1
                or tuple(raw_errors[0].get("loc", ())) != ("reasoning_effort",)
                or raw_errors[0].get("type") != "literal_error"
                or raw_errors[0].get("input") != "xhigh"):
            raise RuntimeError("vLLM schema authority did not isolate top-level xhigh")
        def enum_candidates(value: object) -> list[list[str]]:
            if type(value) is dict:
                candidates = ([list(value["enum"])] if (
                    type(value.get("enum")) is list
                    and all(type(item) is str for item in value["enum"])
                ) else [])
                for item in value.values():
                    candidates.extend(enum_candidates(item))
                return candidates
            if type(value) is list:
                return [candidate for item in value for candidate in enum_candidates(item)]
            return []

        allowed_values = enum_candidates(
            ChatCompletionRequest.model_json_schema().get("properties", {}).get(
                "reasoning_effort"))
        if allowed_values != [["none", "low", "medium", "high"]]:
            raise RuntimeError("vLLM reasoning_effort enum changed")
        authority = {
            "schema_version": 1,
            "runtime_versions": {
                "vllm": importlib.metadata.version("vllm"),
                "fastapi": importlib.metadata.version("fastapi"),
                "pydantic": importlib.metadata.version("pydantic"),
            },
            "field": "reasoning_effort",
            "allowed_values": allowed_values[0],
            "rejected_value": "xhigh",
            "validation": {
                "loc": ["reasoning_effort"],
                "type": "literal_error",
                "input": "xhigh",
            },
        }
        handler_request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(
                    args=SimpleNamespace(log_error_stack=False))))
        handler_response = asyncio.run(validation_exception_handler(
            handler_request, RequestValidationError(raw_errors)))
        body = json.loads(handler_response.body)
        error_body = body.get("error") if type(body) is dict else None
        if type(body) is not dict or type(error_body) is not dict:
            raise RuntimeError("vLLM validation handler omitted error object")
        message = error_body.get("message")
        return {
            "schema_version": 1,
            "schema_authority": authority,
            "schema_authority_sha256": hashlib.sha256(
                json.dumps(authority, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True).encode("ascii")).hexdigest(),
            "direct_errors": direct,
            "handler": {
                "status": handler_response.status_code,
                "body_keys": sorted(body),
                "error_keys": sorted(error_body),
                "error_type": error_body.get("type"),
                "param": error_body.get("param"),
                "code": error_body.get("code"),
                "message_byte_length": len(message.encode("utf-8"))
                if type(message) is str else None,
                "message_sha256": hashlib.sha256(message.encode("utf-8")).hexdigest()
                if type(message) is str else None,
            },
        }

    @app.local_entrypoint()
    def top_level_schema_probe_run() -> None:
        """Run the exact-image CPU schema probe and print only its safe receipt."""
        print(json.dumps(top_level_schema_probe.remote(), sort_keys=True))

    @app.function(image=image, volumes={CACHE_DIR: hf_cache_vol},
                  timeout=3600)
    def warm() -> str:
        """CPU-only snapshot warm — pay the ~30 GB download once WITHOUT an
        H100 attached. Run before the first serve."""
        path = _download_snapshot()
        hf_cache_vol.commit()
        return path

    @app.function(
        image=image,
        gpu=f"{GPU_KIND}:{N_GPU}",
        volumes={CACHE_DIR: hf_cache_vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=PROXY_UPSTREAM_TIMEOUT_S,  # analyzer contract allows 900 s turns
        scaledown_window=IDLE_TIMEOUT_S,   # scale to zero after idle
        max_containers=1,                  # never a surprise second H100
    )
    @modal.concurrent(max_inputs=64)       # one replica takes the whole wave
    @modal.web_server(port=PROXY_PORT, startup_timeout=STARTUP_TIMEOUT_S)
    def serve() -> None:
        model_path = _download_snapshot()
        server_identity = _realized_server_identity(model_path)
        hf_cache_vol.commit()
        cmd = vllm_cmd(model_path)
        print("[arc3-vllm38] starting:", " ".join(cmd), flush=True)
        process = subprocess.Popen(cmd)   # logs inherit -> Modal log stream
        _wait_for_vllm(VLLM_READY_TIMEOUT_S, process)
        _start_lifetime_watchdog()
        _run_auth_proxy(
            server_identity, persistence_hook=hf_cache_vol.commit,
        )  # port opens only once vLLM is ready

    @app.function(
        image=image,
        gpu=f"{GPU_KIND}:{N_GPU}",
        volumes={CACHE_DIR: hf_cache_vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=TRANSPORT_GATE_FUNCTION_TIMEOUT_S,
        max_containers=1,
        single_use_containers=True,
    )
    def transport_gate() -> dict[str, object]:
        """Run Task 7 wholly inside one private H100 container.

        The function is deliberately not a Modal web server or deployment. It
        starts vLLM and a loopback-only proxy, sends authenticated localhost
        requests with the mounted bearer, returns only a redacted receipt, and
        force-reaps vLLM before the one-shot container exits.
        """
        try:
            from qwen38_replay_trace import extract_exact_vllm_token_ids
            from qwen38_transport_gate import (
                EXPECTED_SERVER_IDENTITY_V1,
                run_transport_gate,
            )
        except ModuleNotFoundError:
            from offkaggle.qwen38_replay_trace import extract_exact_vllm_token_ids
            from offkaggle.qwen38_transport_gate import (
                EXPECTED_SERVER_IDENTITY_V1,
                run_transport_gate,
            )

        token = os.environ.get("TOKEN", "").strip()
        if not token:
            raise RuntimeError("transport gate TOKEN secret is unavailable")
        deadline = time.monotonic() + TRANSPORT_GATE_INTERNAL_DEADLINE_S
        process: subprocess.Popen | None = None
        proxy_server = None
        proxy_thread = None

        class _LoopbackClient:
            """Authenticated transport whose bearer remains in this closure."""

            def __init__(self, bearer: str) -> None:
                self._bearer = bearer

            def close(self) -> None:
                self._bearer = ""

            def request(
                self, method: str, path: str, payload: object, *, auth_mode: str,
            ) -> tuple[int, object]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("transport gate internal deadline elapsed")
                data = None if payload is None else json.dumps(
                    payload, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=True, allow_nan=False,
                ).encode("ascii")
                request = urllib.request.Request(
                    f"http://127.0.0.1:8080{path}", data=data, method=method,
                )
                request.add_header("Accept", "application/json")
                if data is not None:
                    request.add_header("Content-Type", "application/json")
                if auth_mode == "valid":
                    request.add_header("Authorization", f"Bearer {self._bearer}")
                elif auth_mode == "invalid":
                    request.add_header("Authorization", "Bearer transport-gate-invalid")
                elif auth_mode != "missing":
                    raise ValueError("invalid transport auth mode")
                timeout = remaining
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        status, raw = response.status, response.read()
                except urllib.error.HTTPError as response:
                    status, raw = response.code, response.read()
                try:
                    body = json.loads(raw)
                except (TypeError, ValueError, json.JSONDecodeError):
                    body = {}
                return status, body

        client = _LoopbackClient(token)
        token = ""
        try:
            model_path = _download_snapshot()
            server_identity = _realized_server_identity(model_path)
            if server_identity != EXPECTED_SERVER_IDENTITY_V1:
                raise RuntimeError("realized identity does not match frozen constants")
            if time.monotonic() >= deadline:
                raise TimeoutError("transport gate internal deadline elapsed")
            cmd = vllm_cmd(model_path)
            print("[arc3-vllm38] Task 7 local transport gate starting vLLM", flush=True)
            process = subprocess.Popen(cmd, start_new_session=True)
            remaining_startup = deadline - time.monotonic()
            if remaining_startup <= 0:
                raise TimeoutError("transport gate internal deadline elapsed")
            _wait_for_vllm(min(TRANSPORT_GATE_STARTUP_TIMEOUT_S, remaining_startup), process)
            proxy_server, proxy_thread = _run_auth_proxy(server_identity, bind_host=VLLM_HOST)
            receipt = run_transport_gate(client, extract_exact_vllm_token_ids)
            print(
                "TASK7_RECEIPT=" + json.dumps(
                    receipt, sort_keys=True, separators=(",", ":")),
                flush=True,
            )
            return receipt
        finally:
            client.close()
            _stop_auth_proxy(proxy_server, proxy_thread)
            _terminate_transport_process(process)

    @app.local_entrypoint()
    def smoke(url: str = "", token: str = "") -> None:
        """Hit /v1/models (unauthenticated, mirrors pc_driver's probe), prove
        auth rejects a bad bearer, then run the scored kernel's exact smoke
        chat completion with the real token."""
        base = (url or serve.get_web_url()).rstrip("/")
        token = token or os.environ.get("ARC3_VLLM_TOKEN", "")
        if not token:
            raise SystemExit("pass --token or set ARC3_VLLM_TOKEN "
                             "(the value from the arc3-vllm-token secret)")

        print(f"[smoke] GET {base}/v1/models (no auth — must be exempt)")
        with urllib.request.urlopen(f"{base}/v1/models", timeout=STARTUP_TIMEOUT_S) as r:
            ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
        assert SERVED_MODEL_NAME in ids, f"served {ids}, want {SERVED_MODEL_NAME!r}"
        print(f"[smoke] models OK: {ids}")

        payload = json.dumps({   # byte-for-byte the scored kernel's smoke test
            "model": SERVED_MODEL_NAME,
            "messages": [{"role": "user",
                          "content": "Answer in one short sentence: what is 2 + 2?"}],
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()

        bad = urllib.request.Request(
            f"{base}/v1/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer wrong-token"})
        try:
            urllib.request.urlopen(bad, timeout=60)
            raise SystemExit("SMOKE FAIL: bad token was ACCEPTED — auth is off")
        except urllib.error.HTTPError as e:
            assert e.code == 401, f"bad token got {e.code}, expected 401"
            print("[smoke] bad token rejected with 401: auth is ON")

        good = urllib.request.Request(
            f"{base}/v1/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(good, timeout=600) as r:
            content = json.loads(r.read())["choices"][0]["message"].get("content", "")
        print(f"[smoke] chat completion OK: {content.strip()!r}")
        print("[smoke] PASS")
