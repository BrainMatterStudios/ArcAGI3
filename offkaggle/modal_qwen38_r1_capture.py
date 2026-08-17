"""One-session Modal web endpoint for the signed Qwen3.8 R1 capture.

Run with ``modal serve`` only.  The Ed25519 seed is injected from the local
process environment as an ephemeral Modal Secret; it is never stored as a
named Modal secret or committed artifact.
"""
from __future__ import annotations

import os
import subprocess
import time

from offkaggle import modal_vllm_serve_qwen38 as server
from offkaggle.qwen38_replay_receipt import public_key_v1_from_private_hex
from offkaggle.qwen38_replay_trace import (
    REPLAY_HTTP_REQUEST_TIMEOUT_S, REPLAY_TOTAL_SESSION_DEADLINE_S,
)


if server.modal is None:  # pragma: no cover - depends on optional Modal client
    raise RuntimeError("the Modal client is required for R1 capture")
modal = server.modal

_RECEIPT_ENV = "ARC3_REPLAY_RECEIPT_PRIVATE_KEY"
_LOCAL_BEARER_ENV = "ARC3_R1_BEARER_TOKEN"
_REMOTE_BEARER_ENV = "TOKEN"
_is_local = modal.is_local()
_context = "local modal serve process" if _is_local else "remote Modal function"
_local_private_key = os.environ.get(_RECEIPT_ENV, "")
if not _local_private_key:
    raise RuntimeError(
        f"{_RECEIPT_ENV} must be present in the {_context}")
public_key_v1_from_private_hex(_local_private_key)
_bearer_env = _LOCAL_BEARER_ENV if _is_local else _REMOTE_BEARER_ENV
_local_bearer = os.environ.get(_bearer_env, "")
if (not _local_bearer or any(char.isspace() for char in _local_bearer)):
    raise RuntimeError(f"{_bearer_env} must be present in the {_context}")

receipt_secret = modal.Secret.from_dict({
    _RECEIPT_ENV: _local_private_key,
    _REMOTE_BEARER_ENV: _local_bearer,
})
_local_private_key = ""
_local_bearer = ""

app = modal.App("arc3-qwen38-r1-capture")

# Six hours is the intentional total H100 cost guard. A synthetic request that
# consumes its 300-second client timeout, or a session that cannot complete
# all 120 rows inside this deadline, is invalid rather than retryable.
R1_CAPTURE_HARD_TIMEOUT_S = REPLAY_TOTAL_SESSION_DEADLINE_S
R1_CAPTURE_PLATFORM_TIMEOUT_S = R1_CAPTURE_HARD_TIMEOUT_S + 900


@app.function(
    image=server.image,
    gpu=f"{server.GPU_KIND}:{server.N_GPU}",
    volumes={server.CACHE_DIR: server.hf_cache_vol},
    secrets=[receipt_secret],
    timeout=R1_CAPTURE_PLATFORM_TIMEOUT_S,
    scaledown_window=server.IDLE_TIMEOUT_S,
    max_containers=1,
)
@modal.concurrent(max_inputs=1)
@modal.web_server(port=server.PROXY_PORT, startup_timeout=server.STARTUP_TIMEOUT_S)
def serve_replay() -> None:
    """Expose exactly one sequential signed replay session, then scale down."""
    deadline = time.monotonic() + R1_CAPTURE_HARD_TIMEOUT_S
    process = None
    proxy = None
    proxy_thread = None
    try:
        model_path = server._download_snapshot()
        server_identity = server._realized_server_identity(model_path)
        server.hf_cache_vol.commit()
        process = subprocess.Popen(
            server.vllm_cmd(model_path), start_new_session=True)
        server._wait_for_vllm(server.VLLM_READY_TIMEOUT_S, process)
        proxy, proxy_thread = server._run_auth_proxy(
            server_identity, persistence_hook=server.hf_cache_vol.commit,
            upstream_timeout_s=REPLAY_HTTP_REQUEST_TIMEOUT_S)
        while process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("R1 capture hard deadline reached")
            time.sleep(min(1.0, remaining))
        raise RuntimeError(
            f"vLLM server exited before capture shutdown: {process.returncode}")
    finally:
        try:
            server._stop_auth_proxy(proxy, proxy_thread)
        finally:
            server._terminate_transport_process(process)


__all__ = [
    "R1_CAPTURE_HARD_TIMEOUT_S", "R1_CAPTURE_PLATFORM_TIMEOUT_S",
    "app", "serve_replay",
]
