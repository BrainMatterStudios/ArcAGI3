"""One-session Modal web endpoint for the signed Qwen3.8 R1 capture.

Run with ``modal serve`` only.  The Ed25519 seed is injected from the local
process environment as an ephemeral Modal Secret; it is never stored as a
named Modal secret or committed artifact.
"""
from __future__ import annotations

import os
import subprocess

from offkaggle import modal_vllm_serve_qwen38 as server
from offkaggle.qwen38_replay_receipt import public_key_v1_from_private_hex


if server.modal is None:  # pragma: no cover - depends on optional Modal client
    raise RuntimeError("the Modal client is required for R1 capture")

_RECEIPT_ENV = "ARC3_REPLAY_RECEIPT_PRIVATE_KEY"
_BEARER_ENV = "ARC3_R1_BEARER_TOKEN"
_local_private_key = os.environ.get(_RECEIPT_ENV, "")
if not _local_private_key:
    raise RuntimeError(
        "ARC3_REPLAY_RECEIPT_PRIVATE_KEY must be present only in the local "
        "modal serve process")
public_key_v1_from_private_hex(_local_private_key)
_local_bearer = os.environ.get(_BEARER_ENV, "")
if (not _local_bearer or any(char.isspace() for char in _local_bearer)):
    raise RuntimeError(
        "ARC3_R1_BEARER_TOKEN must be present only in the local modal serve "
        "process")

modal = server.modal
receipt_secret = modal.Secret.from_dict({
    _RECEIPT_ENV: _local_private_key,
    "TOKEN": _local_bearer,
})
_local_private_key = ""
_local_bearer = ""

app = modal.App("arc3-qwen38-r1-capture")


@app.function(
    image=server.image,
    gpu=f"{server.GPU_KIND}:{server.N_GPU}",
    volumes={server.CACHE_DIR: server.hf_cache_vol},
    secrets=[receipt_secret],
    timeout=server.PROXY_UPSTREAM_TIMEOUT_S,
    scaledown_window=server.IDLE_TIMEOUT_S,
    max_containers=1,
)
@modal.concurrent(max_inputs=1)
@modal.web_server(port=server.PROXY_PORT, startup_timeout=server.STARTUP_TIMEOUT_S)
def serve_replay() -> None:
    """Expose exactly one sequential signed replay session, then scale down."""
    model_path = server._download_snapshot()
    server_identity = server._realized_server_identity(model_path)
    server.hf_cache_vol.commit()
    process = subprocess.Popen(server.vllm_cmd(model_path))
    server._wait_for_vllm(server.VLLM_READY_TIMEOUT_S, process)
    server._start_lifetime_watchdog()
    server._run_auth_proxy(
        server_identity, persistence_hook=server.hf_cache_vol.commit)


__all__ = ["app", "serve_replay"]
