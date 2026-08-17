"""Frozen, content-minimizing replay manifests and exact vLLM token traces.

This module is deliberately usable without importing the scored harness or a
serving client.  The R1 launcher can therefore run its complete preflight and
create the immutable manifest before it is allowed to bind networking.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
from typing import Callable, Mapping
import urllib.error
import urllib.parse
import urllib.request

try:
    from qwen38_request_controls import RequestControls, request_controls_to_dict
    from run_wave import validated_server_identity_v1
except ModuleNotFoundError:
    from offkaggle.qwen38_request_controls import RequestControls, request_controls_to_dict
    from offkaggle.run_wave import validated_server_identity_v1


MANIFEST_SCHEMA_VERSION = 1
TRACE_SCHEMA_VERSION = 1
CAPTURE_PROTOCOL = "exact_vllm_token_ids_v1"
MAX_CORPUS_PROMPTS = 256
MIN_REPLAY_PROMPTS = 10
MAX_RAW_CORPUS_BYTES = 1_048_576
MAX_IMAGES_PER_PROMPT = 4
MAX_TOKEN_IDS_PER_ARRAY = 65_536
ZERO_SHA256 = "0" * 64

_DIGEST_CHARS = frozenset("0123456789abcdef")
_CORPUS_ROLES = frozenset({"protected", "default", "public_synthetic"})
_OUTCOME_CLASSES = frozenset({
    "success_content", "success_tool_call", "empty_response", "malformed_tool_call",
})
_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter"})
_STRATA_KEYS = frozenset({"game", "turn", "prompt_length_quartile", "phase"})
_FORBIDDEN_RAW_KEYS = frozenset({
    "authorization", "authentication", "auth", "headers", "url", "base_url",
    "endpoint", "environment", "env", "secret", "token", "api_key", "password",
    "backend_exception", "exception", "traceback",
})
_SAFE_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


class ReplayContractError(ValueError):
    """A generic fail-closed replay-contract failure."""


def _fail() -> None:
    raise ReplayContractError("replay contract is invalid")


def _is_digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and set(value).issubset(_DIGEST_CHARS)


def _is_safe_identifier(value: object) -> bool:
    return bool(
        type(value) is str
        and _SAFE_IDENTIFIER_RE.fullmatch(value)
        and not value.lower().startswith("bearer")
    )


def _builtin_json_tree(value: object) -> bool:
    if value is None or type(value) in {str, bool, int}:
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_builtin_json_tree(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _builtin_json_tree(item)
                   for key, item in value.items())
    return False


def _exact_value(observed: object, expected: object) -> bool:
    if type(observed) is not type(expected):
        return False
    if type(expected) is dict:
        return (set(observed) == set(expected)
                and all(_exact_value(observed[key], item)
                        for key, item in expected.items()))
    if type(expected) is list:
        return (len(observed) == len(expected)
                and all(_exact_value(item, wanted)
                        for item, wanted in zip(observed, expected)))
    return observed == expected


def _canonical_json_bytes(value: object) -> bytes:
    if not _builtin_json_tree(value):
        _fail()
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError):
        _fail()


def canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _endpoint_fingerprint(endpoint: object) -> dict[str, object]:
    if type(endpoint) is not str or any(char.isspace() for char in endpoint):
        _fail()
    parsed = urllib.parse.urlsplit(endpoint)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") != "/v1"):
        _fail()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return {"scheme": parsed.scheme, "host": parsed.hostname, "port": port, "path": "/v1"}


def _validate_strata(value: object) -> dict[str, object]:
    if (type(value) is not dict or set(value) != _STRATA_KEYS
            or any(type(key) is not str for key in value)):
        _fail()
    game = value.get("game")
    turn = value.get("turn")
    quartile = value.get("prompt_length_quartile")
    phase = value.get("phase")
    if (not _is_safe_identifier(game) or len(game) > 32 or type(turn) is not str
            or turn not in {"first", "continuation"}
            or type(quartile) is not int or quartile not in {1, 2, 3, 4}
            or type(phase) is not str or phase not in {"inspect", "act"}):
        _fail()
    return dict(value)


def _validate_data_image(value: object) -> None:
    if type(value) is not str or not value.startswith("data:image/png;base64,"):
        _fail()
    encoded = value.partition(",")[2]
    if not encoded or len(encoded) > MAX_RAW_CORPUS_BYTES:
        _fail()
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        _fail()
    if not decoded.startswith(b"\x89PNG\r\n\x1a\n"):
        _fail()


def _validate_message_content(value: object, *, role: str) -> int:
    if type(value) is str:
        return 0
    if role != "user" or type(value) is not list or not value:
        _fail()
    images = 0
    for part in value:
        if type(part) is not dict or type(part.get("type")) is not str:
            _fail()
        if part["type"] == "text":
            if set(part) != {"type", "text"} or type(part.get("text")) is not str:
                _fail()
        elif part["type"] == "image_url":
            if set(part) != {"type", "image_url"} or type(part.get("image_url")) is not dict:
                _fail()
            image = part["image_url"]
            if (set(image) not in ({"url"}, {"url", "detail"})
                    or any(type(key) is not str for key in image)
                    or ("detail" in image and (
                        type(image["detail"]) is not str
                        or image["detail"] not in {"auto", "low", "high"}))):
                _fail()
            _validate_data_image(image.get("url"))
            images += 1
        else:
            _fail()
    return images


def _validate_messages(value: object) -> int:
    if type(value) is not list or not value:
        _fail()
    images = 0
    for message in value:
        if (type(message) is not dict or set(message) != {"role", "content"}
                or type(message.get("role")) is not str
                or message["role"] not in {"system", "user"}):
            _fail()
        images += _validate_message_content(message.get("content"), role=message["role"])
    if images > MAX_IMAGES_PER_PROMPT:
        _fail()
    return images


def _validate_base_request(value: object) -> dict[str, object]:
    """Closed content-bearing request projection retained only in authorized input."""
    if (type(value) is not dict or set(value) != {"model", "messages"}
            or any(type(key) is not str for key in value)
            or type(value.get("model")) is not str
            or value.get("model") != "Qwen/Qwen3.8-27B-FP8"):
        _fail()
    _validate_messages(value.get("messages"))
    return json.loads(_canonical_json_bytes(value))


def _request_projection(value: object) -> dict[str, object]:
    if type(value) is not dict:
        _fail()
    allowed = {
        "model", "messages", "stream", "return_token_ids", "chat_template_kwargs",
        "temperature", "top_p", "top_k", "seed", "max_tokens",
    }
    if any(type(key) is not str or key not in allowed for key in value):
        _fail()
    return _validate_base_request({"model": value.get("model"), "messages": value.get("messages")})


def validate_corpus_document(
    value: object, *, public_synthetic_authority: object | None = None,
) -> dict[str, object]:
    """Validate the bounded local corpus without exposing protected content."""
    if (type(value) is not dict
            or set(value) != {"schema_version", "corpus_role", "prompts"}
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or type(value.get("corpus_role")) is not str
            or value.get("corpus_role") not in _CORPUS_ROLES
            or type(value.get("prompts")) is not list
            or not 1 <= len(value["prompts"]) <= MAX_CORPUS_PROMPTS):
        _fail()
    role = value["corpus_role"]
    prompt_ids: set[str] = set()
    for prompt in value["prompts"]:
        expected_keys = {"prompt_id", "request_sha256", "strata"}
        if role == "public_synthetic":
            expected_keys.add("request")
        if (type(prompt) is not dict or set(prompt) != expected_keys
                or any(type(key) is not str for key in prompt)):
            _fail()
        prompt_id = prompt.get("prompt_id")
        if not _is_safe_identifier(prompt_id) or prompt_id in prompt_ids:
            _fail()
        prompt_ids.add(prompt_id)
        if not _is_digest(prompt.get("request_sha256")):
            _fail()
        _validate_strata(prompt.get("strata"))
        if role == "public_synthetic":
            request = prompt.get("request")
            exact_request = _validate_base_request(request)
            if canonical_json_sha256(exact_request) != prompt["request_sha256"]:
                _fail()
    corpus_bytes = _canonical_json_bytes(value)
    if len(corpus_bytes) > MAX_RAW_CORPUS_BYTES:
        _fail()
    if role == "public_synthetic":
        authority = public_synthetic_authority
        if (type(authority) is not dict
                or set(authority) != {"schema_version", "authority_type", "corpus_sha256"}
                or any(type(key) is not str for key in authority)
                or type(authority.get("schema_version")) is not int
                or authority.get("schema_version") != 1
                or type(authority.get("authority_type")) is not str
                or authority.get("authority_type") != "audited_local_public_synthetic_v1"
                or authority.get("corpus_sha256") != hashlib.sha256(corpus_bytes).hexdigest()):
            _fail()
    elif public_synthetic_authority is not None:
        _fail()
    return json.loads(corpus_bytes)


def _corpus_projection(corpus: Mapping[str, object]) -> dict[str, object]:
    prompts = []
    for prompt in corpus["prompts"]:  # type: ignore[index]
        prompts.append({
            "prompt_id": prompt["prompt_id"],
            "request_sha256": prompt["request_sha256"],
            "strata": dict(prompt["strata"]),
        })
    return {
        "schema_version": 1,
        "corpus_role": corpus["corpus_role"],
        "ordered_prompts": prompts,
        "corpus_sha256": canonical_json_sha256(corpus),
    }


def _traced_arms() -> list[dict[str, object]]:
    values = (
        ("A", "inherit", None),
        ("B", "medium", None),
        ("C", "inherit", 8192),
        ("D", "medium", 8192),
    )
    return [{
        "arm_id": arm_id,
        "request_controls_v1": request_controls_to_dict(RequestControls(
            True, effort, cap, CAPTURE_PROTOCOL, 512,
        )),
    } for arm_id, effort, cap in values]


def _validate_model_identity(value: object) -> dict[str, object]:
    keys = {"model_id", "model_revision", "tokenizer_sha256", "chat_template_sha256"}
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("model_id")) is not str
            or value.get("model_id") != "Qwen/Qwen3.8-27B-FP8"
            or type(value.get("model_revision")) is not str
            or len(value["model_revision"]) != 40
            or not set(value["model_revision"]).issubset(_DIGEST_CHARS)
            or not _is_digest(value.get("tokenizer_sha256"))
            or not _is_digest(value.get("chat_template_sha256"))):
        _fail()
    return dict(value)


def _validate_seeds(value: object) -> list[int]:
    if (type(value) is not list or len(value) != 3
            or any(type(seed) is not int or seed < 0 for seed in value)
            or len(set(value)) != 3):
        _fail()
    return list(value)


def _balanced_request_order(
    prompts: list[dict[str, object]], seeds: list[int],
) -> list[dict[str, object]]:
    arms = ("A", "B", "C", "D")
    rows: list[dict[str, object]] = []
    block = 0
    for prompt in prompts:
        for seed in seeds:
            rotation = block % len(arms)
            order = arms[rotation:] + arms[:rotation]
            for position, arm_id in enumerate(order):
                rows.append({
                    "order_index": len(rows),
                    "prompt_id": prompt["prompt_id"],
                    "seed": seed,
                    "position": position,
                    "arm_id": arm_id,
                })
            block += 1
    return rows


def build_replay_manifest(
    corpus_document: object, *, model_identity: object,
    server_identity_v1: object, seeds: object,
    public_synthetic_authority: object | None = None,
    token_id_capture_authority: object | None = None,
    run_challenge_sha256: object = None,
    endpoint_fingerprint_sha256: object = None,
) -> dict[str, object]:
    corpus = validate_corpus_document(
        corpus_document, public_synthetic_authority=public_synthetic_authority)
    if len(corpus["prompts"]) < MIN_REPLAY_PROMPTS:  # type: ignore[arg-type]
        _fail()
    model = _validate_model_identity(model_identity)
    try:
        server = validated_server_identity_v1(server_identity_v1)
    except (TypeError, ValueError):
        _fail()
    if (server["model_revision"] != model["model_revision"]
            or server["tokenizer_sha256"] != model["tokenizer_sha256"]
            or server["chat_template_sha256"] != model["chat_template_sha256"]):
        _fail()
    exact_seeds = _validate_seeds(seeds)
    projected = _corpus_projection(corpus)
    if (not _is_digest(run_challenge_sha256)
            or run_challenge_sha256 == ZERO_SHA256
            or not _is_digest(endpoint_fingerprint_sha256)
            or endpoint_fingerprint_sha256 == ZERO_SHA256):
        _fail()
    if (type(token_id_capture_authority) is not dict
            or set(token_id_capture_authority) != {
                "schema_version", "authority_type", "corpus_sha256"}
            or any(type(key) is not str for key in token_id_capture_authority)
            or type(token_id_capture_authority.get("schema_version")) is not int
            or token_id_capture_authority.get("schema_version") != 1
            or type(token_id_capture_authority.get("authority_type")) is not str
            or token_id_capture_authority.get("authority_type")
            != "audited_replay_token_ids_v1"
            or token_id_capture_authority.get("corpus_sha256")
            != projected["corpus_sha256"]):
        _fail()
    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "capture_protocol": CAPTURE_PROTOCOL,
        "corpus": projected,
        "model_identity": model,
        "arms": _traced_arms(),
        "sampling_controls": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "token_id_capture_authority": dict(token_id_capture_authority),
        "run_challenge_sha256": run_challenge_sha256,
        "endpoint_fingerprint_sha256": endpoint_fingerprint_sha256,
        "seeds": exact_seeds,
        "request_order": _balanced_request_order(projected["ordered_prompts"], exact_seeds),
        "capture_contract": {
            "response_mode": "non_streaming",
            "server_token_source": "native_vllm_return_token_ids",
            "local_retokenization": "forbidden",
            "raw_content_policy": "public_synthetic_separate_authority_only",
            "max_prompts": MAX_CORPUS_PROMPTS,
            "max_token_ids_per_array": MAX_TOKEN_IDS_PER_ARRAY,
        },
        "server_identity_v1": server,
        "server_identity_sha256": canonical_json_sha256(server),
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)
    _validate_manifest(manifest)
    return manifest


def _validate_projected_corpus(value: object) -> dict[str, object]:
    keys = {"schema_version", "corpus_role", "ordered_prompts", "corpus_sha256"}
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or type(value.get("corpus_role")) is not str
            or value.get("corpus_role") not in _CORPUS_ROLES
            or type(value.get("ordered_prompts")) is not list
            or not MIN_REPLAY_PROMPTS <= len(value["ordered_prompts"]) <= MAX_CORPUS_PROMPTS
            or not _is_digest(value.get("corpus_sha256"))):
        _fail()
    ids: set[str] = set()
    for prompt in value["ordered_prompts"]:
        if (type(prompt) is not dict
                or set(prompt) != {"prompt_id", "request_sha256", "strata"}
                or any(type(key) is not str for key in prompt)
                or not _is_safe_identifier(prompt.get("prompt_id"))
                or prompt["prompt_id"] in ids
                or not _is_digest(prompt.get("request_sha256"))):
            _fail()
        ids.add(prompt["prompt_id"])
        _validate_strata(prompt.get("strata"))
    if value["corpus_role"] in {"protected", "default"}:
        source = {
            "schema_version": 1,
            "corpus_role": value["corpus_role"],
            "prompts": value["ordered_prompts"],
        }
        if canonical_json_sha256(source) != value["corpus_sha256"]:
            _fail()
    return json.loads(_canonical_json_bytes(value))


def _validate_manifest(value: object) -> dict[str, object]:
    keys = {
        "schema_version", "capture_protocol", "corpus", "model_identity", "arms",
        "sampling_controls", "token_id_capture_authority", "seeds", "request_order",
        "capture_contract", "server_identity_v1",
        "server_identity_sha256", "run_challenge_sha256",
        "endpoint_fingerprint_sha256", "manifest_sha256",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != MANIFEST_SCHEMA_VERSION
            or type(value.get("capture_protocol")) is not str
            or value.get("capture_protocol") != CAPTURE_PROTOCOL
            or not _is_digest(value.get("run_challenge_sha256"))
            or value.get("run_challenge_sha256") == ZERO_SHA256
            or not _is_digest(value.get("endpoint_fingerprint_sha256"))
            or value.get("endpoint_fingerprint_sha256") == ZERO_SHA256):
        _fail()
    supplied_digest = value.get("manifest_sha256")
    unsigned = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if not _is_digest(supplied_digest) or canonical_json_sha256(unsigned) != supplied_digest:
        _fail()
    corpus = _validate_projected_corpus(value.get("corpus"))
    model = _validate_model_identity(value.get("model_identity"))
    seeds = _validate_seeds(value.get("seeds"))
    if not _exact_value(value.get("arms"), _traced_arms()):
        _fail()
    if not _exact_value(value.get("sampling_controls"), {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20,
    }):
        _fail()
    authority = value.get("token_id_capture_authority")
    if (type(authority) is not dict
            or set(authority) != {"schema_version", "authority_type", "corpus_sha256"}
            or any(type(key) is not str for key in authority)
            or type(authority.get("schema_version")) is not int
            or authority.get("schema_version") != 1
            or type(authority.get("authority_type")) is not str
            or authority.get("authority_type") != "audited_replay_token_ids_v1"
            or authority.get("corpus_sha256") != corpus["corpus_sha256"]):
        _fail()
    try:
        server = validated_server_identity_v1(value.get("server_identity_v1"))
    except (TypeError, ValueError):
        _fail()
    if (value.get("server_identity_sha256") != canonical_json_sha256(server)
            or server["model_revision"] != model["model_revision"]
            or server["tokenizer_sha256"] != model["tokenizer_sha256"]
            or server["chat_template_sha256"] != model["chat_template_sha256"]):
        _fail()
    expected_capture = {
        "response_mode": "non_streaming",
        "server_token_source": "native_vllm_return_token_ids",
        "local_retokenization": "forbidden",
        "raw_content_policy": "public_synthetic_separate_authority_only",
        "max_prompts": MAX_CORPUS_PROMPTS,
        "max_token_ids_per_array": MAX_TOKEN_IDS_PER_ARRAY,
    }
    if not _exact_value(value.get("capture_contract"), expected_capture):
        _fail()
    expected_order = _balanced_request_order(corpus["ordered_prompts"], seeds)
    if not _exact_value(value.get("request_order"), expected_order):
        _fail()
    return json.loads(_canonical_json_bytes(value))


def _read_regular_file(path: Path, *, max_bytes: int = 8_388_608) -> bytes:
    try:
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_size < 0 or before.st_size > max_bytes):
            _fail()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            identity = (opened.st_dev, opened.st_ino, opened.st_size,
                        opened.st_mtime_ns, opened.st_ctime_ns, opened.st_nlink)
            expected = (before.st_dev, before.st_ino, before.st_size,
                        before.st_mtime_ns, before.st_ctime_ns, before.st_nlink)
            if identity != expected or not stat.S_ISREG(opened.st_mode):
                _fail()
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, min(65_536, max_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    _fail()
            after = os.fstat(fd)
            if ((after.st_dev, after.st_ino, after.st_size,
                 after.st_mtime_ns, after.st_ctime_ns, after.st_nlink) != identity):
                _fail()
            return b"".join(chunks)
        finally:
            os.close(fd)
    except ReplayContractError:
        raise
    except (OSError, ValueError):
        _fail()


def _strict_json_file(path: Path) -> object:
    try:
        return json.loads(_read_regular_file(path), parse_constant=lambda _: _fail())
    except ReplayContractError:
        raise
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        _fail()


def load_replay_manifest(
    path: Path | str, *, expected_manifest_sha256: object | None = None,
) -> dict[str, object]:
    manifest = _validate_manifest(_strict_json_file(Path(path)))
    if expected_manifest_sha256 is not None and (
        not _is_digest(expected_manifest_sha256)
        or expected_manifest_sha256 == ZERO_SHA256
        or manifest["manifest_sha256"] != expected_manifest_sha256
    ):
        _fail()
    return manifest


def _write_all(fd: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        written = os.write(fd, data[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _atomic_create(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    temp_path = Path(raw_temp)
    try:
        _write_all(fd, data)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def _atomic_replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    temp_path = Path(raw_temp)
    try:
        _write_all(fd, data)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def create_replay_manifest(path: Path | str, manifest: object) -> str:
    validated = _validate_manifest(manifest)
    _atomic_create(Path(path), _canonical_json_bytes(validated) + b"\n")
    return validated["manifest_sha256"]


def _exact_nonnegative_int(value: object) -> int:
    if type(value) is not int or value < 0:
        _fail()
    return value


def _exact_token_array(value: object) -> list[int]:
    if (type(value) is not list or len(value) > MAX_TOKEN_IDS_PER_ARRAY
            or any(type(item) is not int or item < 0 for item in value)):
        _fail()
    return list(value)


def extract_exact_vllm_token_ids(
    request_payload: object, response_payload: object,
) -> dict[str, object]:
    """Extract only vLLM 0.19 native non-streaming IDs; never retokenize."""
    if (type(request_payload) is not dict
            or request_payload.get("stream") is not False
            or request_payload.get("return_token_ids") is not True
            or type(response_payload) is not dict):
        _fail()
    response_id = response_payload.get("id")
    if not _is_safe_identifier(response_id):
        _fail()
    prompt_ids = _exact_token_array(response_payload.get("prompt_token_ids"))
    choices = response_payload.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        _fail()
    choice = choices[0]
    if type(choice.get("index")) is not int or choice.get("index") != 0:
        _fail()
    generated_ids = _exact_token_array(choice.get("token_ids"))
    finish_reason = choice.get("finish_reason")
    if type(finish_reason) is not str or finish_reason not in _FINISH_REASONS:
        _fail()
    usage = response_payload.get("usage")
    if type(usage) is not dict:
        _fail()
    prompt_tokens = _exact_nonnegative_int(usage.get("prompt_tokens"))
    completion_tokens = _exact_nonnegative_int(usage.get("completion_tokens"))
    total_tokens = _exact_nonnegative_int(usage.get("total_tokens"))
    if (len(prompt_ids) != prompt_tokens or len(generated_ids) != completion_tokens
            or total_tokens != prompt_tokens + completion_tokens):
        _fail()
    return {
        "response_id": response_id,
        "choice_index": 0,
        "raw_prompt_token_ids": prompt_ids,
        "raw_generated_token_ids": generated_ids,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def _derive_outcome_class(response_payload: object) -> str:
    if type(response_payload) is not dict:
        _fail()
    choices = response_payload.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        _fail()
    message = choices[0].get("message")
    if type(message) is not dict:
        return "empty_response"
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        if type(tool_calls) is not list or not tool_calls:
            return "malformed_tool_call"
        for call in tool_calls:
            if (type(call) is not dict or set(call) != {"id", "type", "function"}
                    or not _is_safe_identifier(call.get("id"))
                    or call.get("type") != "function"
                    or type(call.get("function")) is not dict
                    or set(call["function"]) != {"name", "arguments"}
                    or call["function"].get("name") != "python"
                    or type(call["function"].get("arguments")) is not str):
                return "malformed_tool_call"
        return "success_tool_call"
    content = message.get("content")
    return "success_content" if type(content) is str and bool(content) else "empty_response"


def _validate_realized_controls(value: object) -> dict[str, object]:
    keys = {
        "reasoning_effort", "max_tokens_present", "max_tokens", "enable_thinking",
        "prompt_reply_reserve_tokens",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("reasoning_effort")) is not str
            or value.get("reasoning_effort") not in {"inherit", "xhigh", "medium", "low"}
            or type(value.get("max_tokens_present")) is not bool
            or (value.get("max_tokens") is not None
                and (type(value.get("max_tokens")) is not int
                     or value.get("max_tokens") not in {4096, 8192}))
            or value.get("max_tokens_present") is not (value.get("max_tokens") is not None)
            or value.get("enable_thinking") is not True
            or type(value.get("prompt_reply_reserve_tokens")) is not int
            or value.get("prompt_reply_reserve_tokens") != 512):
        _fail()
    return dict(value)


def _validate_trace_record(value: object) -> dict[str, object]:
    keys = {
        "trace_schema_version", "record_id", "prompt_id", "response_id",
        "choice_index", "request_sha256", "request_controls_sha256",
        "authorized_request_sha256",
        "server_identity_sha256", "raw_prompt_token_ids", "raw_generated_token_ids",
        "finish_reason", "usage", "latency_monotonic_seconds", "seed",
        "realized_controls", "outcome_class", "run_challenge_sha256",
        "request_correlation_id",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("trace_schema_version")) is not int
            or value.get("trace_schema_version") != TRACE_SCHEMA_VERSION
            or not _is_digest(value.get("record_id"))
            or not _is_safe_identifier(value.get("prompt_id"))
            or not _is_safe_identifier(value.get("response_id"))
            or type(value.get("choice_index")) is not int or value.get("choice_index") != 0
            or not _is_digest(value.get("request_sha256"))
            or not _is_digest(value.get("authorized_request_sha256"))
            or not _is_digest(value.get("request_controls_sha256"))
            or not _is_digest(value.get("server_identity_sha256"))
            or not _is_digest(value.get("run_challenge_sha256"))
            or not _is_digest(value.get("request_correlation_id"))
            or type(value.get("finish_reason")) is not str
            or value.get("finish_reason") not in _FINISH_REASONS
            or type(value.get("latency_monotonic_seconds")) is not float
            or not math.isfinite(value["latency_monotonic_seconds"])
            or value["latency_monotonic_seconds"] < 0
            or type(value.get("seed")) is not int or value["seed"] < 0
            or type(value.get("outcome_class")) is not str
            or value.get("outcome_class") not in _OUTCOME_CLASSES):
        _fail()
    _exact_token_array(value.get("raw_prompt_token_ids"))
    _exact_token_array(value.get("raw_generated_token_ids"))
    usage = value.get("usage")
    if type(usage) is not dict or set(usage) != {
        "prompt_tokens", "completion_tokens", "total_tokens",
    }:
        _fail()
    p = _exact_nonnegative_int(usage.get("prompt_tokens"))
    c = _exact_nonnegative_int(usage.get("completion_tokens"))
    total = _exact_nonnegative_int(usage.get("total_tokens"))
    if (p != len(value["raw_prompt_token_ids"])
            or c != len(value["raw_generated_token_ids"]) or total != p + c):
        _fail()
    _validate_realized_controls(value.get("realized_controls"))
    unsigned = {key: item for key, item in value.items() if key != "record_id"}
    if canonical_json_sha256(unsigned) != value["record_id"]:
        _fail()
    return json.loads(_canonical_json_bytes(value))


def _head_path(trace_dir: Path) -> Path:
    return trace_dir / "trace-head.json"


def _initial_head(manifest_sha256: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "manifest_sha256": manifest_sha256,
        "record_count": 0,
        "last_envelope_sha256": manifest_sha256,
    }


def _validate_head(value: object, manifest_sha256: str) -> dict[str, object]:
    if (type(value) is not dict
            or set(value) != {"schema_version", "manifest_sha256", "record_count",
                              "last_envelope_sha256"}
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int or value.get("schema_version") != 1
            or value.get("manifest_sha256") != manifest_sha256
            or type(value.get("record_count")) is not int or value["record_count"] < 0
            or not _is_digest(value.get("last_envelope_sha256"))):
        _fail()
    return dict(value)


def _read_trace(
    trace_dir: Path, manifest_sha256: str, *, allow_final: bool = False,
) -> list[dict[str, object]]:
    try:
        directory_stat = trace_dir.lstat()
    except OSError:
        _fail()
    if not stat.S_ISDIR(directory_stat.st_mode):
        _fail()
    allowed_special = {"trace-head.json"}
    if allow_final:
        allowed_special.add("trace-final.json")
    paths = list(trace_dir.iterdir())
    unexpected = [path for path in paths
                  if path.name not in allowed_special and not (
                      len(path.name) == 17 and path.name[:12].isdigit()
                      and path.name.endswith(".json"))]
    if unexpected:
        _fail()
    head = _validate_head(_strict_json_file(_head_path(trace_dir)), manifest_sha256)
    record_paths = sorted(path for path in paths
                          if len(path.name) == 17 and path.name[:12].isdigit()
                          and path.name.endswith(".json"))
    if len(record_paths) != head["record_count"]:
        _fail()
    envelopes: list[dict[str, object]] = []
    previous = manifest_sha256
    for sequence, path in enumerate(record_paths):
        if path.name != f"{sequence:012d}.json":
            _fail()
        envelope = _strict_json_file(path)
        keys = {"schema_version", "sequence", "manifest_sha256",
                "previous_record_sha256", "record", "record_sha256"}
        if (type(envelope) is not dict or set(envelope) != keys
                or any(type(key) is not str for key in envelope)
                or type(envelope.get("schema_version")) is not int
                or envelope.get("schema_version") != 1
                or type(envelope.get("sequence")) is not int
                or envelope.get("sequence") != sequence
                or envelope.get("manifest_sha256") != manifest_sha256
                or envelope.get("previous_record_sha256") != previous):
            _fail()
        record = _validate_trace_record(envelope.get("record"))
        if envelope.get("record_sha256") != canonical_json_sha256(record):
            _fail()
        exact = json.loads(_canonical_json_bytes(envelope))
        previous = canonical_json_sha256(exact)
        envelopes.append(exact)
    if head["last_envelope_sha256"] != previous:
        _fail()
    try:
        final_directory_stat = trace_dir.lstat()
        final_names = {path.name for path in trace_dir.iterdir()}
    except OSError:
        _fail()
    if ((final_directory_stat.st_dev, final_directory_stat.st_ino,
         stat.S_IFMT(final_directory_stat.st_mode))
            != (directory_stat.st_dev, directory_stat.st_ino,
                stat.S_IFMT(directory_stat.st_mode))
            or final_names != {path.name for path in paths}):
        _fail()
    return envelopes


class AtomicTraceLog:
    """Append immutable record files and atomically advance a fail-closed head."""

    def __init__(self, trace_dir: Path | str, manifest_sha256: object):
        if not _is_digest(manifest_sha256) or manifest_sha256 == ZERO_SHA256:
            _fail()
        self.trace_dir = Path(trace_dir)
        self.manifest_sha256 = manifest_sha256
        self._lock = threading.Lock()
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(self.trace_dir.lstat().st_mode):
            _fail()
        head_path = _head_path(self.trace_dir)
        if not head_path.exists():
            _atomic_create(
                head_path, _canonical_json_bytes(_initial_head(manifest_sha256)) + b"\n")
        _read_trace(self.trace_dir, self.manifest_sha256)

    def append(
        self, record: object, *, expected_sequence: int | None = None,
    ) -> dict[str, object]:
        exact_record = _validate_trace_record(record)
        with self._lock:
            envelopes = _read_trace(self.trace_dir, self.manifest_sha256)
            sequence = len(envelopes)
            if expected_sequence is not None and sequence != expected_sequence:
                _fail()
            previous = (self.manifest_sha256 if not envelopes
                        else canonical_json_sha256(envelopes[-1]))
            envelope: dict[str, object] = {
                "schema_version": 1,
                "sequence": sequence,
                "manifest_sha256": self.manifest_sha256,
                "previous_record_sha256": previous,
                "record": exact_record,
                "record_sha256": canonical_json_sha256(exact_record),
            }
            target = self.trace_dir / f"{sequence:012d}.json"
            _atomic_create(target, _canonical_json_bytes(envelope) + b"\n")
            head = {
                "schema_version": 1,
                "manifest_sha256": self.manifest_sha256,
                "record_count": sequence + 1,
                "last_envelope_sha256": canonical_json_sha256(envelope),
            }
            _atomic_replace(_head_path(self.trace_dir), _canonical_json_bytes(head) + b"\n")
            return json.loads(_canonical_json_bytes(envelope))

    def finalize(self, *, expected_record_count: int, run_challenge_sha256: str) -> dict[str, object]:
        with self._lock:
            envelopes = _read_trace(self.trace_dir, self.manifest_sha256)
            if len(envelopes) != expected_record_count:
                _fail()
            response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
            if len(response_ids) != len(set(response_ids)):
                _fail()
            unsigned: dict[str, object] = {
                "schema_version": 1,
                "manifest_sha256": self.manifest_sha256,
                "run_challenge_sha256": run_challenge_sha256,
                "record_count": expected_record_count,
                "last_envelope_sha256": (
                    canonical_json_sha256(envelopes[-1]) if envelopes
                    else self.manifest_sha256),
                "response_ids_sha256": canonical_json_sha256(response_ids),
            }
            commitment = dict(unsigned)
            commitment["final_commitment_sha256"] = canonical_json_sha256(unsigned)
            _atomic_create(
                self.trace_dir / "trace-final.json",
                _canonical_json_bytes(commitment) + b"\n",
            )
            return commitment


def append_exact_trace_response(
    *, log: AtomicTraceLog, manifest: object, order_index: object,
    request: object, response: object, latency_monotonic_seconds: object,
    run_challenge_sha256: object, request_correlation_id: object,
    realized_server_identity_v1: object,
) -> dict[str, object]:
    exact_manifest = _validate_manifest(manifest)
    if (log.manifest_sha256 != exact_manifest["manifest_sha256"]
            or type(order_index) is not int
            or not 0 <= order_index < len(exact_manifest["request_order"])
            or type(latency_monotonic_seconds) not in {int, float}
            or type(latency_monotonic_seconds) is bool
            or not math.isfinite(float(latency_monotonic_seconds))
            or float(latency_monotonic_seconds) < 0
            or run_challenge_sha256 != exact_manifest["run_challenge_sha256"]
            or not _is_digest(request_correlation_id)):
        _fail()
    try:
        realized_identity = validated_server_identity_v1(realized_server_identity_v1)
    except (TypeError, ValueError):
        _fail()
    if (not _exact_value(realized_identity, exact_manifest["server_identity_v1"])
            or canonical_json_sha256(realized_identity)
            != exact_manifest["server_identity_sha256"]):
        _fail()
    order = exact_manifest["request_order"][order_index]
    arm = next(item for item in exact_manifest["arms"] if item["arm_id"] == order["arm_id"])
    control = arm["request_controls_v1"]
    if type(request) is not dict:
        _fail()
    nested = request.get("chat_template_kwargs")
    expected_nested = {"enable_thinking": True}
    if control["reasoning_effort"] != "inherit":
        expected_nested["reasoning_effort"] = control["reasoning_effort"]
    cap = control["max_output_tokens"]
    expected_sampling = exact_manifest["sampling_controls"]
    prompt = next(
        item for item in exact_manifest["corpus"]["ordered_prompts"]
        if item["prompt_id"] == order["prompt_id"])
    projection = _request_projection(request)
    request_sha256 = canonical_json_sha256(request)
    expected_correlation = _correlation_id(
        exact_manifest["manifest_sha256"], exact_manifest["run_challenge_sha256"],
        order_index, request_sha256)
    if (not _exact_value(nested, expected_nested)
            or "reasoning_effort" in request
            or ("max_tokens" in request) is not (cap is not None)
            or request.get("max_tokens") != cap
            or request.get("model") != exact_manifest["model_identity"]["model_id"]
            or type(request.get("seed")) is not int
            or request.get("seed") != order["seed"]
            or type(request.get("temperature")) is not float
            or request.get("temperature") != expected_sampling["temperature"]
            or type(request.get("top_p")) is not float
            or request.get("top_p") != expected_sampling["top_p"]
            or type(request.get("top_k")) is not int
            or request.get("top_k") != expected_sampling["top_k"]
            or canonical_json_sha256(projection) != prompt["request_sha256"]
            or request_correlation_id != expected_correlation):
        _fail()
    token_evidence = extract_exact_vllm_token_ids(request, response)
    existing = _read_trace(log.trace_dir, log.manifest_sha256)
    if any(envelope["record"]["response_id"] == token_evidence["response_id"]
           for envelope in existing):
        _fail()
    outcome_class = _derive_outcome_class(response)
    record: dict[str, object] = {
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "record_id": ZERO_SHA256,
        "prompt_id": order["prompt_id"],
        "response_id": token_evidence["response_id"],
        "choice_index": token_evidence["choice_index"],
        "request_sha256": request_sha256,
        "authorized_request_sha256": prompt["request_sha256"],
        "request_controls_sha256": canonical_json_sha256(control),
        "server_identity_sha256": exact_manifest["server_identity_sha256"],
        "run_challenge_sha256": run_challenge_sha256,
        "request_correlation_id": request_correlation_id,
        "raw_prompt_token_ids": token_evidence["raw_prompt_token_ids"],
        "raw_generated_token_ids": token_evidence["raw_generated_token_ids"],
        "finish_reason": token_evidence["finish_reason"],
        "usage": token_evidence["usage"],
        "latency_monotonic_seconds": float(latency_monotonic_seconds),
        "seed": order["seed"],
        "realized_controls": {
            "reasoning_effort": control["reasoning_effort"],
            "max_tokens_present": cap is not None,
            "max_tokens": cap,
            "enable_thinking": True,
            "prompt_reply_reserve_tokens": control["prompt_reply_reserve_tokens"],
        },
        "outcome_class": outcome_class,
    }
    record["record_id"] = canonical_json_sha256({
        key: item for key, item in record.items() if key != "record_id"
    })
    return log.append(record, expected_sequence=order_index)


def _correlation_id(
    manifest_sha256: str, run_challenge_sha256: str,
    order_index: int | str, request_sha256: str,
) -> str:
    return canonical_json_sha256({
        "manifest_sha256": manifest_sha256,
        "run_challenge_sha256": run_challenge_sha256,
        "order_index": order_index,
        "request_sha256": request_sha256,
    })


def _validate_request_before_network(
    manifest: dict[str, object], order_index: object, request: object,
) -> str:
    if (type(order_index) is not int
            or not 0 <= order_index < len(manifest["request_order"])):
        _fail()
    order = manifest["request_order"][order_index]
    arm = next(item for item in manifest["arms"] if item["arm_id"] == order["arm_id"])
    control = arm["request_controls_v1"]
    if type(request) is not dict:
        _fail()
    nested = request.get("chat_template_kwargs")
    expected_nested = {"enable_thinking": True}
    if control["reasoning_effort"] != "inherit":
        expected_nested["reasoning_effort"] = control["reasoning_effort"]
    cap = control["max_output_tokens"]
    sampling = manifest["sampling_controls"]
    prompt = next(item for item in manifest["corpus"]["ordered_prompts"]
                  if item["prompt_id"] == order["prompt_id"])
    projection = _request_projection(request)
    if (not _exact_value(nested, expected_nested)
            or request.get("stream") is not False
            or request.get("return_token_ids") is not True
            or "reasoning_effort" in request
            or ("max_tokens" in request) is not (cap is not None)
            or request.get("max_tokens") != cap
            or type(request.get("seed")) is not int or request.get("seed") != order["seed"]
            or type(request.get("temperature")) is not float
            or request.get("temperature") != sampling["temperature"]
            or type(request.get("top_p")) is not float
            or request.get("top_p") != sampling["top_p"]
            or type(request.get("top_k")) is not int
            or request.get("top_k") != sampling["top_k"]
            or canonical_json_sha256(projection) != prompt["request_sha256"]):
        _fail()
    return canonical_json_sha256(request)


def _http_identity_transport(endpoint: str, bearer: str, correlation: str) -> dict[str, object]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/identity", method="GET",
        headers={"Authorization": f"Bearer {bearer}",
                 "X-ARC3-Replay-Challenge": correlation},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
            echoed = response.headers.get("X-ARC3-Replay-Challenge")
    except Exception:  # noqa: BLE001 - generic boundary must not leak backend details
        _fail()
    return {"identity": payload, "correlation_id": echoed}


def _http_chat_transport(
    endpoint: str, bearer: str, correlation: str, request_payload: dict[str, object],
) -> dict[str, object]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions", method="POST",
        data=_canonical_json_bytes(request_payload),
        headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json",
                 "X-ARC3-Replay-Challenge": correlation},
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            payload = json.loads(response.read())
            echoed = response.headers.get("X-ARC3-Replay-Challenge")
    except Exception:  # noqa: BLE001 - generic boundary must not leak backend details
        _fail()
    return {"response": payload, "correlation_id": echoed}


class ReplayCaptureSession:
    """One parent-challenged, manifest-gated capture session."""

    @classmethod
    def from_paths(
        cls, *, manifest_path: Path | str, expected_manifest_sha256: object,
        corpus_path: Path | str, trace_dir: Path | str, run_challenge: object,
        endpoint: object, bearer_token: object,
        identity_transport: Callable[..., object] | None = None,
        chat_transport: Callable[..., object] | None = None,
        public_synthetic_authority_path: Path | str | None = None,
    ) -> "ReplayCaptureSession":
        manifest = load_replay_manifest(
            manifest_path, expected_manifest_sha256=expected_manifest_sha256)
        if (type(run_challenge) is not str or len(run_challenge) != 64
                or not set(run_challenge).issubset(_DIGEST_CHARS)):
            _fail()
        try:
            challenge_digest = hashlib.sha256(bytes.fromhex(run_challenge)).hexdigest()
        except ValueError:
            _fail()
        if challenge_digest != manifest["run_challenge_sha256"]:
            _fail()
        fingerprint = _endpoint_fingerprint(endpoint)
        if canonical_json_sha256(fingerprint) != manifest["endpoint_fingerprint_sha256"]:
            _fail()
        if type(bearer_token) is not str or not bearer_token or any(
                char.isspace() for char in bearer_token):
            _fail()
        authority = (None if public_synthetic_authority_path is None
                     else _strict_json_file(Path(public_synthetic_authority_path)))
        corpus = validate_corpus_document(
            _strict_json_file(Path(corpus_path)), public_synthetic_authority=authority)
        if (canonical_json_sha256(corpus) != manifest["corpus"]["corpus_sha256"]
                or not _exact_value(
                    _corpus_projection(corpus)["ordered_prompts"],
                    manifest["corpus"]["ordered_prompts"])):
            _fail()
        log = AtomicTraceLog(trace_dir, manifest["manifest_sha256"])
        return cls(
            manifest=manifest, corpus=corpus, log=log,
            endpoint=endpoint, bearer_token=bearer_token,
            challenge_digest=challenge_digest,
            identity_transport=identity_transport or _http_identity_transport,
            chat_transport=chat_transport or _http_chat_transport,
        )

    def __init__(
        self, *, manifest: dict[str, object], corpus: dict[str, object],
        log: AtomicTraceLog, endpoint: str, bearer_token: str,
        challenge_digest: str, identity_transport: Callable[..., object],
        chat_transport: Callable[..., object],
    ) -> None:
        self.manifest = manifest
        self.corpus = corpus
        self.log = log
        self._endpoint = endpoint
        self._bearer_token = bearer_token
        self._challenge_digest = challenge_digest
        self._identity_transport = identity_transport
        self._chat_transport = chat_transport
        self._realized_identity: dict[str, object] | None = None

    def _identity(self) -> dict[str, object]:
        if self._realized_identity is not None:
            return self._realized_identity
        correlation = _correlation_id(
            self.manifest["manifest_sha256"], self._challenge_digest,
            "identity", self.manifest["server_identity_sha256"])
        result = self._identity_transport(
            self._endpoint, self._bearer_token, correlation)
        if (type(result) is not dict or set(result) != {"identity", "correlation_id"}
                or result.get("correlation_id") != correlation):
            _fail()
        try:
            identity = validated_server_identity_v1(result.get("identity"))
        except (TypeError, ValueError):
            _fail()
        if (not _exact_value(identity, self.manifest["server_identity_v1"])
                or canonical_json_sha256(identity)
                != self.manifest["server_identity_sha256"]):
            _fail()
        self._realized_identity = identity
        return identity

    def capture(self, order_index: int, request: dict[str, object]) -> dict[str, object]:
        request_sha256 = _validate_request_before_network(
            self.manifest, order_index, request)
        if len(_read_trace(self.log.trace_dir, self.log.manifest_sha256)) != order_index:
            _fail()
        correlation = _correlation_id(
            self.manifest["manifest_sha256"], self._challenge_digest,
            order_index, request_sha256)
        identity = self._identity()
        started = time.monotonic()
        result = self._chat_transport(
            self._endpoint, self._bearer_token, correlation, request)
        latency = time.monotonic() - started
        if (type(result) is not dict or set(result) != {"response", "correlation_id"}
                or result.get("correlation_id") != correlation):
            _fail()
        return append_exact_trace_response(
            log=self.log, manifest=self.manifest, order_index=order_index,
            request=request, response=result["response"],
            latency_monotonic_seconds=latency,
            run_challenge_sha256=self._challenge_digest,
            request_correlation_id=correlation,
            realized_server_identity_v1=identity,
        )

    def public_request(self, order_index: int) -> dict[str, object]:
        if self.corpus["corpus_role"] != "public_synthetic":
            _fail()
        order = self.manifest["request_order"][order_index]
        prompt = next(item for item in self.corpus["prompts"]
                      if item["prompt_id"] == order["prompt_id"])
        arm = next(item for item in self.manifest["arms"]
                   if item["arm_id"] == order["arm_id"])
        request = json.loads(_canonical_json_bytes(prompt["request"]))
        control = arm["request_controls_v1"]
        request.update({
            "stream": False, "return_token_ids": True,
            "temperature": self.manifest["sampling_controls"]["temperature"],
            "top_p": self.manifest["sampling_controls"]["top_p"],
            "top_k": self.manifest["sampling_controls"]["top_k"],
            "seed": order["seed"],
            "chat_template_kwargs": {"enable_thinking": True},
        })
        if control["reasoning_effort"] != "inherit":
            request["chat_template_kwargs"]["reasoning_effort"] = control["reasoning_effort"]
        if control["max_output_tokens"] is not None:
            request["max_tokens"] = control["max_output_tokens"]
        _validate_request_before_network(self.manifest, order_index, request)
        return request

    def finalize(self) -> dict[str, object]:
        return self.log.finalize(
            expected_record_count=len(self.manifest["request_order"]),
            run_challenge_sha256=self._challenge_digest,
        )


def _validate_schedule_envelopes(
    envelopes: list[dict[str, object]], exact_manifest: dict[str, object],
) -> None:
    """Bind every record in a trace prefix to its exact scheduled request."""
    for sequence, envelope in enumerate(envelopes):
        if sequence >= len(exact_manifest["request_order"]):
            _fail()
        order = exact_manifest["request_order"][sequence]
        arm = next(item for item in exact_manifest["arms"]
                   if item["arm_id"] == order["arm_id"])
        record = envelope["record"]
        prompt = next(item for item in exact_manifest["corpus"]["ordered_prompts"]
                      if item["prompt_id"] == order["prompt_id"])
        cap = arm["request_controls_v1"]["max_output_tokens"]
        expected_controls = {
            "reasoning_effort": arm["request_controls_v1"]["reasoning_effort"],
            "max_tokens_present": cap is not None,
            "max_tokens": cap,
            "enable_thinking": True,
            "prompt_reply_reserve_tokens": arm["request_controls_v1"][
                "prompt_reply_reserve_tokens"],
        }
        expected_correlation = _correlation_id(
            exact_manifest["manifest_sha256"],
            exact_manifest["run_challenge_sha256"], sequence,
            record["request_sha256"],
        )
        if (record["prompt_id"] != order["prompt_id"]
                or record["seed"] != order["seed"]
                or record["request_controls_sha256"]
                != canonical_json_sha256(arm["request_controls_v1"])
                or record["server_identity_sha256"]
                != exact_manifest["server_identity_sha256"]
                or record["run_challenge_sha256"]
                != exact_manifest["run_challenge_sha256"]
                or record["request_correlation_id"] != expected_correlation
                or record["authorized_request_sha256"] != prompt["request_sha256"]
                or record["realized_controls"] != expected_controls):
            _fail()
    response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
    if len(response_ids) != len(set(response_ids)):
        _fail()


def validate_trace_log(
    trace_dir: Path | str, manifest: object,
) -> list[dict[str, object]]:
    """Validate an in-progress prefix. This never constitutes completion."""
    exact_manifest = _validate_manifest(manifest)
    envelopes = _read_trace(Path(trace_dir), exact_manifest["manifest_sha256"])
    _validate_schedule_envelopes(envelopes, exact_manifest)
    return envelopes


def validate_complete_trace(
    trace_dir: Path | str, manifest: object, *,
    expected_final_commitment_sha256: object,
) -> list[dict[str, object]]:
    exact_manifest = _validate_manifest(manifest)
    if (not _is_digest(expected_final_commitment_sha256)
            or expected_final_commitment_sha256 == ZERO_SHA256):
        _fail()
    envelopes = _read_trace(
        Path(trace_dir), exact_manifest["manifest_sha256"], allow_final=True)
    if len(envelopes) != len(exact_manifest["request_order"]):
        _fail()
    _validate_schedule_envelopes(envelopes, exact_manifest)
    commitment = _strict_json_file(Path(trace_dir) / "trace-final.json")
    keys = {
        "schema_version", "manifest_sha256", "run_challenge_sha256",
        "record_count", "last_envelope_sha256", "response_ids_sha256",
        "final_commitment_sha256",
    }
    response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
    unsigned = {key: value for key, value in commitment.items()
                if key != "final_commitment_sha256"} if type(commitment) is dict else {}
    if (type(commitment) is not dict or set(commitment) != keys
            or commitment.get("schema_version") != 1
            or commitment.get("manifest_sha256") != exact_manifest["manifest_sha256"]
            or commitment.get("run_challenge_sha256")
            != exact_manifest["run_challenge_sha256"]
            or commitment.get("record_count") != len(exact_manifest["request_order"])
            or commitment.get("last_envelope_sha256")
            != canonical_json_sha256(envelopes[-1])
            or commitment.get("response_ids_sha256") != canonical_json_sha256(response_ids)
            or commitment.get("final_commitment_sha256")
            != canonical_json_sha256(unsigned)
            or commitment.get("final_commitment_sha256")
            != expected_final_commitment_sha256):
        _fail()
    return envelopes


def _load_optional(path: str | None) -> object | None:
    return None if path is None else _strict_json_file(Path(path))


def _read_bounded_fd(fd: object, *, max_bytes: int) -> bytes:
    if type(fd) is not int or fd < 0:
        _fail()
    try:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(4096, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                _fail()
        value = b"".join(chunks)
    except OSError:
        _fail()
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if not value:
        _fail()
    return value


def _read_secret_fd(fd: object, *, max_bytes: int) -> str:
    try:
        value = _read_bounded_fd(fd, max_bytes=max_bytes).decode("ascii")
    except UnicodeDecodeError:
        _fail()
    if any(char.isspace() for char in value):
        _fail()
    return value


def _read_request_fd(fd: object) -> dict[str, object]:
    try:
        value = json.loads(_read_bounded_fd(
            fd, max_bytes=MAX_RAW_CORPUS_BYTES).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail()
    if type(value) is not dict or not _builtin_json_tree(value):
        _fail()
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manifest-gated Qwen3.8 replay capture")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--capture-order-index", type=int)
    mode.add_argument("--finalize", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--public-synthetic-authority", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--run-challenge-fd", type=int)
    parser.add_argument("--bearer-token-fd", type=int)
    parser.add_argument(
        "--request-fd", type=int,
        help="bounded JSON request FD; required for protected/default capture",
    )
    args = parser.parse_args(argv)
    try:
        manifest = load_replay_manifest(
            args.manifest,
            expected_manifest_sha256=args.expected_manifest_sha256,
        )
        corpus = validate_corpus_document(
            _strict_json_file(args.corpus),
            public_synthetic_authority=_load_optional(
                str(args.public_synthetic_authority)
                if args.public_synthetic_authority is not None else None),
        )
        if canonical_json_sha256(corpus) != manifest["corpus"]["corpus_sha256"]:
            _fail()
        if [item["prompt_id"] for item in corpus["prompts"]] != [
            item["prompt_id"] for item in manifest["corpus"]["ordered_prompts"]
        ]:
            _fail()
        if args.preflight_only and args.trace_dir is not None:
            validate_trace_log(args.trace_dir, manifest)
        if not args.preflight_only:
            if (args.trace_dir is None or args.endpoint is None
                    or args.run_challenge_fd is None):
                _fail()
            challenge = _read_secret_fd(args.run_challenge_fd, max_bytes=64)
            bearer = ("offline-finalization" if args.finalize else
                      _read_secret_fd(args.bearer_token_fd, max_bytes=4096))
            session = ReplayCaptureSession.from_paths(
                manifest_path=args.manifest,
                expected_manifest_sha256=args.expected_manifest_sha256,
                corpus_path=args.corpus, trace_dir=args.trace_dir,
                run_challenge=challenge, endpoint=args.endpoint,
                bearer_token=bearer,
                public_synthetic_authority_path=args.public_synthetic_authority,
            )
            if args.finalize:
                if args.request_fd is not None:
                    _fail()
                final = session.finalize()
                print(json.dumps({
                    "final_commitment_sha256": final["final_commitment_sha256"],
                    "status": "complete_externally_anchor_this_digest",
                }, sort_keys=True, separators=(",", ":")))
                return 0
            request = (_read_request_fd(args.request_fd)
                       if args.request_fd is not None
                       else session.public_request(args.capture_order_index))
            envelope = session.capture(args.capture_order_index, request)
            print(json.dumps({
                "record_sha256": envelope["record_sha256"],
                "sequence": envelope["sequence"],
                "status": "captured",
            }, sort_keys=True, separators=(",", ":")))
            return 0
    except ReplayContractError:
        parser.error("offline replay preflight failed")
    print(json.dumps({
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight": "valid_offline",
        "requests": len(manifest["request_order"]),
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AtomicTraceLog", "ReplayCaptureSession", "ReplayContractError",
    "append_exact_trace_response",
    "build_replay_manifest", "canonical_json_sha256", "create_replay_manifest",
    "extract_exact_vllm_token_ids", "load_replay_manifest", "main",
    "validate_complete_trace", "validate_corpus_document", "validate_trace_log",
]
