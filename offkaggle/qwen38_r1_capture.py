"""Offline preparation for the public-synthetic Qwen3.8 R1 replay.

The builder writes only audited public content and one-way/public commitments.
The run challenge and Ed25519 private seed enter through inherited file
descriptors in the CLI and never enter an artifact or command-line argument.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from typing import Mapping

try:
    from qwen38_replay_receipt import public_key_v1_from_private_hex
    from qwen38_replay_trace import (
        ReplayContractError, _endpoint_fingerprint, _read_secret_fd,
        _strict_json_file, build_replay_manifest, canonical_json_sha256,
        create_replay_manifest, load_replay_manifest, validate_corpus_document,
    )
    from qwen38_transport_gate import (
        EXPECTED_SERVER_IDENTITY_V1, RGB_GRID_PNG_DATA_URL,
    )
    from run_wave import registered_tool_schema
except ModuleNotFoundError:
    from offkaggle.qwen38_replay_receipt import public_key_v1_from_private_hex
    from offkaggle.qwen38_replay_trace import (
        ReplayContractError, _endpoint_fingerprint, _read_secret_fd,
        _strict_json_file, build_replay_manifest, canonical_json_sha256,
        create_replay_manifest, load_replay_manifest, validate_corpus_document,
    )
    from offkaggle.qwen38_transport_gate import (
        EXPECTED_SERVER_IDENTITY_V1, RGB_GRID_PNG_DATA_URL,
    )
    from offkaggle.run_wave import registered_tool_schema


_MODEL_ID = "Qwen/Qwen3.8-27B-FP8"
_SEEDS = [17, 29, 43]
_EXPECTED_FILES = frozenset({
    "corpus.json",
    "public-synthetic-authority.json",
    "token-id-capture-authority.json",
    "receipt-public-key.json",
    "replay-manifest.json",
    "parent-anchor.json",
})
_ANCHOR_KEYS = frozenset({
    "schema_version", "authority_type", "manifest_sha256", "corpus_sha256",
    "public_synthetic_authority_sha256", "token_id_capture_authority_sha256",
    "run_challenge_sha256", "endpoint_fingerprint_sha256",
    "receipt_public_key_sha256", "request_count",
})


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _string_value_sha256s(value: object) -> list[str]:
    digests: set[str] = set()

    def visit(item: object) -> None:
        if type(item) is str:
            digests.add(hashlib.sha256(item.encode("utf-8")).hexdigest())
        elif type(item) is list:
            for child in item:
                visit(child)
        elif type(item) is dict:
            for child in item.values():
                visit(child)

    visit(value)
    return sorted(digests)


def build_public_synthetic_authority_v1(
    corpus_document: object,
) -> dict[str, object]:
    """Build the separate, parent-reviewable allowlist for public bytes."""
    return {
        "schema_version": 1,
        "authority_type": "audited_local_public_synthetic_v1",
        "corpus_sha256": canonical_json_sha256(corpus_document),
        "allowed_string_sha256s": _string_value_sha256s(corpus_document),
    }


def _user_content(text: str, *, include_image: bool) -> object:
    if not include_image:
        return text
    return [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {
            "url": RGB_GRID_PNG_DATA_URL, "detail": "auto",
        }},
    ]


def _synthetic_request(
    index: int, *, turn: str, quartile: int, phase: str, include_image: bool,
) -> dict[str, object]:
    filler_counts = {1: 12, 2: 110, 3: 300, 4: 720}
    filler = (
        "Observe shapes colors paths counters and recent changes. "
        * filler_counts[quartile]
    ).strip()
    system = (
        "You are an ARC game analyzer in a wholly invented public sandbox. "
        "Use the Python tool to inspect state and call action(actions) only when "
        "the requested synthetic phase calls for acting."
    )
    current = (
        f"Synthetic case {index}; phase {phase}. {filler} "
        + ("Call the Python tool with inspection code that prints a compact "
           "board summary. Do not call action in this inspection phase."
           if phase == "inspect" else
           "Call the Python tool with code that invokes "
           "action([{'name': 'ACTION1'}]) for this invented board.")
    )
    messages: list[dict[str, object]] = [
        {"role": "system", "content": system},
    ]
    if turn == "continuation":
        call_id = f"call_{index:05d}"
        messages.extend([
            {"role": "user", "content": (
                "Begin from an invented grid with a blue marker, two walls, and "
                "the valid actions ACTION1 through ACTION4."
            )},
            {
                "role": "assistant",
                "reasoning": "I will inspect a compact synthetic state summary.",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps(
                            {"code": "print({'marker': [2, 3], 'walls': 2})"},
                            sort_keys=True, separators=(",", ":"),
                        ),
                    },
                }],
            },
            {
                "role": "tool", "tool_call_id": call_id,
                "content": "{'marker': [2, 3], 'walls': 2}",
            },
        ])
    messages.append({
        "role": "user",
        "content": _user_content(current, include_image=include_image),
    })
    return {
        "model": _MODEL_ID,
        "messages": messages,
        "tools": registered_tool_schema(),
        "tool_choice": "auto",
    }


def build_public_synthetic_corpus_v1(
    *, return_authority: bool = False,
) -> dict[str, object] | tuple[dict[str, object], dict[str, object]]:
    """Create ten disjoint, non-protected requests with frozen R1 strata."""
    # Every synthetic game contributes one first and one continuation prompt.
    # Quartiles are assigned independently of generation order and reflected
    # by deliberately separated public filler lengths.
    specs = (
        ("synthetic-g0", "first", 1, "inspect", False),
        ("synthetic-g0", "continuation", 1, "act", False),
        ("synthetic-g1", "first", 1, "act", False),
        ("synthetic-g1", "continuation", 2, "inspect", False),
        ("synthetic-g2", "first", 2, "inspect", False),
        ("synthetic-g2", "continuation", 2, "act", False),
        ("synthetic-g3", "first", 3, "inspect", True),
        ("synthetic-g3", "continuation", 3, "act", False),
        ("synthetic-g4", "first", 4, "act", False),
        ("synthetic-g4", "continuation", 4, "inspect", True),
    )
    prompts: list[dict[str, object]] = []
    for index, (game, turn, quartile, phase, include_image) in enumerate(specs):
        request = _synthetic_request(
            index, turn=turn, quartile=quartile, phase=phase,
            include_image=include_image,
        )
        prompts.append({
            "prompt_id": f"public-{index}",
            "request_sha256": canonical_json_sha256(request),
            "strata": {
                "game": game,
                "turn": turn,
                "prompt_length_quartile": quartile,
                "phase": phase,
            },
            "request": request,
        })
    corpus: dict[str, object] = {
        "schema_version": 1,
        "corpus_role": "public_synthetic",
        "prompts": prompts,
    }
    authority = build_public_synthetic_authority_v1(corpus)
    validate_corpus_document(
        corpus,
        public_synthetic_authority=authority,
        expected_public_synthetic_authority_sha256=canonical_json_sha256(authority),
    )
    return (corpus, authority) if return_authority else corpus


def _write_exclusive_json(path: Path, value: object) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    directory_fd = os.open(
        path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    fd = -1
    try:
        fd = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
        payload = _canonical_bytes(value) + b"\n"
        offset = 0
        while offset < len(payload):
            written = os.write(fd, payload[offset:])
            if written <= 0:
                raise OSError("short artifact write")
            offset += written
        os.fsync(fd)
        os.fsync(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(directory_fd)


def _model_identity() -> dict[str, object]:
    return {
        "model_id": _MODEL_ID,
        "model_revision": EXPECTED_SERVER_IDENTITY_V1["model_revision"],
        "tokenizer_sha256": EXPECTED_SERVER_IDENTITY_V1["tokenizer_sha256"],
        "chat_template_sha256": EXPECTED_SERVER_IDENTITY_V1[
            "chat_template_sha256"],
    }


def prepare_capture_bundle_v1(
    output_dir: Path | str, *, endpoint: object, run_challenge: object,
    receipt_private_key: object,
) -> dict[str, object]:
    """Freeze a six-file public bundle while retaining both secrets in memory."""
    if (type(run_challenge) is not str or len(run_challenge) != 64
            or any(char not in "0123456789abcdef" for char in run_challenge)):
        raise ReplayContractError("replay contract is invalid")
    public_key = public_key_v1_from_private_hex(receipt_private_key)
    corpus, public_authority = build_public_synthetic_corpus_v1(
        return_authority=True)
    corpus_sha256 = canonical_json_sha256(corpus)
    token_authority = {
        "schema_version": 1,
        "authority_type": "audited_replay_token_ids_v1",
        "corpus_sha256": corpus_sha256,
    }
    challenge_sha256 = hashlib.sha256(bytes.fromhex(run_challenge)).hexdigest()
    endpoint_sha256 = canonical_json_sha256(_endpoint_fingerprint(endpoint))
    public_authority_sha256 = canonical_json_sha256(public_authority)
    manifest = build_replay_manifest(
        corpus,
        model_identity=_model_identity(),
        server_identity_v1=EXPECTED_SERVER_IDENTITY_V1,
        seeds=_SEEDS,
        public_synthetic_authority=public_authority,
        expected_public_synthetic_authority_sha256=public_authority_sha256,
        token_id_capture_authority=token_authority,
        run_challenge_sha256=challenge_sha256,
        endpoint_fingerprint_sha256=endpoint_sha256,
        receipt_public_key_v1=public_key,
    )
    anchor = {
        "schema_version": 1,
        "authority_type": "parent_held_r1_capture_anchor_v1",
        "manifest_sha256": manifest["manifest_sha256"],
        "corpus_sha256": corpus_sha256,
        "public_synthetic_authority_sha256": public_authority_sha256,
        "token_id_capture_authority_sha256": canonical_json_sha256(token_authority),
        "run_challenge_sha256": challenge_sha256,
        "endpoint_fingerprint_sha256": endpoint_sha256,
        "receipt_public_key_sha256": canonical_json_sha256(public_key),
        "request_count": 120,
    }

    directory = Path(output_dir)
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    _write_exclusive_json(directory / "corpus.json", corpus)
    _write_exclusive_json(
        directory / "public-synthetic-authority.json", public_authority)
    _write_exclusive_json(
        directory / "token-id-capture-authority.json", token_authority)
    _write_exclusive_json(directory / "receipt-public-key.json", public_key)
    create_replay_manifest(directory / "replay-manifest.json", manifest)
    _write_exclusive_json(directory / "parent-anchor.json", anchor)
    directory_fd = os.open(
        directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    validate_capture_bundle_v1(
        directory, expected_manifest_sha256=manifest["manifest_sha256"])
    return anchor


def _exact_mapping(value: object, expected: Mapping[str, object]) -> bool:
    return type(value) is dict and value == dict(expected)


def validate_capture_bundle_v1(
    output_dir: Path | str, *, expected_manifest_sha256: object,
) -> dict[str, object]:
    """Perform a no-network validation of all public bundle commitments."""
    directory = Path(output_dir)
    directory_stat = directory.lstat()
    if not stat.S_ISDIR(directory_stat.st_mode):
        raise ReplayContractError("replay contract is invalid")
    paths = list(directory.iterdir())
    if {path.name for path in paths} != _EXPECTED_FILES:
        raise ReplayContractError("replay contract is invalid")
    for path in paths:
        metadata = path.lstat()
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) != 0o600):
            raise ReplayContractError("replay contract is invalid")

    manifest = load_replay_manifest(
        directory / "replay-manifest.json",
        expected_manifest_sha256=expected_manifest_sha256,
    )
    corpus = _strict_json_file(directory / "corpus.json")
    public_authority = _strict_json_file(
        directory / "public-synthetic-authority.json")
    token_authority = _strict_json_file(
        directory / "token-id-capture-authority.json")
    public_key = _strict_json_file(directory / "receipt-public-key.json")
    anchor = _strict_json_file(directory / "parent-anchor.json")
    if type(anchor) is not dict or set(anchor) != _ANCHOR_KEYS:
        raise ReplayContractError("replay contract is invalid")
    validate_corpus_document(
        corpus,
        public_synthetic_authority=public_authority,
        expected_public_synthetic_authority_sha256=anchor.get(
            "public_synthetic_authority_sha256"),
    )
    expected_anchor = {
        "schema_version": 1,
        "authority_type": "parent_held_r1_capture_anchor_v1",
        "manifest_sha256": manifest["manifest_sha256"],
        "corpus_sha256": canonical_json_sha256(corpus),
        "public_synthetic_authority_sha256": canonical_json_sha256(
            public_authority),
        "token_id_capture_authority_sha256": canonical_json_sha256(
            token_authority),
        "run_challenge_sha256": manifest["run_challenge_sha256"],
        "endpoint_fingerprint_sha256": manifest[
            "endpoint_fingerprint_sha256"],
        "receipt_public_key_sha256": canonical_json_sha256(public_key),
        "request_count": len(manifest["request_order"]),
    }
    if (not _exact_mapping(anchor, expected_anchor)
            or manifest["corpus"]["corpus_sha256"] != anchor["corpus_sha256"]
            or manifest["corpus"]["public_synthetic_authority_sha256"]
            != anchor["public_synthetic_authority_sha256"]
            or manifest["token_id_capture_authority"] != token_authority
            or manifest["receipt_public_key_v1"] != public_key):
        raise ReplayContractError("replay contract is invalid")
    return json.loads(_canonical_bytes(anchor))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare or preflight the public-synthetic Qwen3.8 R1 replay")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--run-challenge-fd", type=int)
    parser.add_argument("--receipt-private-key-fd", type=int)
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args(argv)
    try:
        if args.prepare:
            if (args.endpoint is None or args.run_challenge_fd is None
                    or args.receipt_private_key_fd is None
                    or args.expected_manifest_sha256 is not None):
                raise ReplayContractError("replay contract is invalid")
            challenge = _read_secret_fd(args.run_challenge_fd, max_bytes=64)
            private_key = _read_secret_fd(
                args.receipt_private_key_fd, max_bytes=64)
            result = prepare_capture_bundle_v1(
                args.output_dir, endpoint=args.endpoint,
                run_challenge=challenge, receipt_private_key=private_key)
            challenge = ""
            private_key = ""
        else:
            if (args.expected_manifest_sha256 is None or args.endpoint is not None
                    or args.run_challenge_fd is not None
                    or args.receipt_private_key_fd is not None):
                raise ReplayContractError("replay contract is invalid")
            result = validate_capture_bundle_v1(
                args.output_dir,
                expected_manifest_sha256=args.expected_manifest_sha256)
    except (FileExistsError, OSError, ReplayContractError, ValueError):
        parser.error("R1 capture preparation failed")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_public_synthetic_authority_v1",
    "build_public_synthetic_corpus_v1",
    "main",
    "prepare_capture_bundle_v1",
    "validate_capture_bundle_v1",
]
