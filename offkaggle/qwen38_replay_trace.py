"""Frozen, content-minimizing replay manifests and exact vLLM token traces.

This module is deliberately usable without importing the scored harness or a
serving client.  The R1 launcher can therefore run its complete preflight and
create the immutable manifest before it is allowed to bind networking.
"""
from __future__ import annotations

import argparse
import ast
import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import threading
import time
from typing import Callable, Mapping
import urllib.error
import urllib.parse
import urllib.request
import zlib

try:
    from qwen38_replay_receipt import (
        decode_header_document, encode_header_document,
        validate_public_key_v1, verify_document_v1,
    )
    from qwen38_request_controls import RequestControls, request_controls_to_dict
    from run_wave import validated_server_identity_v1
except ModuleNotFoundError:
    from offkaggle.qwen38_replay_receipt import (
        decode_header_document, encode_header_document,
        validate_public_key_v1, verify_document_v1,
    )
    from offkaggle.qwen38_request_controls import RequestControls, request_controls_to_dict
    from offkaggle.run_wave import validated_server_identity_v1


MANIFEST_SCHEMA_VERSION = 2
TRACE_SCHEMA_VERSION = 2
CAPTURE_PROTOCOL = "exact_vllm_token_ids_and_diagnostics_v2"
REPLAY_HTTP_REQUEST_TIMEOUT_S = 300
REPLAY_TOTAL_SESSION_DEADLINE_S = 6 * 3600
REPLAY_PROMPT_COUNT = 10
MAX_CORPUS_PROMPTS = 256
MAX_RAW_CORPUS_BYTES = 1_048_576
MAX_IMAGES_PER_PROMPT = 4
MAX_TOKEN_IDS_PER_ARRAY = 65_536
ZERO_SHA256 = "0" * 64

_DIGEST_CHARS = frozenset("0123456789abcdef")
_CORPUS_ROLES = frozenset({"protected", "default", "public_synthetic"})
_OUTCOME_CLASSES = frozenset({
    "success_content", "success_tool_call", "empty_response", "parse_error",
})
_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter"})
_STRATA_KEYS = frozenset({"game", "turn", "prompt_length_quartile", "phase"})
_DIAGNOSTIC_KEYS = frozenset({
    "schema_version", "text_fields_valid", "reasoning_characters",
    "content_characters", "native_python_call_count",
    "native_python_ast_valid", "direct_action_syntax_present",
})
_FORBIDDEN_RAW_KEYS = frozenset({
    "authorization", "authentication", "auth", "headers", "url", "base_url",
    "endpoint", "environment", "env", "secret", "token", "api_key", "password",
    "backend_exception", "exception", "traceback",
})
_CORPUS_PROMPT_ID_RE = re.compile(r"p-[0-9]{2}\Z")
_PUBLIC_PROMPT_ID_RE = re.compile(r"public-[0-9]+\Z")
_PUBLIC_GAME_ID_RE = re.compile(r"synthetic-g[0-9]+\Z")
_CORPUS_GAME_ID_RE = re.compile(r"g[0-9]+\Z")
_RESPONSE_ID_RE = re.compile(r"chatcmpl-[0-9a-f]{16}\Z")
_TOOL_CALL_ID_RE = re.compile(r"call_[0-9]{5}\Z")
_PUBLIC_SECRET_RE = re.compile(
    r"(?i)(?:authorization(?:\s*[:=]\s*|\s+)(?:basic|bearer)\s+\S+|"
    r"bearer\s+[A-Za-z0-9._~+/=-]+|api[.\s_-]*key\s*[:=]|"
    r"pass(?:word|phrase|code|wd)\s*[:=]|secret\s*[:=]|"
    r"credentials?\s*[:=]|(?:private|secret|client)[\s_-]*key\s*[:=]|"
    r"client[\s_-]*secret\s*[:=]|-{5}begin\s+(?:[a-z]+\s+)*private\s+key-{5}|"
    r"client[\s_-]*secret\s+is\s+(?:reusable[-_])?"
    r"(?:pass(?:word|wd)|secret|token|key)\b|"
    r"sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"(?:access[\s_-]*)?token\s*[:=])")
_PUBLIC_HIGH_ENTROPY_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/=_-]{32,})(?![A-Za-z0-9+/=_-])")
_MAX_TEXT_CHARS = 131_072
_MAX_JSON_DEPTH = 16
_MAX_JSON_NODES = 2_048
_MAX_PNG_DIMENSION = 8_192


class ReplayContractError(ValueError):
    """A generic fail-closed replay-contract failure."""


def _fail() -> None:
    raise ReplayContractError("replay contract is invalid")


def _is_digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and set(value).issubset(_DIGEST_CHARS)


def _is_prompt_identifier(value: object, corpus_role: str | None = None) -> bool:
    if type(value) is not str:
        return False
    if corpus_role == "public_synthetic":
        return bool(_PUBLIC_PROMPT_ID_RE.fullmatch(value))
    if corpus_role in {"protected", "default"}:
        return bool(_CORPUS_PROMPT_ID_RE.fullmatch(value))
    return bool(
        _CORPUS_PROMPT_ID_RE.fullmatch(value)
        or _PUBLIC_PROMPT_ID_RE.fullmatch(value)
    )


def _is_game_identifier(value: object, corpus_role: str) -> bool:
    if type(value) is not str:
        return False
    if corpus_role == "public_synthetic":
        return value == "synthetic" or bool(_PUBLIC_GAME_ID_RE.fullmatch(value))
    return corpus_role in {"protected", "default"} and bool(
        _CORPUS_GAME_ID_RE.fullmatch(value))


def _is_response_identifier(value: object) -> bool:
    return type(value) is str and bool(_RESPONSE_ID_RE.fullmatch(value))


def _is_tool_call_identifier(value: object) -> bool:
    return type(value) is str and bool(_TOOL_CALL_ID_RE.fullmatch(value))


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


def _validate_strata(
    value: object, *, corpus_role: str,
) -> dict[str, object]:
    if (type(value) is not dict or set(value) != _STRATA_KEYS
            or any(type(key) is not str for key in value)):
        _fail()
    game = value.get("game")
    turn = value.get("turn")
    quartile = value.get("prompt_length_quartile")
    phase = value.get("phase")
    if (not _is_game_identifier(game, corpus_role) or type(turn) is not str
            or turn not in {"first", "continuation"}
            or type(quartile) is not int or quartile not in {1, 2, 3, 4}
            or type(phase) is not str or phase not in {"inspect", "act"}):
        _fail()
    if corpus_role == "public_synthetic":
        for item in (game, turn, phase):
            _validate_text(item, public_synthetic=True, allow_empty=False)
    return dict(value)


def _png_scanline_widths(
    width: int, height: int, bit_depth: int, color_type: int, interlace: int,
) -> list[int]:
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bits_per_pixel = channels * bit_depth
    passes = ([(0, 0, 1, 1)] if interlace == 0 else [
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
        (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
    ])
    scanline_widths: list[int] = []
    for x_start, y_start, x_step, y_step in passes:
        pass_width = max(0, (width - x_start + x_step - 1) // x_step)
        pass_height = max(0, (height - y_start + y_step - 1) // y_step)
        if pass_width and pass_height:
            row_bytes = (pass_width * bits_per_pixel + 7) // 8
            scanline_widths.extend([row_bytes] * pass_height)
    if (not scanline_widths
            or sum(row_bytes + 1 for row_bytes in scanline_widths)
            > MAX_RAW_CORPUS_BYTES):
        _fail()
    return scanline_widths


def _validate_png_scanlines(compressed: bytes, scanline_widths: list[int]) -> bytes:
    expected_size = sum(row_bytes + 1 for row_bytes in scanline_widths)
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(compressed, expected_size + 1)
    except zlib.error:
        _fail()
    if (len(raw) != expected_size or not decompressor.eof
            or decompressor.unused_data or decompressor.unconsumed_tail):
        _fail()
    offset = 0
    for row_bytes in scanline_widths:
        if raw[offset] > 4:
            _fail()
        offset += row_bytes + 1
    if offset != len(raw):
        _fail()
    return raw


def _paeth_predictor(left: int, above: int, upper_left: int) -> int:
    estimate = left + above - upper_left
    left_distance = abs(estimate - left)
    above_distance = abs(estimate - above)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= above_distance and left_distance <= upper_left_distance:
        return left
    if above_distance <= upper_left_distance:
        return above
    return upper_left


def _validate_palette_indexes(
    raw: bytes, *, width: int, height: int, bit_depth: int,
    interlace: int, palette_entries: int,
) -> None:
    passes = ([(0, 0, 1, 1)] if interlace == 0 else [
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
        (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
    ])
    offset = 0
    for x_start, y_start, x_step, y_step in passes:
        pass_width = max(0, (width - x_start + x_step - 1) // x_step)
        pass_height = max(0, (height - y_start + y_step - 1) // y_step)
        if not pass_width or not pass_height:
            continue
        row_bytes = (pass_width * bit_depth + 7) // 8
        previous = bytes(row_bytes)
        for _ in range(pass_height):
            filter_type = raw[offset]
            encoded = raw[offset + 1:offset + 1 + row_bytes]
            reconstructed = bytearray(row_bytes)
            for index, byte in enumerate(encoded):
                left = reconstructed[index - 1] if index else 0
                above = previous[index]
                upper_left = previous[index - 1] if index else 0
                predictor = {
                    0: 0,
                    1: left,
                    2: above,
                    3: (left + above) // 2,
                    4: _paeth_predictor(left, above, upper_left),
                }[filter_type]
                reconstructed[index] = (byte + predictor) & 0xFF
            for pixel in range(pass_width):
                bit_offset = pixel * bit_depth
                byte = reconstructed[bit_offset // 8]
                shift = 8 - bit_depth - (bit_offset % 8)
                palette_index = (byte >> shift) & ((1 << bit_depth) - 1)
                if palette_index >= palette_entries:
                    _fail()
            previous = bytes(reconstructed)
            offset += row_bytes + 1
    if offset != len(raw):
        _fail()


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
    offset = 8
    chunk_index = 0
    saw_idat = False
    saw_iend = False
    saw_plte = False
    chunk_phase = "before_idat"
    palette_entries: int | None = None
    png_properties: tuple[int, int, int, int, int] | None = None
    scanline_widths: list[int] | None = None
    idat_parts: list[bytes] = []
    while offset < len(decoded):
        if len(decoded) - offset < 12:
            _fail()
        length = struct.unpack(">I", decoded[offset:offset + 4])[0]
        chunk_type = decoded[offset + 4:offset + 8]
        end = offset + 12 + length
        if (length > MAX_RAW_CORPUS_BYTES or end > len(decoded)
                or len(chunk_type) != 4
                or any(not (65 <= byte <= 90 or 97 <= byte <= 122)
                       for byte in chunk_type)):
            _fail()
        data = decoded[offset + 8:offset + 8 + length]
        supplied_crc = struct.unpack(">I", decoded[offset + 8 + length:end])[0]
        if zlib.crc32(chunk_type + data) & 0xFFFFFFFF != supplied_crc:
            _fail()
        if chunk_index == 0:
            if chunk_type != b"IHDR" or length != 13:
                _fail()
            width, height = struct.unpack(">II", data[:8])
            bit_depth, color_type, compression, filtering, interlace = data[8:]
            valid_depths = {
                0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8},
                4: {8, 16}, 6: {8, 16},
            }
            if (not 1 <= width <= _MAX_PNG_DIMENSION
                    or not 1 <= height <= _MAX_PNG_DIMENSION
                    or color_type not in valid_depths
                    or bit_depth not in valid_depths[color_type]
                    or compression != 0 or filtering != 0
                    or interlace not in {0, 1}):
                _fail()
            scanline_widths = _png_scanline_widths(
                width, height, bit_depth, color_type, interlace)
            png_properties = width, height, bit_depth, color_type, interlace
        elif chunk_type not in {b"PLTE", b"IDAT", b"IEND"}:
            _fail()
        if chunk_type == b"PLTE":
            if (chunk_phase != "before_idat" or saw_plte
                    or png_properties is None):
                _fail()
            bit_depth = png_properties[2]
            color_type = png_properties[3]
            palette_entries = length // 3
            if (not 1 <= palette_entries <= 256 or length % 3
                    or color_type in {0, 4}
                    or (color_type == 3 and palette_entries > 1 << bit_depth)):
                _fail()
            saw_plte = True
        elif chunk_type == b"IDAT":
            if chunk_phase not in {"before_idat", "idat"}:
                _fail()
            chunk_phase = "idat"
            saw_idat = True
            idat_parts.append(data)
        elif chunk_type == b"IEND":
            if (chunk_phase != "idat" or length != 0 or end != len(decoded)):
                _fail()
            chunk_phase = "end"
            saw_iend = True
        elif saw_iend:
            _fail()
        offset = end
        chunk_index += 1
    if (not saw_idat or not saw_iend or offset != len(decoded)
            or scanline_widths is None or png_properties is None
            or (png_properties[3] == 3 and not saw_plte)):
        _fail()
    raw = _validate_png_scanlines(b"".join(idat_parts), scanline_widths)
    if png_properties[3] == 3:
        if palette_entries is None:
            _fail()
        _validate_palette_indexes(
            raw, width=png_properties[0], height=png_properties[1],
            bit_depth=png_properties[2], interlace=png_properties[4],
            palette_entries=palette_entries)


def _validate_text(value: object, *, public_synthetic: bool, allow_empty: bool = True) -> str:
    if (type(value) is not str or len(value) > _MAX_TEXT_CHARS
            or (not allow_empty and not value)
            or any(ord(char) < 32 and char not in "\t\n\r" for char in value)
            or (public_synthetic and _contains_public_secret(value))):
        _fail()
    return value


def _contains_public_secret(value: str) -> bool:
    if _PUBLIC_SECRET_RE.search(value):
        return True
    for match in _PUBLIC_HIGH_ENTROPY_RE.finditer(value):
        candidate = match.group(1)
        character_classes = sum((
            any(char.islower() for char in candidate),
            any(char.isupper() for char in candidate),
            any(char.isdigit() for char in candidate),
            any(char in "+/=_-" for char in candidate),
        ))
        frequencies = (candidate.count(char) / len(candidate) for char in set(candidate))
        entropy = -sum(frequency * math.log2(frequency) for frequency in frequencies)
        if character_classes >= 3 and entropy >= 4.0:
            return True
    return False


def _validate_bounded_json(value: object, *, depth: int = 0, budget: list[int] | None = None) -> None:
    if budget is None:
        budget = [_MAX_JSON_NODES]
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_JSON_DEPTH:
        _fail()
    if value is None or type(value) in {bool, int, str}:
        if type(value) is str and len(value) > _MAX_TEXT_CHARS:
            _fail()
        return
    if type(value) is float:
        if not math.isfinite(value):
            _fail()
        return
    if type(value) is list:
        for item in value:
            _validate_bounded_json(item, depth=depth + 1, budget=budget)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str or len(key) > 256:
                _fail()
            _validate_bounded_json(item, depth=depth + 1, budget=budget)
        return
    _fail()


def _validate_tool_call(value: object, *, public_synthetic: bool) -> str:
    if (type(value) is not dict or set(value) != {"id", "type", "function"}
            or not _is_tool_call_identifier(value.get("id"))
            or value.get("type") != "function"
            or type(value.get("function")) is not dict
            or set(value["function"]) != {"name", "arguments"}
            or value["function"].get("name") != "python"):
        _fail()
    if public_synthetic:
        _validate_text(value["id"], public_synthetic=True, allow_empty=False)
    arguments = _validate_text(
        value["function"].get("arguments"), public_synthetic=public_synthetic,
        allow_empty=False)
    if len(arguments.encode("utf-8")) > 65_536:
        _fail()
    try:
        parsed = json.loads(arguments, parse_constant=lambda _: _fail())
    except (TypeError, ValueError, json.JSONDecodeError):
        _fail()
    _validate_bounded_json(parsed)
    if (type(parsed) is not dict or set(parsed) != {"code"}
            or type(parsed.get("code")) is not str
            or not parsed["code"].strip()):
        _fail()
    _validate_text(
        parsed["code"], public_synthetic=public_synthetic, allow_empty=False)
    return value["id"]


def _validate_message_content(
    value: object, *, role: str, public_synthetic: bool,
) -> int:
    if type(value) is str:
        _validate_text(value, public_synthetic=public_synthetic)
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
            _validate_text(part["text"], public_synthetic=public_synthetic)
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


def _validate_messages(value: object, *, public_synthetic: bool) -> int:
    if type(value) is not list or not value:
        _fail()
    images = 0
    pending_tool_calls: list[str] = []
    seen_tool_calls: set[str] = set()
    for index, message in enumerate(value):
        if type(message) is not dict or type(message.get("role")) is not str:
            _fail()
        role = message["role"]
        if pending_tool_calls and role != "tool":
            _fail()
        if role in {"system", "user"}:
            if set(message) != {"role", "content"} or (role == "system" and index != 0):
                _fail()
            images += _validate_message_content(
                message.get("content"), role=role, public_synthetic=public_synthetic)
        elif role == "assistant":
            allowed = {"role", "content", "reasoning", "tool_calls"}
            if (not set(message).issubset(allowed) or set(message) == {"role"}
                    or ("content" in message and message["content"] is not None
                        and type(message["content"]) is not str)
                    or ("reasoning" in message and type(message["reasoning"]) is not str)
                    or ("tool_calls" in message and (
                        type(message["tool_calls"]) is not list
                        or not message["tool_calls"] or len(message["tool_calls"]) > 8))):
                _fail()
            for key in ("content", "reasoning"):
                if type(message.get(key)) is str:
                    _validate_text(message[key], public_synthetic=public_synthetic)
            for call in message.get("tool_calls", []):
                call_id = _validate_tool_call(call, public_synthetic=public_synthetic)
                if call_id in seen_tool_calls:
                    _fail()
                seen_tool_calls.add(call_id)
                pending_tool_calls.append(call_id)
        elif role == "tool":
            if (set(message) != {"role", "tool_call_id", "content"}
                    or not _is_tool_call_identifier(message.get("tool_call_id"))
                    or not pending_tool_calls
                    or message["tool_call_id"] != pending_tool_calls[0]):
                _fail()
            if public_synthetic:
                _validate_text(
                    message["tool_call_id"], public_synthetic=True,
                    allow_empty=False)
            _validate_text(message.get("content"), public_synthetic=public_synthetic)
            pending_tool_calls.pop(0)
        else:
            _fail()
    if pending_tool_calls or images > MAX_IMAGES_PER_PROMPT:
        _fail()
    return images


def _validate_tools(value: object, *, public_synthetic: bool) -> None:
    if type(value) is not list or len(value) != 1:
        _fail()
    tool = value[0]
    if (type(tool) is not dict or set(tool) != {"type", "function"}
            or tool.get("type") != "function" or type(tool.get("function")) is not dict):
        _fail()
    function = tool["function"]
    if (set(function) != {"name", "description", "parameters"}
            or function.get("name") != "python"):
        _fail()
    _validate_text(function.get("description"), public_synthetic=public_synthetic)
    parameters = function.get("parameters")
    if (type(parameters) is not dict
            or set(parameters) != {"type", "properties", "required"}
            or parameters.get("type") != "object"
            or type(parameters.get("properties")) is not dict
            or set(parameters["properties"]) != {"code"}
            or type(parameters["properties"].get("code")) is not dict
            or set(parameters["properties"]["code"]) != {"type", "description"}
            or parameters["properties"]["code"].get("type") != "string"
            or parameters.get("required") != ["code"]):
        _fail()
    _validate_text(
        parameters["properties"]["code"].get("description"),
        public_synthetic=public_synthetic)


def _validate_base_request(
    value: object, *, public_synthetic: bool = False,
) -> dict[str, object]:
    """Closed content-bearing request projection retained only in authorized input."""
    if (type(value) is not dict
            or set(value) not in ({"model", "messages"},
                                  {"model", "messages", "tools", "tool_choice"})
            or any(type(key) is not str for key in value)
            or type(value.get("model")) is not str
            or value.get("model") != "Qwen/Qwen3.8-27B-FP8"):
        _fail()
    _validate_messages(value.get("messages"), public_synthetic=public_synthetic)
    if "tools" in value:
        _validate_tools(value["tools"], public_synthetic=public_synthetic)
        if value.get("tool_choice") != "auto":
            _fail()
    return json.loads(_canonical_json_bytes(value))


def _request_projection(value: object) -> dict[str, object]:
    if type(value) is not dict:
        _fail()
    allowed = {
        "model", "messages", "stream", "return_token_ids", "chat_template_kwargs",
        "temperature", "top_p", "top_k", "seed", "max_tokens", "tools", "tool_choice",
    }
    if any(type(key) is not str or key not in allowed for key in value):
        _fail()
    projection = {key: value[key] for key in ("model", "messages", "tools", "tool_choice")
                  if key in value}
    return _validate_base_request(projection)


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


def validate_corpus_document(
    value: object, *, public_synthetic_authority: object | None = None,
    expected_public_synthetic_authority_sha256: object = None,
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
        if (not _is_prompt_identifier(prompt_id, role)
                or prompt_id in prompt_ids):
            _fail()
        prompt_ids.add(prompt_id)
        if not _is_digest(prompt.get("request_sha256")):
            _fail()
        _validate_strata(prompt.get("strata"), corpus_role=role)
        if role == "public_synthetic":
            _validate_text(prompt_id, public_synthetic=True, allow_empty=False)
            request = prompt.get("request")
            exact_request = _validate_base_request(request, public_synthetic=True)
            if canonical_json_sha256(exact_request) != prompt["request_sha256"]:
                _fail()
    corpus_bytes = _canonical_json_bytes(value)
    if len(corpus_bytes) > MAX_RAW_CORPUS_BYTES:
        _fail()
    if role == "public_synthetic":
        authority = public_synthetic_authority
        if (not _is_digest(expected_public_synthetic_authority_sha256)
                or type(authority) is not dict
                or set(authority) != {
                    "schema_version", "authority_type", "corpus_sha256",
                    "allowed_string_sha256s",
                }
                or any(type(key) is not str for key in authority)
                or type(authority.get("schema_version")) is not int
                or authority.get("schema_version") != 1
                or type(authority.get("authority_type")) is not str
                or authority.get("authority_type") != "audited_local_public_synthetic_v1"
                or authority.get("corpus_sha256") != hashlib.sha256(corpus_bytes).hexdigest()
                or authority.get("allowed_string_sha256s")
                != _string_value_sha256s(value)
                or canonical_json_sha256(authority)
                != expected_public_synthetic_authority_sha256):
            _fail()
    elif (public_synthetic_authority is not None
          or expected_public_synthetic_authority_sha256 is not None):
        _fail()
    return json.loads(corpus_bytes)


def _corpus_projection(
    corpus: Mapping[str, object],
    public_synthetic_authority_sha256: object = None,
) -> dict[str, object]:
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
        "public_synthetic_authority_sha256": (
            public_synthetic_authority_sha256
            if corpus["corpus_role"] == "public_synthetic" else None),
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
    expected_public_synthetic_authority_sha256: object = None,
    token_id_capture_authority: object | None = None,
    run_challenge_sha256: object = None,
    endpoint_fingerprint_sha256: object = None,
    receipt_public_key_v1: object = None,
) -> dict[str, object]:
    corpus = validate_corpus_document(
        corpus_document,
        public_synthetic_authority=public_synthetic_authority,
        expected_public_synthetic_authority_sha256=(
            expected_public_synthetic_authority_sha256),
    )
    if len(corpus["prompts"]) != REPLAY_PROMPT_COUNT:  # type: ignore[arg-type]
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
    projected = _corpus_projection(
        corpus, expected_public_synthetic_authority_sha256)
    if (not _is_digest(run_challenge_sha256)
            or run_challenge_sha256 == ZERO_SHA256
            or not _is_digest(endpoint_fingerprint_sha256)
            or endpoint_fingerprint_sha256 == ZERO_SHA256):
        _fail()
    try:
        receipt_public_key = validate_public_key_v1(receipt_public_key_v1)
    except ValueError:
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
        "receipt_public_key_v1": receipt_public_key,
        "seeds": exact_seeds,
        "request_order": _balanced_request_order(projected["ordered_prompts"], exact_seeds),
        "capture_contract": {
            "response_mode": "non_streaming",
            "server_token_source": "native_vllm_return_token_ids",
            "local_retokenization": "forbidden",
            "raw_content_policy": "public_synthetic_separate_authority_only",
            "exact_prompts": REPLAY_PROMPT_COUNT,
            "max_token_ids_per_array": MAX_TOKEN_IDS_PER_ARRAY,
        },
        "attempt_policy": {
            "schema_version": 1,
            "expected_attempts": REPLAY_PROMPT_COUNT * 3 * 4,
            "required_successes": REPLAY_PROMPT_COUNT * 3 * 4,
            "max_errors": 0,
            "max_retries": 0,
            "request_timeout_seconds": REPLAY_HTTP_REQUEST_TIMEOUT_S,
            "total_session_deadline_seconds": REPLAY_TOTAL_SESSION_DEADLINE_S,
            "policy": "exactly_one_no_retry_abort_on_non_2xx",
        },
        "server_identity_v1": server,
        "server_identity_sha256": canonical_json_sha256(server),
    }
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)
    _validate_manifest(manifest)
    return manifest


def _validate_projected_corpus(value: object) -> dict[str, object]:
    keys = {
        "schema_version", "corpus_role", "ordered_prompts", "corpus_sha256",
        "public_synthetic_authority_sha256",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or type(value.get("corpus_role")) is not str
            or value.get("corpus_role") not in _CORPUS_ROLES
            or type(value.get("ordered_prompts")) is not list
            or len(value["ordered_prompts"]) != REPLAY_PROMPT_COUNT
            or not _is_digest(value.get("corpus_sha256"))
            or (value["corpus_role"] == "public_synthetic")
            is not _is_digest(value.get("public_synthetic_authority_sha256"))
            or (value["corpus_role"] != "public_synthetic"
                and value.get("public_synthetic_authority_sha256") is not None)):
        _fail()
    ids: set[str] = set()
    for prompt in value["ordered_prompts"]:
        if (type(prompt) is not dict
                or set(prompt) != {"prompt_id", "request_sha256", "strata"}
                or any(type(key) is not str for key in prompt)
                or not _is_prompt_identifier(
                    prompt.get("prompt_id"), value["corpus_role"])
                or prompt["prompt_id"] in ids
                or not _is_digest(prompt.get("request_sha256"))):
            _fail()
        ids.add(prompt["prompt_id"])
        _validate_strata(
            prompt.get("strata"), corpus_role=value["corpus_role"])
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
        "capture_contract", "attempt_policy", "server_identity_v1",
        "server_identity_sha256", "run_challenge_sha256",
        "endpoint_fingerprint_sha256", "receipt_public_key_v1", "manifest_sha256",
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
    try:
        validate_public_key_v1(value.get("receipt_public_key_v1"))
    except ValueError:
        _fail()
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
        "exact_prompts": REPLAY_PROMPT_COUNT,
        "max_token_ids_per_array": MAX_TOKEN_IDS_PER_ARRAY,
    }
    if not _exact_value(value.get("capture_contract"), expected_capture):
        _fail()
    if not _exact_value(value.get("attempt_policy"), {
        "schema_version": 1,
        "expected_attempts": REPLAY_PROMPT_COUNT * 3 * 4,
        "required_successes": REPLAY_PROMPT_COUNT * 3 * 4,
        "max_errors": 0,
        "max_retries": 0,
        "request_timeout_seconds": REPLAY_HTTP_REQUEST_TIMEOUT_S,
        "total_session_deadline_seconds": REPLAY_TOTAL_SESSION_DEADLINE_S,
        "policy": "exactly_one_no_retry_abort_on_non_2xx",
    }):
        _fail()
    expected_order = _balanced_request_order(corpus["ordered_prompts"], seeds)
    if not _exact_value(value.get("request_order"), expected_order):
        _fail()
    return json.loads(_canonical_json_bytes(value))


def _validate_path_ancestors(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    for ancestor in reversed(absolute.parents):
        try:
            ancestor_stat = ancestor.lstat()
        except OSError:
            _fail()
        if not stat.S_ISDIR(ancestor_stat.st_mode):
            _fail()


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev, value.st_ino, stat.S_IFMT(value.st_mode), value.st_size,
        value.st_mtime_ns, value.st_ctime_ns, value.st_nlink,
    )


def _read_regular_file(path: Path, *, max_bytes: int = 8_388_608) -> bytes:
    try:
        _validate_path_ancestors(path)
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_size < 0 or before.st_size > max_bytes):
            _fail()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            identity = _file_identity(opened)
            expected = _file_identity(before)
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
            after_path = path.lstat()
            _validate_path_ancestors(path)
            if (_file_identity(after) != identity
                    or _file_identity(after_path) != identity
                    or not stat.S_ISREG(after_path.st_mode)
                    or after_path.st_nlink != 1):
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
    _validate_path_ancestors(path)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    temp_path = Path(raw_temp)
    try:
        _write_all(fd, data)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(temp_path, path)
        directory_fd = os.open(
            path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0))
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
    _validate_path_ancestors(path)
    fd, raw_temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    temp_path = Path(raw_temp)
    try:
        _write_all(fd, data)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temp_path, path)
        directory_fd = os.open(
            path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0))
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
    if not _is_response_identifier(response_id):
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


def _derive_outcome_class(
    response_payload: object, *, request_payload: object,
) -> str:
    if type(response_payload) is not dict:
        _fail()
    choices = response_payload.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        _fail()
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason not in _FINISH_REASONS:
        _fail()
    message = choice.get("message")
    allowed_message_keys = {"role", "content", "reasoning", "tool_calls"}
    if (type(message) is not dict
            or not {"role", "content"}.issubset(message)
            or not set(message).issubset(allowed_message_keys)
            or message.get("role") != "assistant"
            or type(message.get("content")) not in {str, type(None)}
            or ("reasoning" in message
                and type(message.get("reasoning")) is not str)):
        return "parse_error"
    try:
        if type(message.get("content")) is str:
            _validate_text(message["content"], public_synthetic=False)
        if "reasoning" in message:
            _validate_text(message["reasoning"], public_synthetic=False)
    except ReplayContractError:
        return "parse_error"
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        if (type(tool_calls) is not list or not 1 <= len(tool_calls) <= 8
                or finish_reason != "tool_calls" or message.get("content") is not None):
            return "parse_error"
        try:
            declared_request = _request_projection(request_payload)
        except ReplayContractError:
            return "parse_error"
        if set(declared_request) != {"model", "messages", "tools", "tool_choice"}:
            return "parse_error"
        call_ids: set[str] = set()
        for call in tool_calls:
            try:
                call_id = _validate_tool_call(call, public_synthetic=False)
            except ReplayContractError:
                return "parse_error"
            if call_id in call_ids:
                return "parse_error"
            call_ids.add(call_id)
        return "success_tool_call"
    if finish_reason == "tool_calls":
        return "parse_error"
    content = message.get("content")
    if type(content) is not str:
        return "parse_error"
    has_content = type(content) is str and bool(content)
    if finish_reason == "length":
        return "success_content" if has_content else "parse_error"
    if finish_reason == "content_filter":
        return "parse_error" if has_content else "empty_response"
    return "success_content" if has_content else "empty_response"


def validate_response_diagnostics_v1(value: object) -> dict[str, object]:
    """Validate the closed, content-free diagnostics signed by both boundaries."""
    if (type(value) is not dict or set(value) != _DIAGNOSTIC_KEYS
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or type(value.get("text_fields_valid")) is not bool
            or type(value.get("reasoning_characters")) is not int
            or value["reasoning_characters"] < 0
            or type(value.get("content_characters")) is not int
            or value["content_characters"] < 0
            or type(value.get("native_python_call_count")) is not int
            or value["native_python_call_count"] < 0
            or type(value.get("native_python_ast_valid")) is not bool
            or type(value.get("direct_action_syntax_present")) is not bool
            or (not value["text_fields_valid"] and (
                value["reasoning_characters"] != 0
                or value["content_characters"] != 0))
            or (value["native_python_call_count"] == 0 and (
                value["native_python_ast_valid"]
                or value["direct_action_syntax_present"]))
            or (value["direct_action_syntax_present"]
                and not value["native_python_ast_valid"])):
        _fail()
    return json.loads(_canonical_json_bytes(value))


def _module_scope_action_call_present(trees: list[ast.AST]) -> bool:
    """Find an unshadowed bare action call in module execution order."""
    def eager_comprehension_binds_action(
        node: ast.AST, *, consume_generator: bool = False,
    ) -> bool:
        class EscapeVisitor(ast.NodeVisitor):
            found = False

            def visit_consumed_generator(
                self, current: ast.GeneratorExp,
            ) -> None:
                """Visit expressions evaluated while a generator is consumed."""
                self.visit(current.elt)
                for generator in current.generators:
                    if isinstance(generator.iter, ast.GeneratorExp):
                        self.visit_consumed_generator(generator.iter)
                    else:
                        self.visit(generator.iter)
                    for condition in generator.ifs:
                        self.visit(condition)

            def visit_NamedExpr(self, current: ast.NamedExpr) -> None:  # noqa: N802
                if isinstance(current.target, ast.Name) and current.target.id == "action":
                    self.found = True
                self.visit(current.value)

            def visit_Lambda(self, current: ast.Lambda) -> None:  # noqa: N802
                for default in current.args.defaults:
                    self.visit(default)
                for default in current.args.kw_defaults:
                    if default is not None:
                        self.visit(default)

            def visit_Call(self, current: ast.Call) -> None:  # noqa: N802
                self.visit(current.func)
                for argument in current.args:
                    if isinstance(argument, ast.GeneratorExp):
                        self.visit_consumed_generator(argument)
                    else:
                        self.visit(argument)
                for keyword in current.keywords:
                    if isinstance(keyword.value, ast.GeneratorExp):
                        self.visit_consumed_generator(keyword.value)
                    else:
                        self.visit(keyword.value)

            def visit_Starred(self, current: ast.Starred) -> None:  # noqa: N802
                if isinstance(current.value, ast.GeneratorExp):
                    self.visit_consumed_generator(current.value)
                else:
                    self.visit(current.value)

            def visit_Compare(self, current: ast.Compare) -> None:  # noqa: N802
                self.visit(current.left)
                for operator, comparator in zip(
                    current.ops, current.comparators,
                ):
                    if (isinstance(operator, (ast.In, ast.NotIn))
                            and isinstance(comparator, ast.GeneratorExp)):
                        self.visit_consumed_generator(comparator)
                    else:
                        self.visit(comparator)

            def visit_GeneratorExp(self, current: ast.GeneratorExp) -> None:  # noqa: N802
                if current.generators:
                    self.visit(current.generators[0].iter)

        visitor = EscapeVisitor()
        if isinstance(node, ast.GeneratorExp) and consume_generator:
            visitor.visit_consumed_generator(node)
        else:
            visitor.visit(node)
        return visitor.found

    def class_body_binds_module_action(
        node: ast.ClassDef, *, postponed_annotations: bool,
    ) -> bool:
        class ClassVisitor(ast.NodeVisitor):
            global_declared = False
            binding_present = False
            nested_escape = False

            def visit_Global(self, current: ast.Global) -> None:  # noqa: N802
                if "action" in current.names:
                    self.global_declared = True

            def visit_Name(self, current: ast.Name) -> None:  # noqa: N802
                if (current.id == "action"
                        and isinstance(current.ctx, (ast.Store, ast.Del))):
                    self.binding_present = True

            def visit_alias(self, current: ast.alias) -> None:
                bound = current.asname or current.name.split(".", 1)[0]
                if current.name == "*" or bound == "action":
                    self.binding_present = True

            def visit_FunctionDef(self, current: ast.FunctionDef) -> None:  # noqa: N802
                if current.name == "action":
                    self.binding_present = True
                for decorator in current.decorator_list:
                    self.visit(decorator)
                for default in current.args.defaults:
                    self.visit(default)
                for default in current.args.kw_defaults:
                    if default is not None:
                        self.visit(default)
                if not postponed_annotations:
                    for argument in (
                        *current.args.posonlyargs, *current.args.args,
                        *current.args.kwonlyargs,
                    ):
                        if argument.annotation is not None:
                            self.visit(argument.annotation)
                    if (current.args.vararg is not None
                            and current.args.vararg.annotation is not None):
                        self.visit(current.args.vararg.annotation)
                    if (current.args.kwarg is not None
                            and current.args.kwarg.annotation is not None):
                        self.visit(current.args.kwarg.annotation)
                    if current.returns is not None:
                        self.visit(current.returns)

            visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

            def visit_ClassDef(self, current: ast.ClassDef) -> None:  # noqa: N802
                if current.name == "action":
                    self.binding_present = True
                for decorator in current.decorator_list:
                    self.visit(decorator)
                for base in current.bases:
                    self.visit(base)
                for keyword in current.keywords:
                    self.visit(keyword.value)
                if class_body_binds_module_action(
                    current, postponed_annotations=postponed_annotations,
                ):
                    self.nested_escape = True

            def visit_Lambda(self, current: ast.Lambda) -> None:  # noqa: N802
                for default in current.args.defaults:
                    self.visit(default)
                for default in current.args.kw_defaults:
                    if default is not None:
                        self.visit(default)

            def visit_AnnAssign(self, current: ast.AnnAssign) -> None:  # noqa: N802
                if current.value is None:
                    if not isinstance(current.target, ast.Name):
                        self.visit(current.target)
                else:
                    self.visit(current.value)
                    self.visit(current.target)
                if not postponed_annotations:
                    self.visit(current.annotation)

            def visit_ExceptHandler(self, current: ast.ExceptHandler) -> None:  # noqa: N802
                if current.name == "action":
                    self.binding_present = True
                self.generic_visit(current)

            def visit_MatchAs(self, current: ast.MatchAs) -> None:  # noqa: N802
                if current.name == "action":
                    self.binding_present = True
                self.generic_visit(current)

            def visit_MatchStar(self, current: ast.MatchStar) -> None:  # noqa: N802
                if current.name == "action":
                    self.binding_present = True

            def visit_MatchMapping(self, current: ast.MatchMapping) -> None:  # noqa: N802
                if current.rest == "action":
                    self.binding_present = True
                self.generic_visit(current)

            def visit_ListComp(self, _current: ast.ListComp) -> None:  # noqa: N802
                return

            visit_SetComp = visit_ListComp  # noqa: N815
            visit_DictComp = visit_ListComp  # noqa: N815
            visit_GeneratorExp = visit_ListComp  # noqa: N815

        visitor = ClassVisitor()
        for statement in node.body:
            visitor.visit(statement)
        return visitor.nested_escape or (
            visitor.global_declared and visitor.binding_present)

    class Analyzer:
        def __init__(self) -> None:
            self.bound = False
            self.found = False
            self.postponed_annotations = False

        def bind_target(self, node: ast.AST | None) -> None:
            if node is None:
                return
            if isinstance(node, ast.Name):
                if node.id == "action":
                    self.bound = True
                return
            if isinstance(node, (ast.Tuple, ast.List)):
                for element in node.elts:
                    self.bind_target(element)
                return
            if isinstance(node, ast.Starred):
                self.bind_target(node.value)
                return
            if isinstance(node, ast.Attribute):
                self.scan_expr(node.value)
                return
            if isinstance(node, ast.Subscript):
                self.scan_expr(node.value)
                self.scan_expr(node.slice)

        def scan_arguments(self, arguments: ast.arguments) -> None:
            for default in arguments.defaults:
                self.scan_expr(default)
            for default in arguments.kw_defaults:
                self.scan_expr(default)

        def scan_expr(self, node: ast.AST | None) -> None:
            if node is None:
                return
            if isinstance(node, ast.Call):
                direct = (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "action"
                    and not self.bound)
                self.scan_expr(node.func)
                for argument in node.args:
                    self.scan_expr(argument)
                for keyword in node.keywords:
                    self.scan_expr(keyword.value)
                if any(
                    isinstance(argument, ast.GeneratorExp)
                    and eager_comprehension_binds_action(
                        argument, consume_generator=True)
                    for argument in (
                        *node.args, *(keyword.value for keyword in node.keywords))
                ):
                    # An arbitrary callee can synchronously consume a generator.
                    # Fail closed instead of claiming native action evidence.
                    self.bound = True
                if direct:
                    self.found = True
                return
            if isinstance(node, ast.Compare):
                self.scan_expr(node.left)
                for operator, comparator in zip(node.ops, node.comparators):
                    if isinstance(operator, (ast.In, ast.NotIn)):
                        self.scan_consumed_iterable(comparator)
                    else:
                        self.scan_expr(comparator)
                return
            if isinstance(node, ast.Starred):
                self.scan_consumed_iterable(node.value)
                return
            if isinstance(node, ast.NamedExpr):
                self.scan_expr(node.value)
                self.bind_target(node.target)
                return
            if isinstance(node, ast.Lambda):
                self.scan_arguments(node.args)
                return
            if isinstance(node, ast.IfExp):
                self.scan_expr(node.test)
                incoming = self.bound
                body_bound = self.scan_expr_branch(node.body, incoming)
                else_bound = self.scan_expr_branch(node.orelse, incoming)
                self.bound = body_bound or else_bound
                return
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    self.scan_expr(key)
                    self.scan_expr(value)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp)):
                if node.generators:
                    self.scan_consumed_iterable(node.generators[0].iter)
                if eager_comprehension_binds_action(node):
                    self.bound = True
                return
            if isinstance(node, ast.DictComp):
                if node.generators:
                    self.scan_consumed_iterable(node.generators[0].iter)
                if eager_comprehension_binds_action(node):
                    self.bound = True
                return
            if isinstance(node, ast.GeneratorExp):
                if node.generators:
                    self.scan_expr(node.generators[0].iter)
                return
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    self.scan_expr(child)

        def scan_consumed_iterable(self, node: ast.AST | None) -> None:
            """Scan syntax that necessarily or possibly consumes a generator."""
            self.scan_expr(node)
            if (isinstance(node, ast.GeneratorExp)
                    and eager_comprehension_binds_action(
                        node, consume_generator=True)):
                self.bound = True

        def scan_expr_branch(self, node: ast.expr, incoming: bool) -> bool:
            saved = self.bound
            self.bound = incoming
            self.scan_expr(node)
            result = self.bound
            self.bound = saved
            return result

        def scan_block_branch(self, body: list[ast.stmt], incoming: bool) -> bool:
            saved = self.bound
            self.bound = incoming
            self.scan_block(body)
            result = self.bound
            self.bound = saved
            return result

        def bind_pattern(self, node: ast.AST | None) -> None:
            if node is None:
                return
            if isinstance(node, (ast.MatchAs, ast.MatchStar)):
                if node.name == "action":
                    self.bound = True
            elif isinstance(node, ast.MatchMapping) and node.rest == "action":
                self.bound = True
            for child in ast.iter_child_nodes(node):
                self.bind_pattern(child)

        def scan_definition(self, node) -> None:
            for decorator in node.decorator_list:
                self.scan_expr(decorator)
            self.scan_arguments(node.args)
            if not self.postponed_annotations:
                for argument in (
                    *node.args.posonlyargs, *node.args.args,
                    *node.args.kwonlyargs,
                ):
                    self.scan_expr(argument.annotation)
                if node.args.vararg is not None:
                    self.scan_expr(node.args.vararg.annotation)
                if node.args.kwarg is not None:
                    self.scan_expr(node.args.kwarg.annotation)
                self.scan_expr(node.returns)
            if node.name == "action":
                self.bound = True

        def scan_stmt(self, node: ast.stmt) -> None:
            if isinstance(node, ast.Expr):
                self.scan_expr(node.value)
            elif isinstance(node, ast.Assign):
                if (isinstance(node.value, ast.GeneratorExp)
                        and any(isinstance(target, (ast.Tuple, ast.List))
                                for target in node.targets)):
                    self.scan_consumed_iterable(node.value)
                else:
                    self.scan_expr(node.value)
                for target in node.targets:
                    self.bind_target(target)
            elif isinstance(node, ast.AnnAssign):
                if node.value is None:
                    if not isinstance(node.target, ast.Name):
                        self.bind_target(node.target)
                else:
                    self.scan_expr(node.value)
                    self.bind_target(node.target)
                if not self.postponed_annotations:
                    self.scan_expr(node.annotation)
            elif isinstance(node, ast.AugAssign):
                self.scan_expr(node.target)
                self.scan_expr(node.value)
                self.bind_target(node.target)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    self.bind_target(target)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.scan_definition(node)
            elif isinstance(node, ast.ClassDef):
                for decorator in node.decorator_list:
                    self.scan_expr(decorator)
                for base in node.bases:
                    self.scan_expr(base)
                for keyword in node.keywords:
                    self.scan_expr(keyword.value)
                if class_body_binds_module_action(
                    node, postponed_annotations=self.postponed_annotations,
                ):
                    self.bound = True
                if node.name == "action":
                    self.bound = True
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".", 1)[0]
                    if alias.name == "*" or name == "action":
                        self.bound = True
                if (isinstance(node, ast.ImportFrom)
                        and node.module == "__future__"
                        and any(alias.name == "annotations" for alias in node.names)):
                    self.postponed_annotations = True
            elif isinstance(node, ast.If):
                self.scan_expr(node.test)
                incoming = self.bound
                body_bound = self.scan_block_branch(node.body, incoming)
                else_bound = self.scan_block_branch(node.orelse, incoming)
                self.bound = body_bound or else_bound
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                self.scan_consumed_iterable(node.iter)
                incoming = self.bound
                self.bind_target(node.target)
                self.scan_block(node.body)
                loop_bound = self.bound
                self.bound = incoming or loop_bound
                self.scan_block(node.orelse)
            elif isinstance(node, ast.While):
                self.scan_expr(node.test)
                incoming = self.bound
                loop_bound = self.scan_block_branch(node.body, incoming)
                self.bound = incoming or loop_bound
                self.scan_block(node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self.scan_expr(item.context_expr)
                    self.bind_target(item.optional_vars)
                self.scan_block(node.body)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                incoming = self.bound
                body_bound = self.scan_block_branch(node.body, incoming)
                merged = body_bound
                for handler in node.handlers:
                    self.bound = incoming or body_bound
                    self.scan_expr(handler.type)
                    if handler.name == "action":
                        self.bound = True
                    self.scan_block(handler.body)
                    merged = merged or self.bound
                self.bound = body_bound
                self.scan_block(node.orelse)
                merged = merged or self.bound
                self.bound = merged
                self.scan_block(node.finalbody)
            elif isinstance(node, ast.Match):
                self.scan_expr(node.subject)
                incoming = self.bound
                merged = incoming
                for case in node.cases:
                    self.bound = incoming
                    self.bind_pattern(case.pattern)
                    self.scan_expr(case.guard)
                    self.scan_block(case.body)
                    merged = merged or self.bound
                self.bound = merged
            elif type(node).__name__ == "TypeAlias":
                self.bind_target(node.name)
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.expr):
                        self.scan_expr(child)

        def scan_block(self, body: list[ast.stmt]) -> None:
            for statement in body:
                self.scan_stmt(statement)

    analyzer = Analyzer()
    for tree in trees:
        if not isinstance(tree, ast.Module):
            return False
        analyzer.postponed_annotations = False
        analyzer.scan_block(tree.body)
    return analyzer.found


def response_diagnostics_v1(
    request_payload: object, response_payload: object,
) -> dict[str, object]:
    """Derive safe Python/action and text-count claims without retaining text."""
    message: object = None
    if type(response_payload) is dict:
        choices = response_payload.get("choices")
        if type(choices) is list and len(choices) == 1 and type(choices[0]) is dict:
            message = choices[0].get("message")
    allowed_message_keys = {"role", "content", "reasoning", "tool_calls"}
    text_valid = (
        type(message) is dict
        and "role" in message
        and set(message).issubset(allowed_message_keys)
        and message.get("role") == "assistant"
        and type(message.get("content")) in {str, type(None)}
        and type(message.get("reasoning")) in {str, type(None)}
    )
    reasoning_characters = (
        len(message.get("reasoning") or "") if text_valid else 0)
    content_characters = (
        len(message.get("content") or "") if text_valid else 0)

    try:
        outcome = _derive_outcome_class(
            response_payload, request_payload=request_payload)
    except ReplayContractError:
        outcome = "parse_error"
    call_count = 0
    ast_valid = False
    direct_action = False
    if outcome == "success_tool_call" and type(message) is dict:
        calls = message.get("tool_calls")
        if type(calls) is list:
            call_count = len(calls)
            trees: list[ast.AST] = []
            try:
                for call in calls:
                    arguments = json.loads(call["function"]["arguments"])
                    code = arguments["code"].rstrip()
                    if not code:
                        raise ValueError("empty Python code")
                    tree = ast.parse(code, mode="exec", feature_version=(3, 12))
                    compile(tree, "<signed-response-diagnostic>", "exec")
                    trees.append(tree)
            except (KeyError, TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                trees = []
            if trees and len(trees) == call_count:
                ast_valid = True
                direct_action = _module_scope_action_call_present(trees)
    diagnostics = {
        "schema_version": 1,
        "text_fields_valid": text_valid,
        "reasoning_characters": reasoning_characters,
        "content_characters": content_characters,
        "native_python_call_count": call_count,
        "native_python_ast_valid": ast_valid,
        "direct_action_syntax_present": direct_action,
    }
    return validate_response_diagnostics_v1(diagnostics)


def _trace_claims_sha256(
    token_evidence: Mapping[str, object], outcome_class: str,
    response_diagnostics: object,
) -> str:
    diagnostics = validate_response_diagnostics_v1(response_diagnostics)
    return canonical_json_sha256({
        "response_id": token_evidence["response_id"],
        "choice_index": token_evidence["choice_index"],
        "raw_prompt_token_ids": token_evidence["raw_prompt_token_ids"],
        "raw_generated_token_ids": token_evidence["raw_generated_token_ids"],
        "finish_reason": token_evidence["finish_reason"],
        "usage": token_evidence["usage"],
        "outcome_class": outcome_class,
        "response_diagnostics_v1": diagnostics,
    })


def response_trace_claims_sha256(
    request_payload: object, response_payload: object,
) -> str:
    """Server/client shared digest of the exact content-minimized response claims."""
    evidence = extract_exact_vllm_token_ids(request_payload, response_payload)
    outcome = _derive_outcome_class(response_payload, request_payload=request_payload)
    return _trace_claims_sha256(
        evidence, outcome,
        response_diagnostics_v1(request_payload, response_payload),
    )


def _verified_session_payload(
    manifest: dict[str, object], authority: object,
) -> dict[str, object]:
    try:
        payload = verify_document_v1(manifest["receipt_public_key_v1"], authority)
    except ValueError:
        _fail()
    keys = {
        "schema_version", "domain", "manifest_sha256", "run_challenge_sha256",
        "session_id", "server_identity_sha256", "receipt_public_key_sha256",
        "server_process_id", "expected_record_count",
    }
    if (set(payload) != keys or payload.get("schema_version") != 2
            or payload.get("domain") != "arc3-qwen38-replay-session-v2"
            or payload.get("manifest_sha256") != manifest["manifest_sha256"]
            or payload.get("run_challenge_sha256") != manifest["run_challenge_sha256"]
            or not _is_digest(payload.get("session_id"))
            or payload.get("server_identity_sha256") != manifest["server_identity_sha256"]
            or payload.get("receipt_public_key_sha256")
            != canonical_json_sha256(manifest["receipt_public_key_v1"])
            or not _is_digest(payload.get("server_process_id"))
            or type(payload.get("expected_record_count")) is not int
            or payload.get("expected_record_count") != REPLAY_PROMPT_COUNT * 3 * 4):
        _fail()
    return payload


def _verified_response_receipt_payload(
    manifest: dict[str, object], authority_payload: dict[str, object],
    receipt: object, *, sequence: int, request_sha256: str,
    request_correlation_id: str, response_id: str, response_body_sha256: str,
    trace_claims_sha256: str, response_diagnostics_sha256: str,
    append_capability_sha256: str,
) -> dict[str, object]:
    try:
        payload = verify_document_v1(manifest["receipt_public_key_v1"], receipt)
    except ValueError:
        _fail()
    keys = {
        "schema_version", "domain", "manifest_sha256", "run_challenge_sha256",
        "session_id", "sequence", "request_sha256", "request_correlation_id",
        "response_id", "response_body_sha256", "trace_claims_sha256",
        "response_diagnostics_sha256",
        "append_capability_sha256", "server_identity_sha256",
    }
    if (set(payload) != keys or payload.get("schema_version") != 2
            or payload.get("domain") != "arc3-qwen38-response-receipt-v2"
            or payload.get("manifest_sha256") != manifest["manifest_sha256"]
            or payload.get("run_challenge_sha256") != manifest["run_challenge_sha256"]
            or payload.get("session_id") != authority_payload["session_id"]
            or type(payload.get("sequence")) is not int or payload.get("sequence") != sequence
            or payload.get("request_sha256") != request_sha256
            or payload.get("request_correlation_id") != request_correlation_id
            or payload.get("response_id") != response_id
            or payload.get("response_body_sha256") != response_body_sha256
            or payload.get("trace_claims_sha256") != trace_claims_sha256
            or payload.get("response_diagnostics_sha256")
            != response_diagnostics_sha256
            or payload.get("append_capability_sha256") != append_capability_sha256
            or payload.get("server_identity_sha256") != manifest["server_identity_sha256"]):
        _fail()
    return payload


def _verified_final_attempt_summary_payload(
    manifest: dict[str, object], authority_payload: dict[str, object],
    summary: object,
) -> dict[str, object]:
    try:
        payload = verify_document_v1(manifest["receipt_public_key_v1"], summary)
    except ValueError:
        _fail()
    keys = {
        "schema_version", "domain", "manifest_sha256", "run_challenge_sha256",
        "session_id", "server_identity_sha256", "attempts", "successes",
        "errors", "next_sequence", "policy",
    }
    if (set(payload) != keys or payload.get("schema_version") != 2
            or payload.get("domain") != "arc3-qwen38-replay-final-v2"
            or payload.get("manifest_sha256") != manifest["manifest_sha256"]
            or payload.get("run_challenge_sha256") != manifest["run_challenge_sha256"]
            or payload.get("session_id") != authority_payload["session_id"]
            or payload.get("server_identity_sha256")
            != manifest["server_identity_sha256"]
            or payload.get("attempts") != REPLAY_PROMPT_COUNT * 3 * 4
            or payload.get("successes") != REPLAY_PROMPT_COUNT * 3 * 4
            or payload.get("errors") != 0
            or payload.get("next_sequence") != REPLAY_PROMPT_COUNT * 3 * 4
            or payload.get("policy")
            != "exactly_one_no_retry_abort_on_non_2xx"
            or any(type(payload.get(key)) is not int for key in (
                "attempts", "successes", "errors", "next_sequence"))):
        _fail()
    return payload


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
        "request_correlation_id", "session_id", "session_authority_v1",
        "session_authority_sha256", "response_body_sha256",
        "trace_claims_sha256", "response_receipt_v1", "response_receipt_sha256",
        "response_diagnostics_v1", "response_diagnostics_sha256",
        "append_capability_sha256",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)
            or type(value.get("trace_schema_version")) is not int
            or value.get("trace_schema_version") != TRACE_SCHEMA_VERSION
            or not _is_digest(value.get("record_id"))
            or not _is_prompt_identifier(value.get("prompt_id"))
            or not _is_response_identifier(value.get("response_id"))
            or type(value.get("choice_index")) is not int or value.get("choice_index") != 0
            or not _is_digest(value.get("request_sha256"))
            or not _is_digest(value.get("authorized_request_sha256"))
            or not _is_digest(value.get("request_controls_sha256"))
            or not _is_digest(value.get("server_identity_sha256"))
            or not _is_digest(value.get("run_challenge_sha256"))
            or not _is_digest(value.get("request_correlation_id"))
            or not _is_digest(value.get("session_id"))
            or not _is_digest(value.get("session_authority_sha256"))
            or not _is_digest(value.get("response_body_sha256"))
            or not _is_digest(value.get("trace_claims_sha256"))
            or not _is_digest(value.get("response_diagnostics_sha256"))
            or not _is_digest(value.get("response_receipt_sha256"))
            or not _is_digest(value.get("append_capability_sha256"))
            or type(value.get("finish_reason")) is not str
            or value.get("finish_reason") not in _FINISH_REASONS
            or type(value.get("latency_monotonic_seconds")) is not float
            or not math.isfinite(value["latency_monotonic_seconds"])
            or value["latency_monotonic_seconds"] < 0
            or type(value.get("seed")) is not int or value["seed"] < 0
            or type(value.get("outcome_class")) is not str
            or value.get("outcome_class") not in _OUTCOME_CLASSES):
        _fail()
    if (type(value.get("session_authority_v1")) is not dict
            or canonical_json_sha256(value["session_authority_v1"])
            != value["session_authority_sha256"]
            or type(value.get("response_receipt_v1")) is not dict
            or canonical_json_sha256(value["response_receipt_v1"])
            != value["response_receipt_sha256"]):
        _fail()
    diagnostics = validate_response_diagnostics_v1(
        value.get("response_diagnostics_v1"))
    if canonical_json_sha256(diagnostics) != value["response_diagnostics_sha256"]:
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
    if _trace_claims_sha256({
        "response_id": value["response_id"],
        "choice_index": value["choice_index"],
        "raw_prompt_token_ids": value["raw_prompt_token_ids"],
        "raw_generated_token_ids": value["raw_generated_token_ids"],
        "finish_reason": value["finish_reason"],
        "usage": value["usage"],
    }, value["outcome_class"], diagnostics) != value["trace_claims_sha256"]:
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
        "schema_version": TRACE_SCHEMA_VERSION,
        "manifest_sha256": manifest_sha256,
        "record_count": 0,
        "last_envelope_sha256": manifest_sha256,
    }


def _validate_head(value: object, manifest_sha256: str) -> dict[str, object]:
    if (type(value) is not dict
            or set(value) != {"schema_version", "manifest_sha256", "record_count",
                              "last_envelope_sha256"}
            or any(type(key) is not str for key in value)
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != TRACE_SCHEMA_VERSION
            or value.get("manifest_sha256") != manifest_sha256
            or type(value.get("record_count")) is not int or value["record_count"] < 0
            or not _is_digest(value.get("last_envelope_sha256"))):
        _fail()
    return dict(value)


def _read_trace(
    trace_dir: Path, manifest_sha256: str, *, allow_final: bool = False,
) -> list[dict[str, object]]:
    _validate_path_ancestors(trace_dir / "trace-head.json")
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
                or envelope.get("schema_version") != TRACE_SCHEMA_VERSION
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
        _validate_path_ancestors(self.trace_dir)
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
                "schema_version": TRACE_SCHEMA_VERSION,
                "sequence": sequence,
                "manifest_sha256": self.manifest_sha256,
                "previous_record_sha256": previous,
                "record": exact_record,
                "record_sha256": canonical_json_sha256(exact_record),
            }
            target = self.trace_dir / f"{sequence:012d}.json"
            _atomic_create(target, _canonical_json_bytes(envelope) + b"\n")
            head = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "manifest_sha256": self.manifest_sha256,
                "record_count": sequence + 1,
                "last_envelope_sha256": canonical_json_sha256(envelope),
            }
            _atomic_replace(_head_path(self.trace_dir), _canonical_json_bytes(head) + b"\n")
            return json.loads(_canonical_json_bytes(envelope))

    def finalize(
        self, *, manifest: object, final_attempt_summary_v2: object,
    ) -> dict[str, object]:
        exact_manifest = _validate_manifest(manifest)
        if exact_manifest["manifest_sha256"] != self.manifest_sha256:
            _fail()
        with self._lock:
            envelopes = _read_trace(self.trace_dir, self.manifest_sha256)
            expected_record_count = REPLAY_PROMPT_COUNT * 3 * 4
            if (len(envelopes) != expected_record_count
                    or len(exact_manifest["request_order"]) != expected_record_count):
                _fail()
            _validate_schedule_envelopes(envelopes, exact_manifest)
            authority_payload = _verified_session_payload(
                exact_manifest, envelopes[0]["record"]["session_authority_v1"])
            _verified_final_attempt_summary_payload(
                exact_manifest, authority_payload, final_attempt_summary_v2)
            response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
            if len(response_ids) != len(set(response_ids)):
                _fail()
            unsigned: dict[str, object] = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "manifest_sha256": self.manifest_sha256,
                "run_challenge_sha256": exact_manifest["run_challenge_sha256"],
                "record_count": expected_record_count,
                "last_envelope_sha256": (
                    canonical_json_sha256(envelopes[-1]) if envelopes
                    else self.manifest_sha256),
                "response_ids_sha256": canonical_json_sha256(response_ids),
                "response_receipts_sha256": canonical_json_sha256([
                    envelope["record"]["response_receipt_sha256"]
                    for envelope in envelopes
                ]),
                "session_authority_sha256": envelopes[0]["record"][
                    "session_authority_sha256"],
                "final_attempt_summary_v2": final_attempt_summary_v2,
                "final_attempt_summary_sha256": canonical_json_sha256(
                    final_attempt_summary_v2),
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
    request: object, response_body: object, latency_monotonic_seconds: object,
    session_authority_v1: object, response_receipt_v1: object,
    append_capability: object, realized_server_identity_v1: object,
) -> dict[str, object]:
    exact_manifest = _validate_manifest(manifest)
    if (log.manifest_sha256 != exact_manifest["manifest_sha256"]
            or type(order_index) is not int
            or not 0 <= order_index < len(exact_manifest["request_order"])
            or type(latency_monotonic_seconds) not in {int, float}
            or type(latency_monotonic_seconds) is bool
            or not math.isfinite(float(latency_monotonic_seconds))
            or float(latency_monotonic_seconds) < 0
            or type(response_body) is not bytes
            or not 0 < len(response_body) <= 8_388_608
            or type(append_capability) is not str
            or len(append_capability) != 64
            or not set(append_capability).issubset(_DIGEST_CHARS)):
        _fail()
    try:
        realized_identity = validated_server_identity_v1(realized_server_identity_v1)
    except (TypeError, ValueError):
        _fail()
    if (not _exact_value(realized_identity, exact_manifest["server_identity_v1"])
            or canonical_json_sha256(realized_identity)
            != exact_manifest["server_identity_sha256"]):
        _fail()
    authority_payload = _verified_session_payload(exact_manifest, session_authority_v1)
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
        authority_payload["session_id"], order_index, request_sha256)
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
            or canonical_json_sha256(projection) != prompt["request_sha256"]):
        _fail()
    try:
        response = json.loads(
            response_body.decode("utf-8"), parse_constant=lambda _: _fail())
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
        _fail()
    token_evidence = extract_exact_vllm_token_ids(request, response)
    outcome_class = _derive_outcome_class(response, request_payload=request)
    diagnostics = response_diagnostics_v1(request, response)
    diagnostics_sha256 = canonical_json_sha256(diagnostics)
    trace_claims_sha256 = _trace_claims_sha256(
        token_evidence, outcome_class, diagnostics)
    response_body_sha256 = hashlib.sha256(response_body).hexdigest()
    append_capability_sha256 = hashlib.sha256(
        bytes.fromhex(append_capability)).hexdigest()
    _verified_response_receipt_payload(
        exact_manifest, authority_payload, response_receipt_v1,
        sequence=order_index, request_sha256=request_sha256,
        request_correlation_id=expected_correlation,
        response_id=token_evidence["response_id"],
        response_body_sha256=response_body_sha256,
        trace_claims_sha256=trace_claims_sha256,
        response_diagnostics_sha256=diagnostics_sha256,
        append_capability_sha256=append_capability_sha256,
    )
    existing = _read_trace(log.trace_dir, log.manifest_sha256)
    receipt_sha256 = canonical_json_sha256(response_receipt_v1)
    if any(
        envelope["record"]["response_id"] == token_evidence["response_id"]
        or envelope["record"]["response_receipt_sha256"] == receipt_sha256
        for envelope in existing
    ):
        _fail()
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
        "run_challenge_sha256": exact_manifest["run_challenge_sha256"],
        "request_correlation_id": expected_correlation,
        "session_id": authority_payload["session_id"],
        "session_authority_v1": session_authority_v1,
        "session_authority_sha256": canonical_json_sha256(session_authority_v1),
        "response_body_sha256": response_body_sha256,
        "trace_claims_sha256": trace_claims_sha256,
        "response_diagnostics_v1": diagnostics,
        "response_diagnostics_sha256": diagnostics_sha256,
        "append_capability_sha256": append_capability_sha256,
        "response_receipt_v1": response_receipt_v1,
        "response_receipt_sha256": receipt_sha256,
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
    session_id: str, order_index: int, request_sha256: str,
) -> str:
    return canonical_json_sha256({
        "domain": "arc3-qwen38-request-correlation-v2",
        "manifest_sha256": manifest_sha256,
        "run_challenge_sha256": run_challenge_sha256,
        "session_id": session_id,
        "sequence": order_index,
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


def _http_identity_transport(
    endpoint: str, bearer: str, raw_challenge: str,
    manifest_sha256: str, server_identity_sha256: str,
) -> dict[str, object]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/identity", method="GET",
        headers={
            "Authorization": f"Bearer {bearer}",
            "X-ARC3-Run-Challenge": raw_challenge,
            "X-ARC3-Manifest-SHA256": manifest_sha256,
            "X-ARC3-Server-Identity-SHA256": server_identity_sha256,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
            authority = decode_header_document(
                response.headers.get("X-ARC3-Replay-Session"))
    except Exception:  # noqa: BLE001 - generic boundary must not leak backend details
        _fail()
    return {"identity": payload, "session_authority_v1": authority}


def _http_chat_transport(
    endpoint: str, bearer: str, session_authority_v1: dict[str, object],
    sequence: int, correlation: str, request_body: bytes,
) -> dict[str, object]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions", method="POST",
        data=request_body,
        headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json",
                 "X-ARC3-Replay-Session": encode_header_document(session_authority_v1),
                 "X-ARC3-Sequence": str(sequence),
                 "X-ARC3-Request-SHA256": hashlib.sha256(request_body).hexdigest(),
                 "X-ARC3-Request-Correlation": correlation},
    )
    try:
        with urllib.request.urlopen(
                request, timeout=REPLAY_HTTP_REQUEST_TIMEOUT_S) as response:
            response_body = response.read()
            receipt = decode_header_document(
                response.headers.get("X-ARC3-Response-Receipt"))
            append_capability = response.headers.get("X-ARC3-Append-Capability")
    except Exception:  # noqa: BLE001 - generic boundary must not leak backend details
        _fail()
    return {
        "response_body": response_body, "response_receipt_v1": receipt,
        "append_capability": append_capability,
    }


def _http_finalize_transport(
    endpoint: str, bearer: str, session_authority_v1: dict[str, object],
) -> dict[str, object]:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/replay/finalize", method="POST",
        headers={
            "Authorization": f"Bearer {bearer}",
            "X-ARC3-Replay-Session": encode_header_document(session_authority_v1),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 200:
                _fail()
            response.read()
            summary = decode_header_document(
                response.headers.get("X-ARC3-Replay-Final"))
    except Exception:  # noqa: BLE001 - generic boundary must not leak details
        _fail()
    return summary


class ReplayCaptureSession:
    """One parent-challenged, manifest-gated capture session."""

    @classmethod
    def from_paths(
        cls, *, manifest_path: Path | str, expected_manifest_sha256: object,
        corpus_path: Path | str, trace_dir: Path | str, run_challenge: object,
        endpoint: object, bearer_token: object,
        identity_transport: Callable[..., object] | None = None,
        chat_transport: Callable[..., object] | None = None,
        finalize_transport: Callable[..., object] | None = None,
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
            _strict_json_file(Path(corpus_path)),
            public_synthetic_authority=authority,
            expected_public_synthetic_authority_sha256=manifest["corpus"][
                "public_synthetic_authority_sha256"],
        )
        if (canonical_json_sha256(corpus) != manifest["corpus"]["corpus_sha256"]
                or not _exact_value(
                    _corpus_projection(
                        corpus, manifest["corpus"][
                            "public_synthetic_authority_sha256"])["ordered_prompts"],
                    manifest["corpus"]["ordered_prompts"])):
            _fail()
        log = AtomicTraceLog(trace_dir, manifest["manifest_sha256"])
        return cls(
            manifest=manifest, corpus=corpus, log=log,
            endpoint=endpoint, bearer_token=bearer_token,
            run_challenge=run_challenge, challenge_digest=challenge_digest,
            identity_transport=identity_transport or _http_identity_transport,
            chat_transport=chat_transport or _http_chat_transport,
            finalize_transport=finalize_transport or _http_finalize_transport,
        )

    def __init__(
        self, *, manifest: dict[str, object], corpus: dict[str, object],
        log: AtomicTraceLog, endpoint: str, bearer_token: str,
        run_challenge: str, challenge_digest: str,
        identity_transport: Callable[..., object],
        chat_transport: Callable[..., object],
        finalize_transport: Callable[..., object],
    ) -> None:
        self.manifest = manifest
        self.corpus = corpus
        self.log = log
        self._endpoint = endpoint
        self._bearer_token = bearer_token
        self._run_challenge: str | None = run_challenge
        self._challenge_digest = challenge_digest
        self._identity_transport = identity_transport
        self._chat_transport = chat_transport
        self._finalize_transport = finalize_transport
        self._realized_identity: dict[str, object] | None = None
        self._session_authority: dict[str, object] | None = None

    def _identity(self) -> dict[str, object]:
        if self._realized_identity is not None:
            return self._realized_identity
        if self._run_challenge is None:
            _fail()
        result = self._identity_transport(
            self._endpoint, self._bearer_token, self._run_challenge,
            self.manifest["manifest_sha256"], self.manifest["server_identity_sha256"])
        self._run_challenge = None
        if (type(result) is not dict
                or set(result) != {"identity", "session_authority_v1"}):
            _fail()
        try:
            identity = validated_server_identity_v1(result.get("identity"))
        except (TypeError, ValueError):
            _fail()
        if (not _exact_value(identity, self.manifest["server_identity_v1"])
                or canonical_json_sha256(identity)
                != self.manifest["server_identity_sha256"]):
            _fail()
        _verified_session_payload(self.manifest, result["session_authority_v1"])
        self._realized_identity = identity
        self._session_authority = result["session_authority_v1"]
        return identity

    def capture(self, order_index: int, request: dict[str, object]) -> dict[str, object]:
        request_sha256 = _validate_request_before_network(
            self.manifest, order_index, request)
        if len(_read_trace(self.log.trace_dir, self.log.manifest_sha256)) != order_index:
            _fail()
        identity = self._identity()
        if self._session_authority is None:
            _fail()
        session_payload = _verified_session_payload(
            self.manifest, self._session_authority)
        correlation = _correlation_id(
            self.manifest["manifest_sha256"], self._challenge_digest,
            session_payload["session_id"], order_index, request_sha256)
        request_body = _canonical_json_bytes(request)
        started = time.monotonic()
        result = self._chat_transport(
            self._endpoint, self._bearer_token, self._session_authority,
            order_index, correlation, request_body)
        latency = time.monotonic() - started
        if (type(result) is not dict
                or set(result) != {
                    "response_body", "response_receipt_v1", "append_capability"}):
            _fail()
        return append_exact_trace_response(
            log=self.log, manifest=self.manifest, order_index=order_index,
            request=request, response_body=result["response_body"],
            latency_monotonic_seconds=latency,
            session_authority_v1=self._session_authority,
            response_receipt_v1=result["response_receipt_v1"],
            append_capability=result["append_capability"],
            realized_server_identity_v1=identity,
        )

    def public_request(self, order_index: int) -> dict[str, object]:
        if self.corpus["corpus_role"] != "public_synthetic":
            _fail()
        order = self.manifest["request_order"][order_index]
        prompt = next(item for item in self.corpus["prompts"]
                      if item["prompt_id"] == order["prompt_id"])
        return self.controlled_request(order_index, prompt["request"])

    def controlled_request(
        self, order_index: int, base_request: object,
    ) -> dict[str, object]:
        request = _validate_base_request(base_request)
        order = self.manifest["request_order"][order_index]
        arm = next(item for item in self.manifest["arms"]
                   if item["arm_id"] == order["arm_id"])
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
        self._identity()
        if self._session_authority is None:
            _fail()
        authority_payload = _verified_session_payload(
            self.manifest, self._session_authority)
        summary = self._finalize_transport(
            self._endpoint, self._bearer_token, self._session_authority)
        _verified_final_attempt_summary_payload(
            self.manifest, authority_payload, summary)
        return self.log.finalize(
            manifest=self.manifest, final_attempt_summary_v2=summary)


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
        authority_payload = _verified_session_payload(
            exact_manifest, record["session_authority_v1"])
        expected_correlation = _correlation_id(
            exact_manifest["manifest_sha256"],
            exact_manifest["run_challenge_sha256"], authority_payload["session_id"],
            sequence,
            record["request_sha256"],
        )
        _verified_response_receipt_payload(
            exact_manifest, authority_payload, record["response_receipt_v1"],
            sequence=sequence, request_sha256=record["request_sha256"],
            request_correlation_id=record["request_correlation_id"],
            response_id=record["response_id"],
            response_body_sha256=record["response_body_sha256"],
            trace_claims_sha256=record["trace_claims_sha256"],
            response_diagnostics_sha256=record[
                "response_diagnostics_sha256"],
            append_capability_sha256=record["append_capability_sha256"],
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
                or record["session_id"] != authority_payload["session_id"]
                or record["authorized_request_sha256"] != prompt["request_sha256"]
                or record["realized_controls"] != expected_controls):
            _fail()
    response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
    receipt_ids = [envelope["record"]["response_receipt_sha256"] for envelope in envelopes]
    session_authorities = {
        envelope["record"]["session_authority_sha256"] for envelope in envelopes}
    if (len(response_ids) != len(set(response_ids))
            or len(receipt_ids) != len(set(receipt_ids))
            or len(session_authorities) > 1):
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
        "response_receipts_sha256", "session_authority_sha256",
        "final_attempt_summary_v2", "final_attempt_summary_sha256",
        "final_commitment_sha256",
    }
    response_ids = [envelope["record"]["response_id"] for envelope in envelopes]
    unsigned = {key: value for key, value in commitment.items()
                if key != "final_commitment_sha256"} if type(commitment) is dict else {}
    if (type(commitment) is not dict or set(commitment) != keys
            or commitment.get("schema_version") != TRACE_SCHEMA_VERSION
            or commitment.get("manifest_sha256") != exact_manifest["manifest_sha256"]
            or commitment.get("run_challenge_sha256")
            != exact_manifest["run_challenge_sha256"]
            or commitment.get("record_count") != len(exact_manifest["request_order"])
            or commitment.get("last_envelope_sha256")
            != canonical_json_sha256(envelopes[-1])
            or commitment.get("response_ids_sha256") != canonical_json_sha256(response_ids)
            or commitment.get("response_receipts_sha256") != canonical_json_sha256([
                envelope["record"]["response_receipt_sha256"]
                for envelope in envelopes
            ])
            or commitment.get("session_authority_sha256")
            != envelopes[0]["record"]["session_authority_sha256"]
            or canonical_json_sha256(commitment.get("final_attempt_summary_v2"))
            != commitment.get("final_attempt_summary_sha256")
            or commitment.get("final_commitment_sha256")
            != canonical_json_sha256(unsigned)
            or commitment.get("final_commitment_sha256")
            != expected_final_commitment_sha256):
        _fail()
    authority_payload = _verified_session_payload(
        exact_manifest, envelopes[0]["record"]["session_authority_v1"])
    _verified_final_attempt_summary_payload(
        exact_manifest, authority_payload,
        commitment["final_attempt_summary_v2"])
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


def _read_capture_requests_fd(
    fd: object, manifest: dict[str, object],
) -> dict[str, dict[str, object]]:
    try:
        value = json.loads(_read_bounded_fd(
            fd, max_bytes=8_388_608).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail()
    if (type(value) is not dict or set(value) != {"schema_version", "requests"}
            or value.get("schema_version") != 1
            or type(value.get("requests")) is not list
            or len(value["requests"]) != REPLAY_PROMPT_COUNT):
        _fail()
    expected_prompts = manifest["corpus"]["ordered_prompts"]
    result: dict[str, dict[str, object]] = {}
    for index, row in enumerate(value["requests"]):
        if (type(row) is not dict or set(row) != {"prompt_id", "request"}
                or row.get("prompt_id") != expected_prompts[index]["prompt_id"]
                or row["prompt_id"] in result):
            _fail()
        request = _validate_base_request(row.get("request"))
        if canonical_json_sha256(request) != expected_prompts[index]["request_sha256"]:
            _fail()
        result[row["prompt_id"]] = request
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manifest-gated Qwen3.8 replay capture")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--capture-all", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--public-synthetic-authority", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--run-challenge-fd", type=int)
    parser.add_argument("--bearer-token-fd", type=int)
    parser.add_argument("--requests-fd", type=int)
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
            expected_public_synthetic_authority_sha256=manifest["corpus"][
                "public_synthetic_authority_sha256"],
        )
        if canonical_json_sha256(corpus) != manifest["corpus"]["corpus_sha256"]:
            _fail()
        if [item["prompt_id"] for item in corpus["prompts"]] != [
            item["prompt_id"] for item in manifest["corpus"]["ordered_prompts"]
        ]:
            _fail()
        if args.preflight_only and args.trace_dir is not None:
            validate_trace_log(args.trace_dir, manifest)
        if args.capture_all:
            if (args.trace_dir is None or args.endpoint is None
                    or args.run_challenge_fd is None
                    or args.bearer_token_fd is None):
                _fail()
            challenge = _read_secret_fd(args.run_challenge_fd, max_bytes=64)
            bearer = _read_secret_fd(args.bearer_token_fd, max_bytes=4096)
            session = ReplayCaptureSession.from_paths(
                manifest_path=args.manifest,
                expected_manifest_sha256=args.expected_manifest_sha256,
                corpus_path=args.corpus, trace_dir=args.trace_dir,
                run_challenge=challenge, endpoint=args.endpoint,
                bearer_token=bearer,
                public_synthetic_authority_path=args.public_synthetic_authority,
            )
            if args.requests_fd is None:
                if corpus["corpus_role"] != "public_synthetic":
                    _fail()
                requests_by_prompt = None
            else:
                requests_by_prompt = _read_capture_requests_fd(args.requests_fd, manifest)
            for order_index, order in enumerate(manifest["request_order"]):
                request = (
                    session.public_request(order_index)
                    if requests_by_prompt is None
                    else session.controlled_request(
                        order_index, requests_by_prompt[order["prompt_id"]])
                )
                session.capture(order_index, request)
                if (order_index + 1) % 10 == 0:
                    print(json.dumps({
                        "captured": order_index + 1, "expected": 120,
                    }, sort_keys=True, separators=(",", ":")), file=sys.stderr)
            final = session.finalize()
            print(json.dumps({
                "final_commitment_sha256": final["final_commitment_sha256"],
                "records": 120,
                "status": "complete_externally_anchor_this_digest",
            }, sort_keys=True, separators=(",", ":")))
            return 0
    except ReplayContractError:
        parser.error("replay capture failed")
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
