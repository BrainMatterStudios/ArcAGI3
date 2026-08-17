"""Minimal Ed25519 document signatures for Qwen3.8 replay receipts.

Only the serving boundary receives the private seed. Capture artifacts retain
the signed public documents and the manifest-bound raw public key.
"""
from __future__ import annotations

import base64
import json
import math

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


_HEX = frozenset("0123456789abcdef")


def _valid_tree(value: object) -> bool:
    if value is None or type(value) in {str, bool, int}:
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_valid_tree(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _valid_tree(item) for key, item in value.items())
    return False


def canonical_bytes(value: object) -> bytes:
    if not _valid_tree(value):
        raise ValueError("invalid signed document")
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise ValueError("invalid signed document") from error


def _private_key(private_key_hex: object) -> Ed25519PrivateKey:
    if (type(private_key_hex) is not str or len(private_key_hex) != 64
            or not set(private_key_hex).issubset(_HEX)):
        raise ValueError("invalid receipt key")
    try:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key_hex))
    except ValueError as error:
        raise ValueError("invalid receipt key") from error


def public_key_v1_from_private_hex(private_key_hex: object) -> dict[str, object]:
    raw = _private_key(private_key_hex).public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return {
        "schema_version": 1,
        "algorithm": "ed25519",
        "public_key_base64": base64.b64encode(raw).decode("ascii"),
    }


def validate_public_key_v1(value: object) -> dict[str, object]:
    if (type(value) is not dict
            or set(value) != {"schema_version", "algorithm", "public_key_base64"}
            or type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or value.get("algorithm") != "ed25519"
            or type(value.get("public_key_base64")) is not str):
        raise ValueError("invalid receipt key")
    try:
        raw = base64.b64decode(value["public_key_base64"], validate=True)
        Ed25519PublicKey.from_public_bytes(raw)
    except (ValueError, TypeError) as error:
        raise ValueError("invalid receipt key") from error
    if len(raw) != 32:
        raise ValueError("invalid receipt key")
    return json.loads(canonical_bytes(value))


def sign_document_v1(private_key_hex: object, payload: object) -> dict[str, object]:
    if type(payload) is not dict:
        raise ValueError("invalid signed document")
    exact_payload = json.loads(canonical_bytes(payload))
    signature = _private_key(private_key_hex).sign(canonical_bytes(exact_payload))
    return {
        "schema_version": 1,
        "payload": exact_payload,
        "signature_base64": base64.b64encode(signature).decode("ascii"),
    }


def verify_document_v1(public_key_v1: object, document: object) -> dict[str, object]:
    public = validate_public_key_v1(public_key_v1)
    if (type(document) is not dict
            or set(document) != {"schema_version", "payload", "signature_base64"}
            or type(document.get("schema_version")) is not int
            or document.get("schema_version") != 1
            or type(document.get("payload")) is not dict
            or type(document.get("signature_base64")) is not str):
        raise ValueError("invalid signed document")
    exact_payload = json.loads(canonical_bytes(document["payload"]))
    try:
        raw_public = base64.b64decode(public["public_key_base64"], validate=True)
        signature = base64.b64decode(document["signature_base64"], validate=True)
        if len(signature) != 64:
            raise ValueError("invalid signed document")
        Ed25519PublicKey.from_public_bytes(raw_public).verify(
            signature, canonical_bytes(exact_payload))
    except (InvalidSignature, TypeError, ValueError) as error:
        raise ValueError("invalid signed document") from error
    return exact_payload


def encode_header_document(document: object) -> str:
    raw = canonical_bytes(document)
    if len(raw) > 12_288:
        raise ValueError("invalid signed document")
    return base64.b64encode(raw).decode("ascii")


def decode_header_document(value: object) -> dict[str, object]:
    if type(value) is not str or not value or len(value) > 16_384:
        raise ValueError("invalid signed document")
    try:
        raw = base64.b64decode(value, validate=True)
        if base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("invalid signed document")
        document = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(
            ValueError("invalid signed document")))
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("invalid signed document") from error
    if type(document) is not dict or canonical_bytes(document) != raw:
        raise ValueError("invalid signed document")
    return document


__all__ = [
    "canonical_bytes", "decode_header_document", "encode_header_document",
    "public_key_v1_from_private_hex", "sign_document_v1",
    "validate_public_key_v1", "verify_document_v1",
]
