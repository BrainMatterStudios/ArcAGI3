"""One-shot Ed25519 signing primitives for Qwen3.8 arm attestations."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


_SCHEMA_VERSION = 1
_ALGORITHM = "Ed25519"
_SEED_BYTES = 32
_SIGNATURE_BYTES = 64
_MAX_READ_INTERRUPTS = 4
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 10_000
_MAX_JSON_STRING_CHARS = 1_000_000
_BYTEARRAY_TYPE = bytearray
_HEX_64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX_128 = re.compile(r"[0-9a-f]{128}\Z")
_PUBLIC_CONTRACT_KEYS = frozenset({
    "schema_version", "algorithm", "public_key", "key_id",
})
_ENVELOPE_KEYS = frozenset({
    "schema_version", "algorithm", "key_id", "payload", "signature",
})

# Named aliases make the descriptor boundary controllable in the EINTR test.
_read = os.read
_close = os.close


def _raw_public_key(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _validate_json(value: object, *, label: str) -> None:
    """Validate a bounded graph made only of exact built-in JSON types."""
    nodes = 0
    string_chars = 0
    active_containers: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(value, 0, False)]

    while stack:
        current, depth, leaving = stack.pop()
        current_type = type(current)

        if leaving:
            active_containers.remove(id(current))
            continue

        nodes += 1
        if nodes > _MAX_JSON_NODES or depth > _MAX_JSON_DEPTH:
            raise ValueError(f"invalid {label}")

        if current is None or current_type is bool or current_type is int:
            continue
        if current_type is float:
            if not math.isfinite(current):
                raise ValueError(f"invalid {label}")
            continue
        if current_type is str:
            string_chars += len(current)
            if string_chars > _MAX_JSON_STRING_CHARS:
                raise ValueError(f"invalid {label}")
            continue
        if current_type is not dict and current_type is not list:
            raise ValueError(f"invalid {label}")

        identity = id(current)
        if identity in active_containers:
            raise ValueError(f"invalid {label}")
        active_containers.add(identity)
        stack.append((current, depth, True))

        if nodes + len(current) > _MAX_JSON_NODES:
            raise ValueError(f"invalid {label}")

        if current_type is dict:
            for key, child in current.items():
                if type(key) is not str:
                    raise ValueError(f"invalid {label}")
                string_chars += len(key)
                if string_chars > _MAX_JSON_STRING_CHARS:
                    raise ValueError(f"invalid {label}")
                stack.append((child, depth + 1, False))
        else:
            for child in current:
                stack.append((child, depth + 1, False))


def _canonical_payload(payload: object) -> tuple[bytes, dict[str, object]]:
    _validate_json(payload, label="payload")
    if type(payload) is not dict:
        raise ValueError("invalid payload")
    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != _SCHEMA_VERSION:
        raise ValueError("invalid payload")
    try:
        text = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        detached = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid payload") from None
    return text.encode("ascii"), detached


def _is_canonical_hex(value: object, pattern: re.Pattern[str]) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _has_exact_string_keys(value: object, required: frozenset[str]) -> bool:
    if type(value) is not dict or len(value) != len(required):
        return False
    for key in value:
        if type(key) is not str or key not in required:
            return False
    return True


def _validated_public_contract(contract: object) -> tuple[bytes, str]:
    if not _has_exact_string_keys(contract, _PUBLIC_CONTRACT_KEYS):
        raise ValueError("invalid public key contract")
    if type(contract["schema_version"]) is not int or contract["schema_version"] != 1:
        raise ValueError("invalid public key contract")
    if type(contract["algorithm"]) is not str or contract["algorithm"] != _ALGORITHM:
        raise ValueError("invalid public key contract")
    public_hex = contract["public_key"]
    key_id = contract["key_id"]
    if not _is_canonical_hex(public_hex, _HEX_64):
        raise ValueError("invalid public key contract")
    if not _is_canonical_hex(key_id, _HEX_64):
        raise ValueError("invalid public key contract")
    raw_public = bytes.fromhex(public_hex)
    derived_key_id = hashlib.sha256(raw_public).hexdigest()
    if key_id != derived_key_id:
        raise ValueError("invalid public key contract")
    return raw_public, key_id


class ArmSigner:
    """Authority that permits exactly one export of a raw signing seed."""

    __slots__ = ("_key_id", "_lock", "_public_hex", "_seed")

    def __init__(self, seed: bytes, raw_public: bytes) -> None:
        self._seed: bytearray | None = bytearray(seed)
        self._lock = threading.Lock()
        self._public_hex = raw_public.hex()
        self._key_id = hashlib.sha256(raw_public).hexdigest()

    def __repr__(self) -> str:
        return "<ArmSigner>"

    def public_contract(self) -> dict[str, object]:
        failed = False
        try:
            contract = _build_public_contract(self._public_hex, self._key_id)
        except BaseException:
            failed = True
            contract = None
        if failed or contract is None:
            _burn_arm_seed(self)
            raise RuntimeError("public contract failed") from None
        return contract

    def raw_seed_once(self) -> bytearray:
        helper_escaped = False
        try:
            status, exported = _attempt_seed_export(self)
        except BaseException:
            helper_escaped = True
            status, exported = "failed", None
        if helper_escaped:
            _burn_arm_seed(self)
        if status == "ok" and exported is not None:
            return exported
        exported = None
        if status == "already_used":
            raise RuntimeError("seed export already used") from None
        raise RuntimeError("seed export failed") from None

    def discard(self) -> None:
        """Idempotently destroy an unexported seed without exporting it."""
        failed = False
        try:
            _discard_arm_seed(self)
        except BaseException:
            failed = True
        if failed:
            _burn_arm_seed(self)
            raise RuntimeError("authority discard failed") from None


def _build_public_contract(public_hex: str, key_id: str) -> dict[str, object]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "algorithm": _ALGORITHM,
        "public_key": public_hex,
        "key_id": key_id,
    }


def _burn_arm_seed(authority: ArmSigner) -> None:
    seed: object = None
    try:
        seed = object.__getattribute__(authority, "_seed")
    except BaseException:
        pass
    try:
        object.__setattr__(authority, "_seed", None)
    except BaseException:
        pass
    if type(seed) is _BYTEARRAY_TYPE:
        try:
            seed[:] = b"\x00" * len(seed)
        except BaseException:
            pass
    seed = None


def _discard_arm_seed(authority: ArmSigner) -> None:
    seed: bytearray | None = None
    with authority._lock:
        seed = authority._seed
        authority._seed = None
        if type(seed) is _BYTEARRAY_TYPE:
            seed[:] = b"\x00" * len(seed)
        seed = None


def _attempt_seed_export(authority: ArmSigner) -> tuple[str, bytearray | None]:
    status = "failed"
    seed: bytearray | None = None
    exported: bytearray | None = None
    try:
        with authority._lock:
            seed = authority._seed
            if seed is None:
                status = "already_used"
            else:
                authority._seed = None
                status = "exporting"
        if status == "exporting":
            exported = bytearray(seed)
            status = "ok"
    except BaseException:
        status = "failed"
        exported = None
    finally:
        if type(seed) is _BYTEARRAY_TYPE:
            try:
                seed[:] = b"\x00" * len(seed)
            except BaseException:
                pass
        seed = None
        if status == "failed":
            _burn_arm_seed(authority)
    return status, exported


class OneShotSigner:
    """Ed25519 signer that destroys its signing authority after one signature."""

    __slots__ = ("_key_id", "_lock", "_signing_key", "_used")

    def __init__(self, signing_key: Ed25519PrivateKey, key_id: str) -> None:
        self._signing_key: Ed25519PrivateKey | None = signing_key
        self._key_id = key_id
        self._lock = threading.Lock()
        self._used = False

    def __repr__(self) -> str:
        return "<OneShotSigner>"

    def sign(self, payload: Mapping[str, object]) -> dict[str, object]:
        helper_escaped = False
        try:
            status, signing_key = _consume_signing_authority(self)
        except BaseException:
            helper_escaped = True
            status, signing_key = "failed", None
        if helper_escaped:
            _burn_signing_authority(self)
        if status == "already_used":
            raise RuntimeError("signer already used") from None
        if status != "ok" or signing_key is None:
            signing_key = None
            _burn_signing_authority(self)
            raise RuntimeError("signing failed") from None
        attempt_escaped = False
        try:
            status, envelope = _attempt_signing(signing_key, self._key_id, payload)
        except BaseException:
            attempt_escaped = True
            status, envelope = "signing_failed", None
        finally:
            signing_key = None
        if attempt_escaped:
            _burn_signing_authority(self)
        if status == "invalid_payload":
            raise ValueError("invalid payload") from None
        if status != "ok" or envelope is None:
            raise RuntimeError("signing failed") from None
        return envelope

    def discard(self) -> None:
        """Idempotently destroy this signer's remaining authority."""
        failed = False
        try:
            _discard_signing_authority(self)
        except BaseException:
            failed = True
        if failed:
            _burn_signing_authority(self)
            raise RuntimeError("discard failed") from None


def _burn_signing_authority(signer: OneShotSigner) -> None:
    try:
        object.__setattr__(signer, "_signing_key", None)
    except BaseException:
        pass
    try:
        object.__setattr__(signer, "_used", True)
    except BaseException:
        pass


def _discard_signing_authority(signer: OneShotSigner) -> None:
    with signer._lock:
        signer._signing_key = None
        signer._used = True


def _consume_signing_authority(
    signer: OneShotSigner,
) -> tuple[str, object | None]:
    status = "failed"
    signing_key: object | None = None
    try:
        with signer._lock:
            if signer._used or signer._signing_key is None:
                status = "already_used"
            else:
                signing_key = signer._signing_key
                signer._used = True
                signer._signing_key = None
                status = "ok"
    except BaseException:
        status = "failed"
    if status == "failed":
        signing_key = None
        _burn_signing_authority(signer)
    return status, signing_key


def _attempt_signing(
    signing_key: Ed25519PrivateKey,
    key_id: str,
    payload: object,
) -> tuple[str, dict[str, object] | None]:
    try:
        canonical, detached = _canonical_payload(payload)
    except BaseException:
        return "invalid_payload", None
    try:
        signature = signing_key.sign(canonical)
        if type(signature) is not bytes or len(signature) != _SIGNATURE_BYTES:
            return "signing_failed", None
        envelope = _build_signed_envelope(key_id, detached, signature)
        return "ok", envelope
    except BaseException:
        return "signing_failed", None


def _build_signed_envelope(
    key_id: str,
    payload: dict[str, object],
    signature: bytes,
) -> dict[str, object]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "algorithm": _ALGORITHM,
        "key_id": key_id,
        "payload": payload,
        "signature": signature.hex(),
    }


def generate_arm_signer() -> ArmSigner:
    try:
        signer = _attempt_generate_arm_signer()
    except BaseException:
        signer = None
    if signer is None:
        raise RuntimeError("key generation failed") from None
    return signer


def _attempt_generate_arm_signer() -> ArmSigner | None:
    signer: ArmSigner | None = None
    signing_key: Ed25519PrivateKey | None = None
    raw_seed: bytes | None = None
    seed_buffer = bytearray()
    try:
        signing_key = Ed25519PrivateKey.generate()
        raw_seed = signing_key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        if type(raw_seed) is not bytes or len(raw_seed) != _SEED_BYTES:
            return None
        seed_buffer.extend(raw_seed)
        raw_seed = None
        raw_public = _raw_public_key(signing_key)
        if type(raw_public) is not bytes or len(raw_public) != _SEED_BYTES:
            return None
        signer = ArmSigner(bytes(seed_buffer), raw_public)
    except BaseException:
        signer = None
    finally:
        raw_seed = None
        seed_buffer[:] = b"\x00" * len(seed_buffer)
        signing_key = None
    return signer


def _consume_signer_descriptor(
    fd: int,
    expected: object,
) -> tuple[str, OneShotSigner | None]:
    status = "invalid_descriptor"
    signer: OneShotSigner | None = None
    seed_buffer: bytearray | None = None
    read_interruptions = 0
    signing_key: Ed25519PrivateKey | None = None
    chunk: bytes | None = None
    try:
        try:
            seed_buffer = bytearray()
            try:
                expected_public, key_id = _validated_public_contract(expected)
            except BaseException:
                status = "invalid_public_contract"
            else:
                status = "reading"
                while len(seed_buffer) < _SEED_BYTES + 1:
                    try:
                        chunk = _read(fd, _SEED_BYTES + 1 - len(seed_buffer))
                    except OSError as error:
                        interrupted = (
                            isinstance(error, InterruptedError)
                            or error.errno == errno.EINTR
                        )
                        if interrupted:
                            read_interruptions += 1
                            if read_interruptions < _MAX_READ_INTERRUPTS:
                                continue
                        status = "invalid_descriptor"
                        break
                    except BaseException:
                        status = "invalid_descriptor"
                        break
                    if (
                        type(chunk) is not bytes
                        or len(chunk) > _SEED_BYTES + 1 - len(seed_buffer)
                    ):
                        status = "invalid_descriptor"
                        break
                    if not chunk:
                        break
                    seed_buffer.extend(chunk)

                if status == "reading":
                    if len(seed_buffer) != _SEED_BYTES:
                        status = "invalid_seed"
                    else:
                        try:
                            signing_key = Ed25519PrivateKey.from_private_bytes(
                                bytes(seed_buffer),
                            )
                            actual_public = _raw_public_key(signing_key)
                        except BaseException:
                            status = "invalid_seed"
                        else:
                            if actual_public != expected_public:
                                status = "public_mismatch"
                            else:
                                signer = OneShotSigner(signing_key, key_id)
                                status = "ok"
        except BaseException:
            status = "invalid_descriptor"
            signer = None
        finally:
            cleanup_failed = False
            if seed_buffer is not None:
                try:
                    seed_buffer[:] = b"\x00" * len(seed_buffer)
                except BaseException:
                    cleanup_failed = True
            seed_buffer = None
            chunk = None
            signing_key = None
            if cleanup_failed:
                status = "invalid_descriptor"
                signer = None
    finally:
        # close(2) may have consumed the fd even when reporting EINTR. A retry
        # could therefore close an unrelated descriptor that reused the number.
        try:
            _close(fd)
        except BaseException:
            if status == "ok":
                status = "invalid_descriptor"
                signer = None
    return status, signer


def read_one_shot_signer(
    fd: int,
    expected: Mapping[str, object],
) -> OneShotSigner:
    """Consume one exact 32-byte seed from ``fd`` and always close it."""
    if type(fd) is not int or fd < 0:
        raise ValueError("invalid signing descriptor")

    helper_escaped = False
    try:
        status, signer = _consume_signer_descriptor(fd, expected)
    except BaseException:
        helper_escaped = True
        status, signer = "invalid_descriptor", None
    if helper_escaped:
        raise ValueError("invalid signing descriptor") from None
    if status == "ok" and signer is not None:
        return signer
    signer = None
    if status == "invalid_public_contract":
        raise ValueError("invalid public key contract") from None
    if status == "invalid_seed":
        raise ValueError("invalid signing seed") from None
    if status == "public_mismatch":
        raise ValueError("signing seed does not match public key") from None
    raise ValueError("invalid signing descriptor") from None


def verify_signed_payload(
    envelope: object,
    expected_public_contract: object,
    expected_payload: object,
) -> tuple[str, ...]:
    """Return validation violations; malformed untrusted input never escapes."""
    violations: list[str] = []
    try:
        raw_public, expected_key_id = _validated_public_contract(
            expected_public_contract,
        )
    except (TypeError, ValueError):
        raw_public = b""
        expected_key_id = ""
        violations.append("invalid expected public contract")

    try:
        expected_bytes, _ = _canonical_payload(expected_payload)
    except (TypeError, ValueError):
        expected_bytes = b""
        violations.append("invalid expected payload")

    envelope_bytes = b""
    signature = b""
    envelope_valid = True
    if not _has_exact_string_keys(envelope, _ENVELOPE_KEYS):
        violations.append("invalid signed envelope")
        envelope_valid = False
    else:
        if type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1:
            violations.append("invalid envelope schema version")
            envelope_valid = False
        if type(envelope["algorithm"]) is not str or envelope["algorithm"] != _ALGORITHM:
            violations.append("invalid envelope algorithm")
            envelope_valid = False
        if not _is_canonical_hex(envelope["key_id"], _HEX_64):
            violations.append("invalid envelope key id")
            envelope_valid = False
        elif expected_key_id and envelope["key_id"] != expected_key_id:
            violations.append("unexpected envelope key id")
            envelope_valid = False
        if not _is_canonical_hex(envelope["signature"], _HEX_128):
            violations.append("invalid envelope signature")
            envelope_valid = False
        else:
            signature = bytes.fromhex(envelope["signature"])
        try:
            envelope_bytes, _ = _canonical_payload(envelope["payload"])
        except (TypeError, ValueError):
            violations.append("invalid envelope payload")
            envelope_valid = False

    if expected_bytes and envelope_bytes and envelope_bytes != expected_bytes:
        violations.append("signed payload differs from expected payload")
        envelope_valid = False

    if envelope_valid and raw_public and expected_bytes:
        try:
            Ed25519PublicKey.from_public_bytes(raw_public).verify(
                signature, envelope_bytes,
            )
        except (InvalidSignature, TypeError, ValueError):
            violations.append("invalid payload signature")

    return tuple(violations)
