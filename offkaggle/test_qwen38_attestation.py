from __future__ import annotations

import builtins
import errno
import os
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import offkaggle.qwen38_attestation as attestation
from offkaggle.qwen38_attestation import (
    generate_arm_signer,
    read_one_shot_signer,
    verify_signed_payload,
)


def _descriptor(payload: bytes) -> int:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, payload)
    finally:
        os.close(write_fd)
    return read_fd


def _force_uppercase_hex(value: object) -> str:
    return "A" + str(value)[1:]


def _secret_absent(secret: str, *values: object) -> bool:
    return all(secret not in str(value) for value in values)


def _require_secret_absent(secret: str, *values: object) -> None:
    if not _secret_absent(secret, *values):
        pytest.fail("secret-derived material was exposed", pytrace=False)


def _require_generic_message(error: BaseException, expected: str) -> None:
    if str(error) != expected:
        pytest.fail("exception message exposed non-generic detail", pytrace=False)


def _capture_error(operation: Callable[[], object]) -> BaseException:
    try:
        operation()
    except BaseException as error:
        return error
    pytest.fail("expected operation to fail", pytrace=False)


def _traceback_recovers_signing_authority(
    error: BaseException,
    expected_public_hex: str,
) -> bool:
    pending: list[tuple[object, int]] = []
    pending_errors: list[BaseException] = [error]
    seen_errors: set[int] = set()
    while pending_errors:
        current_error = pending_errors.pop()
        error_identity = id(current_error)
        if error_identity in seen_errors:
            continue
        seen_errors.add(error_identity)
        traceback = current_error.__traceback__
        while traceback is not None:
            pending.extend((value, 0) for value in traceback.tb_frame.f_locals.values())
            traceback = traceback.tb_next
        if current_error.__cause__ is not None:
            pending_errors.append(current_error.__cause__)
        if current_error.__context__ is not None:
            pending_errors.append(current_error.__context__)

    seen: set[int] = set()
    while pending:
        value, depth = pending.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)

        candidate: Ed25519PrivateKey | None = None
        if isinstance(value, Ed25519PrivateKey):
            candidate = value
        elif type(value) in {bytes, bytearray} and len(value) == 32:
            try:
                candidate = Ed25519PrivateKey.from_private_bytes(bytes(value))
            except (TypeError, ValueError):
                pass

        if candidate is not None:
            public_hex = candidate.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            ).hex()
            if public_hex == expected_public_hex:
                signature = candidate.sign(b"traceback authority recovery probe")
                candidate.public_key().verify(
                    signature, b"traceback authority recovery probe",
                )
                return True

        if depth >= 2:
            continue
        if type(value) is dict:
            pending.extend((child, depth + 1) for child in value.values())
        elif type(value) in {list, tuple, set}:
            pending.extend((child, depth + 1) for child in value)
        else:
            attributes = getattr(value, "__dict__", None)
            if type(attributes) is dict:
                pending.extend((child, depth + 1) for child in attributes.values())
            for slot in getattr(type(value), "__slots__", ()):
                if type(slot) is str and hasattr(value, slot):
                    pending.append((getattr(value, slot), depth + 1))
    return False


def _require_no_traceback_authority(
    error: BaseException,
    expected_public_hex: str,
) -> None:
    if _traceback_recovers_signing_authority(error, expected_public_hex):
        pytest.fail(
            "escaping traceback retained usable signing authority", pytrace=False,
        )


def _public_hex(private_key: Ed25519PrivateKey) -> str:
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()


class _FailingLock:
    def __init__(self, phase: str) -> None:
        self.phase = phase

    def __enter__(self) -> _FailingLock:
        if self.phase == "enter":
            raise RuntimeError("lock enter backend detail")
        return self

    def __exit__(self, *args: object) -> None:
        if self.phase == "exit":
            raise RuntimeError("lock exit backend detail")


class _ExplodingEqualityKey:
    def __init__(self) -> None:
        self.armed = False

    def __hash__(self) -> int:
        return hash("schema_version")

    def __eq__(self, other: object) -> bool:
        if self.armed:
            raise RuntimeError("attacker-controlled key equality")
        return self is other


def _mapping_with_armed_exploding_key(
    initial: dict[object, object],
) -> dict[object, object]:
    first_key = _ExplodingEqualityKey()
    second_key = _ExplodingEqualityKey()
    initial[first_key] = None
    initial[second_key] = None
    first_key.armed = True
    second_key.armed = True
    return initial


def test_generated_signer_exposes_only_exact_public_identity() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    assert set(public) == {"schema_version", "algorithm", "public_key", "key_id"}
    assert public["schema_version"] == 1
    assert public["algorithm"] == "Ed25519"
    assert isinstance(public["public_key"], str) and len(public["public_key"]) == 64
    assert isinstance(public["key_id"], str) and len(public["key_id"]) == 64
    assert public["public_key"] == public["public_key"].lower()
    assert public["key_id"] == public["key_id"].lower()
    assert repr(authority) == "<ArmSigner>"


def test_public_contract_failure_burns_seed_and_hides_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    def fail_contract(*args: object) -> dict[str, object]:
        raise MemoryError("contract allocation detail")

    monkeypatch.setattr(
        attestation, "_build_public_contract", fail_contract, raising=False,
    )
    error = _capture_error(authority.public_contract)

    if type(error) is not RuntimeError:
        pytest.fail("public contract leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "public contract failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    reuse_error = _capture_error(authority.raw_seed_once)
    _require_generic_message(reuse_error, "seed export already used")


def test_generation_private_seed_failure_hides_generated_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = Ed25519PrivateKey.generate()

    class PrivateSeedFailure:
        __slots__ = ("private_key",)

        def __init__(self, key: Ed25519PrivateKey) -> None:
            self.private_key = key

        def private_bytes(self, *args, **kwargs) -> bytes:
            raise RuntimeError("private seed backend detail")

    class FixedFactory:
        @staticmethod
        def generate() -> PrivateSeedFailure:
            return PrivateSeedFailure(private_key)

    monkeypatch.setattr(attestation, "Ed25519PrivateKey", FixedFactory)
    error = _capture_error(generate_arm_signer)

    if type(error) is not RuntimeError:
        pytest.fail("key generation leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "key generation failed")
    _require_no_traceback_authority(error, _public_hex(private_key))


def test_generation_public_key_failure_hides_generated_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = Ed25519PrivateKey.generate()

    class FixedFactory:
        @staticmethod
        def generate() -> Ed25519PrivateKey:
            return private_key

    def fail_public_key(key: Ed25519PrivateKey) -> bytes:
        raise RuntimeError("public key backend detail")

    monkeypatch.setattr(attestation, "Ed25519PrivateKey", FixedFactory)
    monkeypatch.setattr(attestation, "_raw_public_key", fail_public_key)
    error = _capture_error(generate_arm_signer)

    if type(error) is not RuntimeError:
        pytest.fail("key generation leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "key generation failed")
    _require_no_traceback_authority(error, _public_hex(private_key))


def test_generation_signer_construction_failure_hides_seed_and_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = Ed25519PrivateKey.generate()

    class FixedFactory:
        @staticmethod
        def generate() -> Ed25519PrivateKey:
            return private_key

    def fail_signer_construction(seed: bytes, raw_public: bytes) -> object:
        raise RuntimeError("signer construction detail")

    monkeypatch.setattr(attestation, "Ed25519PrivateKey", FixedFactory)
    monkeypatch.setattr(attestation, "ArmSigner", fail_signer_construction)
    error = _capture_error(generate_arm_signer)

    if type(error) is not RuntimeError:
        pytest.fail("key generation leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "key generation failed")
    _require_no_traceback_authority(error, _public_hex(private_key))


def test_generation_helper_escape_is_caught_and_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = Ed25519PrivateKey.generate()

    def escape_with_key() -> object:
        generated_key = private_key
        raise RuntimeError("generation helper detail")

    monkeypatch.setattr(attestation, "_attempt_generate_arm_signer", escape_with_key)
    error = _capture_error(generate_arm_signer)

    if type(error) is not RuntimeError:
        pytest.fail("generation helper leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "key generation failed")
    _require_no_traceback_authority(error, _public_hex(private_key))


def test_seed_export_authority_is_consumed_once_without_secret_leakage() -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()

    assert type(seed) is bytearray
    error = _capture_error(authority.raw_seed_once)

    if type(error) is not RuntimeError:
        pytest.fail("seed reuse leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "seed export already used")
    _require_secret_absent(seed_hex, repr(authority), error)


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_seed_export_lock_failure_burns_and_hides_authority(phase: str) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    authority._lock = _FailingLock(phase)

    error = _capture_error(authority.raw_seed_once)

    if type(error) is not RuntimeError:
        pytest.fail("seed export lock leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "seed export failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    authority._lock = threading.Lock()
    reuse_error = _capture_error(authority.raw_seed_once)
    _require_generic_message(reuse_error, "seed export already used")


def test_seed_export_copy_failure_burns_and_hides_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    def fail_copy(value: object) -> bytearray:
        raise MemoryError("seed copy allocation detail")

    monkeypatch.setattr(attestation, "bytearray", fail_copy, raising=False)
    error = _capture_error(authority.raw_seed_once)

    if type(error) is not RuntimeError:
        pytest.fail("seed copy leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "seed export failed")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_seed_crosses_one_descriptor_and_signs_once_without_secret_leakage() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()
    signer = read_one_shot_signer(_descriptor(bytes(seed)), public)
    seed[:] = b"\x00" * len(seed)
    payload = {"schema_version": 1, "domain": "test", "arm": "candidate"}

    envelope = signer.sign(payload)

    assert set(envelope) == {"schema_version", "algorithm", "key_id", "payload", "signature"}
    assert envelope["payload"] == payload
    assert verify_signed_payload(envelope, public, payload) == ()
    _require_secret_absent(seed_hex, repr(authority), repr(signer), repr(envelope))
    assert repr(signer) == "<OneShotSigner>"
    reuse_error = _capture_error(lambda: signer.sign(payload))
    if type(reuse_error) is not RuntimeError:
        pytest.fail("signer reuse leaked a non-generic error", pytrace=False)
    _require_generic_message(reuse_error, "signer already used")


def test_invalid_payload_attempt_consumes_signing_authority() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )

    error = _capture_error(lambda: signer.sign({"schema_version": True}))

    if type(error) is not ValueError:
        pytest.fail("invalid payload leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid payload")
    _require_no_traceback_authority(error, str(public["public_key"]))
    reuse_error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "must-not-sign"}),
    )
    _require_generic_message(reuse_error, "signer already used")


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_signing_lock_failure_burns_and_hides_authority(phase: str) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )
    signer._lock = _FailingLock(phase)

    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "lock-failure"}),
    )

    if type(error) is not RuntimeError:
        pytest.fail("signing lock leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    signer._lock = threading.Lock()
    reuse_error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "must-not-sign"}),
    )
    _require_generic_message(reuse_error, "signer already used")
    assert repr(signer) == "<OneShotSigner>"


def test_signing_authority_helper_escape_is_caught_and_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )

    def escape_with_key(target: object):
        private_key = target._signing_key
        raise RuntimeError("authority helper detail")

    monkeypatch.setattr(
        attestation, "_consume_signing_authority", escape_with_key, raising=False,
    )
    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "helper-escape"}),
    )

    if type(error) is not RuntimeError:
        pytest.fail("signing helper leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing failed")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_signing_backend_helper_escape_is_caught_and_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )

    def escape_with_key(private_key: Ed25519PrivateKey, *args: object):
        raise RuntimeError("signing helper detail")

    monkeypatch.setattr(attestation, "_attempt_signing", escape_with_key)
    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "helper-escape"}),
    )

    if type(error) is not RuntimeError:
        pytest.fail("signing helper leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing failed")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_backend_failure_consumes_authority_and_hides_backend_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()
    signer = read_one_shot_signer(_descriptor(bytes(seed)), authority.public_contract())

    class FailingBackend:
        __slots__ = ("private_key",)

        def __init__(self, private_key: Ed25519PrivateKey) -> None:
            self.private_key = private_key

        def sign(self, payload: bytes) -> bytes:
            raise RuntimeError(f"backend detail containing {seed_hex}")

    backend = FailingBackend(signer._signing_key)
    monkeypatch.setattr(signer, "_signing_key", backend)

    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "backend-failure"}),
    )

    if type(error) is not RuntimeError:
        pytest.fail("backend signing leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing failed")
    _require_secret_absent(seed_hex, error)
    _require_no_traceback_authority(
        error, str(authority.public_contract()["public_key"]),
    )
    reuse_error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "must-not-sign"}),
    )
    if type(reuse_error) is not RuntimeError:
        pytest.fail("signer reuse leaked a non-generic error", pytrace=False)
    _require_generic_message(reuse_error, "signer already used")


def test_envelope_construction_failure_hides_consumed_signing_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )

    def fail_envelope(*args, **kwargs) -> dict[str, object]:
        raise RuntimeError("envelope construction detail")

    monkeypatch.setattr(
        attestation, "_build_signed_envelope", fail_envelope, raising=False,
    )
    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "envelope-failure"}),
    )

    if type(error) is not RuntimeError:
        pytest.fail("envelope construction leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    reuse_error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "must-not-sign"}),
    )
    _require_generic_message(reuse_error, "signer already used")


def test_concurrent_seed_exports_are_atomic_and_exactly_one_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    start = threading.Barrier(8)
    copy_race = threading.Barrier(2)

    def racing_bytearray(value: object = b"") -> bytearray:
        try:
            copy_race.wait(timeout=0.2)
        except threading.BrokenBarrierError:
            pass
        return builtins.bytearray(value)

    def export() -> bytearray | BaseException:
        start.wait()
        try:
            return authority.raw_seed_once()
        except BaseException as exc:
            return exc

    monkeypatch.setattr(attestation, "bytearray", racing_bytearray, raising=False)
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: export(), range(8)))

    success_count = sum(type(result) is bytearray for result in results)
    lifecycle_errors = [result for result in results if type(result) is not bytearray]
    for result in results:
        if type(result) is bytearray:
            result[:] = b"\x00" * len(result)
    if success_count != 1:
        pytest.fail(
            f"expected one seed export, observed {success_count}", pytrace=False,
        )
    if len(lifecycle_errors) != 7 or any(
        type(error) is not RuntimeError or str(error) != "seed export already used"
        for error in lifecycle_errors
    ):
        pytest.fail("concurrent seed export leaked a non-generic error", pytrace=False)


def test_concurrent_signing_is_atomic_and_exactly_one_envelope_is_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), authority.public_contract(),
    )
    start = threading.Barrier(8)
    canonical_race = threading.Barrier(2)
    original_canonical_payload = attestation._canonical_payload

    def delayed_canonical_payload(payload: object):
        try:
            canonical_race.wait(timeout=0.2)
        except threading.BrokenBarrierError:
            pass
        return original_canonical_payload(payload)

    def sign() -> dict[str, object] | BaseException:
        start.wait()
        try:
            return signer.sign({"schema_version": 1, "domain": "concurrent"})
        except BaseException as exc:
            return exc

    monkeypatch.setattr(attestation, "_canonical_payload", delayed_canonical_payload)
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: sign(), range(8)))

    success_count = sum(type(result) is dict for result in results)
    lifecycle_errors = [result for result in results if type(result) is not dict]
    if success_count != 1:
        pytest.fail(
            f"expected one signed envelope, observed {success_count}", pytrace=False,
        )
    if len(lifecycle_errors) != 7 or any(
        type(error) is not RuntimeError or str(error) != "signer already used"
        for error in lifecycle_errors
    ):
        pytest.fail("concurrent signing leaked a non-generic error", pytrace=False)


@pytest.mark.parametrize("size", [0, 1, 31, 33, 64])
def test_descriptor_rejects_short_or_extra_seed_and_always_closes(size: int) -> None:
    authority = generate_arm_signer()
    descriptor = _descriptor(b"x" * size)

    with pytest.raises(ValueError, match="signing seed"):
        read_one_shot_signer(descriptor, authority.public_contract())
    with pytest.raises(OSError):
        os.read(descriptor, 1)


def test_descriptor_rejects_seed_that_does_not_match_precommitted_public_key() -> None:
    expected = generate_arm_signer()
    wrong = generate_arm_signer()
    wrong_seed = wrong.raw_seed_once()
    wrong_seed_hex = bytes(wrong_seed).hex()
    descriptor = _descriptor(bytes(wrong_seed))
    wrong_seed[:] = b"\x00" * len(wrong_seed)

    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, expected.public_contract()),
    )

    if type(error) is not ValueError:
        pytest.fail("seed mismatch leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "signing seed does not match public key")
    _require_secret_absent(wrong_seed_hex, error)
    _require_no_traceback_authority(
        error, str(wrong.public_contract()["public_key"]),
    )


def test_descriptor_tolerates_eintr_and_partial_reads_with_bounded_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    seed = bytes(authority.raw_seed_once())
    responses: list[bytes | BaseException] = [
        InterruptedError(), seed[:7], seed[7:31], seed[31:], b"",
    ]
    requested: list[int] = []
    closed: list[int] = []

    def fake_read(fd: int, size: int) -> bytes:
        assert fd == 73
        requested.append(size)
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(attestation, "_read", fake_read)
    monkeypatch.setattr(attestation, "_close", closed.append)

    signer = read_one_shot_signer(73, authority.public_contract())

    assert requested == [33, 33, 26, 2, 1]
    assert closed == [73]
    assert "OneShotSigner" in repr(signer)


def test_descriptor_read_eintr_retries_are_bounded_and_failure_is_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()
    descriptor = _descriptor(bytes(seed))
    read_attempts = 0

    def repeatedly_interrupted(fd: int, size: int) -> bytes:
        nonlocal read_attempts
        assert fd == descriptor
        assert size == 33
        read_attempts += 1
        if read_attempts <= 8:
            raise InterruptedError(f"read detail containing {seed_hex}")
        raise OSError(errno.EIO, f"read backend detail containing {seed_hex}")

    monkeypatch.setattr(attestation, "_read", repeatedly_interrupted)
    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, authority.public_contract()),
    )

    if type(error) is not ValueError:
        pytest.fail("descriptor read leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid signing descriptor")
    _require_secret_absent(seed_hex, error)
    if not 1 < read_attempts <= 8:
        pytest.fail("descriptor read EINTR retries were not bounded", pytrace=False)
    with pytest.raises(OSError):
        os.read(descriptor, 1)


def test_descriptor_read_failure_traceback_cannot_recover_full_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    seed_bytes = bytes(seed)
    seed[:] = b"\x00" * len(seed)
    descriptor = _descriptor(b"")
    responses: list[bytes | BaseException] = [
        seed_bytes,
        OSError(errno.EIO, "read failed after full seed"),
    ]

    def full_seed_then_failure(fd: int, size: int) -> bytes:
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(attestation, "_read", full_seed_then_failure)
    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, public),
    )

    if type(error) is not ValueError:
        pytest.fail("descriptor read leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid signing descriptor")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_descriptor_buffer_allocation_failure_still_closes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    descriptor = _descriptor(bytes(seed))
    seed[:] = b"\x00" * len(seed)
    close_attempts = 0

    def fail_buffer_allocation(*args: object) -> bytearray:
        raise MemoryError("descriptor buffer allocation detail")

    def count_and_close(fd: int) -> None:
        nonlocal close_attempts
        close_attempts += 1
        os.close(fd)

    monkeypatch.setattr(
        attestation, "bytearray", fail_buffer_allocation, raising=False,
    )
    monkeypatch.setattr(attestation, "_close", count_and_close)
    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, public),
    )

    if type(error) is not ValueError:
        pytest.fail("buffer allocation leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid signing descriptor")
    _require_no_traceback_authority(error, str(public["public_key"]))
    if close_attempts != 1:
        pytest.fail("descriptor allocation failure did not close once", pytrace=False)
    with pytest.raises(OSError):
        os.read(descriptor, 1)


def test_descriptor_buffer_wipe_failure_still_closes_once_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    descriptor = _descriptor(bytes(seed))
    seed[:] = b"\x00" * len(seed)
    close_attempts = 0

    class WipeFailureBuffer(bytearray):
        def __setitem__(self, key: object, value: object) -> None:
            if isinstance(key, slice):
                raise MemoryError("descriptor buffer wipe detail")
            super().__setitem__(key, value)

    def wipe_failure_buffer(*args: object) -> WipeFailureBuffer:
        return WipeFailureBuffer(*args)

    def count_and_close(fd: int) -> None:
        nonlocal close_attempts
        close_attempts += 1
        os.close(fd)

    monkeypatch.setattr(
        attestation, "bytearray", wipe_failure_buffer, raising=False,
    )
    monkeypatch.setattr(attestation, "_close", count_and_close)
    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, public),
    )

    if type(error) is not ValueError:
        pytest.fail("buffer cleanup leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid signing descriptor")
    _require_no_traceback_authority(error, str(public["public_key"]))
    if close_attempts != 1:
        pytest.fail("descriptor wipe failure did not close once", pytrace=False)
    with pytest.raises(OSError):
        os.read(descriptor, 1)


def test_descriptor_helper_escape_is_caught_and_hides_constructed_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    seed_bytes = bytes(seed)
    seed[:] = b"\x00" * len(seed)
    descriptor = _descriptor(b"")

    def escape_with_key(fd: int, expected: object):
        private_key = Ed25519PrivateKey.from_private_bytes(seed_bytes)
        raise RuntimeError("descriptor helper detail")

    monkeypatch.setattr(attestation, "_consume_signer_descriptor", escape_with_key)
    try:
        error = _capture_error(
            lambda: read_one_shot_signer(descriptor, public),
        )
    finally:
        os.close(descriptor)

    if type(error) is not ValueError:
        pytest.fail("descriptor helper leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "invalid signing descriptor")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_descriptor_close_eintr_never_retries_or_closes_reused_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    descriptor = _descriptor(bytes(authority.raw_seed_once()))
    close_attempts = 0
    replacement_read: int | None = None
    replacement_write: int | None = None

    def close_reuse_then_interrupt(fd: int) -> None:
        nonlocal close_attempts, replacement_read, replacement_write
        close_attempts += 1
        os.close(fd)
        if close_attempts == 1:
            replacement_read, replacement_write = os.pipe()
            if replacement_read != fd:
                os.dup2(replacement_read, fd)
                os.close(replacement_read)
                replacement_read = fd
        raise InterruptedError()

    monkeypatch.setattr(attestation, "_close", close_reuse_then_interrupt)
    error = _capture_error(
        lambda: read_one_shot_signer(descriptor, authority.public_contract()),
    )

    try:
        if type(error) is not ValueError:
            pytest.fail("close EINTR leaked a non-generic error", pytrace=False)
        _require_generic_message(error, "invalid signing descriptor")
        _require_no_traceback_authority(
            error, str(authority.public_contract()["public_key"]),
        )
        if close_attempts != 1:
            pytest.fail("descriptor close retried after EINTR", pytrace=False)
        if replacement_read is None or replacement_write is None:
            pytest.fail("replacement descriptor was not created", pytrace=False)
        os.write(replacement_write, b"x")
        if os.read(replacement_read, 1) != b"x":
            pytest.fail("replacement descriptor was not usable", pytrace=False)
    finally:
        for replacement_fd in (replacement_read, replacement_write):
            try:
                os.close(replacement_fd)
            except OSError:
                pass


def test_descriptor_close_failure_is_single_attempt_and_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()
    descriptor = _descriptor(bytes(seed))
    close_attempts = 0

    def always_interrupted(fd: int) -> None:
        nonlocal close_attempts
        assert fd == descriptor
        close_attempts += 1
        raise InterruptedError(f"close detail containing {seed_hex}")

    monkeypatch.setattr(attestation, "_close", always_interrupted)
    try:
        error = _capture_error(
            lambda: read_one_shot_signer(descriptor, authority.public_contract()),
        )

        if type(error) is not ValueError:
            pytest.fail("descriptor close leaked a non-generic error", pytrace=False)
        _require_generic_message(error, "invalid signing descriptor")
        _require_secret_absent(seed_hex, error)
        _require_no_traceback_authority(
            error, str(authority.public_contract()["public_key"]),
        )
        if close_attempts != 1:
            pytest.fail("descriptor close was attempted more than once", pytrace=False)
    finally:
        os.close(descriptor)


def test_seed_error_survives_single_close_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _descriptor(b"x" * 31)
    close_attempts = 0

    def interrupted_then_failed_close(fd: int) -> None:
        nonlocal close_attempts
        assert fd == descriptor
        close_attempts += 1
        raise InterruptedError("close backend detail")

    monkeypatch.setattr(attestation, "_close", interrupted_then_failed_close)
    try:
        with pytest.raises(ValueError) as raised:
            read_one_shot_signer(
                descriptor, generate_arm_signer().public_contract(),
            )

        _require_generic_message(raised.value, "invalid signing seed")
        assert "close backend detail" not in str(raised.value)
        assert close_attempts == 1
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("descriptor", [-1, -100])
def test_descriptor_rejects_negative_descriptors_generically(descriptor: int) -> None:
    with pytest.raises(ValueError, match="descriptor"):
        read_one_shot_signer(descriptor, generate_arm_signer().public_contract())


def test_descriptor_rejects_closed_descriptor_generically() -> None:
    descriptor = _descriptor(b"x" * 32)
    os.close(descriptor)

    with pytest.raises(ValueError, match="descriptor"):
        read_one_shot_signer(descriptor, generate_arm_signer().public_contract())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda public: {**public, "extra": None},
        lambda public: {**public, "schema_version": True},
        lambda public: {**public, "algorithm": "ed25519"},
        lambda public: {**public, "public_key": _force_uppercase_hex(public["public_key"])},
        lambda public: {**public, "key_id": _force_uppercase_hex(public["key_id"])},
        lambda public: {**public, "key_id": "0" * 64},
    ],
)
def test_descriptor_rejects_noncanonical_or_untrusted_public_contract(
    mutate,
) -> None:
    authority = generate_arm_signer()
    descriptor = _descriptor(bytes(authority.raw_seed_once()))

    with pytest.raises(ValueError):
        read_one_shot_signer(descriptor, mutate(authority.public_contract()))
    with pytest.raises(OSError):
        os.read(descriptor, 1)


class _DictSubclass(dict):
    pass


class _ListSubclass(list):
    pass


class _StringSubclass(str):
    pass


class _IntSubclass(int):
    pass


def _invalid_payloads() -> tuple[Mapping[object, object], ...]:
    cycle: dict[str, object] = {"schema_version": 1}
    cycle["cycle"] = cycle
    too_deep: object = None
    for _ in range(80):
        too_deep = [too_deep]
    return (
        {"schema_version": True},
        {"schema_version": 1, "number": float("nan")},
        {"schema_version": 1, "number": float("inf")},
        {"schema_version": 1, 7: "non-string key"},
        _DictSubclass(schema_version=1),
        {"schema_version": 1, "value": _ListSubclass()},
        {"schema_version": 1, "value": _StringSubclass("x")},
        {"schema_version": 1, "value": _IntSubclass(7)},
        {"schema_version": 1, "value": object()},
        cycle,
        {"schema_version": 1, "value": too_deep},
        {"schema_version": 1, "value": [None] * 20_001},
        {"schema_version": 1, "value": "x" * 1_000_001},
    )


@pytest.mark.parametrize("payload", _invalid_payloads())
def test_signer_rejects_non_exact_or_excessive_json_values(
    payload: Mapping[object, object],
) -> None:
    authority = generate_arm_signer()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), authority.public_contract(),
    )

    with pytest.raises(ValueError, match="payload"):
        signer.sign(payload)


def test_signer_canonicalizes_exact_json_and_detaches_envelope_payload() -> None:
    authority = generate_arm_signer()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), authority.public_contract(),
    )
    payload = {
        "schema_version": 1,
        "unicode": "caf\N{LATIN SMALL LETTER E WITH ACUTE}",
        "nested": [None, True, -7, 1.25, {"z": "last", "a": "first"}],
    }

    envelope = signer.sign(payload)
    payload["nested"] = []

    assert envelope["payload"] != payload
    assert verify_signed_payload(
        envelope,
        authority.public_contract(),
        {
            "nested": [None, True, -7, 1.25, {"a": "first", "z": "last"}],
            "schema_version": 1,
            "unicode": "caf\N{LATIN SMALL LETTER E WITH ACUTE}",
        },
    ) == ()


def test_verifier_rejects_payload_signature_and_public_contract_mutation() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    signer = read_one_shot_signer(_descriptor(bytes(seed)), public)
    payload = {"schema_version": 1, "domain": "test", "arm": "candidate"}
    envelope = signer.sign(payload)

    changed_payload = {**payload, "arm": "control"}
    assert verify_signed_payload(envelope, public, changed_payload)

    changed_signature = dict(envelope)
    changed_signature["signature"] = "0" * 128
    assert verify_signed_payload(changed_signature, public, payload)

    other_public = generate_arm_signer().public_contract()
    assert verify_signed_payload(envelope, other_public, payload)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda envelope: {**envelope, "extra": None},
        lambda envelope: {**envelope, "schema_version": True},
        lambda envelope: {**envelope, "algorithm": "ed25519"},
        lambda envelope: {
            **envelope, "key_id": _force_uppercase_hex(envelope["key_id"]),
        },
        lambda envelope: {
            **envelope, "signature": _force_uppercase_hex(envelope["signature"]),
        },
        lambda envelope: {**envelope, "signature": "0" * 126},
    ],
)
def test_verifier_rejects_noncanonical_envelope_values(mutate) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )
    payload = {"schema_version": 1, "domain": "test"}
    envelope = signer.sign(payload)

    assert verify_signed_payload(mutate(envelope), public, payload)


def test_verifier_returns_violations_for_malformed_inputs_instead_of_raising() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    assert verify_signed_payload({}, public, {"schema_version": 1})
    assert verify_signed_payload({}, {**public, "key_id": "0" * 64}, {})
    assert verify_signed_payload({}, public, {"schema_version": True})


def test_public_contract_preflights_key_types_before_set_comparison() -> None:
    public = generate_arm_signer().public_contract()
    malformed = _mapping_with_armed_exploding_key(dict(public))

    error = _capture_error(
        lambda: attestation._validated_public_contract(malformed),
    )

    if type(error) is not ValueError:
        pytest.fail("public contract executed attacker key equality", pytrace=False)
    _require_generic_message(error, "invalid public key contract")
    if not verify_signed_payload({}, malformed, {"schema_version": 1}):
        pytest.fail("malformed public contract was accepted", pytrace=False)


def test_verifier_preflights_envelope_key_types_before_set_comparison() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )
    payload = {"schema_version": 1, "domain": "malformed-envelope"}
    envelope = signer.sign(payload)
    malformed = _mapping_with_armed_exploding_key(dict(envelope))

    violations = verify_signed_payload(malformed, public, payload)

    if not violations:
        pytest.fail("malformed envelope was accepted", pytrace=False)


def _b2_one_shot_signer() -> tuple[object, dict[str, object]]:
    authority = generate_arm_signer()
    public = authority.public_contract()
    signer = read_one_shot_signer(
        _descriptor(bytes(authority.raw_seed_once())), public,
    )
    return signer, public


def test_b2_discard_is_idempotent_and_permanently_burns_signing_authority() -> None:
    """B2 deliberately specifies idempotent discard, including repeat cleanup."""
    signer, public = _b2_one_shot_signer()

    assert signer.discard() is None
    assert signer.discard() is None
    error = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "after-discard"}),
    )

    _require_generic_message(error, "signer already used")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_b2_discard_after_successful_signature_is_safe_and_idempotent() -> None:
    signer, public = _b2_one_shot_signer()
    envelope = signer.sign({"schema_version": 1, "domain": "signed-first"})

    assert verify_signed_payload(
        envelope, public, {"schema_version": 1, "domain": "signed-first"},
    ) == ()
    assert signer.discard() is None
    assert signer.discard() is None


def test_b2_concurrent_discard_vs_sign_has_exactly_one_terminal_outcome() -> None:
    for attempt in range(16):
        signer, public = _b2_one_shot_signer()
        barrier = threading.Barrier(2)

        def sign() -> tuple[str, object]:
            barrier.wait()
            try:
                return "signed", signer.sign({
                    "schema_version": 1, "domain": "discard-race", "attempt": attempt,
                })
            except BaseException as error:
                return "rejected", error

        def discard() -> tuple[str, object]:
            barrier.wait()
            try:
                return "discarded", signer.discard()
            except BaseException as error:
                return "discard_failed", error

        with ThreadPoolExecutor(max_workers=2) as pool:
            sign_future = pool.submit(sign)
            discard_future = pool.submit(discard)
            sign_outcome, discard_outcome = sign_future.result(), discard_future.result()

        assert discard_outcome == ("discarded", None)
        assert sign_outcome[0] in {"signed", "rejected"}
        if sign_outcome[0] == "signed":
            assert verify_signed_payload(
                sign_outcome[1], public,
                {"schema_version": 1, "domain": "discard-race", "attempt": attempt},
            ) == ()
        else:
            assert isinstance(sign_outcome[1], RuntimeError)
            _require_generic_message(sign_outcome[1], "signer already used")
        reuse = _capture_error(
            lambda: signer.sign({"schema_version": 1, "domain": "reuse"}),
        )
        _require_generic_message(reuse, "signer already used")


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_b2_discard_lock_failure_is_generic_burns_and_hides_authority(
    phase: str,
) -> None:
    signer, public = _b2_one_shot_signer()
    signer._lock = _FailingLock(phase)

    error = _capture_error(signer.discard)

    if type(error) is not RuntimeError:
        pytest.fail("discard leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "discard failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    signer._lock = threading.Lock()
    reuse = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "after-lock-failure"}),
    )
    _require_generic_message(reuse, "signer already used")


def test_b2_discard_helper_failure_is_generic_burns_and_hides_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signer, public = _b2_one_shot_signer()

    def fail_discard(*args: object) -> None:
        raise RuntimeError("discard helper backend detail")

    monkeypatch.setattr(
        attestation, "_discard_signing_authority", fail_discard, raising=False,
    )
    error = _capture_error(signer.discard)

    if type(error) is not RuntimeError:
        pytest.fail("discard helper leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "discard failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    reuse = _capture_error(
        lambda: signer.sign({"schema_version": 1, "domain": "after-helper-failure"}),
    )
    _require_generic_message(reuse, "signer already used")


def test_b2_arm_authority_discard_is_idempotent_and_never_exports_seed() -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    assert authority.discard() is None
    assert authority.discard() is None
    error = _capture_error(authority.raw_seed_once)

    _require_generic_message(error, "seed export already used")
    _require_no_traceback_authority(error, str(public["public_key"]))


def test_b2_arm_authority_discard_after_seed_export_is_safe() -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed[:] = b"\x00" * len(seed)

    assert authority.discard() is None
    assert authority.discard() is None


def test_b2_concurrent_arm_authority_discard_vs_export_has_one_outcome() -> None:
    authority = generate_arm_signer()
    barrier = threading.Barrier(2)

    def export():
        barrier.wait()
        try:
            return authority.raw_seed_once()
        except RuntimeError as error:
            return error

    def discard():
        barrier.wait()
        return authority.discard()

    with ThreadPoolExecutor(max_workers=2) as pool:
        export_future = pool.submit(export)
        discard_future = pool.submit(discard)
        exported = export_future.result()
        discarded = discard_future.result()

    assert discarded is None
    if type(exported) is bytearray:
        assert len(exported) == 32
        exported[:] = b"\x00" * len(exported)
    else:
        assert type(exported) is RuntimeError
        _require_generic_message(exported, "seed export already used")
    assert authority.discard() is None


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_b2_arm_authority_discard_lock_failure_burns_and_hides_seed(
    phase: str,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()
    authority._lock = _FailingLock(phase)

    error = _capture_error(authority.discard)

    if type(error) is not RuntimeError:
        pytest.fail("authority discard leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "authority discard failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    authority._lock = threading.Lock()
    reuse = _capture_error(authority.raw_seed_once)
    _require_generic_message(reuse, "seed export already used")


def test_b2_arm_authority_discard_helper_failure_burns_and_hides_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = generate_arm_signer()
    public = authority.public_contract()

    def fail_discard(*args: object) -> None:
        raise RuntimeError("authority discard backend detail")

    monkeypatch.setattr(attestation, "_discard_arm_seed", fail_discard)
    error = _capture_error(authority.discard)

    if type(error) is not RuntimeError:
        pytest.fail("authority discard leaked a non-generic error", pytrace=False)
    _require_generic_message(error, "authority discard failed")
    _require_no_traceback_authority(error, str(public["public_key"]))
    reuse = _capture_error(authority.raw_seed_once)
    _require_generic_message(reuse, "seed export already used")
