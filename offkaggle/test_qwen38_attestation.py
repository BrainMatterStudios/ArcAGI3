from __future__ import annotations

import os
from collections.abc import Mapping

import pytest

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
    assert "private" not in repr(authority).casefold()


def test_seed_export_authority_is_consumed_once_without_secret_leakage() -> None:
    authority = generate_arm_signer()
    seed = authority.raw_seed_once()
    seed_hex = bytes(seed).hex()

    assert type(seed) is bytearray
    with pytest.raises(RuntimeError) as raised:
        authority.raw_seed_once()

    assert seed_hex not in repr(authority)
    assert seed_hex not in str(raised.value)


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
    assert seed_hex not in repr(authority)
    assert seed_hex not in repr(signer)
    assert seed_hex not in repr(envelope)
    with pytest.raises(RuntimeError, match="already used"):
        signer.sign(payload)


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

    with pytest.raises(ValueError, match="public key") as raised:
        read_one_shot_signer(
            _descriptor(bytes(wrong_seed)), expected.public_contract(),
        )

    assert bytes(wrong_seed).hex() not in str(raised.value)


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
