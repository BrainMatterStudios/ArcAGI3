from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from offkaggle.qwen38_request_controls import (
    RequestControls,
    canonical_request_controls_json,
    canonical_request_controls_sha256,
    request_controls_from_dict,
    request_controls_to_dict,
)


def _enabled(**changes: object) -> RequestControls:
    values: dict[str, object] = {
        "enabled": True,
        "reasoning_effort": "inherit",
        "max_output_tokens": None,
        "token_trace": "disabled",
        "prompt_reply_reserve_tokens": 512,
    }
    values.update(changes)
    return RequestControls(**values)  # type: ignore[arg-type]


def test_control_is_immutable_and_round_trips_its_exact_mapping() -> None:
    control = _enabled(
        reasoning_effort="medium",
        max_output_tokens=8192,
        token_trace="exact_vllm_token_ids_v1",
    )

    assert request_controls_to_dict(control) == {
        "enabled": True,
        "reasoning_effort": "medium",
        "max_output_tokens": 8192,
        "token_trace": "exact_vllm_token_ids_v1",
        "prompt_reply_reserve_tokens": 512,
    }
    assert request_controls_from_dict(request_controls_to_dict(control)) == control
    with pytest.raises(FrozenInstanceError):
        control.reasoning_effort = "low"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("enabled", 1),
        ("enabled", 0),
        ("reasoning_effort", "high"),
        ("reasoning_effort", " medium"),
        ("reasoning_effort", "medium "),
        ("reasoning_effort", b"medium"),
        ("max_output_tokens", True),
        ("max_output_tokens", False),
        ("max_output_tokens", 4096.0),
        ("max_output_tokens", 0),
        ("max_output_tokens", 2048),
        ("max_output_tokens", "4096"),
        ("max_output_tokens", "+4096"),
        ("max_output_tokens", " 4096"),
        ("token_trace", "exact_vllm_token_ids"),
        ("token_trace", " disabled"),
        ("prompt_reply_reserve_tokens", True),
        ("prompt_reply_reserve_tokens", 512.0),
        ("prompt_reply_reserve_tokens", 511),
        ("prompt_reply_reserve_tokens", "512"),
        ("prompt_reply_reserve_tokens", "+512"),
    ],
)
def test_constructor_rejects_non_exact_field_values(field: str, bad_value: object) -> None:
    values: dict[str, object] = {
        "enabled": True,
        "reasoning_effort": "inherit",
        "max_output_tokens": None,
        "token_trace": "disabled",
        "prompt_reply_reserve_tokens": 512,
    }
    values[field] = bad_value

    with pytest.raises(ValueError):
        RequestControls(**values)  # type: ignore[arg-type]


def test_constructor_rejects_builtin_subclasses() -> None:
    class StringSubclass(str):
        pass

    class IntegerSubclass(int):
        pass

    with pytest.raises(ValueError):
        _enabled(reasoning_effort=StringSubclass("medium"))
    with pytest.raises(ValueError):
        _enabled(max_output_tokens=IntegerSubclass(4096))


@pytest.mark.parametrize(
    "changes",
    [
        {"reasoning_effort": "xhigh"},
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "low"},
        {"max_output_tokens": 4096},
        {"max_output_tokens": 8192},
        {"token_trace": "exact_vllm_token_ids_v1"},
    ],
)
def test_disabled_control_rejects_every_non_inherited_setting(
    changes: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "enabled": False,
        "reasoning_effort": "inherit",
        "max_output_tokens": None,
        "token_trace": "disabled",
        "prompt_reply_reserve_tokens": 512,
    }
    values.update(changes)

    with pytest.raises(ValueError):
        RequestControls(**values)  # type: ignore[arg-type]


def test_mapping_parser_requires_exact_builtin_dict_and_exact_keys() -> None:
    valid = {
        "enabled": True,
        "reasoning_effort": "inherit",
        "max_output_tokens": None,
        "token_trace": "disabled",
        "prompt_reply_reserve_tokens": 512,
    }

    class DictSubclass(dict):
        pass

    for bad in (
        DictSubclass(valid),
        {**valid, "unexpected": "value"},
        {key: value for key, value in valid.items() if key != "token_trace"},
        {**valid, 1: "value"},
    ):
        with pytest.raises(ValueError):
            request_controls_from_dict(bad)  # type: ignore[arg-type]


def test_helpers_reject_request_control_subclasses() -> None:
    class RequestControlsSubclass(RequestControls):
        pass

    subclass = RequestControlsSubclass(
        enabled=True,
        reasoning_effort="inherit",
        max_output_tokens=None,
        token_trace="disabled",
        prompt_reply_reserve_tokens=512,
    )

    with pytest.raises(ValueError):
        request_controls_to_dict(subclass)
    with pytest.raises(ValueError):
        canonical_request_controls_json(subclass)
    with pytest.raises(ValueError):
        canonical_request_controls_sha256(subclass)


def test_canonical_json_and_sha256_have_a_literal_stable_identity() -> None:
    control = _enabled(
        reasoning_effort="medium",
        max_output_tokens=8192,
        token_trace="exact_vllm_token_ids_v1",
    )

    assert canonical_request_controls_json(control) == (
        '{"enabled":true,"max_output_tokens":8192,'
        '"prompt_reply_reserve_tokens":512,"reasoning_effort":"medium",'
        '"token_trace":"exact_vllm_token_ids_v1"}'
    )
    assert canonical_request_controls_sha256(control) == (
        "925d8cca884cd733d1185e48ab16315ece46348e07331a621bb206a8e880f00f"
    )
    assert control.canonical_json == canonical_request_controls_json(control)
    assert control.sha256 == canonical_request_controls_sha256(control)


@pytest.mark.parametrize("effort", ["xhigh", "medium", "low"])
def test_explicit_effort_is_derived_only_as_a_nested_control(effort: str) -> None:
    control = _enabled(reasoning_effort=effort)

    assert control.nested_request_controls() == {"reasoning_effort": effort}
    assert control.top_level_request_controls() == {}


def test_inherit_and_unbounded_are_derived_as_omissions() -> None:
    control = _enabled(reasoning_effort="inherit", max_output_tokens=None)

    assert control.nested_request_controls() == {}
    assert control.top_level_request_controls() == {}


@pytest.mark.parametrize("cap", [4096, 8192])
def test_cap_is_derived_only_as_top_level_max_tokens(cap: int) -> None:
    control = _enabled(max_output_tokens=cap)

    assert control.nested_request_controls() == {}
    assert control.top_level_request_controls() == {"max_tokens": cap}
    assert "reasoning_effort" not in control.top_level_request_controls()


def test_disabled_control_derives_no_request_fields() -> None:
    control = RequestControls(
        enabled=False,
        reasoning_effort="inherit",
        max_output_tokens=None,
        token_trace="disabled",
        prompt_reply_reserve_tokens=512,
    )

    assert control.nested_request_controls() == {}
    assert control.top_level_request_controls() == {}


def test_derive_request_preserves_inherited_nested_object_and_input() -> None:
    nested = {"enable_thinking": True, "continue_final_message": True}
    base = {"model": "Qwen/Qwen3.8-27B-FP8", "chat_template_kwargs": nested}

    derived = _enabled().derive_request(base)

    assert derived == base
    assert derived is not base
    assert derived["chat_template_kwargs"] is nested
    assert base == {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "chat_template_kwargs": {
            "enable_thinking": True,
            "continue_final_message": True,
        },
    }


def test_derive_request_adds_only_nested_effort_and_top_level_cap() -> None:
    base = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "act"}],
    }

    derived = _enabled(
        reasoning_effort="medium", max_output_tokens=4096
    ).derive_request(base)

    assert derived == {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        },
        "messages": [{"role": "user", "content": "act"}],
        "max_tokens": 4096,
    }
    assert "reasoning_effort" not in derived
    assert base["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.parametrize(
    "base",
    [
        {"reasoning_effort": "medium"},
        {"max_tokens": 4096},
        {"chat_template_kwargs": {"reasoning_effort": "medium"}},
    ],
)
def test_derive_request_rejects_preexisting_request_control_fields(
    base: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _enabled(reasoning_effort="medium", max_output_tokens=4096).derive_request(base)


def test_derive_request_rejects_non_exact_dicts() -> None:
    class DictSubclass(dict):
        pass

    with pytest.raises(ValueError):
        _enabled().derive_request(DictSubclass(model="Qwen"))
    with pytest.raises(ValueError):
        _enabled(reasoning_effort="low").derive_request(
            {"chat_template_kwargs": DictSubclass(enable_thinking=True)}
        )
