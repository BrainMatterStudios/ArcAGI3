from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from offkaggle.qwen38_request_controls import (
    RequestControls,
    canonical_request_controls_json,
    canonical_request_controls_sha256,
    request_controls_from_dict,
    request_controls_to_dict,
)


REPO = Path(__file__).resolve().parents[1]
SCORED_CLIENT = REPO / "scratchpad/taaf_scored_ref/src/ARC3-Inference"
REQUEST_CONTROLS_ENV = "LOCAL_ANALYZER_REQUEST_CONTROLS_V1"


def _run_scored_client(
    source: str,
    *,
    request_controls: str | None = None,
    legacy_max_output: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCORED_CLIENT)
    env.pop(REQUEST_CONTROLS_ENV, None)
    env.pop("LOCAL_ANALYZER_MAX_OUTPUT", None)
    if request_controls is not None:
        env[REQUEST_CONTROLS_ENV] = request_controls
    if legacy_max_output is not None:
        env["LOCAL_ANALYZER_MAX_OUTPUT"] = legacy_max_output
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _scored_payload_bytes(control: RequestControls | None) -> bytes:
    completed = _run_scored_client(
        """
        import json
        from inference.utils.openai_compat import (
            build_chat_payload,
            load_request_controls_v1_from_environment,
        )

        payload = build_chat_payload(
            provider="vllm",
            model="Qwen/Qwen3.8-27B-FP8",
            messages=[{"role": "user", "content": "act"}],
            max_tokens=None,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            thinking=True,
            tools=[{"type": "function", "function": {"name": "python"}}],
            tool_choice="required",
            seed=7,
            request_controls_v1=load_request_controls_v1_from_environment(),
        )
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=True))
        """,
        request_controls=None if control is None else control.canonical_json,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip().encode("ascii")


def _scored_payload(control: RequestControls | None) -> dict[str, object]:
    return json.loads(_scored_payload_bytes(control))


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


def test_scored_client_legacy_payload_bytes_are_a_literal_golden() -> None:
    completed = _run_scored_client(
        """
        import json
        from inference.utils.openai_compat import build_chat_payload

        payload = build_chat_payload(
            provider="vllm",
            model="Qwen/Qwen3.8-27B-FP8",
            messages=[{"role": "user", "content": "act"}],
            max_tokens=None,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            thinking=True,
            tools=[{"type": "function", "function": {"name": "python"}}],
            tool_choice="required",
            seed=7,
        )
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=True))
        """
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().encode("ascii") == (
        b'{"model":"Qwen/Qwen3.8-27B-FP8","messages":[{"role":"user",'
        b'"content":"act"}],"stream":false,"temperature":0.6,"top_p":0.95,'
        b'"tools":[{"type":"function","function":{"name":"python"}}],'
        b'"tool_choice":"required","top_k":20,"chat_template_kwargs":'
        b'{"enable_thinking":true},"seed":7}'
    )


def test_scored_client_disabled_control_preserves_golden_payload_bytes() -> None:
    disabled = RequestControls(
        enabled=False,
        reasoning_effort="inherit",
        max_output_tokens=None,
        token_trace="disabled",
        prompt_reply_reserve_tokens=512,
    )

    assert _scored_payload_bytes(disabled) == _scored_payload_bytes(None)


def test_scored_client_enabled_inherit_unbounded_preserves_legacy_payload() -> None:
    assert _scored_payload_bytes(_enabled()) == _scored_payload_bytes(None)


@pytest.mark.parametrize("effort", ["xhigh", "medium", "low"])
def test_scored_client_transports_explicit_effort_nested_only(effort: str) -> None:
    payload = _scored_payload(_enabled(reasoning_effort=effort))

    assert payload["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": effort,
    }
    assert "reasoning_effort" not in payload


def test_scored_client_cap_changes_only_max_tokens_not_messages() -> None:
    unbounded = _scored_payload(_enabled())
    capped = _scored_payload(_enabled(max_output_tokens=8192))

    assert "max_tokens" not in unbounded
    assert capped["max_tokens"] == 8192
    assert capped["messages"] == unbounded["messages"]
    without_cap = dict(capped)
    without_cap.pop("max_tokens")
    assert without_cap == unbounded


@pytest.mark.parametrize("cap", [4096, 8192])
def test_controlled_cap_keeps_fixed_prompt_reply_reserve(cap: int) -> None:
    control = _enabled(max_output_tokens=cap)
    completed = _run_scored_client(
        """
        import json
        from inference.agent.tool_agent import ToolAgent

        agent = ToolAgent(model="stub", base_url="http://127.0.0.1:9/v1")
        print(json.dumps({
            "http_max_tokens": agent._max_output_tokens,
            "reply_reserve_tokens": agent._reply_reserve_tokens,
            "context_budget_tokens": agent._context_budget_tokens,
        }, sort_keys=True))
        """,
        request_controls=control.canonical_json,
        legacy_max_output="0",
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "context_budget_tokens": 31744,
        "http_max_tokens": cap,
        "reply_reserve_tokens": 512,
    }


def test_tool_agent_caller_sends_the_exact_controlled_payload() -> None:
    control = _enabled(reasoning_effort="medium", max_output_tokens=4096)
    completed = _run_scored_client(
        """
        import json
        from inference.agent import tool_agent

        captured = {}

        class Response:
            status_code = 200
            text = ""

            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {},
                }

        def post(url, *, headers, json, timeout):
            captured.update(json)
            return Response()

        tool_agent.requests.post = post
        agent = tool_agent.ToolAgent(model="stub", base_url="http://127.0.0.1:9/v1")
        agent._chat_completion(
            [{"role": "user", "content": "act"}],
            tools=None,
        )
        print(json.dumps(captured, sort_keys=True, separators=(",", ":")))
        """,
        request_controls=control.canonical_json,
        legacy_max_output="0",
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["max_tokens"] == 4096
    assert payload["messages"] == [{"role": "user", "content": "act"}]
    assert payload["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "medium",
    }
    assert "reasoning_effort" not in payload


def test_scored_parser_matches_exact_request_control_mapping() -> None:
    control = _enabled(
        reasoning_effort="medium",
        max_output_tokens=4096,
        token_trace="exact_vllm_token_ids_v1",
    )
    completed = _run_scored_client(
        """
        import json
        from inference.utils.openai_compat import load_request_controls_v1_from_environment

        control = load_request_controls_v1_from_environment()
        print(json.dumps(control.to_dict(), sort_keys=True, separators=(",", ":")))
        """,
        request_controls=control.canonical_json,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == request_controls_to_dict(control)


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        '{"enabled":true}',
        (
            '{"enabled":1,"max_output_tokens":null,'
            '"prompt_reply_reserve_tokens":512,"reasoning_effort":"inherit",'
            '"token_trace":"disabled"}'
        ),
        (
            '{"enabled":true,"max_output_tokens":2048,'
            '"prompt_reply_reserve_tokens":512,"reasoning_effort":"inherit",'
            '"token_trace":"disabled"}'
        ),
        (
            '{"enabled":false,"max_output_tokens":4096,'
            '"prompt_reply_reserve_tokens":512,"reasoning_effort":"inherit",'
            '"token_trace":"disabled"}'
        ),
        (
            '{"reasoning_effort":"inherit","enabled":true,'
            '"max_output_tokens":null,"prompt_reply_reserve_tokens":512,'
            '"token_trace":"disabled"}'
        ),
        (
            '{"enabled":true, "max_output_tokens":null,'
            '"prompt_reply_reserve_tokens":512,"reasoning_effort":"inherit",'
            '"token_trace":"disabled"}'
        ),
    ],
)
def test_invalid_or_noncanonical_control_environment_fails_at_setup(
    invalid: str,
) -> None:
    completed = _run_scored_client(
        "import inference.agent.tool_agent",
        request_controls=invalid,
    )

    assert completed.returncode != 0
    assert "LOCAL_ANALYZER_REQUEST_CONTROLS_V1" in completed.stderr


@pytest.mark.parametrize("legacy_max_output", ["4096", "8192", "+0", " 0"])
def test_controlled_environment_rejects_second_max_output_scheme(
    legacy_max_output: str,
) -> None:
    completed = _run_scored_client(
        "import inference.agent.tool_agent",
        request_controls=_enabled(max_output_tokens=4096).canonical_json,
        legacy_max_output=legacy_max_output,
    )

    assert completed.returncode != 0
    assert "LOCAL_ANALYZER_MAX_OUTPUT" in completed.stderr
