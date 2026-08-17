from __future__ import annotations

import copy
import json

import pytest

from offkaggle import qwen38_replay_trace as replay
from offkaggle.test_qwen38_replay_trace import (
    _manifest, _request, _response, _scored_tool,
)


def _tool_request() -> dict[str, object]:
    request = _request()
    request["tools"] = [_scored_tool()]
    request["tool_choice"] = "auto"
    return request


def _tool_response(codes: list[str]) -> dict[str, object]:
    response = _response()
    response["choices"][0]["finish_reason"] = "tool_calls"
    response["choices"][0]["message"] = {
        "role": "assistant",
        "reasoning": "réason🙂",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{index:05d}",
                "type": "function",
                "function": {
                    "name": "python",
                    "arguments": json.dumps(
                        {"code": code}, sort_keys=True, separators=(",", ":")),
                },
            }
            for index, code in enumerate(codes)
        ],
    }
    return response


@pytest.mark.parametrize(
    ("codes", "ast_valid", "direct_action"),
    [
        (["print(1)"], True, False),
        (["action([{'name': 'ACTION1'}])"], True, True),
        (["if True:\n    action([])"], True, True),
        (["'action([])'\n# action([])"], True, False),
        (["controller.action([])"], True, False),
        (["getattr(controller, 'action')([])"], True, False),
        (["alias = action\nalias([])"], True, False),
        (["action([])", "print(2)"], True, True),
        (["print(2)", "action([])"], True, True),
        (["action([])", "if"], False, False),
        (["def helper():\n    action([])"], True, False),
        (["async def helper():\n    action([])"], True, False),
        (["class Helper:\n    action([])"], True, False),
        (["runner = lambda: action([])"], True, False),
        (["action = print\naction([])"], True, False),
        (["def helper(action):\n    pass\naction([])"], True, True),
        (["def helper[action]():\n    pass\naction([])"], True, True),
        (["type Alias[action] = list[action]\naction([])"], True, True),
        (["def action():\n    pass\naction()"], True, False),
        (["class action:\n    pass\naction()"], True, False),
        (["import math as action\naction([])"], True, False),
        (["from math import sin as action\naction([])"], True, False),
        (["from math import *\naction([])"], True, False),
        (["del action\naction([])"], True, False),
        (["(action := print)([])"], True, False),
        (["for action in []:\n    pass\naction([])"], True, False),
        (["with open('x') as action:\n    pass\naction([])"], True, False),
        (["try:\n    pass\nexcept Exception as action:\n    pass\naction([])"], True, False),
        (["[action([]) for action in []]"], True, False),
        (["for item in []:\n    action([])"], True, True),
        (["try:\n    action([])\nexcept Exception:\n    pass"], True, True),
        (["def helper():\n    action = print\naction([])"], True, True),
        (["class Helper:\n    action = print\naction([])"], True, True),
        (["lambda action: action\naction([])"], True, True),
        (["action([])\naction = print"], True, True),
        (["action([])\nfrom math import *"], True, True),
        (["action([])\nimport math as action"], True, True),
        (["action([])\ndef action():\n    pass"], True, True),
        (["action([])\nfor action in []:\n    pass"], True, True),
        (["action([])\nwith open('x') as action:\n    pass"], True, True),
        (["action([])\n(action := print)"], True, True),
        (["action([])\ndel action"], True, True),
        (["action([])", "action = print"], True, True),
        (["action = print", "action([])"], True, False),
        (["[action := print for _ in [0]]\naction([])"], True, False),
        (["[0 for _ in [0] if (action := print)]\naction([])"], True, False),
        (["[[action := print for _ in [0]] for _ in [0]]\naction([])"],
         True, False),
        (["{_: (action := print) for _ in [0]}\naction([])"], True, False),
        (["class Helper:\n    global action\n    action = print\naction([])"],
         True, False),
        (["def helper():\n    global action\n    action = print\naction([])"],
         True, True),
        (["action: int\naction([])"], True, True),
        (["action: action() = print"], True, False),
        (["x: action()"], True, True),
        (["from __future__ import annotations\nx: action()"], True, False),
        (["action().value: int"], True, True),
        (["box[action([])]: int"], True, True),
        (["(action := box).value: action([])"], True, False),
        (["class Helper:\n    global action\n"
          "    [item for action in []]\naction([])"], True, True),
        (["class Helper:\n    global action\n    try:\n"
          "        raise ValueError()\n    except ValueError as action:\n"
          "        pass\naction([])"], True, False),
        (["class Helper:\n    global action\n    match 1:\n"
          "        case action:\n            pass\naction([])"], True, False),
        (["[*((action := print) for _ in [0])]\naction([])"], True, False),
        (["for _ in ((action := print) for _ in [0]):\n"
          "    pass\naction([])"], True, False),
        (["((action := print) for _ in [0])\naction([])"], True, True),
        (["class Helper:\n    global action\n"
          "    (item for action in [])\naction([])"], True, True),
        (["consume(value=((action := print) for _ in [0]))\naction([])"],
         True, False),
        (["None in ((action := print) for _ in [0])\naction([])"], True, False),
        (["None not in ((action := print) for _ in [0])\naction([])"],
         True, False),
        (["for _ in (list((action := print) for _ in [0]) for _ in [0]):\n"
          "    pass\naction([])"], True, False),
        (["[* (list((action := print) for _ in [0]) for _ in [0])]\n"
          "action([])"], True, False),
        (["None in (list((action := print) for _ in [0]) for _ in [0])\n"
          "action([])"], True, False),
        (["(list((action := print) for _ in [0]) for _ in [0])\n"
          "action([])"], True, True),
    ],
)
def test_response_diagnostics_ast_contract(
    codes: list[str], ast_valid: bool, direct_action: bool,
) -> None:
    response = _tool_response(codes)

    diagnostics = replay.response_diagnostics_v1(_tool_request(), response)

    assert diagnostics == {
        "schema_version": 1,
        "text_fields_valid": True,
        "reasoning_characters": 7,
        "content_characters": 0,
        "native_python_call_count": len(codes),
        "native_python_ast_valid": ast_valid,
        "direct_action_syntax_present": direct_action,
    }
    serialized = json.dumps(diagnostics)
    assert "code" not in serialized
    assert all(source not in serialized for source in codes)


@pytest.mark.parametrize("mutation", [
    lambda response: response["choices"][0]["message"].update(content=12),
    lambda response: response["choices"][0]["message"].update(reasoning=[]),
])
def test_response_diagnostics_invalid_text_shapes_zero_both_counts(mutation) -> None:
    response = _response()
    response["choices"][0]["message"]["reasoning"] = "unicode🙂"
    mutation(response)

    diagnostics = replay.response_diagnostics_v1(_tool_request(), response)

    assert diagnostics["text_fields_valid"] is False
    assert diagnostics["reasoning_characters"] == 0
    assert diagnostics["content_characters"] == 0
    assert diagnostics["native_python_call_count"] == 0
    assert diagnostics["native_python_ast_valid"] is False
    assert diagnostics["direct_action_syntax_present"] is False


def test_response_diagnostics_absent_or_null_text_counts_as_zero() -> None:
    response = _response()
    response["choices"][0]["message"].pop("content")
    response["choices"][0]["message"]["reasoning"] = None

    diagnostics = replay.response_diagnostics_v1(_tool_request(), response)

    assert diagnostics["text_fields_valid"] is True
    assert diagnostics["reasoning_characters"] == 0
    assert diagnostics["content_characters"] == 0


@pytest.mark.parametrize("mutation", [
    lambda response: response["choices"][0]["message"]["tool_calls"][0][
        "function"].update(arguments="not-json"),
    lambda response: response["choices"][0]["message"]["tool_calls"][0].update(
        id="call_00001"),
    lambda response: response["choices"][0]["message"].update(extra="x"),
])
def test_response_diagnostics_malformed_native_calls_never_claim_action(mutation) -> None:
    response = _tool_response(["action([])", "print(2)"])
    mutation(response)

    diagnostics = replay.response_diagnostics_v1(_request(), response)

    assert diagnostics["native_python_call_count"] == 0
    assert diagnostics["native_python_ast_valid"] is False
    assert diagnostics["direct_action_syntax_present"] is False


def test_response_diagnostics_counts_unicode_codepoints() -> None:
    response = _response()
    response["choices"][0]["message"] = {
        "role": "assistant", "reasoning": "é🙂", "content": "漢字",
    }

    diagnostics = replay.response_diagnostics_v1(_request(), response)

    assert diagnostics["reasoning_characters"] == 2
    assert diagnostics["content_characters"] == 2


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(extra=False),
    lambda value: value.update(schema_version=True),
    lambda value: value.update(text_fields_valid=1),
    lambda value: value.update(reasoning_characters=True),
    lambda value: value.update(native_python_call_count=-1),
    lambda value: value.update(native_python_ast_valid=0),
    lambda value: value.update(direct_action_syntax_present=1),
])
def test_response_diagnostics_validator_rejects_unknown_keys_and_coercions(
    mutation,
) -> None:
    diagnostics = replay.response_diagnostics_v1(_request(), _response())
    mutation(diagnostics)
    with pytest.raises(replay.ReplayContractError):
        replay.validate_response_diagnostics_v1(diagnostics)


def test_trace_claims_digest_binds_safe_diagnostics() -> None:
    response = _response()
    first = replay.response_trace_claims_sha256(_request(), response)
    response["choices"][0]["message"]["content"] = "longer"
    second = replay.response_trace_claims_sha256(_request(), response)
    assert first != second


def test_manifest_is_hard_v2_with_zero_tolerance_attempt_policy() -> None:
    manifest = _manifest()
    assert manifest["schema_version"] == 2
    assert manifest["capture_protocol"] == "exact_vllm_token_ids_and_diagnostics_v2"
    assert manifest["attempt_policy"] == {
        "schema_version": 1,
        "expected_attempts": 120,
        "required_successes": 120,
        "max_errors": 0,
        "max_retries": 0,
        "request_timeout_seconds": 300,
        "total_session_deadline_seconds": 21600,
        "policy": "exactly_one_no_retry_abort_on_non_2xx",
    }
    assert all(
        arm["request_controls_v1"]["token_trace"]
        == "exact_vllm_token_ids_and_diagnostics_v2"
        for arm in manifest["arms"]
    )

    legacy = copy.deepcopy(manifest)
    legacy["schema_version"] = 1
    legacy["manifest_sha256"] = replay.canonical_json_sha256({
        key: value for key, value in legacy.items() if key != "manifest_sha256"
    })
    with pytest.raises(replay.ReplayContractError):
        replay._validate_manifest(legacy)
