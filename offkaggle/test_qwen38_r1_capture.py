from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

from offkaggle import qwen38_replay_receipt as receipts
from offkaggle import qwen38_replay_trace as replay
from offkaggle.qwen38_r1_capture import (
    build_public_synthetic_authority_v1,
    build_public_synthetic_corpus_v1,
    prepare_capture_bundle_v1,
    validate_capture_bundle_v1,
)


REPO = Path(__file__).resolve().parents[1]
RUN_CHALLENGE = "b" * 64
RECEIPT_PRIVATE_KEY = (
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
)
ENDPOINT = "https://arc3-r1-capture-dev.example/v1"
R1_BEARER = "local-only-r1-bearer-value"


def _canonical_size(request: object) -> int:
    return len(json.dumps(
        request, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii"))


def test_public_synthetic_corpus_is_exact_stratified_and_harness_shaped() -> None:
    corpus = build_public_synthetic_corpus_v1()

    assert set(corpus) == {"schema_version", "corpus_role", "prompts"}
    assert corpus["schema_version"] == 1
    assert corpus["corpus_role"] == "public_synthetic"
    prompts = corpus["prompts"]
    assert len(prompts) == 10
    assert [row["prompt_id"] for row in prompts] == [
        f"public-{index}" for index in range(10)
    ]
    assert len({row["strata"]["game"] for row in prompts}) == 5
    assert all(row["strata"]["game"].startswith("synthetic-g") for row in prompts)
    assert [row["strata"]["turn"] for row in prompts].count("first") == 5
    assert [row["strata"]["turn"] for row in prompts].count("continuation") == 5
    assert [row["strata"]["phase"] for row in prompts].count("inspect") == 5
    assert [row["strata"]["phase"] for row in prompts].count("act") == 5
    assert {row["strata"]["prompt_length_quartile"] for row in prompts} == {1, 2, 3, 4}

    sizes_by_quartile = {
        quartile: [_canonical_size(row["request"]) for row in prompts
                   if row["strata"]["prompt_length_quartile"] == quartile]
        for quartile in range(1, 5)
    }
    assert [sum(values) / len(values) for values in sizes_by_quartile.values()] == sorted(
        sum(values) / len(values) for values in sizes_by_quartile.values())

    images = 0
    for row in prompts:
        request = row["request"]
        assert set(request) == {"model", "messages", "tools", "tool_choice"}
        assert request["tool_choice"] == "auto"
        assert request["tools"][0]["function"]["name"] == "python"
        assert row["request_sha256"] == replay.canonical_json_sha256(request)
        replay._validate_base_request(request, public_synthetic=True)
        messages = request["messages"]
        current_content = messages[-1]["content"]
        current_text = (current_content if type(current_content) is str
                        else current_content[0]["text"])
        if row["strata"]["phase"] == "act":
            assert "action([" in current_text
            assert "Call the Python tool" in current_text
        else:
            assert "Do not call action" in current_text
            assert "Call the Python tool" in current_text
        if row["strata"]["turn"] == "continuation":
            assert any(message["role"] == "assistant" and message.get("tool_calls")
                       for message in messages)
            assert any(message["role"] == "tool" for message in messages)
        for message in messages:
            for part in message.get("content", []) if type(message.get("content")) is list else []:
                images += part.get("type") == "image_url"
    assert images == 2


def test_public_synthetic_validation_accepts_multiple_closed_game_ids() -> None:
    corpus, authority = build_public_synthetic_corpus_v1(return_authority=True)
    commitment = replay.canonical_json_sha256(authority)

    validated = replay.validate_corpus_document(
        corpus,
        public_synthetic_authority=authority,
        expected_public_synthetic_authority_sha256=commitment,
    )
    assert {row["strata"]["game"] for row in validated["prompts"]} == {
        f"synthetic-g{index}" for index in range(5)
    }

    corpus["prompts"][0]["strata"]["game"] = "synthetic/../../protected"
    changed_authority = build_public_synthetic_authority_v1(corpus)
    with pytest.raises(replay.ReplayContractError):
        replay.validate_corpus_document(
            corpus,
            public_synthetic_authority=changed_authority,
            expected_public_synthetic_authority_sha256=replay.canonical_json_sha256(
                changed_authority),
        )


def test_prepare_bundle_writes_only_public_parent_anchored_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "r1-bundle"
    anchor = prepare_capture_bundle_v1(
        output_dir,
        endpoint=ENDPOINT,
        run_challenge=RUN_CHALLENGE,
        receipt_private_key=RECEIPT_PRIVATE_KEY,
    )

    assert set(path.name for path in output_dir.iterdir()) == {
        "corpus.json",
        "public-synthetic-authority.json",
        "token-id-capture-authority.json",
        "receipt-public-key.json",
        "replay-manifest.json",
        "parent-anchor.json",
    }
    for path in output_dir.iterdir():
        mode = path.lstat().st_mode
        assert stat.S_ISREG(mode)
        assert stat.S_IMODE(mode) == 0o600
        assert path.lstat().st_nlink == 1

    persisted = b"".join(path.read_bytes() for path in output_dir.iterdir())
    assert RUN_CHALLENGE.encode("ascii") not in persisted
    assert RECEIPT_PRIVATE_KEY.encode("ascii") not in persisted
    assert b"Bearer " not in persisted

    manifest = json.loads((output_dir / "replay-manifest.json").read_text())
    corpus = json.loads((output_dir / "corpus.json").read_text())
    public_authority = json.loads(
        (output_dir / "public-synthetic-authority.json").read_text())
    token_authority = json.loads(
        (output_dir / "token-id-capture-authority.json").read_text())
    public_key = json.loads((output_dir / "receipt-public-key.json").read_text())
    assert anchor == json.loads((output_dir / "parent-anchor.json").read_text())
    assert anchor["manifest_sha256"] == manifest["manifest_sha256"]
    assert anchor["run_challenge_sha256"] == hashlib.sha256(
        bytes.fromhex(RUN_CHALLENGE)).hexdigest()
    assert anchor["public_synthetic_authority_sha256"] == replay.canonical_json_sha256(
        public_authority)
    assert anchor["token_id_capture_authority_sha256"] == replay.canonical_json_sha256(
        token_authority)
    assert anchor["receipt_public_key_sha256"] == replay.canonical_json_sha256(public_key)
    assert public_key == receipts.public_key_v1_from_private_hex(RECEIPT_PRIVATE_KEY)
    assert token_authority == manifest["token_id_capture_authority"]
    assert len(manifest["request_order"]) == 120
    assert validate_capture_bundle_v1(
        output_dir, expected_manifest_sha256=anchor["manifest_sha256"]
    ) == anchor
    replay.validate_corpus_document(
        corpus,
        public_synthetic_authority=public_authority,
        expected_public_synthetic_authority_sha256=anchor[
            "public_synthetic_authority_sha256"],
    )

    with pytest.raises(FileExistsError):
        prepare_capture_bundle_v1(
            output_dir,
            endpoint=ENDPOINT,
            run_challenge=RUN_CHALLENGE,
            receipt_private_key=RECEIPT_PRIVATE_KEY,
        )


def test_prepare_cli_reads_secrets_only_from_fds_and_preflights_without_network(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "bundle"
    challenge_read, challenge_write = os.pipe()
    key_read, key_write = os.pipe()
    os.write(challenge_write, RUN_CHALLENGE.encode("ascii"))
    os.write(key_write, RECEIPT_PRIVATE_KEY.encode("ascii"))
    os.close(challenge_write)
    os.close(key_write)
    completed = subprocess.run(
        [
            sys.executable, "-m", "offkaggle.qwen38_r1_capture", "--prepare",
            "--output-dir", str(output_dir), "--endpoint", ENDPOINT,
            "--run-challenge-fd", str(challenge_read),
            "--receipt-private-key-fd", str(key_read),
        ],
        cwd=REPO, text=True, capture_output=True, check=False,
        pass_fds=(challenge_read, key_read),
    )
    assert completed.returncode == 0, completed.stderr
    safe_output = json.loads(completed.stdout)
    assert safe_output == json.loads((output_dir / "parent-anchor.json").read_text())
    assert RUN_CHALLENGE not in completed.stdout + completed.stderr
    assert RECEIPT_PRIVATE_KEY not in completed.stdout + completed.stderr

    blocker = tmp_path / "network-blocker"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    raise AssertionError('offline preflight attempted network access')\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    preflight = subprocess.run(
        [
            sys.executable, "-m", "offkaggle.qwen38_r1_capture",
            "--preflight-only", "--output-dir", str(output_dir),
            "--expected-manifest-sha256", safe_output["manifest_sha256"],
        ],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={**os.environ, "PYTHONPATH": str(blocker)},
    )
    assert preflight.returncode == 0, preflight.stderr
    assert json.loads(preflight.stdout) == safe_output


def test_ephemeral_modal_module_requires_local_receipt_key_and_imports_with_it() -> None:
    modal_python = shutil.which("python3")
    if modal_python is None:
        pytest.skip("system Modal Python is unavailable")
    modal_probe = subprocess.run(
        [modal_python, "-c", "import modal"], capture_output=True, check=False)
    if modal_probe.returncode != 0:
        pytest.skip("system Modal Python is unavailable")
    missing = subprocess.run(
        [modal_python, "-c", "import offkaggle.modal_qwen38_r1_capture"],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={key: value for key, value in os.environ.items()
             if key != "ARC3_REPLAY_RECEIPT_PRIVATE_KEY"},
    )
    assert missing.returncode != 0
    assert "ARC3_REPLAY_RECEIPT_PRIVATE_KEY" in missing.stderr

    missing_bearer = subprocess.run(
        [modal_python, "-c", "import offkaggle.modal_qwen38_r1_capture"],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={
            **{
                key: value for key, value in os.environ.items()
                if key != "ARC3_R1_BEARER_TOKEN"
            },
            "ARC3_REPLAY_RECEIPT_PRIVATE_KEY": RECEIPT_PRIVATE_KEY,
            "TOKEN": R1_BEARER,
        },
    )
    assert missing_bearer.returncode != 0
    assert "ARC3_R1_BEARER_TOKEN" in missing_bearer.stderr

    present = subprocess.run(
        [modal_python, "-c", (
            "import modal, os; "
            "observed = []; "
            "original = modal.Secret.from_dict; "
            "modal.Secret.from_dict = lambda values: "
            "(observed.append(dict(values)), original(values))[1]; "
            "import offkaggle.modal_qwen38_r1_capture as app; "
            "assert app.serve_replay is not None; "
            "assert observed == [{"
            "'ARC3_REPLAY_RECEIPT_PRIVATE_KEY': "
            "os.environ['ARC3_REPLAY_RECEIPT_PRIVATE_KEY'], "
            "'TOKEN': os.environ['ARC3_R1_BEARER_TOKEN']}]"
        )],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={
            **os.environ,
            "ARC3_REPLAY_RECEIPT_PRIVATE_KEY": RECEIPT_PRIVATE_KEY,
            "ARC3_R1_BEARER_TOKEN": R1_BEARER,
        },
    )
    assert present.returncode == 0, present.stderr


def test_ephemeral_modal_module_remote_import_reads_injected_token() -> None:
    modal_python = shutil.which("python3")
    if modal_python is None:
        pytest.skip("system Modal Python is unavailable")
    modal_probe = subprocess.run(
        [modal_python, "-c", "import modal"], capture_output=True, check=False)
    if modal_probe.returncode != 0:
        pytest.skip("system Modal Python is unavailable")
    environment = {
        key: value for key, value in os.environ.items()
        if key not in {"ARC3_R1_BEARER_TOKEN", "TOKEN"}
    }
    environment.update({
        "ARC3_REPLAY_RECEIPT_PRIVATE_KEY": RECEIPT_PRIVATE_KEY,
        "TOKEN": R1_BEARER,
    })

    remote = subprocess.run(
        [modal_python, "-c", (
            "import modal; "
            "modal.is_local = lambda: False; "
            "import offkaggle.modal_qwen38_r1_capture as app; "
            "assert app.serve_replay is not None"
        )],
        cwd=REPO, text=True, capture_output=True, check=False,
        env=environment,
    )

    assert remote.returncode == 0, remote.stderr
    assert RECEIPT_PRIVATE_KEY not in remote.stdout + remote.stderr
    assert R1_BEARER not in remote.stdout + remote.stderr


def test_ephemeral_modal_module_remote_import_requires_injected_token() -> None:
    modal_python = shutil.which("python3")
    if modal_python is None:
        pytest.skip("system Modal Python is unavailable")
    modal_probe = subprocess.run(
        [modal_python, "-c", "import modal"], capture_output=True, check=False)
    if modal_probe.returncode != 0:
        pytest.skip("system Modal Python is unavailable")
    environment = {
        key: value for key, value in os.environ.items()
        if key not in {"ARC3_R1_BEARER_TOKEN", "TOKEN"}
    }
    environment["ARC3_REPLAY_RECEIPT_PRIVATE_KEY"] = RECEIPT_PRIVATE_KEY

    missing = subprocess.run(
        [modal_python, "-c", (
            "import modal; "
            "modal.is_local = lambda: False; "
            "import offkaggle.modal_qwen38_r1_capture"
        )],
        cwd=REPO, text=True, capture_output=True, check=False,
        env=environment,
    )

    assert missing.returncode != 0
    assert "TOKEN" in missing.stderr
    assert RECEIPT_PRIVATE_KEY not in missing.stdout + missing.stderr
