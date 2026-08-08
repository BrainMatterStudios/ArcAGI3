from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import build_capability_gate as builder
from capability_config import CANDIDATES, CAPABILITY_HARNESS_PROOF, PANEL

HERE = Path(__file__).resolve().parent
KEYS = tuple(builder.CANDIDATE_KERNELS)


@pytest.fixture(scope="module")
def notebooks(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("kernels")
    return {key: builder.build(key, output_root=root / key) for key in KEYS}


def _text(notebook_path: Path) -> str:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    return "".join("".join(cell["source"]) for cell in nb["cells"])


def test_qwen36_kernel_metadata_is_the_exact_frozen_contract(notebooks):
    metadata = json.loads((notebooks["qwen36"].parent / "kernel-metadata.json").read_text())
    assert metadata == {
        "id": "ahmedmobasher86/arc-agi-3-capability-qwen36",
        "title": "arc-agi-3-capability-qwen36",
        "code_file": "capability-qwen36.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "ahmedmobasher86/arcagi3-bundle-35b",
            "driessmit1/arc3-vllm-h100-wheelhouse-v3",
            "ahmedmobasher86/arcagi3-agent",
            "cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
        ],
        "kernel_sources": [],
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "machine_shape": "NvidiaRtxPro6000",
        "docker_image_pinning_type": "original",
    }


def test_agentworld_kernel_metadata_is_the_exact_frozen_contract(notebooks):
    metadata = json.loads((notebooks["agentworld"].parent / "kernel-metadata.json").read_text())
    assert metadata == {
        "id": "ahmedmobasher86/arc-agi-3-capability-agentworld",
        "title": "arc-agi-3-capability-agentworld",
        "code_file": "capability-agentworld.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "ahmedmobasher86/arcagi3-bundle-35b",
            "driessmit1/arc3-vllm-h100-wheelhouse-v3",
            "ahmedmobasher86/arcagi3-agent",
            "ahmedmobasher86/qwen-agentworld-35b-a3b-bf16",
        ],
        "kernel_sources": [],
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "machine_shape": "NvidiaRtxPro6000",
        "docker_image_pinning_type": "original",
    }


@pytest.mark.parametrize("key", KEYS)
def test_every_code_cell_compiles(notebooks, key):
    nb = json.loads(notebooks[key].read_text(encoding="utf-8"))
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for cell in code_cells:
        ast.parse("".join(cell["source"]))


@pytest.mark.parametrize("key", KEYS)
def test_gate_runs_on_commit_with_no_submission_split(notebooks, key):
    text = _text(notebooks[key])
    assert "KAGGLE_IS_COMPETITION_RERUN" not in text
    assert "TRUE_SUBMISSION" not in text
    assert "CAPABILITY_SERVE_STARTED_MONOTONIC" in text


@pytest.mark.parametrize("key", KEYS)
def test_embedded_gate_modules_are_not_stale(notebooks, key):
    payload = builder.load_payload(notebooks[key])
    assert set(payload["gate"]) == set(builder.GATE_MODULES)
    for name in builder.GATE_MODULES:
        assert payload["gate"][name] == (HERE / name).read_text(encoding="utf-8"), (
            f"embedded {name} is stale; rebuild the notebooks"
        )


@pytest.mark.parametrize("key", KEYS)
def test_embedded_overlay_matches_committed_runtime_and_frozen_pins(notebooks, key):
    payload = builder.load_payload(notebooks[key])
    assert set(payload["overlay"]) == set(builder.OVERLAY_RELPATHS)
    for relpath, text in payload["overlay"].items():
        committed = (HERE / "v7_runtime" / relpath).read_text(encoding="utf-8")
        assert text == committed, f"embedded overlay is stale: {relpath}"
    for relpath, pin in builder.OVERLAY_PINS.items():
        observed = hashlib.sha256(payload["overlay"][relpath].encode("utf-8")).hexdigest()
        assert observed == pin


@pytest.mark.parametrize("key", KEYS)
def test_embedded_v7_artifacts_match_frozen_pins(notebooks, key):
    payload = builder.load_payload(notebooks[key])
    expected = {
        "duck_patches.py": CAPABILITY_HARNESS_PROOF["v7_patch_sha256"],
        "patch_closure_config.py": CAPABILITY_HARNESS_PROOF["v7_config_sha256"],
        "rig-base.ipynb": CAPABILITY_HARNESS_PROOF["v7_notebook_sha256"],
    }
    assert set(payload["v7"]) == set(expected)
    for name, pin in expected.items():
        observed = hashlib.sha256(payload["v7"][name].encode("utf-8")).hexdigest()
        assert observed == pin


@pytest.mark.parametrize("key", KEYS)
def test_notebook_dataset_sources_mirror_kernel_metadata(notebooks, key):
    metadata = json.loads((notebooks[key].parent / "kernel-metadata.json").read_text())
    text = _text(notebooks[key])
    assert f"DATASET_SOURCES = {json.dumps(metadata['dataset_sources'])}" in text
    assert metadata["dataset_sources"][0] == "ahmedmobasher86/arcagi3-bundle-35b"
    assert "DATASET_BUNDLE_MARKER = 'taaf-kaggle-bundle.json'" in text


@pytest.mark.parametrize("key", KEYS)
def test_notebook_invokes_the_frozen_gate_and_persists_evidence(notebooks, key):
    text = _text(notebooks[key])
    assert f"run_capability_gate(CANDIDATES[{json.dumps(key)}], WORKING_DIR)" in text
    assert "capability_result.json" in text
    assert json.dumps(CANDIDATES[key].served_name) in text
    assert ",".join(PANEL) in text
    for pin in (
        CAPABILITY_HARNESS_PROOF["tool_agent_sha256"],
        CAPABILITY_HARNESS_PROOF["solver_sha256"],
        CAPABILITY_HARNESS_PROOF["sandbox_sha256"],
        CAPABILITY_HARNESS_PROOF["benchmark_sha256"],
    ):
        assert pin in text


def test_qwen36_serves_from_the_bundle_setup_commands(notebooks):
    text = _text(notebooks["qwen36"])
    assert "setup_commands.json" in text
    assert "--language-model-only" not in text.split("PAYLOAD = json.loads")[0].split("_PAYLOAD_B64")[0]


def test_agentworld_serves_in_notebook_with_the_frozen_dynamic_fp8_argv(notebooks):
    text = _text(notebooks["agentworld"])
    # Never executes the bundle's (wrong-model) setup commands.
    assert "setup_commands.json" not in text
    # The frozen serve contract, candidate flags included, lives in the notebook
    # where the gate attests it via /proc.
    for token in (
        "'vllm.entrypoints.openai.api_server'",
        "'--served-model-name'",
        '"Qwen/Qwen-AgentWorld-35B-A3B"',
        "'--max-model-len'",
        "'65536'",
        "'--max-num-seqs'",
        "'512'",
        "'--quantization'",
        "'fp8'",
        "'--language-model-only'",
        "'--tensor-parallel-size'",
    ):
        assert token in text, f"missing serve token {token}"
    # Filenames the driver's production probe requires.
    assert "vllm-openai-server.log" in text
    assert "vllm-openai-server.pid" in text
    # Weight-index proof precondition checked before the expensive serve.
    assert "model.safetensors.index.json" in text
    # Documented deviation: --language-model-only rejects image inputs, so the
    # duck's grid-image context is disabled for this candidate.
    assert "'MULTIMODAL_CONTEXT': ''" in text
    # Thinking-tolerant smoke test shape.
    assert "'chat_template_kwargs': {'enable_thinking': False}" in text


@pytest.mark.parametrize("key", KEYS)
def test_build_is_deterministic_and_code_sha_is_canonical(tmp_path, key):
    first = builder.build(key, output_root=tmp_path / "a")
    second = builder.build(key, output_root=tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    nb = json.loads(first.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    canonical = ("\n".join(sources) + "\n").encode("utf-8")
    assert builder.compute_code_cell_sha256(first) == hashlib.sha256(canonical).hexdigest()


@pytest.mark.parametrize("key", KEYS)
def test_checked_in_notebooks_match_a_fresh_build(tmp_path, key):
    checked_in = HERE / key / builder.CANDIDATE_KERNELS[key]["notebook"]
    fresh = builder.build(key, output_root=tmp_path)
    assert checked_in.is_file(), "run build_capability_gate.py to generate the kernels"
    assert checked_in.read_bytes() == fresh.read_bytes(), (
        f"checked-in {key} notebook is stale; re-run build_capability_gate.py"
    )
