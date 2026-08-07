from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import build_capability_gate as builder
from capability_config import CANDIDATES, CAPABILITY_HARNESS_PROOF, PANEL

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def notebook_path(tmp_path_factory) -> Path:
    return builder.build(output_root=tmp_path_factory.mktemp("qwen36"))


@pytest.fixture(scope="module")
def notebook(notebook_path) -> dict:
    return json.loads(notebook_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def notebook_text(notebook) -> str:
    return "".join("".join(cell["source"]) for cell in notebook["cells"])


@pytest.fixture(scope="module")
def payload(notebook_path) -> dict:
    return builder.load_payload(notebook_path)


def test_kernel_metadata_is_the_exact_frozen_contract(notebook_path):
    metadata = json.loads((notebook_path.parent / "kernel-metadata.json").read_text())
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
    }


def test_every_code_cell_compiles(notebook):
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for cell in code_cells:
        ast.parse("".join(cell["source"]))


def test_gate_runs_on_commit_with_no_submission_split(notebook_text):
    assert "KAGGLE_IS_COMPETITION_RERUN" not in notebook_text
    assert "TRUE_SUBMISSION" not in notebook_text
    serve_index = notebook_text.index("setup_commands.json")
    monotonic_index = notebook_text.index("CAPABILITY_SERVE_STARTED_MONOTONIC")
    assert monotonic_index < notebook_text.index("subprocess.run(command", serve_index - 2000)


def test_embedded_gate_modules_are_not_stale(payload):
    assert set(payload["gate"]) == set(builder.GATE_MODULES)
    for name in builder.GATE_MODULES:
        assert payload["gate"][name] == (HERE / name).read_text(encoding="utf-8"), (
            f"embedded {name} is stale; rebuild the notebook"
        )


def test_embedded_overlay_matches_committed_runtime_and_frozen_pins(payload):
    assert set(payload["overlay"]) == set(builder.OVERLAY_RELPATHS)
    for relpath, text in payload["overlay"].items():
        committed = (HERE / "v7_runtime" / relpath).read_text(encoding="utf-8")
        assert text == committed, f"embedded overlay is stale: {relpath}"
    pins = {
        "src/ARC3-Inference/inference/agent/tool_agent.py": CAPABILITY_HARNESS_PROOF["tool_agent_sha256"],
        "src/ARC3-Inference/inference/framework/solver.py": CAPABILITY_HARNESS_PROOF["solver_sha256"],
        "src/ARC3-Inference/inference/agent/python_tool_sandbox.py": CAPABILITY_HARNESS_PROOF["sandbox_sha256"],
    }
    for relpath, pin in pins.items():
        observed = hashlib.sha256(payload["overlay"][relpath].encode("utf-8")).hexdigest()
        assert observed == pin


def test_embedded_v7_artifacts_match_frozen_pins(payload):
    expected = {
        "duck_patches.py": CAPABILITY_HARNESS_PROOF["v7_patch_sha256"],
        "patch_closure_config.py": CAPABILITY_HARNESS_PROOF["v7_config_sha256"],
        "rig-base.ipynb": CAPABILITY_HARNESS_PROOF["v7_notebook_sha256"],
    }
    assert set(payload["v7"]) == set(expected)
    for name, pin in expected.items():
        observed = hashlib.sha256(payload["v7"][name].encode("utf-8")).hexdigest()
        assert observed == pin


def test_notebook_dataset_sources_mirror_kernel_metadata(notebook_path, notebook_text):
    metadata = json.loads((notebook_path.parent / "kernel-metadata.json").read_text())
    embedded = f"DATASET_SOURCES = {json.dumps(metadata['dataset_sources'])}"
    assert embedded in notebook_text
    assert metadata["dataset_sources"][0] == "ahmedmobasher86/arcagi3-bundle-35b"
    assert "DATASET_BUNDLE_MARKER = 'taaf-kaggle-bundle.json'" in notebook_text


def test_notebook_invokes_the_frozen_gate_and_persists_evidence(notebook_text):
    assert "run_capability_gate(CANDIDATES['qwen36'], WORKING_DIR)" in notebook_text
    assert "capability_result.json" in notebook_text
    assert json.dumps(CANDIDATES["qwen36"].served_name) in notebook_text
    assert ",".join(PANEL) in notebook_text
    for relpath, pin in {
        "tool_agent": CAPABILITY_HARNESS_PROOF["tool_agent_sha256"],
        "solver": CAPABILITY_HARNESS_PROOF["solver_sha256"],
        "sandbox": CAPABILITY_HARNESS_PROOF["sandbox_sha256"],
        "benchmark": CAPABILITY_HARNESS_PROOF["benchmark_sha256"],
    }.items():
        assert pin in notebook_text, f"kernel-side pin missing: {relpath}"


def test_build_is_deterministic_and_code_sha_is_canonical(tmp_path):
    first = builder.build(output_root=tmp_path / "a")
    second = builder.build(output_root=tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    nb = json.loads(first.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    canonical = ("\n".join(sources) + "\n").encode("utf-8")
    assert builder.compute_code_cell_sha256(first) == hashlib.sha256(canonical).hexdigest()
    assert builder.compute_code_cell_sha256(first) == builder.compute_code_cell_sha256(second)


def test_checked_in_notebook_matches_a_fresh_build(tmp_path):
    checked_in = HERE / "qwen36" / builder.NOTEBOOK_NAME
    fresh = builder.build(output_root=tmp_path)
    assert checked_in.is_file(), "run build_capability_gate.py to generate the kernel"
    assert checked_in.read_bytes() == fresh.read_bytes(), (
        "checked-in notebook is stale; re-run build_capability_gate.py"
    )
