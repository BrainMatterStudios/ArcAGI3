#!/usr/bin/env python3
"""Build the qwen36 capability-gate commit kernel (Task 4).

Produces submission/_capability_gate/qwen36/{capability-qwen36.ipynb,
kernel-metadata.json}. The kernel is a GATE, not a competition submission:
there is no TRUE_SUBMISSION split -- the commit run serves the 35B via the
mounted bundle's setup_commands.json and executes the frozen six-game panel.

Kernel flow:
1. arc-agi runtime install from the competition wheels.
2. Bundle located by its taaf-kaggle-bundle.json marker (duck-sparse pattern);
   setup_commands.json therefore comes from ahmedmobasher86/arcagi3-bundle-35b.
3. The v7 runtime is materialized: bundle src is copied to /kaggle/working and
   the committed v7_runtime/ overlay (the byte-reconstructed v7 sources the
   local E2E suite tests against) is applied on top; the three pinned files
   are hash-attested against CAPABILITY_HARNESS_PROOF BEFORE any GPU serve.
4. Bundle setup commands start the vLLM server (--max-num-seqs 512 contract).
5. run_capability_gate() writes capability_result.json to /kaggle/working and
   prints the per-game PROTOCOL lines plus PROTOCOL_TOTAL.

The notebook never raises after the serve stage: a failed gate must still
persist its evidence artifact through a successful commit.

Push (ONLY after Ahmed's explicit approval):
    kaggle kernels push -p submission/_capability_gate/qwen36
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from capability_config import CANDIDATES, CAPABILITY_HARNESS_PROOF, PANEL  # noqa: E402

KERNEL_SLUG = "ahmedmobasher86/arc-agi-3-capability-qwen36"
NOTEBOOK_NAME = "capability-qwen36.ipynb"
DATASET_SOURCES = [
    "ahmedmobasher86/arcagi3-bundle-35b",
    "driessmit1/arc3-vllm-h100-wheelhouse-v3",
    "ahmedmobasher86/arcagi3-agent",
    "cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
]
COMPETITION_SOURCES = ["arc-prize-2026-arc-agi-3"]

KERNEL_METADATA = {
    "id": KERNEL_SLUG,
    "title": "arc-agi-3-capability-qwen36",
    "code_file": NOTEBOOK_NAME,
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": DATASET_SOURCES,
    "kernel_sources": [],
    "competition_sources": COMPETITION_SOURCES,
    "machine_shape": "NvidiaRtxPro6000",
}

GATE_MODULES = ("capability_config.py", "serving_probe.py", "capability_driver.py")

# Materialized v7 runtime overlay applied over the pristine bundle src. The
# three CAPABILITY_HARNESS_PROOF-pinned files are attested at build AND in the
# kernel before serving; the rest are required imports/behavior of that runtime
# (geodesic_postpass, search_primitives, pass-diversity solver plumbing, the
# benchmark.run(minimal_diagnostics=...) signature the driver calls).
OVERLAY_RELPATHS = (
    "src/ARC3-Inference/inference/agent/prompts.py",
    "src/ARC3-Inference/inference/agent/python_tool_sandbox.py",
    "src/ARC3-Inference/inference/agent/tool_agent.py",
    "src/ARC3-Inference/inference/framework/geodesic_postpass.py",
    "src/ARC3-Inference/inference/framework/kaggle.py",
    "src/ARC3-Inference/inference/framework/run.py",
    "src/ARC3-Inference/inference/framework/solver.py",
    "src/ARC3-Inference/inference/utils/search_primitives.py",
    "src/tufa-arc-agi-framework/src/taaf/benchmark.py",
)
OVERLAY_PINS = {
    "src/ARC3-Inference/inference/agent/tool_agent.py": CAPABILITY_HARNESS_PROOF["tool_agent_sha256"],
    "src/ARC3-Inference/inference/framework/solver.py": CAPABILITY_HARNESS_PROOF["solver_sha256"],
    "src/ARC3-Inference/inference/agent/python_tool_sandbox.py": CAPABILITY_HARNESS_PROOF["sandbox_sha256"],
}
ADOPT_SRC = REPO / "submission" / "_adopt" / "taaf-src"

V7_ARTIFACTS = {
    "duck_patches.py": (
        REPO / "submission" / "_duck_patched" / "duck_patches.py",
        CAPABILITY_HARNESS_PROOF["v7_patch_sha256"],
    ),
    "patch_closure_config.py": (
        REPO / "submission" / "_ab_patch_closure" / "patch_closure_config.py",
        CAPABILITY_HARNESS_PROOF["v7_config_sha256"],
    ),
    "rig-base.ipynb": (
        REPO / "submission" / "_rig" / "base" / "rig-base.ipynb",
        CAPABILITY_HARNESS_PROOF["v7_notebook_sha256"],
    ),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_payload() -> dict:
    overlay = {}
    for relpath in OVERLAY_RELPATHS:
        committed = HERE / "v7_runtime" / relpath
        data = committed.read_bytes()
        pin = OVERLAY_PINS.get(relpath)
        if pin is not None and _sha256_bytes(data) != pin:
            raise SystemExit(f"overlay file does not match its frozen pin: {relpath}")
        adopt = ADOPT_SRC / relpath
        if adopt.exists() and adopt.read_bytes() != data:
            raise SystemExit(
                f"committed overlay drifted from the local _adopt runtime: {relpath}"
            )
        overlay[relpath] = data.decode("utf-8")
    v7 = {}
    for name, (path, pin) in V7_ARTIFACTS.items():
        data = path.read_bytes()
        if _sha256_bytes(data) != pin:
            raise SystemExit(f"v7 artifact does not match its frozen pin: {path}")
        v7[name] = data.decode("utf-8")
    gate = {name: (HERE / name).read_text(encoding="utf-8") for name in GATE_MODULES}
    return {"overlay": overlay, "v7": v7, "gate": gate}


def _encode_payload(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    blob = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    lines = [blob[index : index + 120] for index in range(0, len(blob), 120)]
    return "\n".join(f'    "{line}"' for line in lines)


def load_payload(notebook_path: Path) -> dict:
    """Decode the embedded payload from a built notebook (also used by tests)."""

    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] == "code" and "_PAYLOAD_B64 = (" in source:
            namespace: dict = {"json": json, "zlib": zlib, "base64": base64}
            exec(compile(source.split("# payload-decode-end")[0], "<payload>", "exec"), namespace)
            return namespace["PAYLOAD"]
    raise RuntimeError(f"no payload cell in {notebook_path}")


def compute_code_cell_sha256(notebook_path: Path) -> str:
    """Canonical notebook identity: newline-join code cells + trailing newline."""

    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    return _sha256_bytes(("\n".join(sources) + "\n").encode("utf-8"))


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.rstrip("\n").splitlines()],
    }


def _markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.rstrip("\n").splitlines()],
    }


def _notebook_cells(payload: dict) -> list[dict]:
    spec = CANDIDATES["qwen36"]
    pins = json.dumps(
        {
            "overlay": OVERLAY_PINS,
            "benchmark": CAPABILITY_HARNESS_PROOF["benchmark_sha256"],
            "v7": {name: pin for name, (_, pin) in V7_ARTIFACTS.items()},
        },
        indent=2,
        sort_keys=True,
    )

    cells = [
        _markdown(
            "# ARC3 capability gate -- qwen36 (Track B)\n"
            "\n"
            "Sparse-model capability gate for `cmechevalier/Qwen3.6-35B-A3B-FP8` on the\n"
            f"frozen six-game panel `{','.join(PANEL)}`. This is a GATE kernel: the commit\n"
            "run IS the test (no competition-rerun split). Evidence is written to\n"
            "`/kaggle/working/capability_result.json`; the per-game protocol-compliance\n"
            "metric prints as `PROTOCOL:` lines plus a final `PROTOCOL_TOTAL ok_rate=`."
        ),
        _code(
            "# Environment. The gate always runs: no submission-rerun gating anywhere.\n"
            "import base64\n"
            "import hashlib\n"
            "import json\n"
            "import os\n"
            "import shutil\n"
            "import subprocess\n"
            "import sys\n"
            "import sysconfig\n"
            "import time\n"
            "import zlib\n"
            "from pathlib import Path\n"
            "\n"
            "os.environ['MPLBACKEND'] = 'Agg'\n"
            "# Production duck semantics: RESET keeps the level (pinned before any arc_agi client).\n"
            "os.environ['ONLY_RESET_LEVELS'] = 'true'\n"
            "os.environ['TAAF_RUN_AS_SUBMISSION'] = '0'\n"
            "cuda_library_path = '/usr/local/nvidia/lib64'\n"
            "os.environ['LIBRARY_PATH'] = os.pathsep.join(\n"
            "    entry for entry in [cuda_library_path, *os.environ.get('LIBRARY_PATH', '').split(os.pathsep)] if entry\n"
            ")\n"
            "WORKING_DIR = Path('/kaggle/working')\n"
            "WORKING_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('capability-gate: commit run executes the full gate', flush=True)"
        ),
        _code(
            "# Install the ARC runtime from the bundled competition wheels.\n"
            "COMPETITION_DIR = next(\n"
            "    root\n"
            "    for root in (\n"
            "        Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-3'),\n"
            "        Path('/kaggle/input/arc-prize-2026-arc-agi-3'),\n"
            "    )\n"
            "    if root.exists()\n"
            ")\n"
            "subprocess.check_call(\n"
            "    [\n"
            "        sys.executable, '-m', 'pip', 'install', '--quiet', '--no-index',\n"
            "        '--no-warn-conflicts', '--disable-pip-version-check',\n"
            "        '--find-links', str(COMPETITION_DIR / 'arc_agi_3_wheels'), 'arc-agi',\n"
            "    ],\n"
            "    stdout=subprocess.DEVNULL,\n"
            ")\n"
            "print(f'capability-gate: competition dir = {COMPETITION_DIR}', flush=True)"
        ),
        _code(
            "# Locate the source bundle by its marker file (duck-sparse pattern): the\n"
            "# 35B serve command therefore comes from the mounted arcagi3-bundle-35b.\n"
            f"DATASET_SOURCES = {json.dumps(DATASET_SOURCES)}\n"
            "KERNEL_SOURCES = []\n"
            "DATASET_BUNDLE_MARKER = 'taaf-kaggle-bundle.json'\n"
            "SETUP_ENV_PATH = WORKING_DIR / 'taaf_setup_env.json'\n"
            "\n"
            "\n"
            "def _find_bundle_dir() -> Path:\n"
            "    for marker in Path('/kaggle/input').rglob(DATASET_BUNDLE_MARKER):\n"
            "        return marker.parent\n"
            "    raise RuntimeError('TAAF source bundle not found under /kaggle/input.')\n"
            "\n"
            "\n"
            "def _dataset_mount_candidates(ref: str) -> list[Path]:\n"
            "    owner, slug = ref.split('/', 1)\n"
            "    return [Path('/kaggle/input') / slug, Path('/kaggle/input/datasets') / owner / slug]\n"
            "\n"
            "\n"
            "def _first_existing(candidates: list[Path]) -> Path | None:\n"
            "    return next((c for c in candidates if c.exists()), None)\n"
            "\n"
            "\n"
            "BUNDLE_DIR = _find_bundle_dir()\n"
            "print(f'capability-gate: source bundle = {BUNDLE_DIR}', flush=True)\n"
            "\n"
            "kaggle_input_paths: dict[str, str] = {}\n"
            "for i, ref in enumerate(DATASET_SOURCES):\n"
            "    candidates = _dataset_mount_candidates(ref)\n"
            "    resolved = BUNDLE_DIR if i == 0 else _first_existing(candidates)\n"
            "    kaggle_input_paths[ref] = str(resolved or candidates[0])\n"
            "\n"
            "setup_env = {\n"
            "    'TAAF_KAGGLE_INPUT_PATHS': json.dumps(kaggle_input_paths, sort_keys=True),\n"
            "    'TAAF_KAGGLE_DATASET_SOURCES': json.dumps(DATASET_SOURCES),\n"
            "    'TAAF_KAGGLE_KERNEL_SOURCES': json.dumps(KERNEL_SOURCES),\n"
            "}\n"
            "os.environ.update(setup_env)\n"
            "os.environ['TAAF_KAGGLE_BUNDLE_DIR'] = str(BUNDLE_DIR)\n"
            "SETUP_ENV_PATH.write_text(json.dumps(setup_env, indent=2, sort_keys=True) + '\\n')\n"
            "print(f\"capability-gate: input paths = {setup_env['TAAF_KAGGLE_INPUT_PATHS']}\", flush=True)"
        ),
        _code(
            "# Embedded payload: materialized v7 runtime overlay, v7 artifacts, gate modules.\n"
            "_PAYLOAD_B64 = (\n"
            f"{_encode_payload(payload)}\n"
            ")\n"
            "PAYLOAD = json.loads(zlib.decompress(base64.b64decode(_PAYLOAD_B64)))\n"
            "# payload-decode-end\n"
            "\n"
            f"PINS = {pins}\n"
            "\n"
            "\n"
            "def _sha256_file(path: Path) -> str:\n"
            "    return hashlib.sha256(path.read_bytes()).hexdigest()\n"
            "\n"
            "\n"
            "# Materialize the byte-reconstructed v7 runtime: pristine bundle src plus the\n"
            "# attested overlay. This is the exact tree the local E2E gate suite runs.\n"
            "V7_RUNTIME_DIR = WORKING_DIR / 'v7-runtime'\n"
            "for repo in ('ARC3-Inference', 'tufa-arc-agi-framework'):\n"
            "    shutil.copytree(BUNDLE_DIR / 'src' / repo, V7_RUNTIME_DIR / 'src' / repo, dirs_exist_ok=True)\n"
            "for relpath, text in sorted(PAYLOAD['overlay'].items()):\n"
            "    target = V7_RUNTIME_DIR / relpath\n"
            "    target.parent.mkdir(parents=True, exist_ok=True)\n"
            "    target.write_text(text, encoding='utf-8')\n"
            "\n"
            "# Fail fast BEFORE the GPU serve if the runtime bytes are not the pinned ones.\n"
            "for relpath, pin in PINS['overlay'].items():\n"
            "    observed = _sha256_file(V7_RUNTIME_DIR / relpath)\n"
            "    assert observed == pin, f'runtime pin mismatch for {relpath}: {observed}'\n"
            "observed_benchmark = _sha256_file(BUNDLE_DIR / 'benchmark_initial.pkl')\n"
            "assert observed_benchmark == PINS['benchmark'], f'benchmark pin mismatch: {observed_benchmark}'\n"
            "\n"
            "# v7 artifacts consumed by the driver's harness proof.\n"
            "V7_ARTIFACT_DIR = WORKING_DIR / 'v7-artifacts'\n"
            "V7_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "for name, text in sorted(PAYLOAD['v7'].items()):\n"
            "    (V7_ARTIFACT_DIR / name).write_text(text, encoding='utf-8')\n"
            "    observed = _sha256_file(V7_ARTIFACT_DIR / name)\n"
            "    assert observed == PINS['v7'][name], f'v7 artifact pin mismatch for {name}: {observed}'\n"
            "os.environ['CAPABILITY_V7_PATCH_PATH'] = str(V7_ARTIFACT_DIR / 'duck_patches.py')\n"
            "os.environ['CAPABILITY_V7_CONFIG_PATH'] = str(V7_ARTIFACT_DIR / 'patch_closure_config.py')\n"
            "os.environ['CAPABILITY_V7_NOTEBOOK_PATH'] = str(V7_ARTIFACT_DIR / 'rig-base.ipynb')\n"
            "\n"
            "# Gate modules become importable from the working dir.\n"
            "GATE_SRC_DIR = WORKING_DIR / 'capability-gate-src'\n"
            "GATE_SRC_DIR.mkdir(parents=True, exist_ok=True)\n"
            "for name, text in sorted(PAYLOAD['gate'].items()):\n"
            "    (GATE_SRC_DIR / name).write_text(text, encoding='utf-8')\n"
            "\n"
            "\n"
            "# The materialized repos (not the pristine bundle) go on sys.path, plus a .pth\n"
            "# so sandbox child processes resolve the identical runtime.\n"
            "def _source_path_entries(root: Path) -> list:\n"
            "    entries = []\n"
            "    for repo in sorted((root / 'src').iterdir(), reverse=True):\n"
            "        for candidate in (repo / 'src', repo):\n"
            "            if candidate.is_dir():\n"
            "                entries.append(candidate)\n"
            "    return entries\n"
            "\n"
            "\n"
            "source_entries = _source_path_entries(V7_RUNTIME_DIR)\n"
            "for entry in source_entries:\n"
            "    sys.path.insert(0, str(entry))\n"
            "sys.path.insert(0, str(GATE_SRC_DIR))\n"
            "pth_path = Path(sysconfig.get_paths()['purelib']) / 'taaf_kaggle_sources.pth'\n"
            "pth_path.write_text(''.join(f'{entry}\\n' for entry in [GATE_SRC_DIR, *source_entries]))\n"
            "print(f'capability-gate: materialized v7 runtime at {V7_RUNTIME_DIR}', flush=True)"
        ),
        _code(
            "# Serve the 35B via the bundle's setup commands (vLLM wheelhouse install +\n"
            "# server start with the frozen --max-num-seqs 512 contract). Unconditional:\n"
            "# the commit run is the gate.\n"
            "def _command_env() -> dict:\n"
            "    env = os.environ.copy()\n"
            "    env['PYTHON'] = sys.executable\n"
            "    env['TAAF_KAGGLE_BUNDLE_DIR'] = str(BUNDLE_DIR)\n"
            "    env['TAAF_KAGGLE_WORKING_DIR'] = str(WORKING_DIR)\n"
            "    env['TAAF_KAGGLE_SETUP_ENV'] = str(SETUP_ENV_PATH)\n"
            "    env.update({str(k): str(v) for k, v in json.loads(SETUP_ENV_PATH.read_text()).items()})\n"
            "    return env\n"
            "\n"
            "\n"
            "os.environ['CAPABILITY_SERVE_STARTED_MONOTONIC'] = str(time.monotonic())\n"
            "env = _command_env()\n"
            "for command in json.loads((BUNDLE_DIR / 'setup_commands.json').read_text()):\n"
            "    print(f'capability-gate: setup command: {command[:200]}...', flush=True)\n"
            "    subprocess.run(command, shell=True, check=True, cwd=WORKING_DIR, env=env)\n"
            "    env = _command_env()\n"
            "    os.environ.update(env)\n"
            "\n"
            "for entry in reversed([e for e in os.environ.get('PYTHONPATH', '').split(os.pathsep) if e]):\n"
            "    if entry not in sys.path:\n"
            "        sys.path.insert(0, entry)\n"
            "print('capability-gate: serve setup complete', flush=True)"
        ),
        _code(
            "# Run the frozen six-game capability gate. Never raise past this point on a\n"
            "# gate outcome: the evidence artifact must survive the commit either way.\n"
            "os.environ.setdefault('CAPABILITY_MODEL_ROOTS', '/kaggle/input')\n"
            "environments_dir = COMPETITION_DIR / 'environment_files'\n"
            "assert environments_dir.is_dir(), f'missing offline environments: {environments_dir}'\n"
            "os.environ['ARC_ENVIRONMENTS_DIR'] = str(environments_dir)\n"
            "\n"
            "from capability_config import CANDIDATES, PANEL\n"
            "from capability_driver import run_capability_gate\n"
            "\n"
            f"assert CANDIDATES['qwen36'].served_name == {json.dumps(spec.served_name)}\n"
            "result = run_capability_gate(CANDIDATES['qwen36'], WORKING_DIR)\n"
            "\n"
            "print('capability-gate: stage =', result.get('stage'), flush=True)\n"
            "for key in ('harness_error', 'probe_error', 'driver_error'):\n"
            "    if key in result:\n"
            "        print(f'capability-gate: {key} = {result[key]}', flush=True)\n"
            "for row in result.get('rows', []):\n"
            "    print(\n"
            "        f\"capability-gate: row game={row['source_game']} levels={row['levels_completed']} \"\n"
            "        f\"state={row['state']} wallclock={row['wallclock_s']:.1f}s tokens={row['generated_tokens']}\",\n"
            "        flush=True,\n"
            "    )\n"
            "if 'protocol' in result:\n"
            "    print('capability-gate: protocol =', json.dumps(result['protocol'], sort_keys=True), flush=True)\n"
            "assert (WORKING_DIR / 'capability_result.json').is_file(), 'gate evidence was not persisted'\n"
            "print('capability-gate: evidence at /kaggle/working/capability_result.json', flush=True)"
        ),
        _code(
            "# Best-effort teardown so the commit log ends cleanly; never fails the run.\n"
            "try:\n"
            "    teardown_path = BUNDLE_DIR / 'teardown_commands.json'\n"
            "    if teardown_path.is_file():\n"
            "        for command in json.loads(teardown_path.read_text()):\n"
            "            subprocess.run(command, shell=True, check=False, cwd=WORKING_DIR, env=_command_env())\n"
            "    pid_path = WORKING_DIR / 'vllm-openai-server.pid'\n"
            "    if pid_path.is_file():\n"
            "        subprocess.run(['kill', pid_path.read_text().strip()], check=False)\n"
            "except Exception as exc:  # noqa: BLE001 -- teardown must never mask gate evidence\n"
            "    print(f'capability-gate: teardown skipped: {exc}', flush=True)\n"
            "print('capability-gate: done', flush=True)"
        ),
    ]
    return cells


def build(output_root: Path | None = None) -> Path:
    output_dir = Path(output_root) if output_root is not None else HERE / "qwen36"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = _build_payload()
    notebook = {
        "cells": _notebook_cells(payload),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    notebook_path = output_dir / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    (output_dir / "kernel-metadata.json").write_text(
        json.dumps(KERNEL_METADATA, indent=2) + "\n", encoding="utf-8"
    )
    return notebook_path


def main() -> int:
    notebook_path = build()
    reloaded = load_payload(notebook_path)
    if reloaded != _build_payload():
        raise SystemExit("CRITICAL ERROR: payload did not round-trip")
    print(f"wrote {notebook_path}")
    print(f"wrote {notebook_path.parent / 'kernel-metadata.json'}")
    print(f"panel: {','.join(PANEL)}")
    print(f"model source: {CANDIDATES['qwen36'].source}")
    print(f"served name:  {CANDIDATES['qwen36'].served_name}")
    print(f"code-cell sha256: {compute_code_cell_sha256(notebook_path)}")
    print("push (ONLY after explicit approval):")
    print(f"  kaggle kernels push -p {notebook_path.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
