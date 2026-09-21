"""Host-only tests for offkaggle/pack_kernel.py: the staged notebook differs from the byte copy in exactly
two cells, carries the graft verbatim, and the inserted blocks are executable Python that installs the
graft on the june_stock ToolAgent (simulated: the install block is exec'd with the notebook globals it
expects)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
sys.path.insert(0, str(HERE))
import pack_kernel as pk  # noqa: E402


def _cells(path: Path) -> list[str]:
    return ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]


def test_stage_changes_exactly_two_cells_and_attests():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "push_pack"
        att = pk.stage(out)
        src = _cells(pk.SRC_NB)
        staged = _cells(out / f"{pk.KERNEL_SLUG}.ipynb")
        assert len(src) == len(staged)
        diff = [i for i, (a, b) in enumerate(zip(src, staged)) if a != b]
        assert diff == [3, 5], diff
        assert staged[3].startswith(src[3]) and staged[5].startswith(src[5])
        assert "PACK ATTEST" in staged[5]
        meta = json.loads((out / "kernel-metadata.json").read_text())
        assert meta["id"].endswith("/" + pk.KERNEL_SLUG) and meta["code_file"] == f"{pk.KERNEL_SLUG}.ipynb"
        base = json.loads((pk.SRC_DIR / "kernel-metadata.json").read_text())
        for k in ("dataset_sources", "model_sources", "docker_image", "machine_shape"):
            assert meta[k] == base[k], k
        a2 = json.loads((out / "PACK_ATTEST.json").read_text())
        assert a2["graft_sha256"] == att["graft_sha256"] and a2["env"] == pk.PACK_ENV
        assert a2["source_code_cells_sha256"] != a2["staged_code_cells_sha256"]


def test_install_block_installs_graft_on_june_stock():
    """Run the inserted install block the way the notebook would (WORKING_DIR/SETUP_ENV_PATH/json in
    scope, the bundle on sys.path) and check the graft is live and hash-verified."""
    bundle = REPO / "scratchpad/bundles/june_stock/src/ARC3-Inference"
    sys.path.insert(0, str(bundle))
    os.environ.setdefault("LOCAL_ANALYZER_BASE_URL", "http://127.0.0.1:9/v1")
    os.environ.setdefault("LOCAL_ANALYZER_MODEL_ID", "mock")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "push_pack"
        pk.stage(out)
        staged = _cells(out / f"{pk.KERNEL_SLUG}.ipynb")
        block = staged[3][len(_cells(pk.SRC_NB)[3]):]
        working = Path(tmp) / "working"
        working.mkdir()
        setup_env = working / "taaf_setup_env.json"
        setup_env.write_text("{}")
        g = {"json": json, "WORKING_DIR": working, "SETUP_ENV_PATH": setup_env, "__name__": "nb"}
        exec(compile(block, "<pack-install-cell>", "exec"), g)  # noqa: S102 - the staged cell, on purpose
        assert g["_PACK_STATUS"] in ("pack: OK", "pack: SKIP (already applied)")
        assert json.loads(setup_env.read_text())["PACK_ENABLE"] == "1"
        assert (working / "pack" / "graft_pack.py").read_bytes() == pk.GRAFT.read_bytes()
        attest = staged[5][len(_cells(pk.SRC_NB)[5]):]
        exec(compile(attest, "<pack-attest-cell>", "exec"), {"json": json, "__name__": "nb"})  # noqa: S102
        for k in list(os.environ):
            if k.startswith("PACK_"):
                os.environ.pop(k)


def test_vllm_override_changes_only_the_profile_cell():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "push_pack"
        pk.stage(out, vllm={"TAAF_VLLM_MAX_NUM_SEQS": "5"})
        src = _cells(pk.SRC_NB)
        staged = _cells(out / f"{pk.KERNEL_SLUG}.ipynb")
        diff = [i for i, (a, b) in enumerate(zip(src, staged)) if a != b]
        assert diff == [0, 3, 5], diff
        assert '"TAAF_VLLM_MAX_NUM_SEQS": "5"' in staged[0] and '"TAAF_VLLM_MAX_NUM_SEQS": "8"' not in staged[0]
        assert "kv5-bf16-mtp3-c8-cg32-seqs5" in staged[0]
        assert '"TAAF_VLLM_KV_CACHE_MEMORY_BYTES": "5368709120"' in staged[0]


if __name__ == "__main__":
    test_stage_changes_exactly_two_cells_and_attests()
    test_install_block_installs_graft_on_june_stock()
    test_vllm_override_changes_only_the_profile_cell()
    print("pack_kernel tests OK")
