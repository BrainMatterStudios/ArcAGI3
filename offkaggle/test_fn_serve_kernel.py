import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fn_serve_kernel as K  # noqa: E402


def test_bundle_patch_is_consistent(tmp_path):
    if not K.KEITH_BUNDLE_DEFAULT.is_dir():
        import pytest; pytest.skip("keith bundle not downloaded")
    out = tmp_path / "bundle"
    K.stage_bundle(K.KEITH_BUNDLE_DEFAULT, out, manifest_sha="ab" * 32, total_bytes=123456, derived={"x": 1})
    src = (out / "serving_setup.py").read_text()
    ast.parse(src)                                                    # still valid python
    assert re.search(r'^MODEL_MANIFEST_SHA256 = "' + "ab" * 32 + '"$', src, re.M)
    assert re.search(r"^MODEL_TOTAL_BYTES = 123456$", src, re.M)
    assert re.search(r'^MODEL_KAGGLE_PATH = Path\("/kaggle/working/model_tuned"\)', src, re.M)
    assert src.count("MODEL_KAGGLE_PATH = ") == 1 and "pytorch/radixark-modelopt-fp4/1\"\n)" not in src
    ident = json.loads((out / "SOURCE_IDENTITY.json").read_text())
    assert ident["serving_setup_sha256"] == K.sha256_file(out / "serving_setup.py")   # what source_identity() checks
    assert ident["model_manifest_sha256"] == "ab" * 32 == ident["model"]["manifest_sha256"]
    assert ident["model"]["hf_repo"] == "RadixArk/Qwen3.8-Flash-Next-NVFP4"          # identity check keeps the base provenance
    assert ident["derived"]["x"] == 1
    # everything else byte-identical to keith's bundle
    for p in K.KEITH_BUNDLE_DEFAULT.rglob("*"):
        rel = p.relative_to(K.KEITH_BUNDLE_DEFAULT)
        if p.is_file() and rel.name not in ("serving_setup.py", "SOURCE_IDENTITY.json") and "__pycache__" not in str(rel):
            assert (out / rel).read_bytes() == p.read_bytes(), rel


def test_kernel_cell_inserted_before_setup_commands(tmp_path):
    out = tmp_path / "push"
    info = K.stage_kernel(out, manifest_sha="cd" * 32, bundle_ref="o/b")
    nb = json.loads((out / f"{K.SLUG}.ipynb").read_text())
    src = json.loads(K.SRC_NB.read_text())
    assert len(nb["cells"]) == len(src["cells"]) + 1
    i = info["inserted_before_code_cell"]
    assert "TUNED_MODEL" in "".join(nb["cells"][i]["source"]) and "setup_commands.json" in "".join(nb["cells"][i + 1]["source"])
    ast.parse("".join(nb["cells"][i]["source"]))
    others = [c for j, c in enumerate(nb["cells"]) if j != i]
    assert [c["source"] for c in others] == [c["source"] for c in src["cells"]]
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"][0] == "o/b" and meta["kernel_sources"] == [K.MERGE_KERNEL] and meta["enable_internet"] is False
    assert meta["competition_sources"] == ["arc-prize-2026-arc-agi-3"] and meta["machine_shape"] == "NvidiaRtxPro6000"
