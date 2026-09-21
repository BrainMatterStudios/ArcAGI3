#!/usr/bin/env python3
"""pack_kernel.py -- stage the mechanical harness pack as a Kaggle kernel (2026-09-20).

Takes the attested byte copy of the flown kernel (submission/_keith_copy/push/arc3-keith-copy.ipynb)
and produces submission/_keith_copy/push_pack/ with exactly THREE changes, mirroring the yield900
variant's shape (one env/install block appended to the setup cell, one attestation block appended to
the settings cell) plus the graft source carried inside the notebook:

  1. cell 3 (after the setup commands ran and the bundle's src is on sys.path): write
     submission/_throughput_v1/graft_pack.py verbatim into /kaggle/working/pack/graft_pack.py, set the
     PACK_* env (persisted to taaf_setup_env.json like the yield900 knob), import it and install() --
     the import-time ToolAgent class is patched BEFORE cell 4 unpickles the benchmark.
  2. cell 5 (settings): assert the graft is installed on the imported ToolAgent (fail before any game).
  3. kernel-metadata.json: id/title/code_file renamed; datasets, model, docker, machine unchanged.

Nothing in the bundle datasets changes; the agent bytes stay keith's. PACK_ATTEST.json records the source
notebook's code-cell hash, the graft file's sha256, the inserted blocks' sha256 and the env.

Usage:
  python3 offkaggle/pack_kernel.py                      # stage (writes push_pack/, never pushes)
  # then, with Ahmed's go:  kaggle kernels push -p submission/_keith_copy/push_pack
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC_DIR = REPO / "submission/_keith_copy/push"
SRC_NB = SRC_DIR / "arc3-keith-copy.ipynb"
GRAFT = REPO / "submission/_throughput_v1/graft_pack.py"
DEFAULT_OUT = REPO / "submission/_keith_copy/push_pack"
KERNEL_SLUG = "arc3-keith-pack"   # v2 pushes as version 2 of the same kernel

PACK_ENV = {"PACK_ENABLE": "1", "PACK_PERSIST": "1", "PACK_KEEP_NOTES": "1", "PACK_REENTRY": "1",
            "PACK_IMAGE_NEWEST": "1", "PACK_DEDUPE": "1", "PACK_RESET": "1", "PACK_RESET_MIN_TURNS": "8",
            "PACK_RESET_MAX_PER_LEVEL": "3", "PACK_CALIBRATE": "0",
            # v2 (2026-09-21): the diet under a 24k window — v1 under 32k just refilled the window (23.8k prompt tokens)
            "LOCAL_ANALYZER_CONTEXT_WINDOW": "24576"}

SETUP_ANCHOR = "        sys.path.insert(0, entry)"
SETTINGS_ANCHOR = "    flush=True,\n)\n"

INSTALL_BLOCK = '''

# ===================== PACK (offkaggle/pack_kernel.py, {stamp}) =====================
# Mechanical harness pack, installed IN MEMORY on the stock ToolAgent (the bundle bytes are untouched):
# persistent per-game python interpreter, world model kept across game_over, cheap yield re-entry,
# image only on the newest turn, static prompt block deduped into the system prompt, model-chosen RESET
# gated on deaths / turns-on-level. Source carried verbatim in this cell (sha256 {graft_sha}).
# Must run BEFORE the benchmark is unpickled (next cell imports the harness classes).
import base64 as _b64, importlib as _il, os as _os, sys as _sys
_PACK_ENV = {env!r}
for _k, _v in _PACK_ENV.items():
    _os.environ[_k] = _v
_se = json.loads(SETUP_ENV_PATH.read_text()); _se.update(_PACK_ENV)
SETUP_ENV_PATH.write_text(json.dumps(_se, indent=2, sort_keys=True) + "\\n")
_PACK_DIR = WORKING_DIR / "pack"; _PACK_DIR.mkdir(parents=True, exist_ok=True)
_PACK_SRC = _b64.b64decode("{graft_b64}").decode("utf-8")
(_PACK_DIR / "graft_pack.py").write_text(_PACK_SRC, encoding="utf-8")
import hashlib as _hl
assert _hl.sha256(_PACK_SRC.encode("utf-8")).hexdigest() == "{graft_sha}", "graft source hash mismatch"
if str(_PACK_DIR) not in _sys.path:
    _sys.path.insert(0, str(_PACK_DIR))
import graft_pack as _gp
_PACK_STATUS = _gp.install()
print(f"PACK install: {{_PACK_STATUS}} env={{json.dumps(_PACK_ENV, sort_keys=True)}}", flush=True)
assert _PACK_STATUS == "pack: OK", _PACK_STATUS
'''

ATTEST_BLOCK = '''

# PACK attestation: the graft must be live on the imported ToolAgent, else abort before any game.
import os as _os
import inference.agent.tool_agent as _ta
assert getattr(_ta.ToolAgent.analyze, "_pack_stock", None) is not None, "graft_pack is not installed on ToolAgent.analyze"
assert getattr(_ta.run_sandboxed_python, "_pack_stock", None) is not None, "graft_pack did not rebind run_sandboxed_python"
import graft_pack as _gp
_want_ctx = int(_os.environ.get("LOCAL_ANALYZER_CONTEXT_WINDOW", "32768"))
assert int(_ta._LOCAL_ANALYZER_CONTEXT_WINDOW) == _want_ctx, (_ta._LOCAL_ANALYZER_CONTEXT_WINDOW, _want_ctx)
print(f"PACK ATTEST installed={_gp.status()['installed']} context_window={_ta._LOCAL_ANALYZER_CONTEXT_WINDOW} flags={json.dumps(_gp.status()['flags'], sort_keys=True)}", flush=True)
'''


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_cells_sha256(nb: dict) -> str:
    return _sha("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code").encode("utf-8"))


def _cell_src(cell: dict) -> str:
    return "".join(cell["source"])


def _set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    cell["source"] = lines
    cell["outputs"] = []
    cell["execution_count"] = None


def stage(out_dir: Path = DEFAULT_OUT, *, slug: str = KERNEL_SLUG, env: dict | None = None,
          vllm: dict | None = None) -> dict:
    env = dict(env or PACK_ENV)
    vllm = dict(vllm or {})
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    if vllm:
        profile_cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and "PUBLIC25_VLLM_PROFILE_ENV = {" in _cell_src(c))
        psrc = _cell_src(profile_cell)
        for k, v in vllm.items():
            import re as _re
            pat = _re.compile(r'("%s": ")[^"]*(")' % _re.escape(k))
            assert len(pat.findall(psrc)) == 1, f"vllm key {k} not found exactly once in the profile cell"
            psrc = pat.sub(lambda m: m.group(1) + str(v) + m.group(2), psrc)
        name_old = "PUBLIC25_VLLM_PROFILE_NAME = 'kv5-bf16-mtp3-c8-cg32'"
        assert name_old in psrc
        psrc = psrc.replace(name_old, "PUBLIC25_VLLM_PROFILE_NAME = 'kv5-bf16-mtp3-c8-cg32-seqs%s'  # PACK v3 (offkaggle/pack_kernel.py --vllm)" % vllm.get("TAAF_VLLM_MAX_NUM_SEQS", "x"))
        _set_src(profile_cell, psrc)
    graft_bytes = GRAFT.read_bytes()
    graft_sha = _sha(graft_bytes)
    import base64
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    install_block = INSTALL_BLOCK.format(stamp=stamp, graft_sha=graft_sha, env=env,
                                         graft_b64=base64.b64encode(graft_bytes).decode("ascii"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    setup_cell = next(c for c in code if SETUP_ANCHOR in _cell_src(c) and "setup_commands.json" in _cell_src(c))
    settings_cell = next(c for c in code if "PUBLIC25_SETTINGS" in _cell_src(c))
    src = _cell_src(setup_cell)
    assert src.count(SETUP_ANCHOR) == 1 and src.rstrip().endswith(SETUP_ANCHOR), "setup cell anchor not unique / not last"
    assert "PACK (offkaggle/pack_kernel.py" not in src, "already staged"
    _set_src(setup_cell, src + install_block)
    ssrc = _cell_src(settings_cell)
    assert ssrc.rstrip().endswith(")"), "settings cell shape changed"
    _set_src(settings_cell, ssrc + ATTEST_BLOCK)

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_name = f"{slug}.ipynb"
    (out_dir / nb_name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    owner = meta["id"].split("/", 1)[0]
    meta["id"] = f"{owner}/{slug}"
    meta["title"] = slug
    meta["code_file"] = nb_name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    attest = {
        "staged_utc": stamp,
        "source_notebook": str(SRC_NB.relative_to(REPO)),
        "source_code_cells_sha256": code_cells_sha256(json.loads(SRC_NB.read_text(encoding="utf-8"))),
        "staged_code_cells_sha256": code_cells_sha256(nb),
        "graft_file": str(GRAFT.relative_to(REPO)),
        "graft_sha256": graft_sha,
        "install_block_sha256": _sha(install_block.encode("utf-8")),
        "attest_block_sha256": _sha(ATTEST_BLOCK.encode("utf-8")),
        "env": env,
        "vllm_profile_overrides": vllm,
        "kernel": meta["id"],
        "sources": {"datasets": meta["dataset_sources"], "models": meta.get("model_sources"),
                    "docker": meta.get("docker_image"), "machine": meta.get("machine_shape")},
        "changes": ["setup cell += PACK install block", "settings cell += PACK attest block",
                    "kernel-metadata id/title/code_file"],
    }
    (out_dir / "PACK_ATTEST.json").write_text(json.dumps(attest, indent=1) + "\n", encoding="utf-8")
    return attest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--slug", default=KERNEL_SLUG)
    p.add_argument("--knob", action="append", default=None, metavar="KEY=VALUE", help="override a PACK_* flag")
    p.add_argument("--vllm", action="append", default=None, metavar="KEY=VALUE", help="override a TAAF_VLLM_* profile value in the notebook's profile cell")
    a = p.parse_args()
    env = dict(PACK_ENV)
    for kv in a.knob or []:
        k, v = kv.split("=", 1)
        assert k.startswith("PACK_") or k.startswith("LOCAL_ANALYZER_"), k
        env[k] = v
    vllm = {}
    for kv in a.vllm or []:
        k, v = kv.split("=", 1)
        assert k.startswith("TAAF_VLLM_"), k
        vllm[k] = v
    att = stage(a.out, slug=a.slug, env=env, vllm=vllm)
    print(json.dumps(att, indent=1))
    print(f"\nstaged -> {a.out}  (NOT pushed; with Ahmed's go: kaggle kernels push -p {a.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
