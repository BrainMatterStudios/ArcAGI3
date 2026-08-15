#!/usr/bin/env python3
"""Quota-safe Qwen3.8 subset screen over one shared Modal vLLM server.

This is a screening tool, not a certification runner. Four isolated seven-game
arms share an aggregate concurrency of 28 and differ on exactly one sampling or
vision variable. The manifest is written before any network request.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request


REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNNER = REPO / "offkaggle/run_wave.py"
DEFAULT_RESULTS = REPO / "offkaggle/results"
QWEN38_MODEL = "Qwen/Qwen3.8-27B-FP8"
FOCUS_GAMES = ("ar25", "cd82", "sc25", "vc33", "ft09", "dc22", "tr87")
ARM_VALUES = (
    ("control", 0.6, 4),
    ("temp1", 1.0, 4),
    ("vision8", 0.6, 8),
    ("temp1_vision8", 1.0, 8),
)
MAX_AGGREGATE_CONCURRENCY = 28
MAX_INITIAL_PER_GAME_S = 3600
RESULT_FILENAME = "patch_closure_result.json"


@dataclass(frozen=True)
class LaunchSpec:
    name: str
    argv: tuple[str, ...]
    env: dict[str, str]
    output_root: Path
    games: tuple[str, ...]
    clones: int
    concurrency: int
    per_game_s: int
    seed: int
    temperature: float
    upscale: int


def validate_screen_budget(specs: list[LaunchSpec]) -> None:
    if len(specs) != 4:
        raise ValueError(f"screen requires exactly four arms, got {len(specs)}")
    aggregate = sum(spec.concurrency for spec in specs)
    if aggregate > MAX_AGGREGATE_CONCURRENCY:
        raise ValueError(
            f"aggregate concurrency {aggregate} exceeds {MAX_AGGREGATE_CONCURRENCY}")
    if len({spec.output_root for spec in specs}) != len(specs):
        raise ValueError("each arm must have a unique output root")
    for spec in specs:
        if spec.clones != len(FOCUS_GAMES) or spec.concurrency != spec.clones:
            raise ValueError(f"{spec.name}: expected seven clones at concurrency seven")
        if spec.games != FOCUS_GAMES:
            raise ValueError(f"{spec.name}: focus games drifted from the registered subset")
        if spec.per_game_s <= 0 or spec.per_game_s > MAX_INITIAL_PER_GAME_S:
            raise ValueError(
                f"{spec.name}: initial per-game time must be 1..{MAX_INITIAL_PER_GAME_S}s")
        if spec.env.get("ARC3_WAVE_SERVED_MODEL") != QWEN38_MODEL:
            raise ValueError(f"{spec.name}: served model is not exact Qwen3.8")


def build_screen_commands(
    *,
    python: Path,
    runner: Path,
    base_url: str,
    output_root: Path,
    seed: int,
    per_game_s: int = MAX_INITIAL_PER_GAME_S,
) -> list[LaunchSpec]:
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        raise ValueError(f"base URL must end in /v1, got {base_url!r}")
    if per_game_s <= 0 or per_game_s > MAX_INITIAL_PER_GAME_S:
        raise ValueError(f"initial per-game time must be 1..{MAX_INITIAL_PER_GAME_S}s")

    specs: list[LaunchSpec] = []
    games_arg = ",".join(FOCUS_GAMES)
    for name, temperature, upscale in ARM_VALUES:
        arm_out = output_root / name
        argv = (
            str(python),
            str(runner),
            "--arm", "shipped",
            "--base-url", base_url,
            "--clones", "7",
            "--concurrency", "7",
            "--per-game-s", str(per_game_s),
            "--games", games_arg,
            "--analyzer-temperature", str(temperature),
            "--analyzer-seed", str(seed),
            "--multimodal-upscale", str(upscale),
            "--out", str(arm_out),
            "--skip-preflight",
        )
        specs.append(
            LaunchSpec(
                name=name,
                argv=argv,
                env={"ARC3_WAVE_SERVED_MODEL": QWEN38_MODEL},
                output_root=arm_out,
                games=FOCUS_GAMES,
                clones=7,
                concurrency=7,
                per_game_s=per_game_s,
                seed=seed,
                temperature=temperature,
                upscale=upscale,
            )
        )
    validate_screen_budget(specs)
    return specs


def _arm_metrics(result: dict[str, Any]) -> dict[str, Any]:
    rows = list(result.get("rows") or [])
    scores = [float(row.get("score") or 0.0) for row in rows]
    levels = [int(row.get("levels_completed") or 0) for row in rows]
    actions = [int(row.get("actions_total") or 0) for row in rows]
    generated = [
        int((row.get("analyzer_tokens") or {}).get("generated") or 0) for row in rows
    ]
    return {
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
        "completed_levels": sum(levels),
        "nonzero_games": sum(score > 0 for score in scores),
        "games_l1": sum(depth >= 1 for depth in levels),
        "games_l2": sum(depth >= 2 for depth in levels),
        "actions_total": sum(actions),
        "generated_tokens": sum(generated),
        "llm_turns": int((result.get("adoption") or {}).get("llm_turns") or 0),
    }


def _per_game(result: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    return {
        str(row["source_game"]): {
            "score": float(row.get("score") or 0.0),
            "levels": int(row.get("levels_completed") or 0),
        }
        for row in result.get("rows") or []
    }


def summarize_block(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    invalid: list[str] = []
    expected_arms = {name for name, _, _ in ARM_VALUES}
    missing_arms = sorted(expected_arms - set(results))
    if missing_arms:
        invalid.append(f"missing arms: {missing_arms}")

    metrics: dict[str, dict[str, Any]] = {}
    per_game: dict[str, dict[str, dict[str, float | int]]] = {}
    expected_games = set(FOCUS_GAMES)
    for name in sorted(expected_arms & set(results)):
        result = results[name]
        if result.get("stage") != "done" or result.get("error") is not None:
            invalid.append(
                f"{name}: stage={result.get('stage')!r} error={result.get('error')!r}")
        actual_games = set(result.get("rows_by_source") or {})
        missing = sorted(expected_games - actual_games)
        extra = sorted(actual_games - expected_games)
        if missing:
            invalid.append(f"{name}: missing focus games {missing}")
        if extra:
            invalid.append(f"{name}: unexpected games {extra}")
        metrics[name] = _arm_metrics(result)
        per_game[name] = _per_game(result)

    paired: dict[str, dict[str, Any]] = {}
    control = per_game.get("control", {})
    if control:
        for name in sorted(expected_arms - {"control"}):
            candidate = per_game.get(name, {})
            common = sorted(set(control) & set(candidate))
            score_deltas = [
                float(candidate[game]["score"]) - float(control[game]["score"])
                for game in common
            ]
            level_deltas = [
                int(candidate[game]["levels"]) - int(control[game]["levels"])
                for game in common
            ]
            paired[name] = {
                "n_games": len(common),
                "mean_score_delta": (
                    sum(score_deltas) / len(score_deltas) if score_deltas else 0.0),
                "completed_levels_delta": sum(level_deltas),
                "games_better_score": sum(delta > 0 for delta in score_deltas),
                "games_worse_score": sum(delta < 0 for delta in score_deltas),
            }

    return {
        "screen_type": "seven-game-subset-not-certification",
        "valid": not invalid,
        "invalid_reasons": invalid,
        "arms": metrics,
        "paired_vs_control": paired,
    }


def manifest_for(specs: list[LaunchSpec]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "screen_type": "seven-game-subset-not-certification",
        "model": QWEN38_MODEL,
        "aggregate_concurrency": sum(spec.concurrency for spec in specs),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": [
            {
                **asdict(spec),
                "argv": list(spec.argv),
                "output_root": str(spec.output_root),
                "games": list(spec.games),
            }
            for spec in specs
        ],
    }


def write_manifest(output_root: Path, specs: list[LaunchSpec]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "screen_manifest.json"
    path.write_text(json.dumps(manifest_for(specs), indent=2) + "\n", encoding="utf-8")
    return path


def preflight_qwen38(base_url: str, token: str, timeout_s: float = 3600) -> None:
    base = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=600) as response:
                models = json.loads(response.read()).get("data", [])
            ids = [item.get("id") for item in models]
            if ids != [QWEN38_MODEL] and QWEN38_MODEL not in ids:
                raise RuntimeError(f"endpoint serves {ids}, expected {QWEN38_MODEL}")
            break
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            print(f"[screen] endpoint not ready ({exc!r}); retrying in 15s", flush=True)
            time.sleep(15)
    else:
        raise TimeoutError(f"Qwen3.8 endpoint did not become ready: {last!r}")

    payload = {
        "model": QWEN38_MODEL,
        "messages": [{
            "role": "user",
            "content": "Call the python tool exactly once with code that prints the word ok.",
        }],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{
            "type": "function",
            "function": {
                "name": "python",
                "description": "Run Python code.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }],
        "tool_choice": "required",
    }
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.loads(response.read())
    tool_calls = body["choices"][0]["message"].get("tool_calls") or []
    if len(tool_calls) != 1 or tool_calls[0].get("function", {}).get("name") != "python":
        raise RuntimeError(f"Qwen3.8 tool-call smoke failed: {tool_calls!r}")
    print("[screen] exact Qwen3.8 model and Python tool transport: OK", flush=True)


def preflight_host(spec: LaunchSpec) -> None:
    """Exercise the exact runner/interpreter before waking remote GPU compute."""
    env = os.environ.copy()
    env.update(spec.env)
    completed = subprocess.run(
        [*spec.argv, "--host-check"],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "local runner host preflight failed before GPU launch:\n"
            + completed.stdout)
    print("[screen] local runner host preflight: OK", flush=True)


def run_block(specs: list[LaunchSpec]) -> dict[str, int]:
    processes: dict[str, tuple[subprocess.Popen[str], Any]] = {}
    try:
        for spec in specs:
            spec.output_root.mkdir(parents=True, exist_ok=True)
            log_handle = (spec.output_root / "screen_runner.log").open(
                "w", encoding="utf-8")
            env = os.environ.copy()
            env.update(spec.env)
            process = subprocess.Popen(
                list(spec.argv),
                cwd=REPO,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes[spec.name] = (process, log_handle)
            print(f"[screen] launched {spec.name} pid={process.pid}", flush=True)
        statuses = {}
        for name, (process, _) in processes.items():
            statuses[name] = process.wait()
            print(f"[screen] {name} exited rc={statuses[name]}", flush=True)
        return statuses
    finally:
        failed = any(process.poll() not in (None, 0) for process, _ in processes.values())
        if failed:
            for process, _ in processes.values():
                if process.poll() is None:
                    process.terminate()
        for _, handle in processes.values():
            handle.close()


def find_arm_result(arm_root: Path) -> Path:
    matches = sorted(arm_root.glob(f"*-shipped/{RESULT_FILENAME}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one result under {arm_root}, found {matches}")
    return matches[0]


def load_results(block_root: Path) -> dict[str, dict[str, Any]]:
    results = {}
    for name, _, _ in ARM_VALUES:
        path = find_arm_result(block_root / name)
        results[name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-block", action="store_true")
    mode.add_argument("--summarize", type=Path, metavar="BLOCK_ROOT")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=38101)
    parser.add_argument("--per-game-s", type=int, default=MAX_INITIAL_PER_GAME_S)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--preflight-timeout", type=float, default=3600)
    args = parser.parse_args(argv)

    if args.summarize is not None:
        summary = summarize_block(load_results(args.summarize))
        path = args.summarize / "screen_summary.json"
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if summary["valid"] else 2

    if not args.base_url:
        parser.error("--base-url is required for --dry-run/--run-block")
    output_root = args.output_root or (
        DEFAULT_RESULTS / f"qwen38-screen-{time.strftime('%Y%m%d-%H%M%S')}")
    specs = build_screen_commands(
        python=args.python,
        runner=args.runner,
        base_url=args.base_url,
        output_root=output_root,
        seed=args.seed,
        per_game_s=args.per_game_s,
    )
    manifest_path = write_manifest(output_root, specs)
    print(f"[screen] manifest: {manifest_path}")
    if args.dry_run:
        print(json.dumps(manifest_for(specs), indent=2))
        return 0

    token = os.environ.get("ARC3_VLLM_TOKEN", "")
    if not token:
        parser.error("ARC3_VLLM_TOKEN is required for --run-block")
    preflight_host(specs[0])
    preflight_qwen38(args.base_url, token, timeout_s=args.preflight_timeout)
    statuses = run_block(specs)
    if any(status != 0 for status in statuses.values()):
        print(f"[screen] failed arm statuses: {statuses}", file=sys.stderr)
        return 2
    summary = summarize_block(load_results(output_root))
    summary_path = output_root / "screen_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
