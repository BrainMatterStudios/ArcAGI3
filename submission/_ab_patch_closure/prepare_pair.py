#!/usr/bin/env python3
"""Preregister a randomized patch-closure pair and regenerate both notebooks."""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from typing import Any, Callable, MutableSequence, Protocol, Sequence

from build_patch_closure import OUTPUT_ROOT, build_arm
from patch_closure_config import ARM_ENV, ARM_HYPOTHESIS, HYPOTHESIS
from patch_closure_identity import DEFAULT_PAIR_MANIFEST, current_commit, expected_shared_identity
from patch_closure_identity import assert_tracked_inputs_match_commit


class ShuffleRng(Protocol):
    def shuffle(self, values: MutableSequence[str]) -> None: ...


def prepare_pair(
    *,
    output_root: Path = OUTPUT_ROOT,
    manifest_path: Path = DEFAULT_PAIR_MANIFEST,
    rng: ShuffleRng | None = None,
    pair_id_factory: Callable[[], str] | None = None,
    _implementation_commit: str | None = None,
) -> dict[str, Any]:
    """Create one local preregistration and bind both generated artifacts to it.

    The injectable RNG and ID factory exist for tests only. The CLI always uses
    ``SystemRandom`` and ``secrets.token_hex``.
    """
    randomizer = rng if rng is not None else secrets.SystemRandom()
    make_id = pair_id_factory if pair_id_factory is not None else lambda: secrets.token_hex(16)
    order = ["base", "candidate"]
    randomizer.shuffle(order)
    commit = _implementation_commit or current_commit()
    assert_tracked_inputs_match_commit(commit)
    manifest = {
        "schema_version": 1,
        "pair_id": f"patch-closure-{make_id()}",
        "hypothesis": HYPOTHESIS,
        "execution_order": order,
        "positions": {arm: order.index(arm) + 1 for arm in order},
        "shared_identity": expected_shared_identity(commit),
        "arms": {
            arm: {
                "hypothesis": ARM_HYPOTHESIS[arm],
                "expected_environment": dict(ARM_ENV[arm]),
            }
            for arm in ("base", "candidate")
        },
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(manifest, sort_keys=True))
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    artifacts = {
        arm: build_arm(arm, output_root=Path(output_root), pair_manifest=manifest)
        for arm in ("base", "candidate")
    }
    return {"manifest": manifest, "artifacts": artifacts}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_PAIR_MANIFEST)
    args = parser.parse_args(argv)
    prepared = prepare_pair(output_root=args.output_root, manifest_path=args.manifest)
    manifest = prepared["manifest"]
    print(f"pair_id={manifest['pair_id']}")
    print("randomized execution order:")
    for arm in manifest["execution_order"]:
        print(
            f"  {manifest['positions'][arm]}. {arm}: "
            f"kaggle kernels push -p {Path(args.output_root) / arm} "
            "--accelerator NvidiaRtxPro6000"
        )
    print("Do not execute either push without Ahmed's explicit approval.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
