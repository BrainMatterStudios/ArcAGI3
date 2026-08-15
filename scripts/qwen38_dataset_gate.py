"""Read-only structural gate for a Kaggle Qwen3.8 snapshot dataset."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetReport:
    ref: str
    file_count: int
    total_bytes: int
    weight_file_count: int
    weight_files: tuple[str, ...]
    manifest_present: bool


def required_weight_files() -> tuple[str, ...]:
    return tuple(f"layers-{i}.safetensors" for i in range(64)) + (
        "mtp.safetensors",
        "outside.safetensors",
    )


def verify_dataset_rows(
    ref: str,
    rows: Sequence[dict[str, object]],
    *,
    min_bytes: int = 25_000_000_000,
) -> DatasetReport:
    by_name: dict[str, int] = {}
    for index, row in enumerate(rows):
        name = row.get("name")
        size = row.get("size")
        if not isinstance(name, str) or not name or not isinstance(size, int) or size < 0:
            raise DatasetError(f"invalid Kaggle file row at index {index}: {row!r}")
        if name in by_name:
            raise DatasetError(f"duplicate Kaggle dataset filename: {name}")
        by_name[name] = size

    weights = required_weight_files()
    required = (*weights, "model.safetensors.index.json", "crc32.txt", "config.json",
                "tokenizer.json", "tokenizer_config.json")
    missing = tuple(name for name in required if name not in by_name)
    if missing:
        raise DatasetError(f"missing required Kaggle dataset files: {', '.join(missing)}")
    empty_weights = tuple(name for name in weights if by_name[name] <= 0)
    if empty_weights:
        raise DatasetError(f"required weight files have zero bytes: {', '.join(empty_weights)}")
    total_bytes = sum(by_name.values())
    if total_bytes < min_bytes:
        raise DatasetError(
            f"dataset byte total {total_bytes} is below minimum {min_bytes}"
        )
    return DatasetReport(
        ref=ref,
        file_count=len(by_name),
        total_bytes=total_bytes,
        weight_file_count=len(weights),
        weight_files=weights,
        manifest_present="crc32.txt" in by_name,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--rows-json", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--min-bytes", type=int, default=25_000_000_000)
    args = parser.parse_args(argv)
    try:
        if args.rows_json:
            rows = json.loads(args.rows_json.read_text())
        else:
            proc = subprocess.run(
                [
                    "python3", "-m", "kaggle", "datasets", "files", args.ref,
                    "--page-size", "200", "--format", "json",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=180,
            )
            rows = json.loads(proc.stdout)
        if not isinstance(rows, list):
            raise DatasetError("Kaggle file response is not a JSON list")
        report = verify_dataset_rows(args.ref, rows, min_bytes=args.min_bytes)
    except (DatasetError, OSError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    payload = json.dumps(asdict(report), indent=2, sort_keys=True) + "\n"
    if args.json_output:
        args.json_output.write_text(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
