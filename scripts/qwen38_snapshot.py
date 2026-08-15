"""Integrity checks for Qwen3.8 Hugging Face snapshots."""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class SnapshotReport:
    root: str
    file_count: int
    total_bytes: int
    required_weight_files: tuple[str, ...]
    crc_checked: int
    incomplete_files: tuple[str, ...]


class SnapshotError(ValueError):
    """The snapshot cannot be trusted as a complete model source."""


def crc32_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> int:
    checksum = 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def parse_crc32(path: Path) -> dict[str, int]:
    entries: dict[str, int] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise SnapshotError(f"missing CRC32 manifest: {path.name}") from exc
    for line_number, line in enumerate(lines, start=1):
        match = re.fullmatch(r"([0-9a-fA-F]{8})  ([^/\\]+)", line)
        if match is None:
            raise SnapshotError(
                f"malformed CRC32 manifest line {line_number}: {line!r}"
            )
        checksum, name = match.groups()
        if name in entries:
            raise SnapshotError(f"duplicate CRC32 manifest entry: {name}")
        entries[name] = int(checksum, 16)
    return entries


def indexed_weight_files(root: Path) -> tuple[str, ...]:
    path = root / "model.safetensors.index.json"
    try:
        data = json.loads(path.read_text())
        values = data["weight_map"].values()
    except (OSError, json.JSONDecodeError, KeyError, AttributeError) as exc:
        raise SnapshotError(f"invalid model index: {path.name}") from exc
    names = tuple(sorted(set(values)))
    if not names or not all(isinstance(name, str) and Path(name).name == name for name in names):
        raise SnapshotError(f"invalid weight target in {path.name}")
    return names


def official_weight_files() -> tuple[str, ...]:
    return tuple(f"layers-{i}.safetensors" for i in range(64)) + (
        "mtp.safetensors",
        "outside.safetensors",
    )


def verify_snapshot(
    root: Path,
    *,
    required_weight_files: Sequence[str] | None = None,
    min_bytes: int = 25_000_000_000,
) -> SnapshotReport:
    root = root.resolve()
    if not root.is_dir():
        raise SnapshotError(f"snapshot root is not a directory: {root}")
    required = tuple(required_weight_files or official_weight_files())
    incomplete = tuple(
        sorted(
            str(path.relative_to(root))
            for path in root.rglob("*")
            if path.is_file() and path.name.endswith(".incomplete")
        )
    )
    if incomplete:
        raise SnapshotError(f"incomplete download files remain: {', '.join(incomplete)}")

    index_targets = indexed_weight_files(root)
    required_configs = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    )
    expected_files = tuple(dict.fromkeys((*required, *index_targets, *required_configs)))
    missing = tuple(name for name in expected_files if not (root / name).is_file())
    if missing:
        raise SnapshotError(f"missing required snapshot files: {', '.join(missing)}")

    manifest = parse_crc32(root / "crc32.txt")
    missing_crc = tuple(name for name in expected_files if name not in manifest)
    if missing_crc:
        raise SnapshotError(
            f"required files missing CRC32 entries: {', '.join(missing_crc)}"
        )
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file():
            raise SnapshotError(f"CRC32 manifest references missing file: {name}")
        actual = crc32_file(path)
        if actual != expected:
            raise SnapshotError(
                f"CRC32 mismatch for {name}: expected {expected:08x}, got {actual:08x}"
            )
    files = tuple(
        path
        for path in root.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(root).parts
    )
    total_bytes = sum(path.stat().st_size for path in files)
    if total_bytes < min_bytes:
        raise SnapshotError(
            f"snapshot byte total {total_bytes} is below minimum {min_bytes}"
        )
    return SnapshotReport(
        root=str(root),
        file_count=len(files),
        total_bytes=total_bytes,
        required_weight_files=required,
        crc_checked=len(manifest),
        incomplete_files=incomplete,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--min-bytes", type=int, default=25_000_000_000)
    parser.add_argument(
        "--required-weight-file",
        action="append",
        dest="required_weight_files",
        help="override the official shard set; repeat once per required file",
    )
    args = parser.parse_args(argv)
    try:
        report = verify_snapshot(
            args.root,
            required_weight_files=args.required_weight_files,
            min_bytes=args.min_bytes,
        )
    except SnapshotError as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
