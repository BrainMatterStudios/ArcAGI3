from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import pytest

from scripts.qwen38_snapshot import SnapshotError, main, verify_snapshot


TEST_WEIGHTS = (
    "layers-0.safetensors",
    "layers-1.safetensors",
    "mtp.safetensors",
    "outside.safetensors",
)


def write_snapshot(root: Path) -> dict[str, bytes]:
    files = {
        "layers-0.safetensors": b"layer zero",
        "layers-1.safetensors": b"layer one",
        "mtp.safetensors": b"mtp",
        "outside.safetensors": b"outside",
        "config.json": b"{}",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
    }
    for name, payload in files.items():
        (root / name).write_bytes(payload)

    index = {
        "metadata": {},
        "weight_map": {f"tensor.{i}": name for i, name in enumerate(TEST_WEIGHTS)},
    }
    index_bytes = (json.dumps(index, sort_keys=True) + "\n").encode()
    (root / "model.safetensors.index.json").write_bytes(index_bytes)
    files["model.safetensors.index.json"] = index_bytes

    manifest = "".join(
        f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}  {name}\n"
        for name, payload in sorted(files.items())
    )
    (root / "crc32.txt").write_text(manifest)
    return files


def remove_manifest_entry(root: Path, name: str) -> None:
    lines = (root / "crc32.txt").read_text().splitlines()
    kept = [line for line in lines if not line.endswith(f"  {name}")]
    (root / "crc32.txt").write_text("\n".join(kept) + "\n")


def test_verify_snapshot_accepts_complete_fixture(tmp_path: Path) -> None:
    files = write_snapshot(tmp_path)

    report = verify_snapshot(
        tmp_path,
        required_weight_files=TEST_WEIGHTS,
        min_bytes=0,
    )

    assert report.file_count == len(files) + 1  # plus crc32.txt
    assert report.crc_checked == len(files)
    assert report.incomplete_files == ()
    assert report.required_weight_files == TEST_WEIGHTS


def test_verify_snapshot_rejects_missing_index_target(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    (tmp_path / "layers-1.safetensors").unlink()
    remove_manifest_entry(tmp_path, "layers-1.safetensors")

    with pytest.raises(SnapshotError, match="layers-1.safetensors"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_rejects_missing_required_config(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    (tmp_path / "tokenizer.json").unlink()
    remove_manifest_entry(tmp_path, "tokenizer.json")

    with pytest.raises(SnapshotError, match="tokenizer.json"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_rejects_incomplete_download_marker(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    cache = tmp_path / ".cache/huggingface/download"
    cache.mkdir(parents=True)
    (cache / "outside.safetensors.incomplete").write_bytes(b"partial")

    with pytest.raises(SnapshotError, match=re.escape("outside.safetensors.incomplete")):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_rejects_crc_mismatch(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    (tmp_path / "layers-0.safetensors").write_bytes(b"corrupted")

    with pytest.raises(SnapshotError, match="CRC32 mismatch.*layers-0.safetensors"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_rejects_malformed_manifest(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    (tmp_path / "crc32.txt").write_text("not-a-checksum config.json\n")

    with pytest.raises(SnapshotError, match="malformed CRC32 manifest"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_requires_crc_for_every_indexed_weight(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    remove_manifest_entry(tmp_path, "outside.safetensors")

    with pytest.raises(SnapshotError, match="CRC32.*outside.safetensors"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=0)


def test_verify_snapshot_rejects_total_below_floor(tmp_path: Path) -> None:
    write_snapshot(tmp_path)
    total = sum(path.stat().st_size for path in tmp_path.iterdir())

    with pytest.raises(SnapshotError, match="below minimum"):
        verify_snapshot(tmp_path, required_weight_files=TEST_WEIGHTS, min_bytes=total + 1)


def test_cli_emits_json_for_an_explicit_weight_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_snapshot(tmp_path)
    argv = [str(tmp_path), "--min-bytes", "0"]
    for name in TEST_WEIGHTS:
        argv.extend(("--required-weight-file", name))

    assert main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["required_weight_files"] == list(TEST_WEIGHTS)
    assert payload["crc_checked"] == 8
