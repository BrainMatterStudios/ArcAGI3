from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import qwen38_dataset_gate as gate
from scripts.qwen38_dataset_gate import DatasetError, verify_dataset_rows


def complete_rows() -> list[dict[str, object]]:
    rows = [
        {"name": f"layers-{i}.safetensors", "size": 380_000_000}
        for i in range(64)
    ]
    rows.extend([
        {"name": "mtp.safetensors", "size": 477_202_224},
        {"name": "outside.safetensors", "size": 6_007_102_112},
        {"name": "model.safetensors.index.json", "size": 137_335},
        {"name": "crc32.txt", "size": 2_426},
        {"name": "config.json", "size": 51_350},
        {"name": "tokenizer.json", "size": 12_809_320},
        {"name": "tokenizer_config.json", "size": 17_928},
    ])
    return rows


def test_verify_dataset_rows_accepts_complete_public_snapshot() -> None:
    rows = complete_rows()

    report = verify_dataset_rows("owner/q38", rows, min_bytes=25_000_000_000)

    assert report.ref == "owner/q38"
    assert report.file_count == len(rows)
    assert report.total_bytes == sum(int(row["size"]) for row in rows)
    assert report.weight_file_count == 66
    assert report.manifest_present is True


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_layer", "layers-63.safetensors"),
        ("missing_outside", "outside.safetensors"),
        ("zero_weight", "layers-0.safetensors"),
        ("duplicate", "duplicate"),
        ("below_floor", "below minimum"),
    ],
)
def test_verify_dataset_rows_rejects_structural_failure(
    mutation: str, message: str
) -> None:
    rows = complete_rows()
    min_bytes = 0
    if mutation == "missing_layer":
        rows = [row for row in rows if row["name"] != "layers-63.safetensors"]
    elif mutation == "missing_outside":
        rows = [row for row in rows if row["name"] != "outside.safetensors"]
    elif mutation == "zero_weight":
        next(row for row in rows if row["name"] == "layers-0.safetensors")["size"] = 0
    elif mutation == "duplicate":
        rows.append(dict(rows[0]))
    elif mutation == "below_floor":
        min_bytes = sum(int(row["size"]) for row in rows) + 1

    with pytest.raises(DatasetError, match=message):
        verify_dataset_rows("owner/q38", rows, min_bytes=min_bytes)


def test_cli_can_gate_saved_kaggle_json_without_network(tmp_path: Path) -> None:
    rows_path = tmp_path / "rows.json"
    output_path = tmp_path / "report.json"
    rows_path.write_text(json.dumps(complete_rows()))

    assert gate.main([
        "--ref", "owner/q38",
        "--rows-json", str(rows_path),
        "--json-output", str(output_path),
        "--min-bytes", "0",
    ]) == 0

    report = json.loads(output_path.read_text())
    assert report["ref"] == "owner/q38"
    assert report["weight_file_count"] == 66
