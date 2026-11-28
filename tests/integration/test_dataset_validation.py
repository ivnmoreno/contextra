import json
from pathlib import Path

import pytest

from contextra.cli import main
from contextra.dataset import DatasetError, load_builtin_dataset, load_dataset
from contextra.jsonio import Json


@pytest.mark.parametrize(
    "filename,records",
    [
        ("questions.jsonl", []),
        ("questions.jsonl", [{"id": "q1", "text": "x"}, {"id": "q1", "text": "y"}]),
        ("questions.jsonl", [{"id": "q1", "text": 4}]),
        (
            "annotations.jsonl",
            [
                {
                    "question_id": "unknown",
                    "answerable": False,
                    "expected_answers": [],
                    "evidence": [],
                }
            ],
        ),
        (
            "annotations.jsonl",
            [
                {
                    "question_id": "q1",
                    "answerable": False,
                    "expected_answers": ["bad"],
                    "evidence": [],
                }
            ],
        ),
        (
            "annotations.jsonl",
            [{"question_id": "q1", "answerable": 1, "expected_answers": [], "evidence": []}],
        ),
        (
            "annotations.jsonl",
            [
                {
                    "question_id": "q1",
                    "answerable": True,
                    "expected_answers": ["48"],
                    "evidence": [{"document_id": "missing", "quote": "48"}],
                }
            ],
        ),
        ("documents.jsonl", [{"id": "d1", "text": "x"}, {"id": "d1", "text": "x"}]),
        ("documents.jsonl", [{"id": "d1", "text": "bad\ud800"}]),
    ],
)
def test_invalid_directory_records(dataset_dir: Path, filename: str, records: list[Json]) -> None:
    (dataset_dir / filename).write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    with pytest.raises(DatasetError, match=filename):
        load_dataset(dataset_dir)


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"n":NaN}',
        '{"n":Infinity}',
        '{"n":-Infinity}',
        '{"n":1e999}',
        '{"n":-1e999}',
        "[]",
    ],
)
def test_manifest_strict_boundary(dataset_dir: Path, text: str) -> None:
    (dataset_dir / "manifest.json").write_text(text, encoding="utf-8")
    with pytest.raises(DatasetError, match="manifest.json"):
        load_dataset(dataset_dir)


def test_public_cli_and_unknown_builtin(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-dataset", "--builtin", "reference-v1"]) == 0
    assert "answerable=10 unanswerable=2" in capsys.readouterr().out
    with pytest.raises(DatasetError):
        load_builtin_dataset("missing")
    assert main(["validate-dataset"]) == 2


def test_custom_filename_reference_diagnostic(dataset_dir: Path) -> None:
    old = dataset_dir / "annotations.jsonl"
    new = dataset_dir / "labels.jsonl"
    record = json.loads(old.read_text())
    record["evidence"][0]["quote"] = "missing quote"
    new.write_text(json.dumps(record), encoding="utf-8")
    manifest = dataset_dir / "manifest.json"
    raw = json.loads(manifest.read_text())
    raw["files"]["annotations"] = "labels.jsonl"
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DatasetError, match="labels.jsonl:1"):
        load_dataset(dataset_dir)
