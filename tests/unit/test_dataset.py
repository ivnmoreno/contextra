import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from contextra.dataset import DatasetError, load_dataset, normalize


def test_load_and_immutable(dataset_dir: Path) -> None:
    data = load_dataset(dataset_dir)
    assert data.corpus[0].id == "d1"
    assert data.questions[0].id == "q1"
    assert len(data.annotations) == 1
    before = data.fingerprint
    with pytest.raises(FrozenInstanceError):
        name = "corpus"
        setattr(data, name, ())
    exported = data.corpus[0].metadata
    exported["category"] = "changed"
    assert data.corpus[0].metadata["category"] == "parts"
    assert data.fingerprint == before


@pytest.mark.parametrize(
    "replacement",
    [
        '{"id":"d1","text":"x","surprise":1}',
        '{"id":"d1","text":""}',
        '{"id":"d1","text":"x","metadata":{"answer":"leak"}}',
        '{"id":"d1","id":"d2","text":"x"}',
        '{"id":"d1","text":"x","metadata":{"n":1e999}}',
        "",
    ],
)
def test_bad_documents(dataset_dir: Path, replacement: str) -> None:
    (dataset_dir / "documents.jsonl").write_text(replacement, encoding="utf-8")
    with pytest.raises(DatasetError, match="documents.jsonl"):
        load_dataset(dataset_dir)


@pytest.mark.parametrize("quote,answer", [(" ", "48"), ("missing", "48"), ("48 volts", "!!!")])
def test_bad_annotation(dataset_dir: Path, quote: str, answer: str) -> None:
    record = {
        "question_id": "q1",
        "answerable": True,
        "expected_answers": [answer],
        "evidence": [{"document_id": "d1", "quote": quote}],
    }
    (dataset_dir / "annotations.jsonl").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(DatasetError, match="annotations.jsonl:1"):
        load_dataset(dataset_dir)


def test_normalization() -> None:
    assert normalize(" ＫＸ-4471-B!  48 V ") == "kx-4471-b 48 v"
    assert normalize("a_b.c-d") == "a_b.c-d"


def test_path_containment(dataset_dir: Path) -> None:
    p = dataset_dir / "manifest.json"
    record = json.loads(p.read_text())
    record["files"]["documents"] = "../outside"
    p.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(DatasetError, match="manifest.json"):
        load_dataset(dataset_dir)
