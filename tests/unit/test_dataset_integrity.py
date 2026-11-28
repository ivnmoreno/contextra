import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from contextra.dataset import Corpus, DatasetError, load_dataset


def test_identity_changes_with_content_and_order(dataset_dir: Path) -> None:
    data = load_dataset(dataset_dir)
    changed_annotation = replace(data.annotations[0], expected_answers=("different",))
    assert replace(data, annotations=(changed_annotation,)).fingerprint != data.fingerprint
    assert (
        replace(data, questions=(replace(data.questions[0], text="changed"),)).fingerprint
        != data.fingerprint
    )
    added = replace(data.corpus[0], id="extra")
    assert (
        replace(data, corpus=(data.corpus[0], added)).fingerprint
        != replace(data, corpus=(added, data.corpus[0])).fingerprint
    )
    manifest = dataset_dir / "manifest.json"
    record = json.loads(manifest.read_text())
    record["title"] = "Editorial change"
    manifest.write_text(json.dumps(record, indent=4), encoding="utf-8")
    assert load_dataset(dataset_dir).fingerprint == data.fingerprint


@pytest.mark.parametrize("target", ["documents.jsonl", "manifest.json"])
def test_symlink_escape_rejected(dataset_dir: Path, target: str) -> None:
    outside = dataset_dir.parent / (dataset_dir.name + ".outside")
    source = dataset_dir / target
    outside.write_bytes(source.read_bytes())
    source.unlink()
    source.symlink_to(outside)
    with pytest.raises(DatasetError, match="escape"):
        load_dataset(dataset_dir)


def test_whitespace_json_and_defensive_collections(dataset_dir: Path) -> None:
    original = load_dataset(dataset_dir)
    for name in ("documents", "questions", "annotations"):
        path = dataset_dir / (name + ".jsonl")
        raw = json.loads(path.read_text())
        path.write_text(json.dumps(raw, separators=(", ", ": ")), encoding="utf-8")
    assert load_dataset(dataset_dir).fingerprint == original.fingerprint
    corpus = list(original.corpus)
    copied = replace(original, corpus=cast(Corpus, corpus))  # Exercise an untyped caller.
    corpus.clear()
    assert len(copied.corpus) == 1


def test_optional_record_members_preserved_in_content_identity(dataset_dir: Path) -> None:
    path = dataset_dir / "documents.jsonl"
    raw = json.loads(path.read_text())
    raw.pop("metadata")
    path.write_text(json.dumps(raw), encoding="utf-8")
    without = load_dataset(dataset_dir).fingerprint
    raw["metadata"] = {}
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_dataset(dataset_dir).fingerprint != without
