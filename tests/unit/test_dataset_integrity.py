import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from contextra.dataset import Corpus, DatasetError, _read_bounded_dataset, load_dataset
from contextra.jsonio import ContextraError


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


@pytest.mark.parametrize("filename", ["manifest.json", "documents.jsonl"])
@pytest.mark.parametrize("bounded", [False, True])
def test_dataset_read_rejects_fifo_without_blocking(
    dataset_dir: Path, filename: str, bounded: bool
) -> None:
    target = dataset_dir / filename
    target.unlink()
    os.mkfifo(target)
    reader = "_read_bounded_dataset" if bounded else "load_dataset"
    code = (
        f"from contextra.dataset import {reader}\n"
        "from contextra.jsonio import ContextraError\n"
        "import sys\n"
        f"try: {reader}(sys.argv[1])\n"
        "except ContextraError: pass\n"
        "else: sys.exit(1)\n"
    )
    subprocess.run([sys.executable, "-c", code, str(dataset_dir)], check=True, timeout=5)


@pytest.mark.parametrize("bounded", [False, True])
def test_contained_legacy_symlink_resolves_to_regular_input(
    dataset_dir: Path, bounded: bool
) -> None:
    reader = _read_bounded_dataset if bounded else load_dataset
    expected = reader(dataset_dir).fingerprint
    nested = dataset_dir / "records"
    nested.mkdir()
    for name in ("manifest.json", "documents.jsonl"):
        original = dataset_dir / name
        original.rename(nested / name)
        original.symlink_to(Path("records") / name)
    assert reader(dataset_dir).fingerprint == expected


@pytest.mark.parametrize("bounded", [False, True])
def test_dataset_open_rejects_symlink_substituted_after_resolution(
    dataset_dir: Path, monkeypatch: pytest.MonkeyPatch, bounded: bool
) -> None:
    file = dataset_dir / "documents.jsonl"
    outside = dataset_dir.parent / "outside.jsonl"
    outside.write_bytes(file.read_bytes())
    original_open = os.open
    substituted = False

    def swap_at_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal substituted
        if path == file.name and dir_fd is not None and not substituted:
            file.unlink()
            file.symlink_to(outside)
            substituted = True
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", swap_at_open)
    reader = _read_bounded_dataset if bounded else load_dataset
    with pytest.raises(ContextraError, match="cannot read input"):
        reader(dataset_dir)
    assert substituted
