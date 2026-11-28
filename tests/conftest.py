import json
from pathlib import Path

import pytest

from contextra.jsonio import Json


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    manifest = {
        "schema_version": 1,
        "dataset_id": "tiny",
        "version": "1.0.0",
        "title": "Tiny",
        "description": "Unit fixture",
        "license": "Apache-2.0",
        "provenance": "Original",
        "language": "en",
        "files": {
            "documents": "documents.jsonl",
            "questions": "questions.jsonl",
            "annotations": "annotations.jsonl",
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    records: dict[str, list[dict[str, Json]]] = {
        "documents": [
            {
                "id": "d1",
                "text": "KX-4471-B voltage is 48 volts.\n\nThe service code is ALPHA.",
                "metadata": {"category": "parts"},
            }
        ],
        "questions": [{"id": "q1", "text": "What is the KX-4471-B voltage?"}],
        "annotations": [
            {
                "question_id": "q1",
                "answerable": True,
                "expected_answers": ["48 volts"],
                "evidence": [{"document_id": "d1", "quote": "voltage is 48 volts"}],
            }
        ],
    }
    for name, rows in records.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
    return tmp_path
