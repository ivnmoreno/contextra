import runpy
import socket
from pathlib import Path

import pytest

from contextra import load_result
from contextra.cli import main
from contextra.jsonio import as_array, as_object

ROOT = Path(__file__).resolve().parents[2]


def test_offline_three_way_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline execution attempted network")

    monkeypatch.setattr(socket, "socket", refuse)
    args = ["run", str(ROOT / "examples/dense-offline/config.toml"), "--output-dir", str(tmp_path)]
    assert main(args) == 0
    assert main(args) == 0
    first, second = [load_result(path).to_dict() for path in tmp_path.glob("*/result.json")]
    assert first["schema"] == "contextra.result/2"
    assert first["deterministic_content_sha256"] == second["deterministic_content_sha256"]
    assert {as_object(row)["strategy_id"] for row in as_array(first["observations"])} == {
        "full_context",
        "lexical_rag",
        "dense_rag",
    }
    assert len(as_array(first["observations"])) == 60
    for report in tmp_path.glob("*/report.md"):
        text = report.read_text()
        assert "hash-bow-v1" in text and "Deterministic offline test provider" in text
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / "examples/dense_offline_demo.py"), run_name="__main__")
    script = load_result(next((tmp_path / "out").glob("*/result.json"))).to_dict()
    assert script["deterministic_content_sha256"] == first["deterministic_content_sha256"]
