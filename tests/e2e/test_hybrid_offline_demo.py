import runpy
import socket
from pathlib import Path

import pytest

from contextra import load_result, render_report
from contextra.cli import main
from contextra.jsonio import as_object

ROOT = Path(__file__).resolve().parents[2]


def test_hybrid_example_roundtrips_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail("offline execution opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.chdir(tmp_path)
    config = ROOT / "examples/hybrid-offline/config.toml"
    assert main(["run", str(config), "--output-dir", str(tmp_path / "cli")]) == 0
    destination = next((tmp_path / "cli").glob("*/result.json"))
    result = load_result(destination)
    assert len(result.observations) == 36
    group = as_object(as_object(result.to_dict()["aggregates"])["hybrid"])
    assert as_object(group["routing"])["route_counts"] == {
        "full_context": 5,
        "lexical_rag": 7,
        "no_decision": 0,
    }
    capsys.readouterr()
    assert main(["report", str(destination)]) == 0
    assert capsys.readouterr().out == render_report(result)
    runpy.run_path(str(ROOT / "examples/hybrid_offline_demo.py"), run_name="__main__")
    api = load_result(next((tmp_path / "out").glob("*/result.json")))
    assert (
        api.to_dict()["deterministic_content_sha256"]
        == result.to_dict()["deterministic_content_sha256"]
    )
