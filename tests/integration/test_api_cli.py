from pathlib import Path

import pytest

from contextra import load_config, render_report, run_experiment, write_result
from contextra.config import ExperimentConfig
from contextra.jsonio import Json, as_array, as_object
from contextra.results import OutputError, load_result


def test_api_in_memory_and_persisted(tmp_path: Path) -> None:
    config = ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    result = run_experiment(config, output_dir=None)
    assert not list(tmp_path.iterdir())
    assert len(as_array(result.to_dict()["observations"])) == 24
    path = write_result(result, tmp_path)
    assert path.name == "report.md"
    assert load_result(path.with_name("result.json")).to_dict() == result.to_dict()
    with pytest.raises(OutputError):
        write_result(result, tmp_path)
    saved = run_experiment(config, output_dir=tmp_path)
    assert as_object(saved.to_dict()["run"])["status"] == "complete"
    assert "offline" in render_report(saved).lower()


def test_invalid_output_precedes_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextra.strategies import FullContext

    called = []
    monkeypatch.setattr(FullContext, "prepare", lambda *a: called.append(True))
    tmp_path.joinpath("file").write_text("existing")
    with pytest.raises(OutputError):
        run_experiment(
            ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}),
            output_dir=tmp_path / "file",
        )
    assert not called


def test_example_config_loads() -> None:
    assert load_config("examples/offline-demo/config.toml").max_output_tokens == 256


def test_retention_requires_explicit_option() -> None:
    raw: dict[str, Json] = {"dataset": {"builtin": "reference-v1"}}
    default = run_experiment(ExperimentConfig.from_dict(raw)).to_dict()
    assert all(
        "text" not in as_object(as_object(o)["delivered_context"])
        for o in as_array(default["observations"])
    )
    retained = run_experiment(
        ExperimentConfig.from_dict({**raw, "output": {"retain_delivered_context": True}})
    ).to_dict()
    assert all(
        "text" in as_object(as_object(o)["delivered_context"])
        for o in as_array(retained["observations"])
    )


def test_later_storage_error_exposes_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextra.report

    def fail(result: object) -> str:
        raise OSError("simulated storage failure")

    monkeypatch.setattr(contextra.report, "render_report", fail)
    with pytest.raises(OutputError) as caught:
        run_experiment(
            ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}),
            output_dir=tmp_path,
        )
    assert caught.value.result is not None
    assert caught.value.result.run["status"] == "complete"
    assert len(caught.value.written_paths) == 2


def test_cli_failures_and_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from contextra.cli import main
    from contextra.providers import GenerationRequest, GenerationResponse, OfflineProvider

    assert main(["run", "examples/failure-demo/config.toml", "--output-dir", str(tmp_path)]) == 0
    assert "partial" in capsys.readouterr().out
    assert main(["run", str(tmp_path / "missing.toml"), "--output-dir", str(tmp_path)]) == 2
    assert "Traceback" not in capsys.readouterr().err

    def interrupt(self: OfflineProvider, request: GenerationRequest) -> GenerationResponse:
        raise KeyboardInterrupt

    monkeypatch.setattr(OfflineProvider, "generate", interrupt)
    assert main(["run", "examples/offline-demo/config.toml", "--output-dir", str(tmp_path)]) == 130
    assert "interrupted" in capsys.readouterr().out


def test_cli_reports_late_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import contextra.report
    from contextra.cli import main

    def fail(result: object) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(contextra.report, "render_report", fail)
    assert main(["run", "examples/offline-demo/config.toml", "--output-dir", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert "storage failed" in captured.err and "partial artifact" in captured.err
    assert not captured.out
