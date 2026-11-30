from pathlib import Path

import pytest

from contextra import load_result, render_report, run_experiment
from contextra.config import make_strategies
from contextra.jsonio import as_array, as_object
from contextra.providers import GenerationResponse, Usage
from contextra.results import OutputError, aggregate_v3, deterministic_fingerprint
from contextra.strategies import HybridRAG
from tests.helpers import RecordingProvider, config, hybrid_config

FIXTURES = Path(__file__).parents[1] / "fixtures" / "results"


@pytest.mark.parametrize("name", ["m1-offline-v1", "m2-offline-v2"])
def test_historical_report_matches_pinned_bytes(name: str) -> None:
    path = FIXTURES / (name + ".json")
    report_path = FIXTURES / (name + "-report.md")
    original, expected = path.read_bytes(), report_path.read_bytes()
    loaded = load_result(path)
    assert render_report(loaded).encode("utf-8") == expected
    assert path.read_bytes() == original and report_path.read_bytes() == expected


def test_v3_fingerprints_separate_provenance_from_timing(tmp_path: Path) -> None:
    settings = hybrid_config()
    first = run_experiment(settings, output_dir=tmp_path)
    second = run_experiment(settings)
    assert first.to_dict()["schema"] == "contextra.result/3"
    assert run_experiment(config()).to_dict()["schema"] == "contextra.result/2"
    assert first.run["run_id"] != second.run["run_id"]
    data = first.to_dict()
    fp = data["deterministic_content_sha256"]
    assert fp == second.to_dict()["deterministic_content_sha256"]
    group = as_object(as_object(data["aggregates"])["hybrid"])
    as_object(as_object(group["routing_timings"])["routing_ms"])["value"] = 123.4
    assert deterministic_fingerprint(data) == fp
    as_object(as_object(as_array(data["observations"])[0])["routing"])["reason"] = "altered"
    assert deterministic_fingerprint(data) != fp
    loaded = load_result(tmp_path / str(first.run["run_id"]) / "result.json")
    assert loaded.to_dict() == first.to_dict()


def test_hybrid_releases_delegates_when_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = hybrid_config()
    (strategy,) = make_strategies(settings, lambda: 0)
    assert isinstance(strategy, HybridRAG)

    def save_failure(*args: object) -> None:
        raise OutputError("storage failed")

    monkeypatch.setattr("contextra.runner.save_reserved", save_failure)
    with pytest.raises(OutputError):
        run_experiment(
            settings,
            strategies=[strategy],
            output_dir=tmp_path,
            provider=RecordingProvider(settings),
        )
    assert strategy.full.corpus == () and strategy.lexical.passages == ()


def test_v3_generation_usage_preserves_large_integer_totals(tmp_path: Path) -> None:
    settings = hybrid_config()
    usage = 2**53 + 1
    provider = RecordingProvider(settings, lambda _: GenerationResponse("fixture", Usage(usage, 1)))
    result = run_experiment(settings, output_dir=tmp_path, provider=provider)
    loaded = load_result(next(tmp_path.glob("*/result.json")))
    assert loaded.to_dict() == result.to_dict()
    group = as_object(as_object(loaded.to_dict()["aggregates"])["hybrid"])
    prompt = as_object(as_object(group["tokens"])["prompt"])
    assert prompt["provider_reported"] == 12 * usage


def test_v3_routing_uses_stable_floating_reduction() -> None:
    data = run_experiment(hybrid_config()).to_dict()
    observations = [as_object(row) for row in as_array(data["observations"])]
    assert len(observations) == 12
    for row in observations:
        as_object(as_object(row["timings"])["routing_ms"])["value"] = 0.1
    aggregates = aggregate_v3(
        observations,
        [as_object(row) for row in as_array(data["evaluation"])],
        as_object(data["embedding_preparation"]),
        None,
        False,
    )
    timings = as_object(as_object(aggregates["hybrid"])["routing_timings"])
    assert as_object(timings["routing_ms"])["value"] == 1.2000000000000002
